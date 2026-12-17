#!/usr/bin/env python3
"""
Finetune an agent to play with a key-value cache: on long stretches of games, each frame
attending to the seq_len frames before it in every layer (Model.forward_sliding), which is what
the cache (fax/rl/stream.py) plays, instead of on windows that each start afresh.

A stretch of --seq frames starts at a random frame of a replay, or at its first frame with
--from-start; when it doesn't start at the first frame, its first --warm frames are context only
(their own context is cut short), not scored. Validation scores the same stretches every time,
from the start of the agent's validation replays and from random frames.

Saves the weights as a run of its own (data/weights/<name>), with the agent's stats, its model
config and run.json, every --val-every steps when validation improves; logs to wandb and to
data/logs/<name>.jsonl, with the time each step spends waiting for data and computing.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import attr
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from tensordict import TensorDict
from torch.utils.data import DataLoader

from fax.config import get_cfg_defaults, model_cfg_path, with_model_cfg
from fax.model import Model
from fax.processing.preprocessor import Preprocessor
from fax.training.dataloader import (
    VAL_SEED,
    EpochSampler,
    FAXDataset,
    collate_tensordicts,
)
from fax.training.train import atomic_save, check_run_name
from fax.utils.runs import PROJECT, line_of, summary_fields

HEADS = ('main_stick', 'c_stick', 'buttons', 'shoulder')


class StretchDataset(FAXDataset):
    """FAXDataset of stretches of `seq` frames, each with the frames to score (`scored`)."""

    def __init__(self, cfg, matchup, split, seq: int, warm: int, from_start: float) -> None:
        super().__init__(
            attr.evolve(cfg, model=attr.evolve(cfg.model, seq_len=seq)), matchup, split
        )
        self.warm, self.from_start = warm, from_start
        self._start = 0

    def window_start(self, rng: random.Random, n_frames: int) -> int:
        self._start = 0 if rng.random() < self.from_start else super().window_start(rng, n_frames)
        return self._start

    def __getitem__(self, item: tuple[int, int]) -> TensorDict:
        td = super().__getitem__(item)
        n = td['inputs'].shape[0]
        scored = torch.ones(n, dtype=torch.bool)
        if self._start > 0:
            scored[: self.warm] = False
        td['scored'] = scored
        return td


def loader(cfg, mds: Path, split: str, args, n_samples: int, seed: int) -> DataLoader:
    cfg = attr.evolve(
        cfg,
        paths=attr.evolve(cfg.paths, mds=mds),
        training=attr.evolve(cfg.training, matchup='FXvA', both_perspectives=True),
    )
    data = StretchDataset(cfg, 'FXvA', split, args.seq, args.warm, args.from_start)
    return DataLoader(
        data,
        batch_size=args.batch,
        sampler=EpochSampler(len(data), n_samples, seed),
        collate_fn=collate_tensordicts,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        generator=torch.Generator().manual_seed(seed),
    )


def masked_loss(outputs: TensorDict, targets: TensorDict, scored: torch.Tensor):
    """The sum over heads of the mean cross-entropy over scored frames, and each head's."""
    per_head = {}
    n = scored.sum()
    for h in HEADS:
        logits = outputs[h].float()
        ce = F.cross_entropy(
            logits.flatten(0, 1), targets[h].argmax(-1).flatten(), reduction='none'
        ).view(scored.shape)
        per_head[h] = (ce * scored).sum() / n
    return torch.stack(list(per_head.values())).sum(), per_head


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('agent', help='Run name of the agent to finetune.')
    p.add_argument('--name', required=True, help='Run name of the finetuned agent.')
    p.add_argument('--mds', type=Path, required=True, help="Views holding the agent's FXvA set.")
    p.add_argument('--seq', type=int, default=4096, help='Frames per stretch.')
    p.add_argument(
        '--warm', type=int, default=1024, help="Context-only frames at a stretch's start."
    )
    p.add_argument('--from-start', type=float, default=0.1, help='Share of stretches from frame 0.')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--warmup', type=int, default=100, help='Steps of linear lr warmup.')
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--val-every', type=int, default=500)
    p.add_argument('--val-samples', type=int, default=256)
    p.add_argument('--precision', choices=['bf16', 'tf32', 'fp32'], required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--no-wandb', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--profile', type=int, default=0, help='Profile this many steps, then exit.')
    args = p.parse_args()

    base = get_cfg_defaults()
    src = base.paths.weights / args.agent / f'{args.agent}.pth'
    cfg = with_model_cfg(base, src)
    if not args.profile:
        check_run_name(args.name, cfg.paths.weights)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = args.precision != 'fp32'
    torch.backends.cudnn.allow_tf32 = args.precision != 'fp32'
    amp = args.precision == 'bf16'

    stats = src.with_suffix('.stats.json')
    view_stats = args.mds / 'fxva' / 'train' / 'stats.json'
    assert view_stats.read_bytes() == stats.read_bytes(), f'{view_stats} differs from {stats}'
    model = Model(Preprocessor(cfg, stats), cfg)
    model.load_state_dict(torch.load(src, map_location='cpu'))
    model.to(dev)
    fwd = model.forward_sliding if args.no_compile else torch.compile(model.forward_sliding)

    train = loader(cfg, args.mds, 'train', args, args.steps * args.batch, args.seed)
    val = loader(cfg, args.mds, 'val', args, args.val_samples, VAL_SEED)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=cfg.optim.wd,
        betas=(cfg.optim.b1, cfg.optim.b2),
        fused=True,
    )

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))

    def autocast():
        return torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp)

    def validate() -> dict:
        model.eval()
        tot = {h: 0.0 for h in HEADS}
        n = 0
        with torch.no_grad():
            for b in val:
                b = b.to(dev, non_blocking=True)
                with autocast():
                    out = fwd(b['inputs'], b['targets'])
                _, per = masked_loss(out, b['targets'], b['scored'])
                k = int(b['scored'].sum())
                for h in HEADS:
                    tot[h] += per[h].item() * k
                n += k
        model.train()
        res = {f'val/{h}': tot[h] / n for h in HEADS}
        res['val/loss'] = sum(tot.values()) / n
        return res

    run_path = cfg.paths.weights / args.name
    weights = run_path / f'{args.name}.pth'
    writer = None
    log_path = cfg.paths.logs / f'{args.name}.jsonl'
    if not args.profile:
        run_path.mkdir(parents=True)
        info = {
            'name': args.name,
            'matchup': 'FXvA',
            'finetuned_from': args.agent,
            # in the line of the agent it finetunes
            'group': line_of(base.paths.weights, args.agent),
            'character': 'FX',
            'sliding': vars(args) | {'mds': str(args.mds)},
            'cfg': json.loads(json.dumps(cfg.to_dict(), default=str)),
        }
        if not args.no_wandb:
            import wandb

            writer = wandb.init(
                project=PROJECT,
                name=args.name,
                config=info | summary_fields('FXvA', info['group'], start=args.agent),
                job_type='slide',
                group=info['group'],
            )
            info['wandb_project'], info['wandb_id'] = writer.project, writer.id
        (run_path / 'run.json').write_text(json.dumps(info, indent=2, default=str))
        logger.add(cfg.paths.logs / f'{args.name}.log')

    def save() -> None:
        atomic_save(model.state_dict(), weights)
        model_cfg_path(weights).write_text(json.dumps(attr.asdict(cfg.model), indent=2))
        shutil.copyfile(stats, weights.with_suffix('.stats.json'))

    def log(row: dict, step: int) -> None:
        row = {'step': step, 'time': time.time()} | row
        if writer is not None:
            writer.log(row, step=step)
        if not args.profile:
            with open(log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')

    if args.profile:
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=args.profile // 2, warmup=2, active=4),
            record_shapes=False,
        )
        prof.start()
    else:
        v = validate()
        best = v['val/loss']
        logger.info(f'step 0: {v}')
        log(v, 0)

    model.train()
    t_last = time.time()
    waits, computes, frames = [], [], 0
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for step, b in enumerate(train, start=1):
        t_data = time.time()
        b = b.to(dev, non_blocking=True)
        for g in opt.param_groups:
            g['lr'] = lr_at(step - 1)
        ev0.record()
        with autocast():
            out = fwd(b['inputs'], b['targets'])
            loss, per = masked_loss(out, b['targets'], b['scored'])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        opt.step()
        ev1.record()
        torch.cuda.synchronize()
        t_end = time.time()
        waits.append(t_data - t_last)
        computes.append(ev0.elapsed_time(ev1) / 1000)
        frames += int(b['scored'].numel())
        t_last = t_end
        if args.profile:
            prof.step()
            if step >= args.profile:
                prof.stop()
                print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=25))
                print(f'peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
                print(
                    f'step: wait {np.mean(waits[3:]):.3f} s, compute {np.mean(computes[3:]):.3f} s'
                )
                return
            continue
        if step % 20 == 0:
            span = sum(waits) + sum(computes)
            row = {
                'train/loss': loss.item(),
                'train/lr': lr_at(step - 1),
                'train/grad_norm': gnorm.item(),
                'perf/frames_per_s': frames / span,
                'perf/data_wait_frac': sum(waits) / span,
                'perf/step_s': span / len(waits),
                'perf/peak_mem_gib': torch.cuda.max_memory_allocated() / 2**30,
            } | {f'train/{h}': per[h].item() for h in HEADS}
            log(row, step)
            waits, computes, frames = [], [], 0
        if step % args.val_every == 0 or step == args.steps:
            v = validate()
            logger.info(f'step {step}: loss {loss.item():.4f}, {v}')
            if v['val/loss'] < best:
                best = v['val/loss']
                save()
                logger.info(f'saved, val loss {best:.4f}')
            log(v | {'val/best': best}, step)
            t_last = time.time()
    if writer is not None:
        writer.finish()
    logger.info('done')


if __name__ == '__main__':
    main()
