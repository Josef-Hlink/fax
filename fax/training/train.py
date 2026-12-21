#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training script for FAX - Fox imitation learning on Melee replays.

This script brings together the dataloader, model, and training loop
to demonstrate how all components interact.
"""

import json
import os
import random
import re
import shutil
from pathlib import Path
from typing import Any

import attr
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from tensordict import TensorDict
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from fax.config import CFG, cfg_from_dict, create_parser, model_cfg_path, parse_args
from fax.model import Model
from fax.processing.preprocessor import Preprocessor
from fax.training.dataloader import EpochSampler, get_dataloaders
from fax.utils.cast import learns_fox, set_dir
from fax.utils.runs import OLD_IMITATION_PROJECT, character_of
from fax.utils.writer import DummyWriter, WandbWriter


def train(cfg: CFG, ckpt: dict[str, Any] | None = None) -> None:
    """Train (and finetune) a model, or with `ckpt` resume the run that saved that checkpoint."""
    logger.info('Starting training...' if ckpt is None else 'Resuming training...')

    # get dataloaders
    own_train_loader, own_val_loader = get_dataloaders(cfg, cfg.training.matchup)
    if cfg.training.matchup == 'FXvFX':
        # no need to load (and validate on) the same data twice
        fvf_train_loader, fvf_val_loader = own_train_loader, own_val_loader
    elif learns_fox(cfg.training.matchup) or cfg.training.n_finetune_epochs > 0:
        # the Fox dittos, to finetune on and to see how a Fox learner plays them; their train
        # split is only needed to finetune, so it may be absent otherwise
        fvf_train_loader, fvf_val_loader = get_dataloaders(
            cfg, 'FXvFX', train=cfg.training.n_finetune_epochs > 0
        )
    else:
        # a learner of another character has nothing to learn from how Foxes play each other
        fvf_train_loader, fvf_val_loader = None, None

    # initialize trainer (seeds the RNGs, so the model has to be built after it)
    trainer = Trainer(cfg, ckpt)
    model = trainer.model
    logger.info(f'Model has {sum(p.numel() for p in model.parameters()):,} parameters.')
    # wandb steps are training steps, counted on through the finetuning epochs
    steps_per_epoch = len(own_train_loader)

    phase, start_epoch, best_val_loss = 'pretrain', 1, float('inf')
    if ckpt is not None:
        phase, start_epoch, best_val_loss = ckpt['phase'], ckpt['epoch'] + 1, ckpt['best_val_loss']
        if phase == 'finetune':
            trainer.start_finetune()
        trainer.load_checkpoint(ckpt)
        logger.info(f'Resumed {trainer.run_name} after {phase} epoch {ckpt["epoch"]}')
        # the values logged right before the checkpoint, in case the run never sent them
        step = (start_epoch - 1) * steps_per_epoch
        if phase == 'finetune':
            step += cfg.training.n_epochs * steps_per_epoch
        trainer.writer.log(ckpt['last_logs'], step, commit=False)

    if phase == 'pretrain':
        for epoch in range(start_epoch, cfg.training.n_epochs + 1):
            sampler(own_train_loader).set_epoch(epoch)
            train_loss = trainer.train_epoch(
                own_train_loader, epoch, cfg.training.n_epochs, (epoch - 1) * steps_per_epoch
            )
            if not validates(epoch, cfg.training.n_epochs, cfg.training.val_every):
                logger.info(f'Epoch {epoch}: tl = {train_loss:.4f}')
                trainer.save_checkpoint('pretrain', epoch, best_val_loss, {})
                continue
            own_val_loss = trainer.validate(own_val_loader)
            logs = {'val/own_loss': own_val_loss}
            line = f'Epoch {epoch}: tl = {train_loss:.4f}, own vl = {own_val_loss:.4f}'
            if fvf_val_loader is not None:
                if fvf_val_loader is own_val_loader:
                    logs['val/fvf_loss'] = own_val_loss
                else:
                    logs['val/fvf_loss'] = trainer.validate(fvf_val_loader)
                line += f', FvF vl = {logs["val/fvf_loss"]:.4f}'
            logger.info(line)
            # logged with the first step of the next epoch, as wandb commits rows on train steps
            trainer.writer.log(logs, epoch * steps_per_epoch, commit=False)

            # save best model
            if own_val_loss < best_val_loss:
                best_val_loss = own_val_loss
                trainer.save_weights(trainer.weights_path)
                logger.info(f'Saved new best model with val loss = {best_val_loss:.4f}')
            trainer.save_checkpoint('pretrain', epoch, best_val_loss, logs)

        if cfg.training.n_finetune_epochs == 0:
            logger.info('No finetuning epochs specified, skipping finetuning.')
            trainer.writer.finish()
            logger.info('Training complete.')
            return

        # finetuning phase
        logger.info('Initial training regiment completed. Starting finetuning phase...')
        # finetune the best checkpoint, not whatever the last epoch left us with
        model.load_state_dict(torch.load(trainer.weights_path, map_location=trainer.device))
        logger.info(f'Loaded best pretrained model (val loss = {best_val_loss:.4f})')
        trainer.start_finetune()
        start_epoch, best_val_loss = 1, float('inf')

    first_ft_step = cfg.training.n_epochs * steps_per_epoch
    for epoch in range(start_epoch, cfg.training.n_finetune_epochs + 1):
        # epochs on from pretraining's, as an FvF run finetunes on the loader it pretrained on
        sampler(fvf_train_loader).set_epoch(cfg.training.n_epochs + epoch)
        train_loss = trainer.train_epoch(
            fvf_train_loader,
            epoch,
            cfg.training.n_finetune_epochs,
            first_ft_step + (epoch - 1) * steps_per_epoch,
        )
        if not validates(epoch, cfg.training.n_finetune_epochs, cfg.training.val_every):
            logger.info(f'Finetune epoch {epoch}: tl = {train_loss:.4f}')
            trainer.save_checkpoint('finetune', epoch, best_val_loss, {})
            continue
        fvf_val_loss = trainer.validate(fvf_val_loader)

        logger.info(f'Finetune epoch {epoch}: tl = {train_loss:.4f}, fvf vl = {fvf_val_loss:.4f}')
        logs = {'val/fvf_loss': fvf_val_loss}
        trainer.writer.log(logs, first_ft_step + epoch * steps_per_epoch, commit=False)

        # save best model
        if fvf_val_loss < best_val_loss:
            best_val_loss = fvf_val_loss
            trainer.save_weights(trainer.ft_weights_path)
            logger.info(f'Saved new best finetuned model with Val Loss = {best_val_loss:.4f}')
        trainer.save_checkpoint('finetune', epoch, best_val_loss, logs)

    trainer.writer.finish()
    logger.info('Finetuning complete.')
    return


class Trainer(torch.nn.Module):
    def __init__(self, cfg: CFG, ckpt: dict[str, Any] | None = None):
        super().__init__()
        self.cfg = cfg

        self.run_name = cfg.training.name if ckpt is None else ckpt['run_name']
        # everything of a run lives in one folder named after it: the best pretrained and
        # finetuned weights (each with its model config and stats), run.json and checkpoints
        self.run_path = cfg.paths.weights / self.run_name
        self.weights_path = self.run_path / f'{self.run_name}.pth'
        self.ft_weights_path = self.run_path / f'{self.run_name}-ft.pth'
        self.ckpt_path = self.run_path / 'ckpt'
        self.ckpt_path.mkdir(parents=True, exist_ok=True)

        logger.info(f'Run name: {self.run_name}')
        run_id = None if ckpt is None else ckpt['wandb_id']
        # a resumed run stays in its project; checkpoints from before PROJECT lack it
        project = None if ckpt is None else ckpt.get('wandb_project', OLD_IMITATION_PROJECT)
        self.writer: WandbWriter | DummyWriter = DummyWriter(cfg, self.run_name)
        if cfg.base.wandb:
            self.writer = WandbWriter(cfg, self.run_name, run_id, project)
        write_run_info(self.run_path, cfg, self.run_name, self.writer)
        # seed everything (only after picking the run name, which should stay unique per run);
        # this covers weight init and, through the main torch RNG, the dataloader workers
        random.seed(cfg.base.seed)
        np.random.seed(cfg.base.seed)
        torch.manual_seed(cfg.base.seed)

        self.model = Model(Preprocessor(cfg), cfg)
        self.device = torch.device('cuda' if cfg.base.n_gpus > 0 else 'cpu')
        self.model.to(self.device)
        self.to(self.device)
        cuda = self.device.type == 'cuda'
        # bf16: the forward pass in bfloat16 where it is safe (autocast keeps softmax, norms and
        # the loss in float32), about 2x faster on the 3090; tf32: float32 with TF32 matmuls
        self.amp_dtype = torch.bfloat16 if cuda and cfg.training.precision == 'bf16' else None
        torch.backends.cuda.matmul.allow_tf32 = cfg.training.precision != 'fp32'
        torch.backends.cudnn.allow_tf32 = cfg.training.precision != 'fp32'
        if cuda and cfg.training.compile:
            # in place, so the weights keep their names in state_dict
            self.model.compile()

        lr, wd, b1, b2 = map(lambda x: getattr(cfg.optim, x), ['lr', 'wd', 'b1', 'b2'])
        self.optimizer = AdamW(
            self.model.parameters(), lr=lr, weight_decay=wd, betas=(b1, b2), fused=cuda
        )
        total_steps = cfg.training.n_epochs * cfg.training.n_samples // cfg.training.batch_size
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps, eta_min=1e-6)

    def start_finetune(self) -> None:
        """Give the finetuning phase its own optimizer and schedule, at a fraction of the lr."""
        cfg = self.cfg
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg.optim.lr * cfg.training.finetune_lr_frac,
            weight_decay=cfg.optim.wd,
            betas=(cfg.optim.b1, cfg.optim.b2),
            fused=self.device.type == 'cuda',
        )
        steps_per_epoch = cfg.training.n_samples // cfg.training.batch_size
        total_steps = cfg.training.n_finetune_epochs * steps_per_epoch
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps, eta_min=1e-6)

    def save_checkpoint(
        self, phase: str, epoch: int, best_val_loss: float, last_logs: dict[str, float]
    ) -> None:
        """
        Save everything a run needs to continue after `epoch` of `phase`: model, optimizer,
        schedule, the best val loss so far and the RNG states (they decide the next epoch's
        samples). Keeps the last two checkpoints, in case the newest one is unreadable.
        """
        state = {
            'version': CKPT_VERSION,
            'run_name': self.run_name,
            'wandb_id': self.writer.run_id,
            'wandb_project': self.writer.project,
            'cfg': json.loads(json.dumps(self.cfg.to_dict(), default=str)),
            'phase': phase,
            'epoch': epoch,
            'best_val_loss': best_val_loss,
            'last_logs': last_logs,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'rng': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None,
            },
        }
        atomic_save(state, self.ckpt_path / f'{phase}-{epoch:04d}.pt')
        for old in list_checkpoints(self.ckpt_path)[:-2]:
            old.unlink()

    def load_checkpoint(self, ckpt: dict[str, Any]) -> None:
        """Restore what save_checkpoint saved; the optimizer must be the one of the saved phase."""
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.scheduler.load_state_dict(ckpt['scheduler'])
        rng = ckpt['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None and self.device.type == 'cuda':
            torch.cuda.set_rng_state_all(rng['cuda'])

    def save_weights(self, weights_path: Path) -> None:
        """Save the model, together with its config and the stats its inputs are normalized with."""
        atomic_save(self.model.state_dict(), weights_path)
        model_cfg_path(weights_path).write_text(json.dumps(attr.asdict(self.cfg.model), indent=2))
        bucket = set_dir(self.cfg.training.matchup)
        shutil.copyfile(
            self.cfg.paths.mds / bucket / 'train' / 'stats.json',
            weights_path.with_suffix('.stats.json'),
        )

    def train_epoch(
        self, train_loader: DataLoader, epoch: int, n_epochs: int, first_step: int
    ) -> float:
        """Train the model on the provided dataloader for one epoch.
        Args:
            train_loader: DataLoader providing training batches.
            epoch: Current epoch number (1-indexed).
            n_epochs: Total number of epochs.
            first_step: The (wandb) step number of the epoch's first batch.
        Returns:
            Average training loss over the epoch.
        """
        self.model.train()
        total_loss = 0.0

        for i, batch in enumerate(tqdm(train_loader, desc=f'epoch {epoch}/{n_epochs}')):
            inputs = batch['inputs'].to(self.device, non_blocking=True)
            targets = batch['targets'].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                outputs = self.model(inputs, targets)
                loss = compute_loss(outputs, targets)
            loss.backward()
            self.optimizer.step()
            # the learning rate this step was taken with (logging it after the commit, as before,
            # attached every value to the next step)
            lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()

            total_loss += loss.item()
            step = first_step + i + 1  # steps taken, this one included
            logs = {
                'train/loss': loss.item(),
                'train/lr': lr,
                # to line up runs whose epochs differ in size; finetuning counts on
                'train/epoch': step / len(train_loader),
                'train/samples': step * self.cfg.training.batch_size,
            }
            self.writer.log(logs, first_step + i, commit=True)

        return total_loss / len(train_loader)

    def validate(self, val_loader: DataLoader) -> float:
        """Evaluate the model on the provided validation dataloader.
        Args:
            val_loader: DataLoader providing validation batches.
        Returns:
            Average validation loss.
        """
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'validating'):
                inputs = batch['inputs'].to(self.device, non_blocking=True)
                targets = batch['targets'].to(self.device, non_blocking=True)
                with self.autocast():
                    outputs = self.model(inputs, targets)
                    loss = compute_loss(outputs, targets)
                total_loss += loss.item()

        return total_loss / len(val_loader)

    def autocast(self) -> torch.autocast:
        """The precision of the forward pass: bf16 autocast, or nothing (float32 / TF32)."""
        return torch.autocast(
            self.device.type,
            dtype=self.amp_dtype or torch.bfloat16,
            enabled=self.amp_dtype is not None,
        )

    @property
    def log_dir(self):
        return self.cfg.paths.logs


# bump when the checkpoint layout changes
CKPT_VERSION = 1


def validates(epoch: int, n_epochs: int, val_every: int) -> bool:
    """Whether a phase validates (and so may save its best weights) after `epoch`: every
    `val_every` epochs, and after its last."""
    return epoch % val_every == 0 or epoch == n_epochs


def sampler(loader: DataLoader | None) -> EpochSampler:
    assert loader is not None and isinstance(loader.sampler, EpochSampler)
    return loader.sampler


def atomic_save(obj: Any, path: Path) -> None:
    """torch.save `obj` so that `path` holds either the old file or the whole new one, even
    after a crash or a power cut halfway through."""
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def list_checkpoints(directory: Path) -> list[Path]:
    """A run's checkpoints, oldest first (pretraining epochs before finetuning ones)."""

    def order(path: Path) -> tuple[bool, int]:
        phase, epoch = path.stem.split('-')
        return phase == 'finetune', int(epoch)

    return sorted(directory.glob('*-[0-9][0-9][0-9][0-9].pt'), key=order)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint file, or the newest readable one of a run's checkpoint directory."""
    assert path.exists(), f'{path} does not exist'
    paths = list_checkpoints(path)[::-1] if path.is_dir() else [path]
    assert paths, f'No checkpoints in {path}'
    for p in paths:
        try:
            # our own files, and they hold RNG states (numpy arrays among them)
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
        except Exception as e:  # noqa: BLE001
            logger.warning(f'Could not read checkpoint {p}: {e}')
            continue
        assert ckpt['version'] == CKPT_VERSION, f'{p} has checkpoint version {ckpt["version"]}'
        logger.info(f'Loaded checkpoint {p}')
        return ckpt
    raise RuntimeError(f'No readable checkpoint in {path}')


RUN_NAME = re.compile(r'[a-z0-9]+(-[a-z0-9]+)*')


def check_run_name(name: str, weights: Path) -> None:
    """A new run's name must be a lowercase slug that no earlier run in `weights` has taken."""
    assert name, 'Name the run with --name: a few words saying what it tests, e.g. masterfox-2k'
    assert RUN_NAME.fullmatch(name), f"'{name}' is not lowercase letters and digits joined by '-'"
    assert not name.endswith('-ft'), f"'{name}' ends in -ft, which marks a run's finetuned weights"
    taken = weights / name
    assert not taken.exists(), f'{taken} exists: pick another name, or continue it with --resume'


def write_run_info(run_path: Path, cfg: CFG, name: str, writer: WandbWriter | DummyWriter) -> None:
    """
    Write run.json to the run's folder: its name, matchup (eval dresses the agent by it), wandb
    run and full config, so the weights on disk and the wandb run can each be found from the other.
    """
    info = {
        'name': name,
        'matchup': cfg.training.matchup,
        'wandb_project': writer.project,
        'wandb_id': writer.run_id,
        'group': name,  # an imitation run starts a line of agents
        'character': character_of(cfg.training.matchup),
        'cfg': cfg.to_dict(),
    }
    (run_path / 'run.json').write_text(json.dumps(info, indent=2, default=str))


def compute_loss(outputs: TensorDict, targets: TensorDict) -> torch.Tensor:
    """
    Compute loss for each controller head.

    Args:
        outputs: Model predictions (TensorDict with keys: main_stick, c_stick, buttons, shoulder)
        targets: Ground truth targets (TensorDict with same keys)

    Returns:
        Total loss as a single scalar tensor.
    """
    losses = {}

    # cross-entropy loss for each head (all are categorical)
    for head_name in ['main_stick', 'c_stick', 'buttons', 'shoulder']:
        # convert one-hot targets to class indices
        target_indices = targets[head_name].argmax(dim=-1)  # (B, L)

        # reshape for cross-entropy: (B*L, num_classes) and (B*L,)
        B, L, C = outputs[head_name].shape
        pred_flat = outputs[head_name].view(B * L, C)
        target_flat = target_indices.view(B * L)

        losses[head_name] = F.cross_entropy(pred_flat, target_flat)

    # total loss is sum of individual losses
    return torch.stack(list(losses.values())).sum()


if __name__ == '__main__':
    exposed_args = {
        'PATHS': 'mds weights',
        'BASE': 'seed debug wandb n-gpus',
        'MODEL': 'n-layers n-heads seq-len emb-dim dropout gamma inputs heads pos frame-skip',
        'OPTIM': 'lr wd b1 b2',
        'TRAINING': '*',  # NOTE: this exposes all exp args
    }
    parser = create_parser(exposed_args)
    parser.add_argument(
        '--resume',
        type=Path,
        default=None,
        help='Continue a run: give its name, its checkpoint directory (<weights>/<name>/ckpt) '
        + 'or one checkpoint file. The run keeps its own settings: other arguments are ignored.',
    )
    args = parser.parse_args()
    cfg = parse_args(args, __file__)
    ckpt = None
    if args.resume is not None:
        resume = args.resume
        if not resume.exists() and len(resume.parts) == 1:
            resume = cfg.paths.weights / resume / 'ckpt'
        ckpt = load_checkpoint(resume)
        cfg = cfg_from_dict(ckpt['cfg'])
    else:
        check_run_name(cfg.training.name, cfg.paths.weights)
    assert cfg.training.matchup is not None, 'Matchup must be specified.'
    train(cfg, ckpt)
