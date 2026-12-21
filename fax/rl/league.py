#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
League self-play in the simulator: several learners in one process, every one of them learning.

Each member is a character and the agent it starts from (`--members FX:masterfox-100 ...`), and
a run of its own in data/weights/<name>-<code>/, as simplay would make it. The games: `n-self` of
each member against itself, and `n-cross` of each pair of members, the two taking turns in port 1;
a member learns from every player it plays, so a cross game teaches both. All members play in one
grouped step (fax/rl/grouped.py) and learn one after another every `rollout` frames, in the
background with --overlap, by selfplay's update. One wandb run logs every member's stats under its
code. Frozen opponents and exploiters come later.

`touch jdh/stop-rl` ends the run after the iteration under way, saving every member first.
"""

import argparse
import copy
import itertools
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import attr
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from tensordict import TensorDict

from fax.config import get_cfg_defaults, setup_logger
from fax.rl.grouped import group, refresh
from fax.rl.selfplay import (
    HEADS,
    INFO,
    Background,
    Learner,
    RLConfig,
    report,
    update_from,
)
from fax.rl.sim import SimEnv, SimGames, SimShards
from fax.rl.stream import StreamingPolicy
from fax.utils.cast import character


class Prefixed:
    """A wandb run that logs one member's stats under its code."""

    def __init__(self, writer, code: str) -> None:
        self.writer, self.code = writer, code

    def log(self, stats: Dict, step: int) -> None:
        self.writer.log({f'{self.code}/{k}': v for k, v in stats.items()}, step=step)


def league_seats(k: int, n_self: int, n_cross: int) -> List[Tuple[int, int]]:
    """Models in port 1 and 2 of every game: each member against itself, then each pair."""
    seats = [(m, m) for m in range(k) for _ in range(n_self)]
    for a, b in itertools.combinations(range(k), 2):
        seats += [(a, b) if i % 2 == 0 else (b, a) for i in range(n_cross)]
    return seats


def play(
    rl: RLConfig,
    members: List[Learner],
    seats: List[Tuple[int, int]],
    games: SimEnv,
    stop_file: Path,
    writer,
) -> None:
    device = torch.device('cuda')
    amp = rl.precision == 'bf16'
    dtype = torch.bfloat16 if amp else torch.float32
    n, K = len(seats), len(members)
    codes = [m.character for m in members]
    # with overlap, play is one update behind: the actors, copies of the policies
    actors = [copy.deepcopy(m.policy).eval() if rl.overlap else m.policy for m in members]
    row_model = torch.tensor([seats[r % n][r // n] for r in range(2 * n)], device=device)
    rows_of = [torch.nonzero(row_model == k).flatten() for k in range(K)]
    order = torch.cat(rows_of)
    off = np.cumsum([0] + [len(r) for r in rows_of])  # member k's rows are order[off[k]:off[k+1]]

    # one grouped stream: each member's rows in chunks of one size, its last chunk padded
    sizes = [len(r) for r in rows_of]
    chunk = next(
        c
        for c in range(max(sizes), 0, -1)
        if sum(-(-s // c) * c for s in sizes) <= 1.125 * sum(sizes)
    )
    slot_models, pad_index, real_pos, pstart = [], [], [], []
    for k, s in enumerate(sizes):
        slots = -(-s // chunk)
        slot_models += [actors[k]] * slots
        pstart.append(len(pad_index))
        real_pos += range(len(pad_index), len(pad_index) + s)
        pad_index += list(range(off[k], off[k] + s)) + [off[k]] * (slots * chunk - s)
    pad_index = torch.tensor(pad_index, device=device)
    real_pos = torch.tensor(real_pos, device=device)
    grouped = group(slot_models)
    stream = StreamingPolicy(grouped, len(pad_index), device, dtype)
    stream.generator = torch.Generator(device).manual_seed(rl.seed)
    row_pos = torch.zeros(2 * n, dtype=torch.long, device=device)
    row_pos[order] = real_pos
    # each member's rows of the cache, to rebuild them after its update
    own = []
    for k in range(K):
        a, b = pstart[k], pstart[k] + sizes[k]
        s = StreamingPolicy(actors[k], 1, device, dtype)
        s.n, s.rows = sizes[k], torch.arange(sizes[k], device=device)
        s.k, s.v, s.t = stream.k[:, a:b], stream.v[:, a:b], stream.t[a:b]
        own.append(s)
    logger.info(f'league: {K} members, rows {sizes}, {len(slot_models)} slots of {chunk}')

    frame = games.frame(120.0)
    if frame is None:
        return
    seq_len = members[0].seq_len
    C = members[0].agent_cfg.model.n_layers * seq_len
    T = rl.rollout
    inputs = frame[0]
    rec_in = [
        torch.stack([inputs[rows_of[k].cpu()] for _ in range(C + T)], dim=1).to(device)
        for k in range(K)
    ]
    widths = members[0].policy.preprocessor.mock_preds_as_tensordict()
    rec_act = [
        TensorDict(
            {h: torch.zeros(sizes[k], C + T, widths[h].shape[-1], device=device) for h in HEADS},
            batch_size=(sizes[k], C + T),
        )
        for k in range(K)
    ]
    rec_dec = [torch.ones(sizes[k], C + T, dtype=torch.bool, device=device) for k in range(K)]
    rec_info = torch.zeros(n, C + T, len(INFO), device=device)
    rec_game = torch.full((n, C + T), -1, dtype=torch.long, device=device)
    n_frames = torch.zeros(2 * n, dtype=torch.long, device=device)
    game_id = torch.zeros(n, dtype=torch.long, device=device)

    results = [{c: deque(maxlen=200) for c in codes if c != codes[k]} for k in range(K)]
    self_lengths = [deque(maxlen=200) for _ in range(K)]
    last_info = torch.zeros(n, len(INFO))
    game_frames = torch.zeros(n, dtype=torch.long)

    def end_game(w: int) -> None:
        p1s, p1p, p2s, p2p = last_info[w].tolist()
        winner = 0 if (p1s, -p1p) > (p2s, -p2p) else 1
        a, b = seats[w]
        if a == b:
            self_lengths[a].append(int(game_frames[w]) / 3600)
        else:
            results[a][codes[b]].append(float(winner == 0))
            results[b][codes[a]].append(float(winner == 1))
        game_frames[w] = 0

    def records(k: int) -> tuple:
        return rec_in[k], rec_act[k], rec_info, rec_game, rec_dec[k]

    def shift() -> None:
        for k in range(K):
            rec_in[k][:, :C] = rec_in[k][:, T:].clone()
            for h in HEADS:
                rec_act[k][h][:, :C] = rec_act[k][h][:, T:].clone()
            rec_dec[k][:, :C] = rec_dec[k][:, T:].clone()
        rec_info[:, :C] = rec_info[:, T:].clone()
        rec_game[:, :C] = rec_game[:, T:].clone()

    def learn_all(snaps: List[tuple]) -> List[Dict[str, float]]:
        return [
            update_from(rl, m, s, rows_of[k], n, C) for k, (m, s) in enumerate(zip(members, snaps))
        ]

    t = 0
    frames_played = 0
    clock = time.time()
    waited = 0.0
    pending: Optional[Background] = None
    compiled = {False: False, True: False}
    learn_stream = torch.cuda.Stream(device)
    stop = False
    while frame is not None:
        inputs, info, new = frame
        for w in torch.nonzero(new).flatten().tolist():
            n_frames[w::n] = 0
            game_id[w] += 1
            end_game(w)
            stream.reset(row_pos[[w, n + w]])
        n_frames += 1
        game_frames += 1
        last_info = info
        now = inputs.to(device)[order]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            out = stream.step(now[pad_index])[real_pos]
        start = time.perf_counter()
        games.send(out, order)
        waited += time.perf_counter() - start

        k_t = C + t
        for k in range(K):
            a, b = off[k], off[k + 1]
            rec_in[k][:, k_t] = now[a:b]
            for h in HEADS:
                rec_act[k][h][:, k_t] = F.one_hot(out[h][a:b].argmax(-1), out[h].shape[-1]).float()
        rec_info[:, k_t] = info.to(device)
        rec_game[:, k_t] = game_id
        t += 1
        frames_played += n

        if t >= T:
            play_end = time.time()
            if rl.overlap:
                stats = pending.wait() if pending is not None else None
                pending = None
                learn_wait = time.time() - play_end
                if stats is not None:
                    for k, m in enumerate(members):
                        stats[k]['learn_wait'] = learn_wait
                        w = Prefixed(writer, codes[k]) if writer is not None else None
                        args = (results[k], self_lengths[k], stats[k], frames_played, clock)
                        stop |= report(m.rl, m, w, *args, waited, play_end, stop_file)
                    if stop:
                        break
                snaps = [tuple(x.clone() for x in records(k)) for k in range(K)]
                shift()
                for m, actor in zip(members, actors):
                    m.behaviour.load_state_dict(actor.state_dict())  # type: ignore[union-attr]
                    actor.load_state_dict(m.policy.state_dict())
                pending = Background(learn_stream, learn_all, snaps)
                policy_update = members[0].iteration >= rl.value_warmup
                if not compiled[policy_update]:
                    # compiling is not thread-safe: play waits for the first updates
                    pending.thread.join()
                    compiled[policy_update] = compiled[False] = True
            else:
                stats = learn_all([records(k) for k in range(K)])
                for k, m in enumerate(members):
                    w = Prefixed(writer, codes[k]) if writer is not None else None
                    args = (results[k], self_lengths[k], stats[k], frames_played, clock)
                    stop |= report(m.rl, m, w, *args, waited, play_end, stop_file)
                if stop:
                    break
                shift()
            # the new parameters, and every member's cache made with them
            refresh(grouped, slot_models)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                for k in range(K):
                    g = rows_of[k]
                    own[k].rebuild_sliding(rec_in[k][:, :C], rec_game[g % n][:, :C], n_frames[g])
            t = 0
            frames_played = 0
            waited = 0.0
            clock = time.time()

        start = time.perf_counter()
        frame = games.frame(30.0)
        waited += time.perf_counter() - start
    if pending is not None:
        pending.wait()
    for m in members:
        m.save('last')


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--name', required=True, help='The league; member <code> is run <name>-<code>.'
    )
    parser.add_argument(
        '--members', nargs='+', required=True, help='<code>:<start agent>, e.g. FX:masterfox-100.'
    )
    parser.add_argument('--n-cross', type=int, default=8, help='Games of each pair of members.')
    parser.add_argument('--sim-data', default='data/msl', help="The simulator's game data.")
    parser.add_argument('--shards', type=int, default=8, help='Processes that step the games.')
    skip = {'name', 'start', 'anchors', 'character', 'n_workers', 'league', 'league_every',
            'opponent_character', 'no_start_anchor', 'kv_cache', 'grouped', 'repeat'}  # fmt: skip
    defaults = {'n_self': 32, 'rollout': 512, 'sliding': True, 'overlap': True, 'kv_cache': True}
    for field in attr.fields(RLConfig):
        if field.name in skip:
            continue
        flag = '--' + field.name.replace('_', '-')
        default = defaults.get(field.name, field.default)
        if field.type is bool or isinstance(field.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(flag, type=type(field.default), default=default)
    args = parser.parse_args()
    values = {f.name: getattr(args, f.name) for f in attr.fields(RLConfig) if f.name not in skip}
    members_spec = [m.split(':', 1) for m in args.members]
    codes = [character(c).code for c, _ in members_spec]
    assert len(set(codes)) == len(codes), 'one member per character'
    seats = league_seats(len(codes), args.n_self, args.n_cross)
    rl = RLConfig(name=args.name, start=members_spec[0][1], anchors=[], character=codes[0],
                  n_workers=len(seats), **values)  # fmt: skip
    assert rl.sliding and rl.repeat == 1, 'the league plays with sliding and no repeat'

    cfg = get_cfg_defaults()
    setup_logger(Path(cfg.paths.logs) / 'league.log')
    torch.manual_seed(rl.seed)
    random.seed(rl.seed)
    if rl.precision == 'tf32':
        torch.set_float32_matmul_precision('high')
    # one compiled graph set per member
    torch._dynamo.config.cache_size_limit = max(64, 8 * len(codes))
    device = torch.device('cuda')
    members = [
        Learner(
            attr.evolve(rl, name=f'{rl.name}-{c}', start=s, character=c, anchors=[]), cfg, device
        )
        for c, (_, s) in zip(codes, members_spec)
    ]
    for m in members:
        assert m.skip == 1, 'the league plays without frame skip for now'
    logger.info(f'league {rl.name}: {codes}, {len(seats)} games: {attr.asdict(rl)}')

    writer = None
    if rl.wandb:
        import wandb

        writer = wandb.init(
            project=rl.wandb_project,
            name=rl.name,
            id=rl.name,
            resume='allow',
            job_type='league',
            config=attr.asdict(rl) | {'members': args.members, 'n_cross': args.n_cross},
        )
    stop_file = Path('jdh/stop-rl').resolve()
    stop_file.unlink(missing_ok=True)
    pairs = [(codes[a], codes[b]) for a, b in seats]
    kw: dict = dict(
        seed=rl.seed, data_dir=args.sim_data, pairs=pairs, stages=rl.stages, sdi_cap=rl.sdi_cap
    )
    sim = (
        SimShards(len(seats), args.shards, **kw) if args.shards > 1 else SimGames(len(seats), **kw)
    )
    try:
        pres = [m.policy.preprocessor for m in members]
        play(rl, members, seats, SimEnv(sim, pres, seats), stop_file, writer)
    except KeyboardInterrupt:
        logger.info('Interrupted')
    finally:
        sim.close()
        if writer is not None:
            writer.finish()
    logger.info('League ended')


if __name__ == '__main__':
    main()
