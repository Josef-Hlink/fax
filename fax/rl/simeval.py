#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
A head-to-head of two agents in melee-sim-light (fax/rl/sim.py), to compare with one in Dolphin
(fax/eval/h2h_stats.py): on Battlefield, each agent as its character (--character, --b-character;
dittos of one by default), half the games with each agent in port 1,
every game a lane of one batch that plays a fixed number of games, so short games are not
over-counted. Prints and writes (--out) the win rates with 95% intervals, per port too, the
stocks left by winners, damage per minute and game length.

An agent is a run name (data/weights/<run>/<run>.pth) or <run>/<weights name> for other weights
of a run, e.g. rl-overnight-5h/rl-overnight-5h-i0300.
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tensordict import TensorDict

from fax.config import CFG, get_cfg_defaults, with_model_cfg
from fax.model import Model
from fax.processing.preprocessor import Preprocessor
from fax.rl.sim import STAGE_EMBED, STAGES, SimEnv, SimGames, SimShards
from fax.rl.stream import StreamingPolicy
from fax.utils.cast import character
from fax.utils.runs import log_eval

# the index the model embeds -> the stage's name
STAGE_NAME = {int(e): s for e, s in zip(STAGE_EMBED, STAGES)}


def weights_path(cfg: CFG, agent: str) -> Path:
    run, _, name = agent.partition('/')
    return cfg.paths.weights / run / f'{name or run}.pth'


def load(cfg: CFG, agent: str, device: torch.device) -> Model:
    w = weights_path(cfg, agent)
    agent_cfg = with_model_cfg(cfg, w)
    model = Model(Preprocessor(agent_cfg, w.with_suffix('.stats.json')), agent_cfg)
    model.load_state_dict(torch.load(w, map_location='cpu'))
    return model.to(device).eval()


def sampled(out: TensorDict) -> TensorDict:
    """A press drawn from every head's logits, as one-hots. Detached heads return plain logits, and
    SimEnv.send plays the likeliest option of what it gets: undrawn, such an agent stands still."""
    return out.apply(
        lambda x: torch.nn.functional.one_hot(
            torch.distributions.Categorical(logits=x.float()).sample(), x.shape[-1]
        ).float()
    )  # type: ignore


def wilson(wins: int, games: int) -> List[float]:
    if games == 0:
        return [0.0, 1.0]
    z = 1.96
    p = wins / games
    centre = (p + z * z / (2 * games)) / (1 + z * z / games)
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / (1 + z * z / games)
    return [round(centre - half, 4), round(centre + half, 4)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('a', help='One agent.')
    parser.add_argument('b', help='The other.')
    parser.add_argument('--games', type=int, default=1024)
    parser.add_argument('--lanes', type=int, default=256, help='Games played at once (even).')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sim-data', default='data/msl')
    parser.add_argument(
        '--character', default='FX', help="a's character: a code from cast.py (MT)."
    )
    parser.add_argument(
        '--b-character', default=None, help="b's character, if not a's: a code from cast.py."
    )
    parser.add_argument('--shards', type=int, default=1, help='Processes that step the games.')
    parser.add_argument(
        '--stages',
        default='BATTLEFIELD',
        help="Every game's stage: 'mix' (the ranked archive's), one or several (fax/rl/sim.py).",
    )
    parser.add_argument(
        '--sdi-cap',
        type=int,
        default=-1,
        help='At most this many SDIs per hitlag window for every player (fax/rl/sdi_cap.py).',
    )
    parser.add_argument('--out', type=Path, help='Where to write the results (JSON).')
    parser.add_argument(
        '--wandb', action='store_true', help="Log the result as an eval run in a's line."
    )
    parser.add_argument(
        '--kv-cache',
        nargs='?',
        const='ab',
        default='',
        choices=['a', 'b', 'ab'],
        help='Play with a key-value cache (fax/rl/stream.py): both agents, or only a or b.',
    )
    parser.add_argument(
        '--fp32',
        action='store_true',
        help='Play in fp32 with TF32 matmuls, as eval does: fp32 agents can play worse in bf16.',
    )
    args = parser.parse_args()
    assert args.lanes % 2 == 0

    cfg = get_cfg_defaults()
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    if args.fp32:
        torch.set_float32_matmul_precision('high')  # as eval: TF32 matmuls
    models = [load(cfg, args.a, device), load(cfg, args.b, device)]
    infer = [torch.compile(m, mode='default') for m in models]
    cached = ['a' in args.kv_cache, 'b' in args.kv_cache]
    seq_len = models[0].block_size
    assert models[1].block_size == seq_len, 'the agents differ in seq_len'

    n = args.lanes
    # lanes [0, n/2): a in port 1; the rest: b in port 1
    seats: List[Tuple[int, int]] = [(0, 1)] * (n // 2) + [(1, 0)] * (n // 2)
    quota = math.ceil(args.games / n)
    chars = (character(args.character).code, character(args.b_character or args.character).code)
    pairs = None if chars[0] == chars[1] else [(chars[s[0]], chars[s[1]]) for s in seats]
    sim = (
        SimShards(
            n,
            args.shards,
            seed=args.seed,
            data_dir=args.sim_data,
            character=args.character,
            pairs=pairs,
            stages=args.stages,
            sdi_cap=args.sdi_cap,
        )
        if args.shards > 1
        else SimGames(
            n,
            seed=args.seed,
            data_dir=args.sim_data,
            character=args.character,
            pairs=pairs,
            stages=args.stages,
            sdi_cap=args.sdi_cap,
        )
    )
    env = SimEnv(sim, [m.preprocessor for m in models], seats)

    row_model = torch.tensor([seats[r % n][r // n] for r in range(2 * n)], device=device)
    groups = [torch.nonzero(row_model == m).flatten() for m in range(2)]
    order = torch.cat(groups)
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    streams = [StreamingPolicy(m, len(g), device, dtype=dtype) for m, g in zip(models, groups)]
    # each row's place in its model's group
    pos = torch.zeros(2 * n, dtype=torch.long, device=device)
    for g in groups:
        pos[g] = torch.arange(len(g), device=device)
    frame = env.frame(0)
    assert frame is not None
    window = torch.stack([frame[0] for _ in range(seq_len)], dim=-1).to(device)
    n_frames = torch.zeros(2 * n, dtype=torch.long, device=device)
    rows = torch.arange(2 * n, device=device)

    done = np.zeros(n, dtype=np.int64)  # games booked per lane
    frames = np.zeros(n, dtype=np.int64)
    dealt = np.zeros((n, 2))  # damage dealt this game by port 1 and 2
    last = frame[1].numpy()
    last_stage = frame[0]['stage'][:n].numpy().copy()  # each lane's stage, as the model embeds it
    games: List[Dict] = []
    start = time.time()
    steps = 0
    # a model with frame skip k decides on every k-th frame and holds its presses in between
    skips = [m.preprocessor.cfg.model.frame_skip for m in models]
    last_out: list = [None, None]  # each model's last presses
    while (done < quota).any():
        inputs, info, new = frame
        info_np = info.numpy()
        for w in np.flatnonzero(new.numpy()):
            n_frames[w::n] = 0
            for r in (w, n + w):
                streams[int(row_model[r])].reset(pos[r : r + 1])
            if done[w] < quota:
                p1s, p1p, p2s, p2p = last[w]
                winner_port = 0 if (p1s, -p1p) > (p2s, -p2p) else 1
                games.append(
                    {
                        'port1': seats[w][0],
                        'winner': seats[w][winner_port],
                        'stocks_left': int(max(p1s, p2s)),
                        'timeout': bool(p1s > 0 and p2s > 0),
                        'frames': int(frames[w]),
                        'dealt': [float(dealt[w, seats[w].index(m)]) for m in range(2)],
                        'stage': STAGE_NAME[int(last_stage[w])],
                    }
                )
                done[w] += 1
            frames[w] = 0
            dealt[w] = 0
        # damage: rises of the other port's percent within a game (percent drops at a death)
        same = ~new.numpy()
        rise = np.clip(info_np[:, [3, 1]] - last[:, [3, 1]], 0, None) * same[:, None]
        dealt += rise
        frames += 1
        last = info_np
        last_stage = inputs['stage'][:n].numpy().copy()

        decide = [steps % k == 0 for k in skips]
        if all(decide):
            live = rows
        else:
            live = torch.cat([g for m, g in enumerate(groups) if decide[m]] + [rows[:0]])
        if len(live):
            nf = n_frames[live]
            full = live[nf >= seq_len]
            at = nf.clamp(max=seq_len - 1)
            for key, win in window.items():
                if len(full):
                    win[full, :-1] = win[full, 1:].clone()
                win[live, at] = inputs[key][live.cpu()].to(device)
            n_frames[live] += 1
        idx = (n_frames - 1).clamp(min=0, max=seq_len - 1)  # each row's frame in its window
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=not args.fp32):
            for m, g in enumerate(groups):
                if decide[m]:
                    press = (
                        streams[m].step(window[g, idx[g]])
                        if cached[m]
                        else infer[m](window[g], temperature=1.0)[
                            torch.arange(len(g), device=device), idx[g]
                        ]
                    )
                    last_out[m] = press if models[m].heads == 'autoregressive' else sampled(press)
            out = torch.cat(last_out, dim=0)  # type: ignore
        env.send(out, order)
        frame = env.frame(0)
        assert frame is not None
        steps += 1
        if steps % 3600 == 0:
            print(
                f'{steps} frames, {int(done.sum())} games, '
                f'{steps * n / (time.time() - start):.0f} frames/s',
                flush=True,
            )

    sim.close()
    names = [args.a, args.b]
    summary: Dict = {'games': len(games), 'agents': {}, 'started': round(start)}
    minutes = np.array([g['frames'] for g in games]) / 3600
    summary['minutes'] = {
        'median': round(float(np.median(minutes)), 2),
        'mean': round(float(minutes.mean()), 2),
    }
    summary['timeouts'] = sum(g['timeout'] for g in games)
    for m, name in enumerate(names):
        wins = [g for g in games if g['winner'] == m]
        by_port = {}
        for port in (1, 2):
            mine = [g for g in games if (g['port1'] == m) == (port == 1)]
            won = sum(g['winner'] == m for g in mine)
            by_port[port] = {'wins': won, 'games': len(mine), 'ci': wilson(won, len(mine))}
        summary['agents'][name] = {
            'wins': len(wins),
            'games': len(games),
            'win_rate': round(len(wins) / len(games), 4),
            'ci': wilson(len(wins), len(games)),
            'by_port': by_port,
            'stocks_left_when_winning': dict(
                sorted(Counter(g['stocks_left'] for g in wins).items())
            ),
            'damage_per_min': round(sum(g['dealt'][m] for g in games) / minutes.sum(), 1),
        }
        by_stage = {}
        for stage in STAGES:
            here = [g for g in games if g['stage'] == stage]
            if here:
                won = sum(g['winner'] == m for g in here)
                by_stage[stage] = {'wins': won, 'games': len(here), 'ci': wilson(won, len(here))}
        summary['agents'][name]['by_stage'] = by_stage
    if getattr(sim, 'sdi_caps', None):  # SimGames in this process (--shards 1): the cap's counts
        per_window = sum(c.per_window for c in sim.sdi_caps)
        summary['sdi'] = {
            'cap': args.sdi_cap,
            'held': sum(c.capped for c in sim.sdi_caps),
            'windows_by_sdis': {i: int(k) for i, k in enumerate(per_window) if k},
        }
    summary['frames_per_second'] = round(steps * n / (time.time() - start))
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.write_text(json.dumps({'summary': summary, 'games': games}, indent=1))
    if args.wandb:
        log_eval(
            cfg.paths.weights,
            'sim',
            args.a,
            args.b,
            summary,
            character=chars[0],
            b_character=chars[1],
            kv_cache=args.kv_cache,
            seed=args.seed,
        )


if __name__ == '__main__':
    main()
