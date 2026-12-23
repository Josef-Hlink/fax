#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
A head-to-head in the simulator as fax/rl/simeval.py --kv-cache plays it, on fax/rl/fastplay.py's
loop: several times the games an hour. Only for RoPE agents that play with a key-value cache. Each
agent is in port 1 in half of the games; every lane plays the same number of games, so short ones
are not over-counted.

    python fax/rl/fasteval.py rl-scratch-100/rl-scratch-100-i2000 masterfox-100 --out x.json
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from fax.config import get_cfg_defaults
from fax.rl.fastplay import FRESH, INFO_COLUMNS, STAGE, Half, Shards
from fax.rl.simeval import STAGE_NAME, load, wilson


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('a')
    parser.add_argument('b')
    parser.add_argument('--games', type=int, default=1024)
    parser.add_argument('--lanes', type=int, default=512, help='Games at once, in two halves.')
    parser.add_argument('--shards', type=int, default=8, help='Processes per half.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--character', default='FX')
    parser.add_argument('--stages', default='mix')
    parser.add_argument('--sdi-cap', type=int, default=2)
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    assert args.lanes % 4 == 0

    device = torch.device('cuda')
    if args.fp32:
        torch.set_float32_matmul_precision('high')
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    models = [load(get_cfg_defaults(), agent, device) for agent in (args.a, args.b)]
    pres = [m.preprocessor for m in models]
    m = args.lanes // 2  # games in a half
    seats = [(0, 1)] * (m // 2) + [(1, 0)] * (m // 2)
    quota = math.ceil(args.games / args.lanes)
    kw = dict(
        data_dir='data/msl', character=args.character, stages=args.stages, sdi_cap=args.sdi_cap
    )
    games: List[Dict] = []
    halves: List[Half] = []
    done = np.zeros((2, m), dtype=np.int64)
    length = np.zeros((2, m), dtype=np.int64)
    dealt = np.zeros((2, m, 2))  # by port
    try:
        for h in range(2):
            shards = Shards(m, args.shards, seed=2 * args.seed + h, **kw)
            halves.append(Half(shards, seats, models, pres, device, dtype, args.seed + h))
        for half in halves:
            half.build()
        for half in halves:
            half.games.wait()
        last = [half.games.frames[:, [*INFO_COLUMNS, STAGE]].copy() for half in halves]
        start, steps = time.time(), 0
        while (done < quota).any():
            for h, half in enumerate(halves):
                if steps:
                    half.games.wait()
                now = half.games.frames[:, [*INFO_COLUMNS, STAGE]].copy()
                fresh = half.games.frames[:, FRESH] > 0
                for w in np.flatnonzero(fresh):
                    if done[h, w] < quota:
                        p1s, p1p, p2s, p2p, stage = last[h][w].tolist()
                        port = 0 if (p1s, -p1p) > (p2s, -p2p) else 1
                        games.append(
                            {
                                'port1': seats[w][0],
                                'winner': seats[w][port],
                                'stocks_left': int(max(p1s, p2s)),
                                'timeout': bool(p1s > 0 and p2s > 0),
                                'frames': int(length[h, w]),
                                'dealt': [float(dealt[h, w, seats[w].index(k)]) for k in (0, 1)],
                                'stage': STAGE_NAME[int(stage)],
                            }
                        )
                    done[h, w] += 1
                    length[h, w] = 0
                    dealt[h, w] = 0
                rise = np.clip(now[:, [3, 1]] - last[h][:, [3, 1]], 0, None)
                dealt[h] += rise * ~fresh[:, None]
                length[h] += 1
                last[h] = now
                half.play()
            steps += 1
        seconds = time.time() - start
        for half in halves:
            half.games.wait()
    finally:
        for half in halves:
            half.games.close()

    minutes = np.array([g['frames'] for g in games]) / 3600
    summary: Dict = {
        'games': len(games),
        'agents': {},
        'started': round(start),
        'minutes': {
            'median': round(float(np.median(minutes)), 2),
            'mean': round(float(minutes.mean()), 2),
        },
        'timeouts': sum(g['timeout'] for g in games),
        'frames_per_second': round(steps * args.lanes / seconds),
        'seconds': round(seconds),
    }
    for k, name in enumerate((args.a, args.b)):
        wins = [g for g in games if g['winner'] == k]
        summary['agents'][name] = {
            'wins': len(wins),
            'games': len(games),
            'win_rate': round(len(wins) / len(games), 4),
            'ci': wilson(len(wins), len(games)),
            'port1_wins': sum(g['port1'] == k for g in wins),
            'stocks_left_when_winning': dict(
                sorted(Counter(g['stocks_left'] for g in wins).items())
            ),
            'damage_per_min': round(sum(g['dealt'][k] for g in games) / minutes.sum(), 1),
        }
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.write_text(json.dumps({'summary': summary, 'games': games}, indent=1))


if __name__ == '__main__':
    main()
