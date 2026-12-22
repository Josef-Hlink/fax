#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run a simulator head-to-head (simeval.py) and keep what happens in it: every frame of each lane's
first game, for fax/eval/silhouette.py to draw or a script to count in.

    python fax/rl/record.py games.npz [--frames 3600] -- <simeval.py's arguments>

Arrays are (frames, lanes, 2), the players in port order. `last` is the last frame of each lane's
first game, `port1` says which agent (0 = a) had port 1, `stage` is libmelee's stage index and
`argv` simeval's arguments. With --frames, it stops after that many frames, before any result.
"""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

import fax.rl.sim as sim

FIELDS = {
    'action': np.int16,  # an index in list(melee.Action), not the game's ID
    'action_frame': np.int16,  # as libmelee counts it, from 1
    'character': np.int8,
    'position_x': np.float32,
    'position_y': np.float32,
    'facing': np.int8,
    'percent': np.int16,
    'stock': np.int8,
    'shield_strength': np.float16,
    'on_ground': np.int8,
    'jumps_left': np.int8,
    'hitlag_left': np.int8,
    'hitstun_left': np.int16,
    'invulnerable': np.int8,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').strip().split('\n\n')[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--frames', type=int, default=0, help='Stop after this many (0: play on).')
    args, rest = parser.parse_known_args()
    rest = [a for a in rest if a != '--']
    if '--shards' not in rest or rest[rest.index('--shards') + 1] == '1':
        parser.error('needs --shards 2 or more in the simeval arguments')

    frames: dict[str, list[np.ndarray]] = {k: [] for k in FIELDS}
    fresh: list[np.ndarray] = []
    stage: list[np.ndarray] = []
    receive, close = sim.SimShards._receive, sim.SimShards.close

    def save() -> None:
        new = np.stack(fresh)
        new[0] = False
        lanes = new.shape[1]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out,
            last=np.where(new.any(0), new.argmax(0) - 1, len(new) - 1),
            stage=stage[0],
            port1=(np.arange(lanes) >= lanes // 2).astype(np.int8),
            argv=json.dumps(rest),
            **{k: np.stack(v) for k, v in frames.items()},  # type: ignore[arg-type]
        )

    def recording_receive(self: sim.SimShards) -> None:
        receive(self)
        for k, dtype in FIELDS.items():
            both = [self._features[f'p{i}_{k}'] for i in (1, 2)]
            frames[k].append(np.stack(both, -1).astype(dtype))
        fresh.append(self._fresh.copy().astype(bool))
        if not stage:
            stage.append(self._features['stage'].copy())
        if args.frames and len(fresh) >= args.frames:
            close(self)
            save()
            os._exit(0)

    def recording_close(self: sim.SimShards) -> None:
        close(self)
        save()

    sim.SimShards._receive = recording_receive  # type: ignore[method-assign]
    sim.SimShards.close = recording_close  # type: ignore[method-assign]
    sys.argv = ['simeval.py', *rest]
    runpy.run_path(str(Path(__file__).with_name('simeval.py')), run_name='__main__')


if __name__ == '__main__':
    main()
