#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script puts together the datasets the agents train on: per bucket (nofox, onefox, twofox)
a train and a val split of the requested sizes, copied out of the pools that slp_to_mds.py
made, into flat arrays of frames (see frames.py). No replay is parsed here, so making another
dataset is cheap.

Besides the buckets there is FvA (`--fva <ranks>`): the Fox's side of every FvF and FvX game
in which a Fox of those ranks plays, e.g. only Master Foxes.
"""

import json
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from loguru import logger
from streaming import StreamingDataset
from tqdm import tqdm

from fax.config import create_parser, parse_args
from fax.dataprep.database import DataBase
from fax.dataprep.frames import BLOCK, EGOS, FramesWriter
from fax.dataprep.index_slp import BUCKETS
from fax.dataprep.slp_to_mds import FAILED, POOL_DIR, pick_order
from fax.utils.schema import (
    COMPACT_CODES,
    COMPACT_TYPE_BY_COLUMN,
    NP_TYPE_BY_COLUMN,
    UNUSED_COLUMNS,
)


def pick_replays(
    db: DataBase, bucket: int, n_train: int, n_val: int, seed: int
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Pick the replays of a bucket's train and val split from the pools, in the seeded order.

    The index remembers which split a replay was picked for, and those come first: a bigger
    dataset contains the smaller one, and a replay never moves from one split to the other.
    """
    replays = [r for r in db.replays_in_bucket(bucket) if r['pool_part'] not in (None, FAILED)]
    replays.sort(key=lambda r: pick_order(r, seed))
    free = [r for r in replays if r['split'] is None]
    splits = {}
    for split, n in (('train', n_train), ('val', n_val)):
        picked = [r for r in replays if r['split'] == split][:n]
        new, free = free[: n - len(picked)], free[n - len(picked) :]
        db.set_split([r['file_name'] for r in new], split)
        splits[split] = picked + new
        if len(splits[split]) < n:
            logger.warning(f'{BUCKETS[bucket]}/{split}: only {len(splits[split])} of {n} replays')
    return splits


def build_dataset(
    db_path: Path,
    mds_dir: Path,
    n_train: int,
    n_val: int,
    seed: int,
    buckets: Sequence[str] = BUCKETS,
    slim: bool = False,
    compact: bool = False,
) -> None:
    """
    Copy the picked replays from the pools into `mds_dir/<bucket>/<split>`, if `slim` without
    the columns that the agents don't use, if `compact` only those they read, in narrow dtypes.
    """
    columns = _columns(slim, compact)
    db = DataBase(db_path)
    db.create_replays_table()
    for bucket in buckets:
        splits = pick_replays(db, BUCKETS.index(bucket), n_train, n_val, seed)
        _write_splits(mds_dir, bucket, splits, columns, compact)
    db.close()


FOX_CHARACTER = 2  # Slippi's character ID of Fox, as in the index


def fox_egos(replay: Dict[str, Any], ranks: Sequence[str]) -> int:
    """Which players of a replay are a Fox of one of `ranks`: 1 for player 1, 2 for player 2."""
    return sum(
        bit
        for bit, player in ((1, 'p1'), (2, 'p2'))
        if replay[f'{player}char'] == FOX_CHARACTER and replay[f'{player}rank'] in ranks
    )


def build_fva(
    db_path: Path,
    mds_dir: Path,
    ranks: Sequence[str],
    n_val: int,
    seed: int,
    slim: bool = False,
    compact: bool = False,
) -> None:
    """
    Copy every FvF and FvX game with a Fox of one of `ranks` into `mds_dir/fva/<split>`, with
    egos.npy naming those Foxes.

    Replays keep the split the index remembers, so no game of a twofox or onefox val split ends
    up in FvA train. The val split is topped up to `n_val` from the replays without one; all the
    others go to train.
    """
    db = DataBase(db_path)
    db.create_replays_table()
    replays = []
    for bucket in ('onefox', 'twofox'):
        for r in db.replays_in_bucket(BUCKETS.index(bucket)):
            egos = fox_egos(r, ranks)
            if egos and r['pool_part'] not in (None, FAILED):
                replays.append({**r, 'egos': egos})
    replays.sort(key=lambda r: pick_order(r, seed))
    val = [r for r in replays if r['split'] == 'val']
    top_up = [r for r in replays if r['split'] is None][: max(0, n_val - len(val))]
    db.set_split([r['file_name'] for r in top_up], 'val')
    val += top_up
    in_val = {r['file_name'] for r in val}
    train = [r for r in replays if r['file_name'] not in in_val]
    db.set_split([r['file_name'] for r in train if r['split'] is None], 'train')
    db.close()
    splits = {'train': train, 'val': val}
    appended = _write_splits(mds_dir, 'fva', splits, _columns(slim, compact), compact)
    meta = {
        'ranks': list(ranks),
        'seed': seed,
        'slim': slim,
        'compact': compact,
        **{f'n_{split}': len(rs) for split, rs in splits.items()},
        **{
            f'n_{split}_fox_sides': sum(bin(r['egos']).count('1') for r in rs)
            for split, rs in splits.items()
        },
        # values the game should not give, added to the code tables (see FramesWriter)
        'appended_codes': appended,
    }
    (mds_dir / 'fva' / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    logger.info(f'FvA: {meta}')


def _columns(slim: bool, compact: bool = False) -> Dict[str, np.dtype]:
    if compact:
        return {name: np.dtype(dtype) for name, dtype in COMPACT_TYPE_BY_COLUMN.items()}
    return {
        name: np.dtype(dtype)
        for name, dtype in NP_TYPE_BY_COLUMN.items()
        if not (slim and name in UNUSED_COLUMNS)
    }


def _write_splits(
    mds_dir: Path,
    name: str,
    splits: Dict[str, List[Dict[str, Any]]],
    columns: Dict[str, np.dtype],
    compact: bool,
) -> Dict[str, Dict[str, int]]:
    """
    Copy the replays of each split from the pools into `mds_dir/name/<split>`; if `compact`, with
    the sticks and shoulders as codes, packed (see frames.py). Returns per split how many values
    each code table had to add.
    """
    # go through the pools part by part, as reading a part means unpacking its shards
    wanted: Dict[str, List[tuple[int, str, int, str]]] = defaultdict(list)
    for split, replays in splits.items():
        for r in replays:
            wanted[r['pool_part']].append((r['pool_pos'], split, r.get('egos', 0), r['file_name']))
    codes, block = (COMPACT_CODES, BLOCK) if compact else ({}, 0)
    egos: Dict[str, List[int]] = defaultdict(list)
    # leaving the stack finishes the writers, or if anything failed removes their frames
    with ExitStack() as stack:
        writers = {
            split: stack.enter_context(
                FramesWriter(mds_dir / name / split, columns, codes, block, workers=4)
            )
            for split in splits
        }
        for part in tqdm(sorted(wanted), desc=f'Building {name}'):
            # unpack in a scratch directory, not in the pool
            with tempfile.TemporaryDirectory(dir=mds_dir, prefix='fax-build-') as cache:
                pool = StreamingDataset(
                    remote=(mds_dir / POOL_DIR / part).as_posix(),
                    local=cache,
                    shuffle=False,
                    batch_size=1,
                )
                for pos, split, ego, file_name in sorted(wanted[part]):
                    sample = pool[pos]
                    try:
                        writers[split].write(
                            {column: sample[column] for column in columns}, label=file_name
                        )
                    except ValueError as e:
                        raise ValueError(f'{part}, replay {pos}: {e}') from e
                    egos[split].append(ego)
                del pool
    for split in splits:
        if any(egos[split]):
            np.save(mds_dir / name / split / EGOS, np.array(egos[split], dtype=np.int8))
        logger.info(f'Wrote {len(splits[split])} replays to {mds_dir / name / split}')
    return {
        split: {column: n for column, n in writer.codes.appended.items() if n}
        for split, writer in writers.items()
    }


if __name__ == '__main__':
    exposed_args = {
        'PATHS': 'sql mds',
        'BASE': 'seed debug',
        'TRAINING': 'n-samples n-val-samples',
    }
    parser = create_parser(exposed_args)
    parser.add_argument(
        '--buckets', nargs='+', choices=BUCKETS, default=list(BUCKETS), help='Buckets to build.'
    )
    parser.add_argument(
        '--fva',
        nargs='+',
        metavar='RANK',
        help='Build the FvA set instead: every FvF and FvX game with a Fox of these ranks (e.g. '
        'Master), all of it in train except --n-val-samples replays in val.',
    )
    parser.add_argument(
        '--slim',
        action='store_true',
        help='Leave out the columns the agents do not use (projectiles and ranks), 42%% smaller.',
    )
    parser.add_argument(
        '--compact',
        action='store_true',
        help='Keep only the columns the agents read, in narrow dtypes, packed into zstd blocks: '
        'about 17 bytes a frame against 364 for --slim. '
        'Not for the projectile inputs.',
    )
    args = parser.parse_args()
    cfg = parse_args(args, __file__)

    mds_dir = cfg.paths.mds.expanduser().resolve()
    for bucket in ['fva'] if args.fva else args.buckets:
        if (mds_dir / bucket).exists() and any((mds_dir / bucket).iterdir()):
            logger.error(f'{mds_dir / bucket} already has contents; please delete it first')
            sys.exit(1)

    if args.fva:
        build_fva(
            cfg.paths.sql,
            mds_dir,
            ranks=args.fva,
            n_val=cfg.training.n_val_samples,
            seed=cfg.base.seed,
            slim=args.slim,
            compact=args.compact,
        )
        sys.exit(0)
    build_dataset(
        cfg.paths.sql,
        mds_dir,
        n_train=cfg.training.n_samples,
        n_val=cfg.training.n_val_samples,
        seed=cfg.base.seed,
        buckets=args.buckets,
        slim=args.slim,
        compact=args.compact,
    )
