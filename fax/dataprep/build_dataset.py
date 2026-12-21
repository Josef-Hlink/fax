#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script puts together the datasets the agents train on: per bucket (nofox, onefox, twofox)
a train and a val split of the requested sizes, copied out of the pools that slp_to_mds.py
made, into flat arrays of frames (see frames.py). No replay is parsed here, so making another
dataset is cheap.

Besides the buckets there is FXvA (`--fva <ranks>`): the Fox's side of every FXvFX and FXvX
game in which a Fox of those ranks plays, e.g. only Master Foxes.

`--views` writes sets that copy nothing: a view lists its replays and which of their players to
learn from, and training reads them straight from the pools (see pools.py). FXvA is every Fox
player, XvA every player who isn't a Fox, so the two hold each player of each game exactly once;
<code>vA is every player of one character (cast.py: MTvA every Marth, in folder mtva), a part of
XvA for any but Fox; nofox, onefox and twofox are the buckets' 32k splits
as the index labelled them for `--labels-from` (their copies were built from those). Every
replay of a view needs a train or val label, which `--label-rest` gives the replays the index
has none for.
"""

import hashlib
import json
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
from loguru import logger
from tqdm import tqdm

from fax.config import create_parser, parse_args
from fax.dataprep.database import DataBase
from fax.dataprep.frames import BLOCK, EGOS, FramesWriter
from fax.dataprep.index_slp import BUCKETS
from fax.dataprep.pools import PoolReader, write_view
from fax.dataprep.slp_to_mds import FAILED, POOL_DIR, pick_order
from fax.utils.cast import BY_CODE, CAST, set_dir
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


FOX_CHARACTER = BY_CODE['FX'].slippi  # Slippi's character IDs, as in the index


def learner_egos(
    replay: Dict[str, Any], learns: Callable[[int], bool], ranks: Sequence[str] = ()
) -> int:
    """
    Which players of a replay to learn from: those whose character `learns` picks, of one of
    `ranks` (any, if none): 1 for player 1, 2 for player 2, 3 for both.
    """
    return sum(
        bit
        for bit, player in ((1, 'p1'), (2, 'p2'))
        if learns(replay[f'{player}char']) and (not ranks or replay[f'{player}rank'] in ranks)
    )


def fox_egos(replay: Dict[str, Any], ranks: Sequence[str]) -> int:
    """Which players of a replay are a Fox of one of `ranks`: 1 for player 1, 2 for player 2."""
    return learner_egos(replay, lambda char: char == FOX_CHARACTER, ranks)


# per view: the buckets it draws from, and the players it learns from by character with a name
# for meta.json; the bucket views (None) reproduce the 32k splits and let the matchup pick the
# player, as the copies did
def _plays(slippi: int) -> Callable[[int], bool]:
    return lambda char: char == slippi


VIEW_SETS: Dict[str, tuple[tuple[str, ...], tuple[Callable[[int], bool], str] | None]] = {
    # every player of one character: a Fox plays in the games with one, anyone else in the others
    **{
        set_dir(f'{c.code}vA'): (
            ('onefox', 'twofox') if c.code == 'FX' else ('nofox', 'onefox'),
            (_plays(c.slippi), c.name),
        )
        for c in CAST
    },
    'xva': (('nofox', 'onefox'), (lambda char: char != FOX_CHARACTER, 'not Fox')),
    # every player of every game, whatever the character: one agent for the whole cast
    'ava': (('nofox', 'onefox', 'twofox'), (lambda char: True, 'anyone')),
    'nofox': (('nofox',), None),
    'onefox': (('onefox',), None),
    'twofox': (('twofox',), None),
}


def val_by_hash(file_name: str, per_mille: int) -> bool:
    """A fixed pick of about `per_mille` in 1,000 replays, the same on every machine and run."""
    digest = hashlib.blake2b(file_name.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'big') % 1000 < per_mille


def label_rest(db_path: Path, val_per_mille: int, changes: Path) -> None:
    """
    Give every pooled replay without a split one: val for about `val_per_mille` in 1,000 (by a
    hash of its file name), train for the rest. Labelled replays keep theirs, so no replay ever
    moves between splits. The changes are listed in `changes` (id, file_name, bucket, split).
    """
    db = DataBase(db_path)
    rows = db.cursor.execute(
        'SELECT id, file_name, bucket FROM replays WHERE split IS NULL '
        'AND pool_part IS NOT NULL AND pool_part != ?',
        (FAILED,),
    ).fetchall()
    new = {'train': [], 'val': []}
    for _, file_name, _ in rows:
        new['val' if val_by_hash(file_name, val_per_mille) else 'train'].append(file_name)
    with open(changes, 'w') as f:
        f.write('id\tfile_name\tbucket\tsplit\n')
        for id_, file_name, bucket in rows:
            split = 'val' if val_by_hash(file_name, val_per_mille) else 'train'
            f.write(f'{id_}\t{file_name}\t{bucket}\t{split}\n')
    for split, names in new.items():
        db.set_split(names, split)
    db.close()
    logger.info(f'Labelled {len(new["train"])} replays train, {len(new["val"])} val ({changes})')


def build_views(
    db_path: Path,
    mds_dir: Path,
    pool_dir: Path,
    sets: Sequence[str],
    ranks: Sequence[str] = (),
    labels_from: Path | None = None,
) -> None:
    """
    Write each of `sets` (see VIEW_SETS) as views of the pools into `mds_dir/<set>/<split>`:
    every labelled replay of its buckets with a player to learn from (of `ranks`, if any), in the
    order of the pools. The bucket sets take their labels from the index at `labels_from`.
    """
    db = DataBase(db_path)
    labels = None
    if any(VIEW_SETS[name][1] is None for name in sets):
        assert labels_from is not None, 'the bucket views need --labels-from'
        old = DataBase(labels_from)
        labels = dict(old.cursor.execute('SELECT file_name, split FROM replays').fetchall())
        old.close()
    for name in sets:
        buckets, learner = VIEW_SETS[name]
        splits: Dict[str, List[tuple[str, int, int]]] = {'train': [], 'val': []}
        unlabelled = 0
        for bucket in buckets:
            for r in db.replays_in_bucket(BUCKETS.index(bucket)):
                if r['pool_part'] in (None, FAILED):
                    continue
                egos = 0 if learner is None else learner_egos(r, learner[0], ranks)
                split = (
                    r['split'] if labels is None or learner is not None else labels[r['file_name']]
                )
                if learner is not None and not egos:
                    continue
                if split is None:
                    unlabelled += learner is not None
                    continue
                splits[split].append((r['pool_part'], r['pool_pos'], egos))
        assert not unlabelled, f'{name}: {unlabelled} replays have no split (see --label-rest)'
        for split, replays in splits.items():
            replays.sort()
            write_view(mds_dir / name / split, pool_dir, replays, 'compact')
        meta = {
            'view': True,
            'buckets': list(buckets),
            'learner': 'by matchup' if learner is None else learner[1],
            'ranks': list(ranks) or 'all',
            **{f'n_{split}': len(rs) for split, rs in splits.items()},
            **{
                f'n_{split}_sides': sum(bin(egos).count('1') for _, _, egos in rs)
                for split, rs in splits.items()
                if learner is not None
            },
        }
        (mds_dir / name / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
        logger.info(f'{name}: {meta}')
    db.close()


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
    Copy every FXvFX and FXvX game with a Fox of one of `ranks` into `mds_dir/fxva/<split>`, with
    egos.npy naming those Foxes.

    Replays keep the split the index remembers, so no game of a twofox or onefox val split ends
    up in FXvA train. The val split is topped up to `n_val` from the replays without one; all the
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
    appended = _write_splits(mds_dir, 'fxva', splits, _columns(slim, compact), compact)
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
    (mds_dir / 'fxva' / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    logger.info(f'FXvA: {meta}')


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
    # go through the pools part by part, in order: each part read front to back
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
            pool = PoolReader(mds_dir / POOL_DIR / part)
            for pos, split, ego, file_name in sorted(wanted[part]):
                # only the columns asked for, so a compact split decodes only their group
                replay = pool.read(pos, names=list(columns), decode=True)
                try:
                    writers[split].write(replay, label=file_name)
                except ValueError as e:
                    raise ValueError(f'{part}, replay {pos}: {e}') from e
                egos[split].append(ego)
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
        help='Build the FXvA set instead: every FXvFX and FXvX game with a Fox of these ranks '
        '(e.g. Master), all of it in train except --n-val-samples replays in val.',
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
    parser.add_argument(
        '--views',
        nargs='+',
        choices=list(VIEW_SETS),
        help='Write these sets as views of the pools (see the module docstring), into --mds.',
    )
    parser.add_argument(
        '--ranks', nargs='+', default=[], help='With --views: only learners of these ranks.'
    )
    parser.add_argument(
        '--pools', type=Path, help='With --views: the pools (default: the pool directory of --mds).'
    )
    parser.add_argument(
        '--labels-from',
        type=Path,
        help='With --views of buckets: the index whose labels their 32k splits were built from.',
    )
    parser.add_argument(
        '--label-rest',
        type=int,
        metavar='PER_MILLE',
        help='Give every replay without a split one: val for about PER_MILLE in 1,000 (by a hash '
        'of its file name), train for the rest; then stop. Lists the changes next to the index.',
    )
    args = parser.parse_args()
    cfg = parse_args(args, __file__)

    if args.label_rest is not None:
        label_rest(cfg.paths.sql, args.label_rest, cfg.paths.sql.with_suffix('.labels.tsv'))
        sys.exit(0)
    mds_dir = cfg.paths.mds.expanduser().resolve()
    if args.views:
        for name in args.views:
            if (mds_dir / name).exists() and any((mds_dir / name).iterdir()):
                logger.error(f'{mds_dir / name} already has contents; please delete it first')
                sys.exit(1)
        build_views(
            cfg.paths.sql,
            mds_dir,
            args.pools or mds_dir / POOL_DIR,
            args.views,
            ranks=args.ranks,
            labels_from=args.labels_from,
        )
        sys.exit(0)
    for bucket in ['fxva'] if args.fva else args.buckets:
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
