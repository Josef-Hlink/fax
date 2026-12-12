#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Make a compact copy of a flat dataset split (see frames.py): only the columns the agents read, in
the dtypes of COMPACT_TYPE_BY_COLUMN (127 bytes a frame instead of 364 for slim) with the sticks
and shoulders as codes (COMPACT_CODES), packed into zstd blocks. Every value is checked to survive
the narrowing; one that does not stops the copy, and no frames are left behind. A stick or
shoulder value the game should not give gets a code of its own (logged), or with --strict stops
the copy too. Replay boundaries, egos and stats are copied as they are.

    python fax/dataprep/compact.py data/mds/fva/val data/mds/fva-compact/val
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
from loguru import logger
from tqdm import tqdm

from fax.dataprep.frames import (
    BLOCK,
    EGOS,
    FRAMES,
    LEVEL,
    PACKED,
    FramesWriter,
    drop_cached,
    load_frames,
)
from fax.utils.schema import COMPACT_CODES, COMPACT_TYPE_BY_COLUMN

# how much of the source to read before dropping it from the page cache (see drop_cached)
DROP_BYTES = 1 << 28


def compact_split(
    src: Path,
    dst: Path,
    block: int = BLOCK,
    level: int = LEVEL,
    workers: int = 8,
    extend: bool = True,
) -> dict:
    """Copy the flat split at `src` to `dst` as a compact one; returns sizes and timing."""
    start = time.time()
    frames, offsets = load_frames(src)
    names = sorted(COMPACT_TYPE_BY_COLUMN)
    missing = set(names) - set(frames.dtype.names or ())
    assert not missing, f'{src} lacks {sorted(missing)}'
    with FramesWriter(
        dst, COMPACT_TYPE_BY_COLUMN, COMPACT_CODES, block, level, workers, extend
    ) as out:
        bounds = zip(offsets[:-1], offsets[1:])
        dropped = 0  # the source's pages before this frame are out of the page cache
        for i, (lo, hi) in enumerate(tqdm(bounds, total=len(offsets) - 1, desc=str(src))):
            rows = frames[lo:hi]
            out.write({name: rows[name] for name in names}, label=f'{src} replay {i}')
            if (hi - dropped) * frames.itemsize >= DROP_BYTES or hi == len(frames):
                drop_cached(frames, dropped, hi)
                dropped = hi
    assert np.array_equal(out.offsets, offsets), 'the replays moved'
    for extra in (EGOS, 'stats.json'):
        if (src / extra).exists():
            shutil.copyfile(src / extra, dst / extra)
    return {
        'split': str(src),
        'frames': len(frames),
        'src_bytes': (src / FRAMES).stat().st_size,
        'dst_bytes': (dst / PACKED).stat().st_size,
        'seconds': round(time.time() - start, 1),
        'appended_codes': {name: n for name, n in out.codes.appended.items() if n},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('src', type=Path, help='A split directory (holding frames.bin).')
    parser.add_argument('dst', type=Path, help='Where its compact copy goes.')
    parser.add_argument('--block', type=int, default=BLOCK, help='Frames per zstd block.')
    parser.add_argument('--level', type=int, default=LEVEL, help='zstd level.')
    parser.add_argument('--workers', type=int, default=8, help='Processes compressing blocks.')
    parser.add_argument(
        '--strict',
        action='store_true',
        help="Refuse a stick or shoulder value outside the game's instead of adding its code.",
    )
    args = parser.parse_args()
    assert not (args.dst / PACKED).exists(), f'{args.dst / PACKED} exists'
    result = compact_split(
        args.src, args.dst, args.block, args.level, args.workers, not args.strict
    )
    logger.info(
        f'{result["frames"]:,} frames: {result["src_bytes"] / 2**30:.2f} GiB into '
        + f'{result["dst_bytes"] / 2**30:.2f} GiB '
        + f'({result["dst_bytes"] / result["frames"]:.1f} B/frame) in {result["seconds"]} s, '
        + f'codes added: {result["appended_codes"] or "none"}'
    )


if __name__ == '__main__':
    main()
