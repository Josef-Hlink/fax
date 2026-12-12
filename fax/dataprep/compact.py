#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Make a compact copy of a dataset split (see frames.py): only the columns the agents read, in the
dtypes of COMPACT_TYPE_BY_COLUMN, 163 bytes a frame instead of 364 (slim) or more. Every value is
checked to survive the narrowing; one that would not stops the copy, and nothing is written
under the final names. Replay boundaries, egos and stats are copied as they are.

    python fax/dataprep/compact.py data/mds/fva/val data/mds/fva-compact/val
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from loguru import logger
from tqdm import tqdm

from fax.dataprep.frames import DTYPE, EGOS, EPISODES, FRAMES, load_frames
from fax.utils.schema import COMPACT_TYPE_BY_COLUMN

CHUNK = 1 << 22  # frames per chunk: ~1.5 GiB of a slim split in memory


def compact_split(src: Path, dst: Path) -> dict:
    """Copy the split at `src` to `dst` in the compact format; returns sizes and timing."""
    start = time.time()
    frames, offsets = load_frames(src)
    names = sorted(COMPACT_TYPE_BY_COLUMN)
    missing = set(names) - set(frames.dtype.names or ())
    assert not missing, f'{src} lacks {sorted(missing)}'
    dtype = np.dtype([(name, COMPACT_TYPE_BY_COLUMN[name]) for name in names])
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / (FRAMES + '.tmp')
    with open(tmp, 'wb') as out:
        for lo in tqdm(range(0, len(frames), CHUNK), desc=f'Compacting {src}'):
            chunk = np.asarray(frames[lo : lo + CHUNK])
            rows = np.empty(len(chunk), dtype=dtype)
            for name in names:
                rows[name] = chunk[name]
                if dtype[name] != chunk.dtype[name]:
                    # compare in the wide dtype: a value that changed did not fit
                    if not np.array_equal(rows[name].astype(chunk.dtype[name]), chunk[name]):
                        raise ValueError(f'{src}: {name} does not fit in {dtype[name]}')
            rows.tofile(out)
        out.flush()
        os.fsync(out.fileno())
    np.save(dst / EPISODES, offsets)
    for extra in (EGOS, 'stats.json'):
        if (src / extra).exists():
            shutil.copyfile(src / extra, dst / extra)
    (dst / DTYPE).write_text(json.dumps({'dtype': dtype.descr}) + '\n')
    os.replace(tmp, dst / FRAMES)
    return {
        'split': str(src),
        'frames': len(frames),
        'src_bytes': (src / FRAMES).stat().st_size,
        'dst_bytes': (dst / FRAMES).stat().st_size,
        'seconds': round(time.time() - start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('src', type=Path, help='A split directory (holding frames.bin).')
    parser.add_argument('dst', type=Path, help='Where its compact copy goes.')
    args = parser.parse_args()
    assert not (args.dst / FRAMES).exists(), f'{args.dst / FRAMES} exists'
    result = compact_split(args.src, args.dst)
    logger.info(
        f'{result["frames"]:,} frames: {result["src_bytes"] / 2**30:.1f} GiB into '
        + f'{result["dst_bytes"] / 2**30:.1f} GiB in {result["seconds"]} s'
    )


if __name__ == '__main__':
    main()
