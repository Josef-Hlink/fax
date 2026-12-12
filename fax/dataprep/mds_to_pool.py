#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert pools from the streaming library's MDS format into our own (see pools.py), without
parsing any replay again. Every part under SRC (a directory with an index.json) is written to the
same place under DST, with its replays in the same order, so the index's pool_part and pool_pos
stay valid. Each part is read back and checked replay by replay before it counts as done. SRC is
only read.

    python fax/dataprep/mds_to_pool.py /data/mds/pool /mnt/t7/fax-park/pool
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path
from typing import Mapping

import numpy as np
from loguru import logger

from fax.dataprep.pools import PoolReader, PoolWriter, is_pool_part, read_mds_part


def digest(replay: Mapping[str, np.ndarray], columns: list[str]) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for name in columns:
        h.update(name.encode())
        h.update(replay[name].dtype.str.encode())
        h.update(replay[name].tobytes())
    return h.digest()


def convert_part(src: Path, dst: Path) -> dict:
    """Convert one MDS part from `src` into `dst`, then check `dst` against what was written."""
    start = time.time()
    if dst.exists():
        shutil.rmtree(dst)  # left by a run that was interrupted
    index = json.loads((src / 'index.json').read_text())
    n_expected = sum(shard['samples'] for shard in index['shards'])
    digests: list[bytes] = []
    writer = None
    for replay in read_mds_part(src):
        if writer is None:
            columns = {name: column.dtype for name, column in replay.items()}
            writer = PoolWriter(dst, columns)
        assert set(replay) == set(columns), f'{src}: replay {len(digests)} has other columns'
        writer.write(replay)
        digests.append(digest(replay, sorted(columns)))
    assert writer is not None, f'{src} is empty'
    writer.finish()
    assert len(digests) == n_expected, f'{src}: read {len(digests)} of {n_expected} replays'
    with PoolReader(dst) as reader:
        assert len(reader) == len(digests), f'{dst} has {len(reader)} replays'
        for pos, replay in enumerate(reader):
            assert digest(replay, sorted(columns)) == digests[pos], f'{dst}: replay {pos} differs'
    mds_bytes = sum(f.stat().st_size for f in src.iterdir())
    pool_bytes = sum(f.stat().st_size for f in dst.iterdir())
    return {
        'part': str(src),
        'replays': len(digests),
        'mds_bytes': mds_bytes,
        'pool_bytes': pool_bytes,
        'seconds': round(time.time() - start, 1),
    }


def _convert(job: tuple[Path, Path]) -> dict:
    return convert_part(*job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('src', type=Path, help='A pool directory in MDS format (or one part).')
    parser.add_argument('dst', type=Path, help='Where the converted pool goes.')
    parser.add_argument('--n-workers', type=int, default=2, help='Parts converted at once.')
    args = parser.parse_args()

    src, dst = args.src.resolve(), args.dst.resolve()
    parts = sorted(p.parent for p in src.rglob('index.json'))
    assert parts, f'No MDS parts under {src}'
    jobs = [(p, dst / p.relative_to(src)) for p in parts]
    todo = [(s, d) for s, d in jobs if not is_pool_part(d)]
    logger.info(f'{len(parts)} parts under {src}, {len(parts) - len(todo)} already converted')
    totals = {'replays': 0, 'mds_bytes': 0, 'pool_bytes': 0}
    with mp.Pool(args.n_workers) as pool:
        for i, result in enumerate(pool.imap_unordered(_convert, todo), 1):
            for key in totals:
                totals[key] += result[key]
            ratio = result['pool_bytes'] / result['mds_bytes']
            logger.info(
                f'[{i}/{len(todo)}] {result["part"]}: {result["replays"]} replays, '
                + f'{ratio:.3f}× the MDS size, {result["seconds"]} s'
            )
    if todo:
        logger.info(
            f'Converted {len(todo)} parts, {totals["replays"]} replays: '
            + f'{totals["mds_bytes"] / 2**30:.1f} GiB of MDS into {totals["pool_bytes"] / 2**30:.1f} GiB'
        )


if __name__ == '__main__':
    main()
