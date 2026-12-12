#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert pools from the streaming library's MDS format into our own (see pools.py), without
parsing any replay again. Every part under SRC (a directory with an index.json) is written to the
same place under DST, with its replays in the same order, so the index's pool_part and pool_pos
stay valid. SRC is only read.

A part is checked before it counts as done: every replay, read back from the new part, must hash
the same as in its MDS shard, column by column and bit for bit. Only then does the part get its
name (it is written as `<part>.tmp`), so a run that stops, however it stops, leaves complete parts
and nothing else, and the next run goes on with the parts not yet done.

    python fax/dataprep/mds_to_pool.py /mnt/t7/fax-backup/mds/pool data/pool --workers 6
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from loguru import logger

from fax.dataprep.pools import PoolReader, PoolWriter, is_pool_part, read_mds_part


def digest(replay: Mapping[str, np.ndarray]) -> bytes:
    """A hash of every column of a replay: its name, dtype and bytes."""
    h = hashlib.blake2b(digest_size=16)
    for name in sorted(replay):
        h.update(name.encode())
        h.update(replay[name].dtype.str.encode())
        h.update(np.ascontiguousarray(replay[name]).tobytes())
    return h.digest()


def convert_part(src: Path, dst: Path) -> dict:
    """Convert the MDS part `src` into the pool part `dst`, and check every replay of it."""
    start = time.time()
    index = json.loads((src / 'index.json').read_text())
    n_expected = sum(shard['samples'] for shard in index['shards'])
    digests: list[bytes] = []
    frames = 0
    writer = PoolWriter(dst)
    try:
        for replay in read_mds_part(src):
            writer.write(replay, label=f'{src} replay {len(digests)}')
            digests.append(digest(replay))
            frames += len(replay['frame'])
        assert len(digests) == n_expected, f'{src}: read {len(digests)} of {n_expected} replays'
        writer.close()
        reader = PoolReader(writer.tmp)
        assert len(reader) == len(digests), f'{dst} has {len(reader)} replays'
        for pos, replay in enumerate(reader):
            if digest(replay) != digests[pos]:
                raise ValueError(f'{dst}: replay {pos} differs from {src}')
        del reader
        writer.commit()
    except BaseException:
        writer.abort()
        raise
    return {
        'part': str(dst),
        'replays': len(digests),
        'frames': frames,
        'mds_bytes': sum(f.stat().st_size for f in src.iterdir()),
        'pool_bytes': sum(f.stat().st_size for f in dst.iterdir()),
        'appended': {name: n for name, n in writer.codes.appended.items() if n},
        'seconds': round(time.time() - start, 1),
    }


def _convert(job: tuple[Path, Path]) -> tuple[Path, Optional[dict], Optional[str]]:
    """convert_part in a worker: a part that fails is reported, and the others go on."""
    src, dst = job
    try:
        return src, convert_part(src, dst), None
    except Exception as e:
        logger.exception(f'{src} failed')
        return src, None, f'{type(e).__name__}: {e}'


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    parser.add_argument('src', type=Path, help='A pool directory in MDS format (or one part).')
    parser.add_argument('dst', type=Path, help='Where the converted pool goes.')
    parser.add_argument('--workers', type=int, default=4, help='Parts converted at once.')
    parser.add_argument('--parts', nargs='*', help='Only these parts (paths under SRC).')
    args = parser.parse_args()

    src, dst = args.src.resolve(), args.dst.resolve()
    parts = sorted(p.parent for p in src.rglob('index.json'))
    if args.parts:
        parts = [p for p in parts if str(p.relative_to(src)) in args.parts]
    assert parts, f'No MDS parts under {src}'
    jobs = [(p, dst / p.relative_to(src)) for p in parts]
    todo = [(s, d) for s, d in jobs if not is_pool_part(d)]
    logger.info(
        f'{len(parts)} parts under {src}, {len(parts) - len(todo)} already converted, '
        + f'{len(todo)} to go with {args.workers} workers'
    )
    start = time.time()
    totals = {'replays': 0, 'frames': 0, 'mds_bytes': 0, 'pool_bytes': 0}
    appended: dict[str, int] = {}
    failed: list[tuple[Path, str]] = []
    pool = mp.Pool(args.workers, maxtasksperchild=1)
    try:
        results = pool.imap_unordered(_convert, todo)
        for i, (part, result, error) in enumerate(results, 1):
            if result is None:
                failed.append((part, error or '?'))
                logger.error(f'[{i}/{len(todo)}] {part} FAILED: {error}')
                continue
            for key in totals:
                totals[key] += result[key]
            for name, n in result['appended'].items():
                appended[name] = appended.get(name, 0) + n
            logger.info(
                f'[{i}/{len(todo)}] {result["part"]}: {result["replays"]} replays, '
                + f'{result["pool_bytes"] / result["frames"]:.2f} B/frame, '
                + f'{result["pool_bytes"] / result["mds_bytes"]:.3f}× the MDS size, '
                + f'{result["seconds"]} s'
                + (f', new codes {result["appended"]}' if result['appended'] else '')
            )
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()
        # what workers that were stopped left behind
        for _, d in todo:
            shutil.rmtree(d.with_name(d.name + '.tmp'), ignore_errors=True)
    hours = (time.time() - start) / 3600
    if totals['frames']:
        logger.info(
            f'Converted {len(todo) - len(failed)} parts in {hours:.2f} h: {totals["replays"]} '
            + f'replays, {totals["frames"]} frames, {totals["mds_bytes"] / 1e9:.1f} GB of MDS '
            + f'into {totals["pool_bytes"] / 1e9:.1f} GB '
            + f'({totals["pool_bytes"] / totals["frames"]:.2f} B/frame); new codes {appended}'
        )
    done = sum(is_pool_part(d) for _, d in jobs)
    if failed:
        for part, error in failed:
            logger.error(f'FAILED {part}: {error}')
        logger.error(f'mds_to_pool ended: {done} of {len(jobs)} parts done, {len(failed)} failed')
        sys.exit(1)
    logger.info(f'mds_to_pool ended cleanly: {done} of {len(jobs)} parts done, none failed')


if __name__ == '__main__':
    main()
