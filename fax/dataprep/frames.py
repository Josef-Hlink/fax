"""
The on-disk format of the datasets the agents train on: per split, one array of frames.

Training samples a window of a few hundred frames from a random replay, so a split is stored in a
form where such a window is one short read. A full or slim split is flat, a compact one packed:

- `frames.bin` (flat): one row-major structured array, a record per frame holding every column,
  the replays one after the other;
- `frames.zst` (packed): the same records in blocks of a fixed number of frames over the whole
  split (the last one shorter), each block one zstd frame of its columns one after the other, and
  each column wider than a byte as its byte planes: all first bytes, then all second ones, ...
  Byte planes of slowly changing numbers compress far better than records do;
- `blocks.npy` (packed): where each block starts in `frames.zst`, plus its size at the end;
- `frames.json`: the dtype of those records: every column of the pools in a full split, all but
  the projectiles and ranks in a slim one, and in a compact one only what the agents read, in
  narrower dtypes (see COMPACT_TYPE_BY_COLUMN); for a column stored as codes, under `codes`, the
  float32 values they stand for (see COMPACT_CODES); for a packed split its `layout`, `block`
  size, zstd `level` and number of `frames`;
- `episodes.npy`: where each replay starts in the frames, plus the total frame count at the end;
- `egos.npy` (XvA and <code>vA sets only): per replay, which players the agent learns from, 1 for
  player 1, 2 for player 2, 3 for both.

`open_split` opens a split of either layout for reading windows, `load_frames` memory-maps a flat
one, and `FramesWriter` appends replays to one.
"""

from __future__ import annotations

import functools
import json
import mmap
import os
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Mapping, Optional

import numpy as np
import zstd
from loguru import logger

FRAMES = 'frames.bin'
PACKED = 'frames.zst'
BLOCKS = 'blocks.npy'
DTYPE = 'frames.json'
EPISODES = 'episodes.npy'
EGOS = 'egos.npy'

# A packed split's frames per block, and its zstd level
BLOCK = 4096
LEVEL = 9


def widen(column: np.ndarray, values: Optional[np.ndarray] = None) -> np.ndarray:
    """
    A column as int32 or float32, whatever dtype a compact split stores it in; one stored as codes
    as the `values` they stand for.
    """
    if values is not None:
        return values[column]
    dtype = np.float32 if column.dtype.kind == 'f' else np.int32
    return column if column.dtype == dtype else column.astype(dtype)


def load_frames(split_dir: Path) -> tuple[np.memmap, np.ndarray]:
    """Memory-map a flat split: its frames, and where each replay starts (plus the total)."""
    frames = FlatFrames(split_dir)
    return frames.rows, _offsets(split_dir, len(frames))


def drop_cached(rows: np.memmap, start: int, stop: int) -> None:
    """
    Let the kernel forget records start..stop of a memory-mapped flat split: unmap their pages and
    drop them from the page cache. Reading a big split once through goes past all of memory, so
    without this it evicts everything else, the splits a training run keeps cached included.
    """
    lo = rows.offset + start * rows.itemsize
    hi = rows.offset + stop * rows.itemsize
    lo, hi = lo // mmap.PAGESIZE * mmap.PAGESIZE, hi // mmap.PAGESIZE * mmap.PAGESIZE
    if hi <= lo:
        return
    rows._mmap.madvise(mmap.MADV_DONTNEED, lo, hi - lo)  # type: ignore[attr-defined]
    fd = os.open(rows.filename, os.O_RDONLY)  # type: ignore[arg-type]
    try:
        os.posix_fadvise(fd, lo, hi - lo, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def open_split(split_dir: Path) -> tuple[Frames, np.ndarray]:
    """
    A split of any layout (or a view of the pools, see pools.py) to read windows of, and where
    each replay starts (and the total).
    """
    from fax.dataprep.pools import VIEW, PoolView  # pools.py builds on this module

    if (split_dir / VIEW).exists():
        frames: Frames = PoolView(split_dir)
        return frames, _offsets(split_dir, len(frames))
    meta = json.loads((split_dir / DTYPE).read_text())
    frames = PackedFrames(split_dir) if meta.get('layout') == 'packed' else FlatFrames(split_dir)
    return frames, _offsets(split_dir, len(frames))


def _offsets(split_dir: Path, n_frames: int) -> np.ndarray:
    offsets = np.load(split_dir / EPISODES)
    assert offsets[-1] == n_frames, f'{split_dir}: its frames and {EPISODES} disagree'
    return offsets


class Frames:
    """
    The frames of a split: their columns (`names`, in the record `dtype`), how many there are, and
    `read`, which gives a window of them, column by column in the dtypes they are stored in. A
    column in `codes` holds codes into the float32 values it maps to (see `widen`).
    """

    def __init__(self, split_dir: Path):
        meta = json.loads((split_dir / DTYPE).read_text())
        self.meta = meta
        self.dtype = np.dtype([tuple(field) for field in meta['dtype']])
        self.names: tuple[str, ...] = self.dtype.names or ()
        self.codes = {
            name: np.array(values, dtype=np.float32)
            for name, values in meta.get('codes', {}).items()
        }

    def __len__(self) -> int:
        raise NotImplementedError

    def read(self, start: int, n: int) -> dict[str, np.ndarray]:
        raise NotImplementedError


class FlatFrames(Frames):
    def __init__(self, split_dir: Path):
        super().__init__(split_dir)
        self.rows = np.memmap(split_dir / FRAMES, dtype=self.dtype, mode='r')

    def __len__(self) -> int:
        return len(self.rows)

    def read(self, start: int, n: int) -> dict[str, np.ndarray]:
        rows = self.rows[start : start + n]
        return {name: rows[name] for name in self.names}


class PackedFrames(Frames):
    """A packed split (see the module docstring): a window decodes the blocks it touches."""

    def __init__(self, split_dir: Path):
        super().__init__(split_dir)
        self.block, self.n_frames = self.meta['block'], self.meta['frames']
        self.data = np.memmap(split_dir / PACKED, dtype=np.uint8, mode='r')
        self.bounds = np.load(split_dir / BLOCKS)
        assert len(self.bounds) - 1 == -(-self.n_frames // self.block), f'{split_dir}: {BLOCKS}?'
        assert self.bounds[-1] == len(self.data), f'{split_dir}: {PACKED} and {BLOCKS} disagree'

    def __len__(self) -> int:
        return self.n_frames

    def read(self, start: int, n: int) -> dict[str, np.ndarray]:
        assert 0 <= start and start + n <= self.n_frames, f'{start} + {n} is past the frames'
        first, last = start // self.block, (start + n - 1) // self.block
        parts = [
            self._unpack(
                b, max(start - b * self.block, 0), min(start + n - b * self.block, self.block)
            )
            for b in range(first, last + 1)
        ]
        rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return {name: rows[name] for name in self.names}

    def _unpack(self, b: int, lo: int, hi: int) -> np.ndarray:
        """Records lo..hi of block b."""
        m = min(self.block, self.n_frames - b * self.block)
        raw = np.frombuffer(
            zstd.decompress(self.data[self.bounds[b] : self.bounds[b + 1]]), np.uint8
        )
        assert len(raw) == m * self.dtype.itemsize, f'block {b} has {len(raw)} bytes'
        return raw[gather(self.dtype, m, lo, hi)].view(self.dtype).reshape(-1)


def gather(
    dtype: np.dtype, m: int, lo: int, hi: int, names: Optional[tuple[str, ...]] = None
) -> np.ndarray:
    """
    For records lo..hi of a block of m frames packed with `dtype`, and per byte of their columns
    `names` (all by default), where that byte is in the block: indexing the block's bytes with it
    gives those records, as a dtype of just those columns.
    """
    return np.arange(lo, hi)[:, None] + _planes(dtype, names)[None, :] * m


@functools.cache
def _planes(dtype: np.dtype, names: Optional[tuple[str, ...]]) -> np.ndarray:
    """Per byte of a record's columns `names`, which byte plane of the block holds it."""
    planes, pos = [], 0
    for name in dtype.names or ():
        size = dtype[name].itemsize
        if names is None or name in names:
            planes += range(pos, pos + size)
        pos += size
    return np.array(planes, dtype=np.int64)


def pack_block(rows: np.ndarray, level: int) -> bytes:
    """A block of records as one zstd frame (see the module docstring)."""
    planes = [
        np.ascontiguousarray(rows[name]).view(np.uint8).reshape(len(rows), -1).T.tobytes()
        for name in rows.dtype.names or ()
    ]
    # one thread: the blocks are compressed in parallel instead, and zstd's own default is all cores
    return zstd.compress(b''.join(planes), level, 1)


def encode(name: str, column: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    The uint8 codes of a float32 column: per value, its index in `values`. A value that isn't
    there, bit for bit, is refused, not rounded to the nearest one.
    """
    assert column.dtype == np.float32 and len(values) <= 256, f'{name} cannot be coded'
    table = values.view(np.uint32)
    order = np.argsort(table)
    bits = np.ascontiguousarray(column).view(np.uint32)
    codes = order[np.searchsorted(table[order], bits).clip(max=len(table) - 1)]
    unknown = table[codes] != bits
    if unknown.any():
        raise ValueError(f'{name} holds {column[unknown][0]!r}, which is not one of its codes')
    return codes.astype(np.uint8)


def unseen(column: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The values of a float32 column that aren't in `values`, bit for bit, in first-seen order."""
    bits = np.ascontiguousarray(column).view(np.uint32)
    new = bits[~np.isin(bits, values.view(np.uint32))]
    _, first = np.unique(new, return_index=True)
    return new[np.sort(first)].view(np.float32)


def fit(name: str, column: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """A column in a narrower `dtype`, which must hold every value as it is."""
    narrow = column.astype(dtype)
    if narrow.dtype != column.dtype and not np.array_equal(narrow, column):
        raise ValueError(f'{name} does not fit in {narrow.dtype}')
    return narrow


class CodeTables:
    """
    The tables of a writer's columns stored as codes (see `encode`). A value not among them is
    appended to its column's table if `extend` (and logged, and counted), as long as the table
    stays within 256 values, and refused otherwise; it is never rounded. The tables grow in the
    order the values are first written, so the same replays give the same codes.
    """

    def __init__(self, codes: Mapping[str, np.ndarray], extend: bool = True):
        self.values = {name: np.array(values, np.float32) for name, values in codes.items()}
        self.extend = extend
        self.appended = dict.fromkeys(self.values, 0)

    def __contains__(self, name: str) -> bool:
        return name in self.values

    def encode(self, name: str, column: np.ndarray, label: str = '') -> np.ndarray:
        """The codes of a column; `label` names the replay when its table grows."""
        try:
            return encode(name, column, self.values[name])
        except ValueError:
            if not self.extend:
                raise
            self._grow(name, column, label)
            return encode(name, column, self.values[name])

    def _grow(self, name: str, column: np.ndarray, label: str) -> None:
        """Append the values of `column` that its code table lacks."""
        new = unseen(column, self.values[name])
        if not len(new):
            return
        if len(self.values[name]) + len(new) > 256:
            raise ValueError(
                f'{name} would need {len(self.values[name]) + len(new)} codes ({label})'
            )
        for value in new:
            logger.warning(
                f'{name}: new code {len(self.values[name])} for {value!r} '
                + f'(0x{value.view(np.uint32):08x}) in {label or "a replay"}'
            )
            self.values[name] = np.append(self.values[name], value)
        self.appended[name] += len(new)

    def meta(self) -> dict:
        """What frames.json and pool.json keep of them: the tables, and how much each grew."""
        if not self.values:
            return {}
        return {
            'codes': {name: values.tolist() for name, values in self.values.items()},
            'appended': self.appended,
        }


def load_egos(split_dir: Path) -> np.ndarray:
    """Per replay of an XvA or <code>vA split, the players to learn from (see the module docstring)."""
    egos = np.load(split_dir / EGOS)
    assert len(egos) == len(np.load(split_dir / EPISODES)) - 1, f'{split_dir}: {EGOS} is off'
    return egos


class FramesWriter:
    """
    Write replays into a split directory, one dict of equally long 1-D arrays per replay.

    The records take their columns in sorted order and their dtypes from the given columns; those
    in `codes` are stored as codes into its values (see `CodeTables`, which `extend` goes to; how
    much each table grew is in `frames.json`).

    With a `block` size the split is packed (see the module docstring), its blocks compressed by
    `workers` processes if any, else flat. The frames go into a temporary file that only gets its
    real name in `finish`, and is removed if writing fails, so a split that exists is complete.
    """

    def __init__(
        self,
        split_dir: Path,
        columns: Mapping[str, np.dtype],
        codes: Mapping[str, np.ndarray] = {},
        block: int = 0,
        level: int = LEVEL,
        workers: int = 0,
        extend: bool = True,
    ):
        split_dir.mkdir(parents=True, exist_ok=True)
        self.split_dir = split_dir
        self.dtype = np.dtype([(name, columns[name]) for name in sorted(columns)])
        self.names = list(self.dtype.names or ())
        self.codes = CodeTables({name: codes[name] for name in self.names if name in codes}, extend)
        self.block, self.level = block, level
        self.path = split_dir / (PACKED if block else FRAMES)
        self.tmp = self.path.with_name(self.path.name + '.tmp')
        self.out = open(self.tmp, 'wb')
        self.offsets = [0]
        # packed: the frames not yet in a block, and the blocks being compressed, in order
        self.pending = np.empty(0, dtype=self.dtype)
        self.pool = ProcessPoolExecutor(workers) if block and workers else None
        self.workers = workers
        self.packing: deque[Future[bytes]] = deque()
        self.bounds = [0]

    def write(self, replay: Mapping[str, np.ndarray], label: str = '') -> None:
        """Append a replay; `label` names it when a code table grows."""
        length = len(next(iter(replay.values())))
        rows = np.empty(length, dtype=self.dtype)
        for name in self.names:
            column = replay[name]
            assert column.shape == (length,), f'{name} has shape {column.shape}, not ({length},)'
            if name in self.codes:
                rows[name] = self.codes.encode(name, column, label)
            else:
                rows[name] = fit(name, column, self.dtype[name])
        self.offsets.append(self.offsets[-1] + length)
        if not self.block:
            rows.tofile(self.out)
            return
        self.pending = np.concatenate([self.pending, rows])
        n_full = len(self.pending) // self.block * self.block
        for lo in range(0, n_full, self.block):
            self._pack(self.pending[lo : lo + self.block])
        self.pending = self.pending[n_full:]

    def _pack(self, rows: np.ndarray) -> None:
        if self.pool is None:
            self._put(pack_block(rows, self.level))
            return
        self.packing.append(self.pool.submit(pack_block, rows, self.level))
        while len(self.packing) > 4 * self.workers:
            self._put(self.packing.popleft().result())

    def _put(self, blob: bytes) -> None:
        self.out.write(blob)
        self.bounds.append(self.bounds[-1] + len(blob))

    def finish(self) -> None:
        meta: dict = {'dtype': self.dtype.descr} | self.codes.meta()
        if self.block:
            if len(self.pending):
                self._pack(self.pending)
            while self.packing:
                self._put(self.packing.popleft().result())
            if self.pool is not None:
                self.pool.shutdown()
            np.save(self.split_dir / BLOCKS, np.array(self.bounds, dtype=np.int64))
            meta |= {'layout': 'packed', 'block': self.block, 'level': self.level}
            meta['frames'] = self.offsets[-1]
        self.out.close()
        np.save(self.split_dir / EPISODES, np.array(self.offsets, dtype=np.int64))
        (self.split_dir / DTYPE).write_text(json.dumps(meta) + '\n')
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        """Stop writing, and leave no frames behind."""
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
        self.out.close()
        self.tmp.unlink(missing_ok=True)

    def __enter__(self) -> FramesWriter:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()
