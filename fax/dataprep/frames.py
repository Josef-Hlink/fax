"""
The on-disk format of the datasets the agents train on: per split, one flat array of frames.

Training samples a window of a few hundred frames from a random replay, so a split is stored in a
form where such a window is a single contiguous read:

- `frames.bin`: one row-major structured array, a record per frame holding every column, the
  replays one after the other;
- `frames.json`: the dtype of those records: every column of the pools in a full split, all but
  the projectiles and ranks in a slim one, and in a compact one only what the agents read, in
  narrower dtypes (see COMPACT_TYPE_BY_COLUMN); for a column stored as codes, under `codes`, the
  float32 values they stand for (see COMPACT_CODES);
- `episodes.npy`: where each replay starts in `frames.bin`, plus the total frame count at the end;
- `egos.npy` (FvA sets only): per replay, which players the agent learns from, 1 for player 1, 2
  for player 2, 3 for both.

`load_frames` memory-maps a split and `load_codes` gives its code tables; `FramesWriter` appends
replays to one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import TracebackType
from typing import Mapping, Optional

import numpy as np

FRAMES = 'frames.bin'
DTYPE = 'frames.json'
EPISODES = 'episodes.npy'
EGOS = 'egos.npy'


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
    """Memory-map a split: its frames, and where each replay starts (plus the total)."""
    descr = json.loads((split_dir / DTYPE).read_text())['dtype']
    dtype = np.dtype([tuple(field) for field in descr])
    frames = np.memmap(split_dir / FRAMES, dtype=dtype, mode='r')
    offsets = np.load(split_dir / EPISODES)
    assert offsets[-1] == len(frames), f'{split_dir}: {FRAMES} and {EPISODES} disagree'
    return frames, offsets


def load_codes(split_dir: Path) -> dict[str, np.ndarray]:
    """Per column a split stores as codes, the float32 values they stand for."""
    codes = json.loads((split_dir / DTYPE).read_text()).get('codes', {})
    return {name: np.array(values, dtype=np.float32) for name, values in codes.items()}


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


def write_dtype(split_dir: Path, dtype: np.dtype, codes: Mapping[str, np.ndarray]) -> None:
    """Write `frames.json`: the records' dtype, and the values of the columns stored as codes."""
    meta: dict = {'dtype': dtype.descr}
    if codes:
        meta['codes'] = {name: values.tolist() for name, values in codes.items()}
    (split_dir / DTYPE).write_text(json.dumps(meta) + '\n')


def load_egos(split_dir: Path) -> np.ndarray:
    """Per replay of an FvA split, the players to learn from (see the module docstring)."""
    egos = np.load(split_dir / EGOS)
    assert len(egos) == len(np.load(split_dir / EPISODES)) - 1, f'{split_dir}: {EGOS} is off'
    return egos


class FramesWriter:
    """
    Write replays into a split directory, one dict of equally long 1-D arrays per replay.

    The records take their columns in sorted order and their dtypes from the given columns; those
    in `codes` are stored as codes into its values (see `encode`). The frames go into a temporary
    file that only gets its real name in `finish`, so a split that exists is always complete.
    """

    def __init__(
        self,
        split_dir: Path,
        columns: Mapping[str, np.dtype],
        codes: Mapping[str, np.ndarray] = {},
    ):
        split_dir.mkdir(parents=True, exist_ok=True)
        self.split_dir = split_dir
        self.dtype = np.dtype([(name, columns[name]) for name in sorted(columns)])
        self.names = list(self.dtype.names or ())
        self.codes = {name: codes[name] for name in self.names if name in codes}
        self.tmp = split_dir / (FRAMES + '.tmp')
        self.out = open(self.tmp, 'wb')
        self.offsets = [0]

    def write(self, replay: Mapping[str, np.ndarray]) -> None:
        length = len(replay['frame'])
        rows = np.empty(length, dtype=self.dtype)
        for name in self.names:
            column = replay[name]
            assert column.shape == (length,), f'{name} has shape {column.shape}, not ({length},)'
            if name in self.codes:
                rows[name] = encode(name, column, self.codes[name])
                continue
            rows[name] = column
            # a compact dtype must hold every value as it is
            if rows[name].dtype != column.dtype and not np.array_equal(rows[name], column):
                raise ValueError(f'{name} does not fit in {rows[name].dtype}')
        rows.tofile(self.out)
        self.offsets.append(self.offsets[-1] + length)

    def finish(self) -> None:
        self.out.close()
        np.save(self.split_dir / EPISODES, np.array(self.offsets, dtype=np.int64))
        write_dtype(self.split_dir, self.dtype, self.codes)
        os.replace(self.tmp, self.split_dir / FRAMES)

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
            self.out.close()
