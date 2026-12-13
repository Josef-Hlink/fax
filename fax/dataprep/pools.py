"""
The on-disk format of the pools: every converted replay, kept so datasets can be built from them
without parsing replays again (slp_to_mds.py writes them, build_dataset.py reads them).

A pool is split into parts of a few thousand replays. A part is a directory holding:

- `replays.zst`: per replay, its frames in blocks of a fixed number of frames (the last one of a
  replay shorter), and per block one zstd frame per column group, each packed as in a packed
  split (frames.py): its columns in turn, each wider than a byte as its byte planes;
- `blocks.npy`: where each of those zstd frames starts in `replays.zst`, plus its size at the end;
- `replays.npy`: where each replay starts in the part's frames, plus their total at the end;
- `pool.json`: the format `version`, the `dtype` of a frame's record (every column, sorted, in
  the dtypes of STORED_TYPE_BY_COLUMN), the column `groups`, `block` size, zstd `level`, and the
  `codes` of the sticks and shoulders with how much each table grew (see frames.CodeTables).

The first group holds what the agents read (COMPACT_TYPE_BY_COLUMN), the second the rest, so a
window for training decodes no more than a packed split's would; a whole replay decodes both.
Blocks keep a window from decoding its whole replay. So a part costs about 19 bytes a frame
against 24 for the MDS shards it replaces, and is read in place: no shard is unpacked to disk.

A part is written into `<part>.tmp` and renamed when complete, so a part that exists is complete.

`PoolWriter` writes a part, `PoolReader` reads replays or windows of one, `read_mds_part` reads a
part in the MDS format of the streaming library, which the pools used before (mds_to_pool.py
converts those). `PoolView` reads a split straight from the pools: a list of replays of the
pools, which `write_view` writes (see `open_split` in frames.py).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import TracebackType
from typing import Iterator, Mapping, Optional, Sequence

import numpy as np
import zstd

from fax.dataprep.frames import (
    BLOCK,
    EGOS,
    EPISODES,
    LEVEL,
    CodeTables,
    Frames,
    fit,
    gather,
    pack_block,
)
from fax.utils.schema import (
    COMPACT_CODES,
    COMPACT_TYPE_BY_COLUMN,
    NP_TYPE_BY_COLUMN,
    STORED_TYPE_BY_COLUMN,
)

REPLAYS = 'replays.zst'
BLOCKS = 'blocks.npy'
OFFSETS = 'replays.npy'
META = 'pool.json'
VERSION = 2
VIEW = 'view.json'
VIEW_REPLAYS = 'view.npy'


def is_pool_part(part_dir: Path) -> bool:
    """Whether `part_dir` is a complete part in this format (MDS parts have no META)."""
    return (part_dir / META).exists()


def _tmp(part_dir: Path) -> Path:
    return part_dir.with_name(part_dir.name + '.tmp')


class PoolWriter:
    """
    Write replays into a part directory, one dict of equally long 1-D arrays per replay holding
    every column of NP_TYPE_BY_COLUMN in its dtype. A value that does not fit its stored dtype is
    refused; one that has no code is appended to its table if `extend` (see frames.CodeTables).

    Everything goes into `<part>.tmp`, which `finish` renames to the part and `abort` removes; a
    `<part>.tmp` left by a run that was killed is replaced.
    """

    def __init__(self, part_dir: Path, block: int = BLOCK, level: int = LEVEL, extend: bool = True):
        assert not part_dir.exists(), f'{part_dir} exists'
        self.part_dir, self.tmp = part_dir, _tmp(part_dir)
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        self.dtype = np.dtype(
            [(name, STORED_TYPE_BY_COLUMN[name]) for name in sorted(NP_TYPE_BY_COLUMN)]
        )
        names = list(self.dtype.names or ())
        compact = [name for name in names if name in COMPACT_TYPE_BY_COLUMN]
        self.groups = [compact, [name for name in names if name not in COMPACT_TYPE_BY_COLUMN]]
        self.codes = CodeTables(COMPACT_CODES, extend)
        self.block, self.level = block, level
        self.out = open(self.tmp / REPLAYS, 'wb')
        self.bounds, self.offsets = [0], [0]

    def write(self, replay: Mapping[str, np.ndarray], label: str = '') -> None:
        """Append a replay; `label` names it when a code table grows or a value does not fit."""
        length = len(replay['frame'])
        assert set(replay) == set(NP_TYPE_BY_COLUMN), f'{label}: other columns'
        rows = np.empty(length, dtype=self.dtype)
        for name in self.dtype.names or ():
            column = replay[name]
            assert column.shape == (length,), f'{name} has shape {column.shape}, not ({length},)'
            assert column.dtype == NP_TYPE_BY_COLUMN[name], f'{name} is {column.dtype}'
            try:
                if name in self.codes:
                    rows[name] = self.codes.encode(name, column, label)
                else:
                    rows[name] = fit(name, column, self.dtype[name])
            except ValueError as e:
                raise ValueError(f'{label}: {e}') from e
        for lo in range(0, length, self.block):
            for group in self.groups:
                blob = pack_block(rows[group][lo : lo + self.block], self.level)
                self.out.write(blob)
                self.bounds.append(self.bounds[-1] + len(blob))
        self.offsets.append(self.offsets[-1] + length)

    def finish(self) -> None:
        self.close()
        self.commit()

    def close(self) -> None:
        """Write the rest of the part into `<part>.tmp`, to be checked there before `commit`."""
        self.out.flush()
        os.fsync(self.out.fileno())
        self.out.close()
        np.save(self.tmp / BLOCKS, np.array(self.bounds, dtype=np.int64))
        np.save(self.tmp / OFFSETS, np.array(self.offsets, dtype=np.int64))
        meta = {
            'version': VERSION,
            'dtype': self.dtype.descr,
            'groups': self.groups,
            'block': self.block,
            'level': self.level,
        } | self.codes.meta()
        (self.tmp / META).write_text(json.dumps(meta) + '\n')

    def commit(self) -> None:
        """Give the closed part its name."""
        os.replace(self.tmp, self.part_dir)

    def abort(self) -> None:
        """Stop writing, and leave nothing behind."""
        if not self.out.closed:
            self.out.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def __enter__(self) -> PoolWriter:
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


class PoolReader:
    """
    Read a part: `reader[pos]` is a whole replay as written (every column in the dtype of
    NP_TYPE_BY_COLUMN), `reader.read(pos, start, n, names)` some columns of a window of it, as
    stored (codes still codes) unless `decode`.
    """

    def __init__(self, part_dir: Path):
        assert is_pool_part(part_dir), f'{part_dir} is not a pool part (maybe still MDS?)'
        self.part_dir = part_dir
        meta = json.loads((part_dir / META).read_text())
        assert meta['version'] == VERSION, f'{part_dir} has pool format {meta["version"]}'
        self.dtype = np.dtype([tuple(field) for field in meta['dtype']])
        self.groups = [
            np.dtype([(name, self.dtype[name]) for name in group]) for group in meta['groups']
        ]
        self.group_of = {name: g for g, group in enumerate(meta['groups']) for name in group}
        self.codes = {name: np.array(v, np.float32) for name, v in meta.get('codes', {}).items()}
        self.block = meta['block']
        self.data = np.memmap(part_dir / REPLAYS, dtype=np.uint8, mode='r')
        self.bounds = np.load(part_dir / BLOCKS)
        self.offsets = np.load(part_dir / OFFSETS)
        assert self.bounds[-1] == len(self.data), f'{part_dir}: {BLOCKS} and {REPLAYS} disagree'
        # where each replay's blocks start among the part's blocks
        n_blocks = -(-np.diff(self.offsets) // self.block)
        self.first_block = np.concatenate([[0], np.cumsum(n_blocks)])
        assert len(self.bounds) - 1 == self.first_block[-1] * len(self.groups), f'{part_dir}?'
        self.layouts: dict[tuple[str, ...], list] = {}

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def length(self, pos: int) -> int:
        return int(self.offsets[pos + 1] - self.offsets[pos])

    def read(
        self,
        pos: int,
        start: int = 0,
        n: Optional[int] = None,
        names: Optional[Sequence[str]] = None,
        decode: bool = False,
    ) -> dict[str, np.ndarray]:
        """Frames start..start + n of replay `pos` (all by default), columns `names` (all)."""
        if not 0 <= pos < len(self):
            raise IndexError(f'replay {pos} of a part with {len(self)}')
        length = self.length(pos)
        n = length - start if n is None else n
        assert 0 <= start and 0 < n and start + n <= length, f'{start} + {n} is past {length}'
        names = tuple(self.dtype.names or ()) if names is None else tuple(names)
        out: dict[str, np.ndarray] = {}
        for g, wanted, dtype in self._layout(names):
            group = self.groups[g]
            parts = []
            for b in range(start // self.block, (start + n - 1) // self.block + 1):
                m = min(self.block, length - b * self.block)
                lo, hi = max(start - b * self.block, 0), min(start + n - b * self.block, m)
                k = (int(self.first_block[pos]) + b) * len(self.groups) + g
                raw = np.frombuffer(
                    zstd.decompress(self.data[self.bounds[k] : self.bounds[k + 1]]), np.uint8
                )
                assert len(raw) == m * group.itemsize, f'{self.part_dir}: block {k} is off'
                parts.append(raw[gather(group, m, lo, hi, wanted)])
            rows = (parts[0] if len(parts) == 1 else np.concatenate(parts)).view(dtype)
            for name in wanted:
                out[name] = rows[name].reshape(-1)
        if decode:
            for name in out:
                if name in self.codes:
                    out[name] = self.codes[name][out[name]]
        return {name: out[name] for name in names}

    def _layout(self, names: tuple[str, ...]) -> list[tuple[int, tuple[str, ...], np.dtype]]:
        """Per group that holds some of `names`: its index, those names, and their dtype."""
        if names not in self.layouts:
            self.layouts[names] = [
                (g, wanted, np.dtype([(name, group[name]) for name in wanted]))
                for g, group in enumerate(self.groups)
                if (wanted := tuple(name for name in group.names or () if name in names))
            ]
        return self.layouts[names]

    def __getitem__(self, pos: int) -> dict[str, np.ndarray]:
        replay = self.read(pos, decode=True)
        return {
            name: column
            if column.dtype == NP_TYPE_BY_COLUMN[name]
            else column.astype(NP_TYPE_BY_COLUMN[name])
            for name, column in replay.items()
        }

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        for pos in range(len(self)):
            yield self[pos]


# the MDS encodings of 1-D numpy arrays: the type of the shape's numbers
_MDS_SHAPE_DTYPES = {0: np.uint8, 1: np.uint16, 2: np.uint32, 3: np.uint64}


def read_mds_part(part_dir: Path) -> Iterator[dict[str, np.ndarray]]:
    """
    The replays of a part in the streaming library's MDS format, in order, as dicts of columns.

    Only what the pools used: zstd-compressed shards of 1-D arrays of a fixed dtype ('ndarray:
    <dtype>'). A shard is decompressed whole, in memory: about 2 GiB.
    """
    index = json.loads((part_dir / 'index.json').read_text())
    for shard in index['shards']:
        assert shard['format'] == 'mds' and shard['version'] == 2, f'{part_dir}: {shard["format"]}'
        assert shard['compression'] == 'zstd', f'{part_dir}: compression {shard["compression"]}'
        data = zstd.decompress((part_dir / shard['zip_data']['basename']).read_bytes())
        assert len(data) == shard['raw_data']['bytes'], f'{part_dir}: shard is cut short'
        names = shard['column_names']
        dtypes = []
        for encoding, size in zip(shard['column_encodings'], shard['column_sizes']):
            kind, _, dtype = encoding.partition(':')
            assert kind == 'ndarray' and dtype and size is None, f'{part_dir}: column {encoding}'
            dtypes.append(np.dtype(dtype))
        n_samples = int(np.frombuffer(data, np.uint32, count=1)[0])
        assert n_samples == shard['samples'], f'{part_dir}: {n_samples} != {shard["samples"]}'
        bounds = np.frombuffer(data, np.uint32, count=n_samples + 1, offset=4)
        view = memoryview(data)
        for i in range(n_samples):
            sample = view[bounds[i] : bounds[i + 1]]
            # every column is variable-sized, so the sample starts with their sizes
            sizes = np.frombuffer(sample, np.uint32, count=len(names))
            pos = 4 * len(names)
            replay = {}
            for name, dtype, size in zip(names, dtypes, sizes):
                column = sample[pos : pos + size]
                ndim, shape_kind = column[0] >> 2, column[0] % 4
                assert ndim == 1, f'{part_dir}: {name} has {ndim} dimensions'
                shape_dtype = np.dtype(_MDS_SHAPE_DTYPES[shape_kind])
                (length,) = np.frombuffer(column, shape_dtype, count=1, offset=1)
                values = np.frombuffer(column, dtype, offset=1 + shape_dtype.itemsize)
                assert len(values) == length, f'{part_dir}: {name} has the wrong length'
                replay[name] = values
                pos += size
            assert pos == len(sample), f'{part_dir}: sample {i} has bytes left over'
            yield replay
        del view, bounds, data


def write_view(
    split_dir: Path, pool_dir: Path, replays: Sequence[tuple[str, int, int]], columns: str
) -> None:
    """
    Write a split that is a view of the pools (see PoolView): its `replays` as (pool part,
    position in it, egos: which players to learn from, 0 when the matchup decides), in order; its
    `columns` 'compact' or 'all'. The pools are found from the split by a relative path, so the
    data directory can move as a whole.
    """
    assert columns in ('compact', 'all'), columns
    split_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted({part for part, _, _ in replays})
    index = {part: i for i, part in enumerate(parts)}
    entries = np.array([(index[part], pos) for part, pos, _ in replays], dtype=np.int64)
    lengths = {part: np.diff(np.load(pool_dir / part / OFFSETS)) for part in parts}
    episodes = np.concatenate(
        [[0], np.cumsum([lengths[part][pos] for part, pos, _ in replays])]
    ).astype(np.int64)
    np.save(split_dir / VIEW_REPLAYS, entries)
    np.save(split_dir / EPISODES, episodes)
    if any(egos for _, _, egos in replays):
        np.save(split_dir / EGOS, np.array([egos for _, _, egos in replays], dtype=np.int8))
    pool = os.path.relpath(pool_dir.resolve(), split_dir.resolve())
    meta = {'pool': pool, 'parts': parts, 'columns': columns}
    (split_dir / VIEW).write_text(json.dumps(meta) + '\n')


class PoolView(Frames):
    """
    A split read straight from the pools (see `write_view`): its frames are its replays' frames
    one after the other, as in any split, and a window decodes only the blocks and column group it
    needs. Codes come out as the values they stand for, so `codes` is empty.
    """

    def __init__(self, split_dir: Path):
        meta = json.loads((split_dir / VIEW).read_text())
        # relative to the split (older views held an absolute path, which joining keeps)
        self.pool, self.parts = split_dir / meta['pool'], meta['parts']
        self.entries = np.load(split_dir / VIEW_REPLAYS)
        self.offsets = np.load(split_dir / EPISODES)
        assert len(self.offsets) == len(self.entries) + 1, f'{split_dir}: {EPISODES} is off'
        names = COMPACT_TYPE_BY_COLUMN if meta['columns'] == 'compact' else NP_TYPE_BY_COLUMN
        self.names = tuple(sorted(names))
        self.dtype = np.dtype([(name, STORED_TYPE_BY_COLUMN[name]) for name in self.names])
        self.codes = {}
        self.meta = meta
        # opened on first use, in each loader worker
        self.readers: dict[int, PoolReader] = {}

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def read(self, start: int, n: int) -> dict[str, np.ndarray]:
        i = int(np.searchsorted(self.offsets, start, side='right')) - 1
        lo = start - int(self.offsets[i])
        assert lo + n <= self.offsets[i + 1] - self.offsets[i], 'a window crosses replays'
        part, pos = (int(x) for x in self.entries[i])
        if part not in self.readers:
            self.readers[part] = PoolReader(self.pool / self.parts[part])
        return self.readers[part].read(pos, lo, n, self.names, decode=True)
