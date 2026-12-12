"""
The on-disk format of the pools: every converted replay, kept so datasets can be built from them
without parsing replays again (slp_to_mds.py writes them, build_dataset.py reads them).

A pool is split into parts of a few thousand replays. A part is a directory holding:

- `replays.zst`: one zstd frame per replay, one after the other. A frame holds the replay's
  columns one after the other, each a 1-D array with a value per frame of the game;
- `replays.npy`: where each replay's zstd frame starts in `replays.zst`, plus its size at the end;
- `pool.json`: the format version and the columns, in their order, with their dtypes.

So a single replay is one read and one decompression, wherever it is in the part. `PoolWriter`
writes a part, `PoolReader` reads one. `read_mds_part` reads a part in the MDS format of the
streaming library, which the pools used before; `mds_to_pool.py` converts those.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Iterator, Mapping, Optional

import numpy as np
import zstandard

REPLAYS = 'replays.zst'
OFFSETS = 'replays.npy'
META = 'pool.json'
VERSION = 1
LEVEL = 3  # zstd's default: about as small as the MDS shards, and fast


def is_pool_part(part_dir: Path) -> bool:
    """Whether `part_dir` is a complete part in this format (`PoolWriter.finish` writes META last)."""
    return (part_dir / META).exists()


class PoolWriter:
    """
    Write replays into a part directory, one dict of equally long 1-D arrays per replay, holding
    at least the given columns (others are left out).

    The frames go into a temporary file that gets its real name in `finish`, which writes the
    metadata last, so a part with a META file is always complete.
    """

    def __init__(self, part_dir: Path, columns: Mapping[str, np.dtype], threads: int = 0):
        part_dir.mkdir(parents=True, exist_ok=True)
        self.part_dir = part_dir
        self.columns = [(name, np.dtype(columns[name])) for name in sorted(columns)]
        self.tmp = part_dir / (REPLAYS + '.tmp')
        self.out: BinaryIO = open(self.tmp, 'wb')
        self.offsets = [0]
        self.cctx = zstandard.ZstdCompressor(level=LEVEL, threads=threads)

    def write(self, replay: Mapping[str, np.ndarray]) -> None:
        length = len(replay['frame'])
        chunks = []
        for name, dtype in self.columns:
            column = np.ascontiguousarray(replay[name], dtype=dtype)
            assert column.shape == (length,), f'{name} has shape {column.shape}, not ({length},)'
            assert replay[name].dtype == dtype, f'{name} is {replay[name].dtype}, not {dtype}'
            chunks.append(column.tobytes())
        frame = self.cctx.compress(b''.join(chunks))
        self.out.write(frame)
        self.offsets.append(self.offsets[-1] + len(frame))

    def finish(self) -> None:
        self.out.flush()
        os.fsync(self.out.fileno())
        self.out.close()
        np.save(self.part_dir / OFFSETS, np.array(self.offsets, dtype=np.int64))
        os.replace(self.tmp, self.part_dir / REPLAYS)
        meta = {'version': VERSION, 'columns': [[name, dtype.str] for name, dtype in self.columns]}
        (self.part_dir / META).write_text(json.dumps(meta) + '\n')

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
            self.out.close()


class PoolReader:
    """Read the replays of a part by their position in it: `reader[pos]` is a dict of columns."""

    def __init__(self, part_dir: Path):
        assert is_pool_part(part_dir), f'{part_dir} is not a pool part (maybe still MDS?)'
        meta = json.loads((part_dir / META).read_text())
        assert meta['version'] == VERSION, f'{part_dir} has pool format {meta["version"]}'
        self.columns = [(name, np.dtype(dtype)) for name, dtype in meta['columns']]
        self.row_bytes = sum(dtype.itemsize for _, dtype in self.columns)
        self.offsets = np.load(part_dir / OFFSETS)
        self.file: BinaryIO = open(part_dir / REPLAYS, 'rb')
        size = os.fstat(self.file.fileno()).st_size
        assert self.offsets[-1] == size, f'{part_dir}: {OFFSETS} and {REPLAYS} disagree'
        self.dctx = zstandard.ZstdDecompressor()

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, pos: int) -> dict[str, np.ndarray]:
        if not 0 <= pos < len(self):
            raise IndexError(f'replay {pos} of a part with {len(self)}')
        start, end = int(self.offsets[pos]), int(self.offsets[pos + 1])
        self.file.seek(start)
        raw = self.dctx.decompress(self.file.read(end - start))
        length, rest = divmod(len(raw), self.row_bytes)
        assert rest == 0, f'replay {pos} has {len(raw)} bytes, not a whole number of frames'
        replay, offset = {}, 0
        for name, dtype in self.columns:
            replay[name] = np.frombuffer(raw, dtype=dtype, count=length, offset=offset)
            offset += length * dtype.itemsize
        return replay

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        for pos in range(len(self)):
            yield self[pos]

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> PoolReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# the MDS encodings of 1-D numpy arrays: the type of the shape's numbers, and of the values
_MDS_SHAPE_DTYPES = {0: np.uint8, 1: np.uint16, 2: np.uint32, 3: np.uint64}


def read_mds_part(part_dir: Path) -> Iterator[dict[str, np.ndarray]]:
    """
    The replays of a part in the streaming library's MDS format, in order, as dicts of columns.

    Only what the pools used: zstd-compressed shards of 1-D arrays of a fixed dtype ('ndarray:
    <dtype>'). A shard is read whole: up to 2 GiB of memory per shard.
    """
    index = json.loads((part_dir / 'index.json').read_text())
    dctx = zstandard.ZstdDecompressor()
    for shard in index['shards']:
        assert shard['format'] == 'mds' and shard['version'] == 2, f'{part_dir}: {shard["format"]}'
        assert shard['compression'] == 'zstd', f'{part_dir}: compression {shard["compression"]}'
        with open(part_dir / shard['zip_data']['basename'], 'rb') as f:
            data = dctx.stream_reader(f).readall()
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
