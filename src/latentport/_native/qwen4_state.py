"""Read and compact Qwen4's pinned llama.cpp hybrid-indexed sequence layout."""
from dataclasses import dataclass
import struct

import numpy as np

from ..errors import StateError


KV_LAYERS = tuple(range(3, 40, 4))
SEQUENCE_HEADER = struct.pack("<II", 0xaf143cd8, 0)
_CELL_FIELDS = 6
_FLOAT16 = 1
_INDEX_WIDTH = 256


@dataclass
class Rows:
    header: np.ndarray
    data: np.ndarray
    transposed: bool

    def select(self, indices):
        rows = self.data[:, indices] if self.transposed else self.data[indices]
        return (self.header, rows.ravel())

    def values(self):
        rows = self.data.view("<f2")
        return rows.reshape(self.data.shape[:2]).T if self.transposed else rows


@dataclass
class Cache:
    cells: np.ndarray
    header: np.ndarray
    keys: list
    values: list

    @property
    def positions(self):
        return self.cells.view("<i4")[:, 0]

    def select(self, indices):
        prefix = np.asarray([1, len(indices)], dtype="<u4").view(np.uint8)
        parts = [prefix, self.cells[indices].ravel(), self.header]
        for rows in (*self.keys, *self.values):
            parts.extend(rows.select(indices))
        return parts


class SequenceArchive:
    def __init__(self, data):
        if data.dtype != np.uint8 or data.ndim != 1 or not data.flags.c_contiguous:
            raise StateError("Invalid Qwen4 GGUF sequence bytes")
        self.data, self.offset = data, 0
        if self.read(len(SEQUENCE_HEADER)).tobytes() != SEQUENCE_HEADER:
            raise StateError("Invalid Qwen4 GGUF sequence header")
        self.attention = self.read_cache(key_width=512, with_values=True)
        # The pinned index section is a suffix with one FP16 key per attention
        # cell. Its extent also locates the recurrent section in older snapshots.
        count = len(self.attention.cells)
        index_size = 8 + 4 * _CELL_FIELDS * count + 16 + len(KV_LAYERS) * (12 + 2 * _INDEX_WIDTH * count)
        recurrent_size = len(data) - self.offset - index_size
        if recurrent_size <= 0:
            raise StateError("Missing Qwen4 GGUF recurrent state")
        self.recurrent = self.read(recurrent_size)
        self.index = self.read_cache(key_width=_INDEX_WIDTH, with_values=False)
        if self.offset != len(data) or not np.array_equal(self.attention.positions, self.index.positions):
            raise StateError("Qwen4 GGUF index and attention positions disagree")

    def read(self, length):
        end = self.offset + length
        if end > len(self.data):
            raise StateError("Truncated Qwen4 GGUF sequence state")
        value = self.data[self.offset:end]
        self.offset = end
        return value

    def read_cache(self, *, key_width, with_values):
        streams, count = struct.unpack("<II", self.read(8))
        if streams != 1 or count == 0:
            raise StateError(f"Invalid Qwen4 GGUF cache stream at byte {self.offset - 8} "
                             f"({streams} streams, {count} cells)")
        cells = self.read(4 * _CELL_FIELDS * count).reshape(count, 4 * _CELL_FIELDS)
        fields = cells.view("<i4")
        positions = fields[:, 0]
        if (np.any(fields[:, 1] != 1) or np.any(fields[:, -1] != 0)
                or np.any(positions < 0) or np.unique(positions).size != count):
            raise StateError("Invalid Qwen4 GGUF cache coordinates")
        header = self.read(16)
        transposed, layers, rotate_keys, rotate_values = struct.unpack("<IIII", header)
        if transposed not in (0, 1) or layers != len(KV_LAYERS) or rotate_keys or rotate_values:
            raise StateError("Unsupported Qwen4 GGUF cache layout")
        keys = [self.read_rows(count, key_width) for _ in KV_LAYERS]
        values = [self.read_rows(count, 512, bool(transposed)) for _ in KV_LAYERS] if with_values else []
        return Cache(cells, header, keys, values)

    def read_rows(self, count, width, transposed=False):
        header = self.read(12)
        dtype, size = struct.unpack("<iQ", header)
        if transposed:
            dtype, element, declared_width = struct.unpack("<iII", header)
            size = element * declared_width
            if element != 2 or declared_width != width:
                raise StateError("Unexpected Qwen4 GGUF value geometry")
        if dtype != _FLOAT16 or size != 2 * width:
            raise StateError("Qwen4 GGUF requires the pinned FP16 cache layout")
        payload = self.read(count * size)
        data = payload.reshape(width, count, 2) if transposed else payload.reshape(count, size)
        return Rows(header, data, transposed)

    @property
    def positions(self):
        return self.attention.positions

    def compact(self, indices):
        return np.concatenate([self.data[:len(SEQUENCE_HEADER)], *self.attention.select(indices),
                               self.recurrent, *self.index.select(indices)])
