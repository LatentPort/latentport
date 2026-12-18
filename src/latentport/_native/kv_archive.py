"""Bounds-checked llama.cpp b12977 sequence cache reader."""
from dataclasses import dataclass
import struct

import numpy as np

from ..errors import StateError


SEQUENCE_HEADER = struct.pack("<II", 0xaf143cd8, 0)
_FLOAT16 = 1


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


class CacheReader:
    def read(self, length):
        end = self.offset + length
        if end > len(self.data):
            raise StateError("Truncated native GGUF sequence state")
        value = self.data[self.offset:end]
        self.offset = end
        return value

    def read_cache(self, *, key_width, layers, cell_fields, with_values=True):
        streams, count = struct.unpack("<II", self.read(8))
        if streams != 1 or count == 0:
            raise StateError(f"Invalid native GGUF cache stream at byte {self.offset - 8} "
                             f"({streams} streams, {count} cells)")
        cells = self.read(4 * cell_fields * count).reshape(count, 4 * cell_fields)
        fields = cells.view("<i4")
        positions = fields[:, 0]
        if (np.any(fields[:, 1] != 1) or np.any(fields[:, -1] != 0)
                or np.any(positions < 0) or np.unique(positions).size != count):
            raise StateError("Invalid native GGUF cache coordinates")
        header = self.read(16)
        transposed, declared_layers, rotate_keys, rotate_values = struct.unpack("<IIII", header)
        if transposed not in (0, 1) or declared_layers != layers or rotate_keys or rotate_values:
            raise StateError("Unsupported native GGUF cache layout")
        keys = [self.read_rows(count, key_width) for _ in range(layers)]
        values = [self.read_rows(count, key_width, bool(transposed)) for _ in range(layers)] if with_values else []
        return Cache(cells, header, keys, values)

    def read_rows(self, count, width, transposed=False):
        header = self.read(12)
        dtype, size = struct.unpack("<iQ", header)
        if transposed:
            dtype, element, declared_width = struct.unpack("<iII", header)
            size = element * declared_width
            if element != 2 or declared_width != width:
                raise StateError("Unexpected native GGUF value geometry")
        if dtype != _FLOAT16 or size != 2 * width:
            raise StateError("native GGUF requires the pinned FP16 cache layout")
        payload = self.read(count * size)
        data = payload.reshape(width, count, 2) if transposed else payload.reshape(count, size)
        return Rows(header, data, transposed)
