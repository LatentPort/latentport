"""Muse Glimmer b12977 sequence with independent global and sliding KV."""
import numpy as np

from ..errors import StateError
from .kv_archive import CacheReader, SEQUENCE_HEADER


KV_LAYERS = tuple(range(3, 52, 4))


class GlimmerArchive(CacheReader):
    def __init__(self, data):
        if data.dtype != np.uint8 or data.ndim != 1 or not data.flags.c_contiguous:
            raise StateError("Invalid Glimmer GGUF sequence bytes")
        self.data, self.offset = data, 0
        if self.read(len(SEQUENCE_HEADER)).tobytes() != SEQUENCE_HEADER:
            raise StateError("Invalid Glimmer GGUF sequence header")
        self.attention = self.read_cache(key_width=256, layers=len(KV_LAYERS), cell_fields=3)
        self.sliding_offset = self.offset
        self.sliding = self.read_cache(key_width=256, layers=39, cell_fields=3)
        if self.offset != len(data) or self.sliding.positions.max() != self.positions.max():
            raise StateError("Inconsistent Glimmer GGUF sliding and global caches")
        clock = int(self.positions.max()) + 1
        if not np.array_equal(np.sort(self.sliding.positions)[-2047:], np.arange(max(0, clock - 2047), clock)):
            raise StateError("Incomplete Glimmer GGUF sliding window")

    @property
    def positions(self):
        return self.attention.positions

    def compact(self, indices):
        return np.concatenate([self.data[:len(SEQUENCE_HEADER)], *self.attention.select(indices),
                               self.data[self.sliding_offset:]])
