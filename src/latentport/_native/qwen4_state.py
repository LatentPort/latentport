"""Read and compact Qwen4's pinned llama.cpp hybrid-indexed sequence layout."""
import numpy as np

from ..errors import StateError
from .kv_archive import CacheReader, SEQUENCE_HEADER


KV_LAYERS = tuple(range(3, 40, 4))
_INDEX_WIDTH = 256
_CELL_FIELDS = 6


class SequenceArchive(CacheReader):
    def __init__(self, data):
        if data.dtype != np.uint8 or data.ndim != 1 or not data.flags.c_contiguous:
            raise StateError("Invalid Qwen4 GGUF sequence bytes")
        self.data, self.offset = data, 0
        if self.read(len(SEQUENCE_HEADER)).tobytes() != SEQUENCE_HEADER:
            raise StateError("Invalid Qwen4 GGUF sequence header")
        self.attention = self.read_cache(layers=len(KV_LAYERS), cell_fields=_CELL_FIELDS,
                                         key_width=512, with_values=True)
        # The pinned index section is a suffix with one FP16 key per attention
        # cell. Its extent also locates the recurrent section in older snapshots.
        count = len(self.attention.cells)
        index_size = 8 + 4 * _CELL_FIELDS * count + 16 + len(KV_LAYERS) * (12 + 2 * _INDEX_WIDTH * count)
        recurrent_size = len(data) - self.offset - index_size
        if recurrent_size <= 0:
            raise StateError("Missing Qwen4 GGUF recurrent state")
        self.recurrent = self.read(recurrent_size)
        self.index = self.read_cache(layers=len(KV_LAYERS), cell_fields=_CELL_FIELDS,
                                     key_width=_INDEX_WIDTH, with_values=False)
        if self.offset != len(data) or not np.array_equal(self.attention.positions, self.index.positions):
            raise StateError("Qwen4 GGUF index and attention positions disagree")

    @property
    def positions(self):
        return self.attention.positions

    def compact(self, indices):
        return np.concatenate([self.data[:len(SEQUENCE_HEADER)], *self.attention.select(indices),
                               self.recurrent, *self.index.select(indices)])
