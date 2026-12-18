"""Gemma 4 text tokenizer and full/sliding attention backend."""
import re

from .._models import GEMMA_ABI
from ..codec import Codec, TokenRecord
from ..errors import CompatibilityError
from .attention import AttentionBackend
from .gemma_decoder import Decoder


class GemmaCodec(Codec):
    initial_bos_id = 2
    turn_end_text = "<turn|>"

    @property
    def chat_eos_id(self):
        return self.tokenizer.convert_tokens_to_ids("<turn|>")

    def record(self, text):
        ids = self.encode(text)
        if not ids:
            raise ValueError("Cannot capture an empty token sequence")
        special = set(self.tokenizer.all_special_ids)
        spans = []
        data = bytearray()
        for idx, piece in zip(ids, self.tokenizer.convert_ids_to_tokens(list(ids))):
            start = len(data)
            if idx not in special and re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece):
                data.append(int(piece[3:5], 16))
            else:
                data.extend((piece if idx in special else piece.replace("▁", " ")).encode())
            spans.append((start, len(data)))
        decoded = self.decode(ids, special=True)
        if data != decoded.encode():
            raise CompatibilityError("Gemma tokenizer byte spans do not round-trip")
        return TokenRecord(text, decoded, ids, tuple(spans))


class GemmaBackend(AttentionBackend):
    state_abi = GEMMA_ABI
    decoder = Decoder
    codec_type = GemmaCodec

    def eos_ids(self, identity):
        return frozenset((1, 106))
