"""Muse Glimmer 1.5 sliding and global KV state for text."""
from .._models import GLIMMER_ABI
from ..codec import GlimmerCodec
from .attention import AttentionBackend
from .glimmer_decoder import Decoder


class GlimmerBackend(AttentionBackend):
    state_abi = GLIMMER_ABI
    decoder = Decoder
    codec_type = GlimmerCodec

    def eos_ids(self, identity):
        codec = self.codec(identity)
        return frozenset((codec.tokenizer.eos_token_id, codec.chat_eos_id))
