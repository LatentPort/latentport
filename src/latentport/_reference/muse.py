"""Muse Glimmer 1.5 text backend shared by LPCombine and LPCompact."""
from .._models import MUSE_ABI
from ..codec import MuseCodec
from .gemma import SlidingBackend
from .glimmer_decoder import Decoder as MuseDecoder


class MuseBackend(SlidingBackend):
    state_abi = MUSE_ABI
    decoder_type = MuseDecoder
    codec_type = MuseCodec
    stop_ids = frozenset((200001, 200008))
