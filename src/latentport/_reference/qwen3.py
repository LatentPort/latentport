"""Native-position Qwen3 execution through the shared model and state API."""

from dataclasses import dataclass

from .._models import QWEN3_ABI
from ..context import ContextOptions
from .attention import AttentionBackend
from .native import ReferenceBackend
from .qwen3_decoder import Decoder


@dataclass(frozen=True, slots=True)
class Qwen3ContextOptions(ContextOptions):
    physical_limit: int = 40960

    native_positions: int = 40960

    @property
    def legacy(self):
        return False

    def record(self):
        return dict(
            position_policy="default",
            rope=dict(rope_type="default", rope_theta=1000000),
            logical_limit=self.logical_limit,
            physical_limit=self.physical_limit,
            execution="qwen3-native-text-positions.v1",
        )


class Qwen3Backend(AttentionBackend):
    state_abi = QWEN3_ABI
    codec = ReferenceBackend.codec
    decoder = Decoder

    def eos_ids(self, identity):
        return frozenset((151643, 151645))
