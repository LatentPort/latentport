"""Exercise the staged worker's real prefill/decode gate, without importing CUDA."""
from types import SimpleNamespace as NS

import pytest

operator = pytest.importorskip("lptune_vllm.operator")


class Scalar(int):
    def item(self):
        return int(self)


def test_mixed_efforts_on_one_worker():
    edited = set()
    # Reasoning modes alter the rendered prompt length. They do not gate LPTune.
    for mode, length in (("off", 18), ("low", 17), ("high", 17), ("xhigh", 19), (None, 17)):
        batch = NS(num_reqs=1, req_ids=["same-slot"], idx_mapping_np=[0],
                   num_scheduled_tokens=[1], reasoning_effort=mode)
        states = NS(prompt_len=NS(np=[length]), prefill_len=NS(np=[length]),
                    num_computed_tokens_np=[length-1], num_computed_tokens=NS(gpu=[Scalar(length-1)]))
        assert not operator.first_decode(batch, states, edited)
        states.num_computed_tokens_np[0] = length
        states.num_computed_tokens.gpu[0] = Scalar(length)
        assert operator.first_decode(batch, states, edited)
        edited.add(batch.req_ids[0])
        assert not operator.first_decode(batch, states, edited)
        states.num_computed_tokens_np[0] += 1
        assert not operator.first_decode(batch, states, edited)
        edited.difference_update(batch.req_ids)


def test_missed_boundary_cannot_apply_a_late_edit():
    batch = NS(num_reqs=1, req_ids=["late"], idx_mapping_np=[0], num_scheduled_tokens=[1])
    states = NS(prompt_len=NS(np=[19]), prefill_len=NS(np=[19]),
                num_computed_tokens_np=[20], num_computed_tokens=NS(gpu=[Scalar(20)]))
    with pytest.raises(RuntimeError, match="resume"):
        operator.first_decode(batch, states, set())
