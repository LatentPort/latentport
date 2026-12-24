"""Boundary cases for LPTune's vLLM scheduler. No CUDA dependency."""
from types import SimpleNamespace

import pytest

cache = pytest.importorskip("lptune_vllm.cache")


def request(n):
    return SimpleNamespace(num_prompt_tokens=n, resumable=False,
                           block_hashes=[bytes([i])*32 for i in range(n//16)],
                           _block_hasher=lambda r: [bytes([len(r.block_hashes)])*32])


@pytest.mark.parametrize("n", [1, 15, 16, 17, 31, 32, 33, 128])
def test_only_complete_prompt_blocks_before_edit_are_shared(n):
    a, b = request(n), request(n)
    original = a.block_hashes.copy()
    for r in (a, b):
        cache.isolate_tail(r, 16)
        for _ in range(3):
            r.block_hashes.extend(r._block_hasher(r))
    count = (n-1)//16
    assert a.block_hashes[:count] == b.block_hashes[:count] == original[:count]
    assert all(x != y and len(x) == len(y) == 32
               for x, y in zip(a.block_hashes[count:], b.block_hashes[count:]))


def test_sessions_and_missing_hasher_fail_closed():
    r = request(32)
    r.resumable = True
    with pytest.raises(ValueError):
        cache.isolate_tail(r, 16)
    r.resumable, r._block_hasher = False, None
    with pytest.raises(RuntimeError):
        cache.isolate_tail(r, 16)
