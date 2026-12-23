"""One live LPTune operator, exercised at every native effort and across turns."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from latentport.lptune import LPTune, LAYERS, transform
from latentport.lptune.bundle import SHAPES


@pytest.fixture(scope="module")
def adapter():
    # A deterministic, small-storage fixture also runs in checkouts without weights.
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        if "LPTUNE_BUNDLE" in os.environ:
            yield LPTune(os.environ["LPTUNE_BUNDLE"], offline=True)
        else:
            from unittest.mock import patch
            weights = {k: torch.tensor(.25).expand(shape) for k, shape in SHAPES.items()}
            with patch("latentport.lptune.adapter.resolve", return_value="fixture"), \
                    patch("safetensors.torch.load_file", return_value=weights):
                yield LPTune(offline=True)
    finally:
        torch.set_num_threads(original)


class LiveCache:
    def __init__(self):
        self.s = torch.linspace(-2, 1, 128).expand(1, 32, 128, 128)
        self.other = object()

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.s if layer_idx in LAYERS and state_idx == 0 else self.other


def test_read_once_and_preserve_history(adapter):
    cache = LiveCache()
    for _ in range(2):
        prior = cache.s
        expected = transform(prior.numpy(), adapter._bias[:1].numpy(), adapter._gain[:1].numpy())
        with adapter.continuation(cache):
            assert cache.get_recurrent_state(0, 1) is cache.other
            assert cache.get_recurrent_state(3) is cache.other
            edited = cache.get_recurrent_state(0)
            np.testing.assert_allclose(edited.numpy(), expected, atol=2e-7, rtol=2e-6)
            assert cache.s is prior
            cache.s = edited + .125  # Simulate the model's writeback.
            assert cache.get_recurrent_state(0) is cache.s
            for i in LAYERS[1:]:
                assert cache.get_recurrent_state(i) is not cache.s
        assert "get_recurrent_state" not in vars(cache)


def test_guard_and_cleanup(adapter):
    cache = LiveCache()
    with pytest.raises(RuntimeError, match="missing layers"):
        with adapter.continuation(cache):
            cache.get_recurrent_state(0)
    with pytest.raises(RuntimeError, match="already has"):
        with adapter.continuation(cache), adapter.continuation(cache):
            pass
    with pytest.raises(ValueError, match="populated"):
        with adapter.continuation(cache):
            cache.s = torch.zeros(1, 128)
            cache.get_recurrent_state(0)
    assert "get_recurrent_state" not in vars(cache)


class Decoder(torch.nn.Module):
    """Exercise hook order without a model download."""
    generation_config = SimpleNamespace(num_beams=None, num_return_sequences=None, use_cache=None)

    def forward(self, **kwargs):
        cache = kwargs[self.cache_key]
        for i in LAYERS:
            state = cache.get_recurrent_state(i)
            if state is not cache.s:
                self.edits.append(i)

    def generate(self, *, logits_processor, mode, cache_key, stop=False, interrupt=False):
        cache = self.cache
        self.cache_key = cache_key
        self.edits = []
        for _ in range(2):  # Chunked prefill, including a previously populated cache.
            self(**{cache_key: cache})
        assert not self.edits
        scores = torch.arange(8, dtype=torch.float32)[None]
        assert logits_processor(None, scores) is scores
        if not stop:
            self(**{cache_key: cache})
            if interrupt:
                raise InterruptedError()
            logits_processor(None, scores)
            self(**{cache_key: cache})
        return mode, self.edits


@pytest.mark.parametrize("cache_key", ["cache", "past_key_values"])
def test_all_modes_and_turn_boundaries(adapter, cache_key):
    pytest.importorskip("transformers")
    model = Decoder()
    model.cache = LiveCache()
    processors = []
    for mode in ("off", "low", "high", "xhigh", None):
        options = dict(mode=mode, cache_key=cache_key, logits_processor=processors)
        assert adapter.generate(model, stop=True, **options) == (mode, [])
        assert adapter.generate(model, **options) == (mode, list(LAYERS))
        assert not processors and not model._forward_pre_hooks
        assert "get_recurrent_state" not in vars(model.cache)
    with pytest.raises(InterruptedError):
        adapter.generate(model, interrupt=True, **options)
    assert not model._forward_pre_hooks and not hasattr(model, "_lptune_generating")
    assert "get_recurrent_state" not in vars(model.cache)
    with pytest.raises(ValueError, match="single-sequence"):
        adapter.generate(model, num_beams=2, **options)
