"""Qwen4 compaction preserves native index group alignment across a fork."""
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from latentport import ModelIdentity, State
from latentport._compact import weights
from latentport._models import MODEL_REVISIONS, QWEN4, QWEN4_ABI
from latentport.context import ContextOptions
from latentport.errors import CompatibilityError, StateError
from latentport.single import load_model


def test_qwen4_gguf_requires_native_positions():
    with pytest.raises(CompatibilityError, match="native text positions"):
        load_model(QWEN4, backend="gguf", position_policy="yarn4")


def test_qwen4_gguf_default_loader(monkeypatch, tmp_path):
    from latentport._native.sequence import QWEN4_STATE_ABI

    tokenizer = tmp_path / "tokenizer-compat"
    tokenizer.mkdir()
    (tokenizer / "chat_template.jinja").write_text("test", encoding="utf-8")
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("latentport.hub._snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("latentport._dependencies.require_backend", lambda *args, **kwargs: None)

    model = load_model(QWEN4, backend="gguf", model_path=path)
    assert model.identity.state_abi == QWEN4_STATE_ABI
    assert model.backend.metadata == tokenizer
    assert model.backend.context.logical_limit == 1_048_576
    assert model.backend.options.context_size == 8192
    assert model._embedding_cache is not None


def test_qwen4_standard_loader_uses_native_kv_capacity(monkeypatch, tmp_path):
    class Backend:
        name = "bf16"
        state_abi = QWEN4_ABI

        def __init__(self, paths, specs, *, options, **kwargs):
            self.options = options
            self.name = kwargs["precision"]

    tokenizer = tmp_path / "tokenizer-compat"
    tokenizer.mkdir()
    (tokenizer / "chat_template.jinja").write_text("test", encoding="utf-8")
    monkeypatch.setattr("latentport.hub._snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("latentport.single._weight_fingerprint", lambda _: "fixture")
    monkeypatch.setattr("latentport._dependencies.require_backend", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "latentport._reference.qwen4", SimpleNamespace(Qwen4Backend=Backend))

    model = load_model(QWEN4, model_path=tmp_path)
    assert model._embedding_cache is not None
    options = model.backend.options
    assert options.logical_limit == options.physical_limit == 1_048_576
    options.check(262_144, 262_144, 4)
    options.check(1_048_575, 1_048_575, 1)
    with pytest.raises(StateError, match="Logical position limit"):
        options.check(1_048_576, 131_072, 1)

    legacy = load_model(QWEN4, model_path=tmp_path, max_kv_positions=262_144)
    assert model.identity == legacy.identity
    assert model.identity.weights == "bf16-sha256:fixture"
    with pytest.raises(StateError, match="Physical attention limit"):
        legacy.backend.options.check(262_144, 262_144, 4)
    with pytest.raises(ValueError, match="32..1048576"):
        load_model(QWEN4, max_kv_positions=1_048_577)
    with pytest.raises(ValueError, match="32..262144"):
        ContextOptions(physical_limit=262_145)

    extended = load_model(QWEN4, model_path=tmp_path, max_logical_positions=8_002_048)
    extended_options = extended.backend.options
    assert extended_options.position_policy == "yarn"
    assert extended_options.physical_limit == 1_048_576
    assert extended_options.logical_limit == 8_002_048
    assert extended_options.yarn_factor == 8_002_048 / 1_048_576
    extended_options.check(1_048_576, 224_000, 1)
    with pytest.raises(StateError, match="Logical position limit"):
        extended_options.check(8_002_048, 224_000, 1)
    assert extended.identity.weights.startswith("bf16-sha256:fixture:execution:")
    assert extended.identity != model.identity

    nf4 = load_model(QWEN4, backend="nf4", model_path=tmp_path)
    assert nf4.identity.backend == "nf4"
    assert nf4.identity != model.identity
    assert nf4._embedding_cache is not None


def test_qwen4_keeps_whole_indexer_blocks_and_partial_tail(monkeypatch, tmp_path):
    n = 8193
    bf = torch.bfloat16
    geo = dict(types=["linear_attention", "full_attention"], hidden=2, kv_heads=1, head_dim=2,
               conv_channels=2, conv_width=4, recurrent_heads=1, recurrent_k=2, recurrent_v=2,
               index_width=2, index_group=4, index_tail_width=4,
               ple_channels=2, ple_width=9, ngram_width=2)
    monkeypatch.setattr("latentport._compact.model_geometry", lambda _: geo)
    monkeypatch.setattr("latentport._compact.compatibility.require_weights", lambda *a, **kw: None)
    monkeypatch.setattr(weights, "score", lambda *_: list(range(n)))
    values = {"H": torch.zeros(1, 1, 2, dtype=bf), "C.0": torch.zeros(1, 2, 4, dtype=bf),
              "R.0": torch.zeros(1, 1, 2, 2), "K.1": torch.zeros(1, 1, n, 2, dtype=bf),
              "V.1": torch.zeros(1, 1, n, 2, dtype=bf), "I.1": torch.rand(1, (n+3)//4, 2).to(bf),
              "T.1": torch.ones(1, 4, 4, dtype=bf), "PLE": torch.zeros(1, 2, 9, dtype=bf),
              "NGRAM": torch.zeros(1, 2, dtype=torch.long)}
    rev = MODEL_REVISIONS[QWEN4]
    state = State(ModelIdentity(QWEN4, rev, "bf16", rev, rev, "template", QWEN4_ABI), n,
                  "context_ready", "test", _components=values)
    child = State.load(state.compact(force=True).save(tmp_path / "partial"))
    assert child.clock == n and child.physical_kv_length == 1025
    tensors = child._read_tensors()
    assert torch.equal(tensors["I.1"], values["I.1"][:, tensors["P"][::4] // 4])
    assert torch.equal(tensors["T.1"], values["T.1"])
    assert tensors["P"][-1] == n - 1
