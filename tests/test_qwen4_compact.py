"""Qwen4 compaction preserves native index group alignment across a fork."""
import sys
import struct
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from latentport import ModelIdentity, State
from latentport._compact import weights
from latentport._models import MODEL_REVISIONS, QWEN4, QWEN4_ABI, QWEN4_GGUF_ABI
from latentport.context import ContextOptions
from latentport.errors import CompatibilityError, StateError
from latentport.single import load_model


def test_qwen4_gguf_rejects_unqualified_extended_positions():
    with pytest.raises(CompatibilityError, match="native text positions"):
        load_model(QWEN4, backend="gguf", position_policy="yarn4")


def test_qwen4_gguf_default_loader(monkeypatch, tmp_path):
    tokenizer = tmp_path / "tokenizer-compat"
    tokenizer.mkdir()
    (tokenizer / "chat_template.jinja").write_text("test", encoding="utf-8")
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("latentport.hub._snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("latentport._dependencies.require_backend", lambda *args, **kwargs: None)

    model = load_model(QWEN4, backend="gguf", model_path=path)
    assert model.identity.state_abi == QWEN4_GGUF_ABI
    assert model.backend.metadata == tokenizer
    assert model.backend.context.logical_limit == 1_048_576
    assert model.backend.options.context_size == 66_560
    assert model._embedding_cache is not None


@pytest.mark.parametrize("transposed", [False, True])
def test_qwen4_gguf_sequence_compacts_mirrored_rows(monkeypatch, transposed):
    import numpy as np
    from latentport._native.qwen4_state import KV_LAYERS, SEQUENCE_HEADER, SequenceArchive

    count = 1033
    positions = np.arange(count, dtype="<i4")
    cells = np.zeros((count, 6), dtype="<i4")
    cells[:, 0], cells[:, 1] = positions, 1
    recurrent = b"recurrent-and-ple"

    def cache(width, values):
        payload = [struct.pack("<II", 1, count), cells.tobytes(),
                   struct.pack("<IIII", int(transposed), len(KV_LAYERS), 0, 0)]
        keys = np.broadcast_to(positions[:, None], (count, width)).astype("<f2")
        payload.extend([struct.pack("<iQ", 1, 2 * width), keys.tobytes()] * len(KV_LAYERS))
        if values:
            header = struct.pack("<iII", 1, 2, width) if transposed else struct.pack("<iQ", 1, 2 * width)
            payload.extend([header, (keys.T if transposed else keys).tobytes()] * len(KV_LAYERS))
        return b"".join(payload)

    raw = bytearray(SEQUENCE_HEADER + cache(512, True) + recurrent + cache(256, False))
    from latentport.state import INPUT_EMBEDDINGS
    embeddings = torch.ones(count, 2)
    components = {"sequence": torch.frombuffer(raw, dtype=torch.uint8), "logits": torch.zeros(1, 4),
                  INPUT_EMBEDDINGS: embeddings}
    rev = MODEL_REVISIONS[QWEN4]
    state = State(ModelIdentity(QWEN4, rev, "gguf", rev, rev, "template", QWEN4_GGUF_ABI),
                  count, "context_ready", "test", _components=components)
    monkeypatch.setattr("latentport._compact.compatibility.require_weights", lambda *a, **kw: None)
    monkeypatch.setattr(weights, "score", lambda *_: list(range(count)))
    child = state.compact(force=True)
    assert child.clock == count and child.physical_kv_length == 1025
    tensors = child._read_tensors()
    compacted = SequenceArchive(tensors["sequence"].numpy())
    assert child._input_embeddings() is embeddings
    assert compacted.recurrent.tobytes() == recurrent
    assert np.array_equal(compacted.positions, tensors["P"].numpy())
    assert np.array_equal(compacted.attention.values[0].values()[:, 0], compacted.positions)
    assert compacted.positions[-1] == count - 1


def test_qwen4_standard_loader_uses_native_kv_capacity(monkeypatch, tmp_path):
    class Backend:
        name = "bf16"
        state_abi = QWEN4_ABI

        def __init__(self, paths, specs, *, options, precision, **kwargs):
            self.options = options
            self.name = precision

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

    nf4 = load_model(QWEN4, model_path=tmp_path, backend="nf4", max_logical_positions=8_002_048)
    assert nf4.backend.options == extended_options
    assert nf4.identity.state_abi == QWEN4_ABI
    assert nf4._embedding_cache is not None
    assert nf4.identity.weights.startswith("nf4-sha256:fixture:execution:")


@pytest.mark.parametrize("backend", ["bf16", "nf4"])
def test_qwen4_keeps_whole_indexer_blocks_and_partial_tail(monkeypatch, tmp_path, backend):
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
    state = State(ModelIdentity(QWEN4, rev, backend, rev, rev, "template", QWEN4_ABI), n,
                  "context_ready", "test", _components=values)
    child = State.load(state.compact(force=True).save(tmp_path / "partial"))
    assert child.clock == n and child.physical_kv_length == 1025
    tensors = child._read_tensors()
    assert torch.equal(tensors["I.1"], values["I.1"][:, tensors["P"][::4] // 4])
    assert torch.equal(tensors["T.1"], values["T.1"])
    assert tensors["P"][-1] == n - 1
