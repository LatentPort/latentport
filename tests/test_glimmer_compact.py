"""Global KV compaction, exact local windows and native serialization."""
import struct

import pytest

torch = pytest.importorskip("torch")

from latentport import ModelIdentity, State, load_model
from latentport._compact import weights
from latentport._models import GLIMMER, GLIMMER_ABI, GLIMMER_GGUF_ABI, MODEL_REVISIONS, model_geometry
from latentport.errors import CompatibilityError, StateError


@pytest.mark.parametrize("limit", [None, 400000, 1048576])
def test_native_limits(tmp_path, monkeypatch, limit):
    pytest.importorskip("transformers.models.muse_glimmer")
    for name in ("chat_template.jinja", "model.safetensors"):
        (tmp_path / name).write_bytes(b"test")
    monkeypatch.setattr("latentport.hub.model_snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("latentport._dependencies.require_backend", lambda *args, **kwargs: None)
    with load_model(GLIMMER, model_path=tmp_path, max_logical_positions=limit, max_kv_positions=8192) as model:
        opts = model.backend.options
        assert opts.logical_limit == (limit or 1048576)
        assert opts.position_policy == "default"
        opts.check(opts.logical_limit - 1, 8191, 1)
        with pytest.raises(StateError, match="Physical"):
            opts.check(8192, 8192, 1)
        with pytest.raises(StateError, match="Logical"):
            opts.check(opts.logical_limit, 8191, 1)
    with pytest.raises(CompatibilityError):
        load_model(GLIMMER, position_policy="yarn4")


def test_native_context_and_gguf_loader(tmp_path, monkeypatch):
    (tmp_path / "chat_template.jinja").write_text("test", encoding="utf-8")
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("latentport.hub.model_snapshot", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("latentport._dependencies.require_backend", lambda *args, **kwargs: None)
    with load_model(GLIMMER, backend="gguf", model_path=path) as model:
        assert model.identity.state_abi == GLIMMER_GGUF_ABI
        assert model.backend.context.logical_limit == 1_048_576
        assert model.backend.options.context_size == 66_560
    with pytest.raises(CompatibilityError):
        load_model(GLIMMER, max_logical_positions=1_048_577)


def identity(backend):
    rev = MODEL_REVISIONS[GLIMMER]
    native = backend == "gguf"
    return ModelIdentity(GLIMMER, rev, backend, backend + ":" + rev, rev, "template",
                         GLIMMER_GGUF_ABI if native else GLIMMER_ABI)


@pytest.mark.parametrize("backend", ["bf16", "nf4"])
def test_only_global_layers_shrink(monkeypatch, backend):
    n = 2081
    geo = model_geometry(GLIMMER)
    values = {"H": torch.zeros(1, 1, geo["hidden"], dtype=torch.bfloat16)}
    for i, kind in enumerate(geo["types"]):
        local = kind == "sliding_attention"
        for name in (("SK", "SV") if local else ("K", "V")):
            values[f"{name}.{i}"] = torch.zeros(1, 2, 2047 if local else n, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(weights, "score", lambda *_: list(range(n)))
    state = State(identity(backend), n, "context_ready", "test", _components=values)
    assert state.compact() is state
    child = state.compact(force=True)
    assert child.physical_kv_length == 1024 and child.clock == state.clock
    tensors = child._read_tensors()
    assert tensors["SV.0"] is values["SV.0"] and tensors["SK.50"] is values["SK.50"]
    assert tensors["K.51"].shape[2] == 1024 and values["K.51"].shape[2] == n
    assert tensors["P"].tolist() == [*range(512), *range(n-512, n)]


@pytest.mark.parametrize("transposed", [False, True])
def test_native_sliding_section_unchanged(monkeypatch, transposed):
    import numpy as np
    from latentport._native.glimmer_state import GlimmerArchive, SEQUENCE_HEADER

    n = 1031

    def cache(layers):
        pos = np.arange(n, dtype="<i4")
        cells = np.stack((pos, np.ones_like(pos), np.zeros_like(pos)), axis=1)
        prefix = struct.pack("<II", 1, n) + cells.tobytes() + struct.pack("<IIII", transposed, layers, 0, 0)
        rows = np.broadcast_to(pos[:, None], (n, 256)).astype("<f2")
        keys = struct.pack("<iQ", 1, 512) + rows.tobytes()
        values = struct.pack("<iII", 1, 2, 256) + rows.T.tobytes() if transposed else keys
        return prefix + keys * layers + values * layers

    sliding = cache(39)
    data = bytearray(SEQUENCE_HEADER + cache(13) + sliding)
    components = {"sequence": torch.frombuffer(data, dtype=torch.uint8), "logits": torch.zeros(1, 4)}
    state = State(identity("gguf"), n, "context_ready", "test", _components=components)
    monkeypatch.setattr(weights, "score", lambda *_: list(range(n)))
    child = state.compact(force=True, allow_unqualified=True)
    assert child.clock == n and child.physical_kv_length == 1024
    archived = GlimmerArchive(child._read_tensors()["sequence"].numpy())
    assert archived.data[archived.sliding_offset:].tobytes() == sliding
    assert np.array_equal(archived.attention.values[-1].values()[:, 0], archived.positions)
    with pytest.raises(StateError):
        GlimmerArchive(archived.data[:-1])


@torch.inference_mode()
def test_decoder_matches_transformers_across_window():
    pytest.importorskip("transformers.models.muse_glimmer")
    from transformers import DynamicCache, MuseGlimmerTextConfig
    from latentport._reference.glimmer_decoder import Decoder, muse
    from latentport._reference.glimmer import GlimmerBackend
    cfg = MuseGlimmerTextConfig(
        num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0], hidden_size=32, intermediate_size=64, head_dim=16,
        num_attention_heads=2, num_key_value_heads=1, sliding_window=8, vocab_size=64, pad_token_id=0,
    )
    cfg._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        text = muse.MuseGlimmerTextModel(cfg).eval().to(torch.bfloat16)
    d = Decoder.__new__(Decoder)
    d.cfg, d.text, d.device, d.host = cfg, text, torch.device("cpu"), {}
    tokens = list(range(2, 21))
    expected = text(torch.tensor([tokens]), use_cache=True)
    cache = DynamicCache(config=cfg)
    d.step(tokens[:12], cache, 0)
    hidden = d.step(tokens[12:], cache, 12)
    torch.testing.assert_close(hidden, expected.last_hidden_state[:, -1:], atol=0.04, rtol=0.04)
    backend = GlimmerBackend.__new__(GlimmerBackend)
    values = backend._extract(d, cache, hidden)
    for key in ("K.1", "V.1"):
        values[key] = values[key][:, :, -4:]
    restored = backend._cache(d, values, len(tokens))
    d.step([21], restored, len(tokens))
    assert restored.layers[0].keys.shape[2] == 7
    assert restored.layers[1].keys.shape[2] == 5
