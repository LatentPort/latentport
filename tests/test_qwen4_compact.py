"""Qwen4 compaction preserves native index group alignment across a fork."""
import pytest

torch = pytest.importorskip("torch")

from latentport import ModelIdentity, State
from latentport._compact import weights
from latentport._models import MODEL_REVISIONS, QWEN4, QWEN4_ABI
from latentport.errors import CompatibilityError
from latentport.single import load_model


def test_qwen4_rejects_non_native_positions_and_quantized_backends():
    with pytest.raises(CompatibilityError, match="native position policy"):
        load_model(QWEN4, position_policy="yarn4")
    with pytest.raises(CompatibilityError, match="native position policy"):
        load_model(QWEN4, max_logical_positions=1048577)
    with pytest.raises(CompatibilityError, match="BF16"):
        load_model(QWEN4, backend="nf4")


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
