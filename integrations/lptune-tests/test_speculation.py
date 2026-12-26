"""Speculation is opt-in. The only edited state is the first real decode source."""
import json
from types import SimpleNamespace as NS

import pytest

from latentport.lptune import serve


@pytest.mark.parametrize("system", ["Windows", "Linux"])
@pytest.mark.parametrize("mode", [None, "mtp", "dflash2"])
def test_matching_server(monkeypatch, tmp_path, system, mode):
    draft = tmp_path / "draft.gguf"
    draft.touch()
    args = NS(spec=mode, draft_model=draft if mode == "dflash2" else None,
              check=True, dry_run=False, yes=False)
    monkeypatch.setattr(serve, "cuda_assets", lambda system: [])
    assets = serve.assets

    class Selected(Exception):
        pass

    def verify(runtime, previous, *args, **kwargs):
        if mode:
            assert runtime == assets.SPEC_SERVERS[system]
            assert previous is None
        else:
            assert runtime == assets.SERVERS[system]
            assert previous == assets.BUNDLED_SERVERS[system]
        raise Selected

    monkeypatch.setattr(assets, "prepare_runtime", verify)
    with pytest.raises(Selected):
        serve.cpp(args, {}, system, {})


def test_staged_worker(tmp_path):
    entry, adapter = serve.stage_spec_plugin(tmp_path)
    worker = tmp_path.joinpath(*entry.split(".")[:-1])
    assert (worker / "qwen4.py").is_file()
    assert (worker / "worker.py").is_file()
    assert (adapter.parent / "bundle.py").is_file()
    assert adapter.name == "adapter"


def test_qwen4_mixed_inputs():
    torch = pytest.importorskip("torch")
    qwen4 = pytest.importorskip("lptune_vllm.qwen4")

    class Attention(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states.add_(1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gdn, self.qsa = Attention(), Attention()
            self.language_model = NS(model=NS(layers=[
                NS(linear_attn=self.gdn, layer_type="linear_attention"),
                NS(self_attn=self.qsa, layer_type="full_attention"),
            ]))

        def forward(self, x):
            return self.qsa(hidden_states=self.gdn(hidden_states=x))

    model = Model()
    for invalid in [(), (1, 1), (-1,), (2,)]:
        with pytest.raises(ValueError, match="target layers"):
            qwen4.attach_inputs(model, invalid)
    qwen4.attach_inputs(model, (1, 0))
    for value in (0, 5):
        out, inputs = model(torch.tensor(value))
        assert out.item() == value + 2
        assert [x.item() for x in inputs] == [value + 1, value]


def test_llama_native_options(tmp_path):
    draft = tmp_path / "draft.gguf"
    draft.touch()
    assert serve.draft_options(NS(), "llama.cpp") == []
    assert serve.draft_options(NS(spec="mtp"), "llama.cpp") == [
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]
    assert serve.draft_options(NS(spec="dflash2", draft_model=draft), "llama.cpp") == [
        "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "--spec-draft-model", str(draft)]
    with pytest.raises(ValueError, match="requires --draft-model"):
        serve.draft_options(NS(spec="dflash2"), "llama.cpp")
    with pytest.raises(ValueError, match="positive"):
        serve.draft_options(NS(spec="mtp", draft_tokens=0), "llama.cpp")


def test_docker_draft_path(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    args = NS(spec="dflash2", draft_model=tmp_path, draft_tokens=4)
    for docker, path in [(False, str(tmp_path)), (True, "/opt/draft")]:
        if docker and ":" in str(tmp_path):
            with pytest.raises(ValueError, match="local vLLM"):
                serve.draft_options(args, "vllm", docker)
            continue
        flag, raw = serve.draft_options(args, "vllm", docker)
        assert flag == "--speculative-config"
        assert json.loads(raw) == dict(method="dflash", model=path, num_speculative_tokens=4)


@pytest.mark.parametrize("method", ["dflash2", "dflash", "mtp"])
@pytest.mark.parametrize("cache", [True, False])
def test_vllm_plugin_options(method, cache, monkeypatch, tmp_path):
    cli = pytest.importorskip("lptune_vllm.cli")
    monkeypatch.setattr(cli, "resolve", lambda _: tmp_path)
    spec = dict(method=method, num_speculative_tokens=3)
    if method != "mtp":
        spec["model"] = "local/draft"
    argv = ["serve", cli.BASE, "--lptune", cli.ADAPTER, "--speculative-config", json.dumps(spec)]
    if not cache:
        argv.append("--no-enable-prefix-caching")
    result = cli.build_args(argv, next(iter(cli.VERSIONS)))
    assert result.count("--no-async-scheduling") == 1
    assert ("--scheduler-cls" in result) == cache
    assert "--enforce-eager" in result
    if method == "dflash2":
        spec["method"] = "dflash"
    assert json.loads(result[result.index("--speculative-config")+1]) == spec


@pytest.mark.parametrize("changes", [
    {"method": "ngram"}, {"method": "dflash2"}, {"enable_adaptive_verification": True},
    {"num_speculative_tokens": 0}, {"num_speculative_tokens": True},
    {"rejection_sample_method": "synthetic"}, {"draft_tensor_parallel_size": 2},
])
def test_invalid_speculation(changes):
    cli = pytest.importorskip("lptune_vllm.cli")
    with pytest.raises(ValueError):
        cli.speculative_args(json.dumps(dict(method="mtp", num_speculative_tokens=1) | changes))


class Scalar(int):
    def item(self):
        return int(self)


def boundary(n=7, prompt=32):
    batch = NS(num_reqs=1, req_ids=["turn"], idx_mapping_np=[0], num_scheduled_tokens=[n+1],
               num_draft_tokens=n, num_draft_tokens_per_req=[n])
    states = NS(prompt_len=NS(np=[prompt]), prefill_len=NS(np=[prompt]),
                num_computed_tokens_np=[prompt], num_computed_tokens=NS(gpu=[Scalar(prompt)]))
    return batch, states


@pytest.mark.parametrize("count", [0, 1, 3, 7])
def test_single_edit_with_rejections(count):
    op = pytest.importorskip("lptune_vllm.operator")
    batch, state = boundary(count)
    edited = set()
    assert op.first_decode(batch, state, edited, 7)
    edited.add("turn")
    # All proposals rejected, or an internal retry at the same position.
    for done in (32, 33, 34, 34):
        state.num_computed_tokens_np[0] = done
        assert not op.first_decode(batch, state, edited, 7)
    edited.clear()
    with pytest.raises(RuntimeError, match="resume"):
        op.first_decode(batch, state, edited, 7)


def test_no_edit_on_padded_prefill_or_invalid_verification():
    op = pytest.importorskip("lptune_vllm.operator")
    batch, state = boundary()
    state.num_computed_tokens_np[0] -= 1
    assert not op.first_decode(batch, state, set(), 7)
    state.num_computed_tokens_np[0] += 1
    with pytest.raises(RuntimeError, match="verification"):
        op.first_decode(batch, state, set())
    batch.num_scheduled_tokens[0] -= 1
    with pytest.raises(RuntimeError, match="verification"):
        op.first_decode(batch, state, set(), 7)
    batch.num_scheduled_tokens[0] += 1
    state.num_computed_tokens.gpu[0] = Scalar(31)
    with pytest.raises(RuntimeError, match="differs"):
        op.first_decode(batch, state, set(), 7)


def test_edit_uses_live_source_across_block_boundary():
    op = pytest.importorskip("lptune_vllm.operator")
    batch, state = boundary()
    model = NS(_mamba_state_idx_gpu=[Scalar(1)], num_accepted_tokens_gpu=[Scalar(1)])
    cache = NS(enable_prefix_caching=True, mamba_block_size=16)
    assert op.live_column(batch, state, model, cache, 7) == 1
    model._mamba_state_idx_gpu[0] = Scalar(2)  # previous padded prefill
    assert op.live_column(batch, state, model, cache, 7) == 2
    with pytest.raises(RuntimeError, match="final state"):
        op.live_column(batch, state, model, cache, 0)
    cache.enable_prefix_caching = False
    assert op.live_column(batch, state, model, cache, 7) == 0
    model.num_accepted_tokens_gpu[0] = Scalar(2)
    with pytest.raises(RuntimeError, match="offset"):
        op.live_column(batch, state, model, cache, 7)
