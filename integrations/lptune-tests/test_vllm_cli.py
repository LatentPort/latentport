"""Run against the separately installed/staged worker wheel."""
import json
import os
import sys
from importlib import metadata
import pytest

cli=pytest.importorskip("lptune_vllm.cli")
REFERENCE=next(iter(cli.VERSIONS))


def test_without_flag():
    argv=["serve","other/model","--foo=bar"]
    assert cli.build_args(argv,"unsupported") is argv


@pytest.mark.parametrize("extra",[["--worker-cls","anything"],["--scheduler-cls","other"],
                                  ["-tp","2"],["--max-num-seqs","3"],["--additional-config",'{"lptune":{}}'],
                                  ["--lptune=duplicate"],["--revision","main","--revision","other"],["--model-impl","transformers"]])
def test_conflicts(extra):
    with pytest.raises(ValueError):
        cli.build_args(["serve",cli.BASE,"--lptune","local",*extra],REFERENCE)


def test_merge_and_pin():
    if "LPTUNE_BUNDLE" not in os.environ:
        pytest.skip("set LPTUNE_BUNDLE")
    a=cli.build_args(["serve",cli.BASE,"--port","8190","--additional-config",'{"diagnostics":true}',
                      "--lptune="+os.environ["LPTUNE_BUNDLE"]],REFERENCE)
    assert a[:4]==["serve",cli.BASE,"--port","8190"]
    assert a[a.index("--revision")+1]==cli.REVISION
    assert a[a.index("--worker-cls")+1]==cli.WORKER
    assert "--enable-prefix-caching" in a and "--no-async-scheduling" in a
    assert a[a.index("--scheduler-cls")+1].endswith(".scheduler.LPTuneScheduler")
    assert "--trust-remote-code" not in a
    cfg=json.loads(a[a.index("--additional-config")+1])
    assert cfg["diagnostics"] and cfg["lptune"]["sha256"]==cli.DIGEST


def test_wrong_runtime():
    with pytest.raises(ValueError):
        cli.build_args(["serve",cli.BASE,"--lptune",cli.ADAPTER],"0.0")


def test_pinned_nvfp4_gpu_residency(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "resolve", lambda _: tmp_path)
    request = ["serve", cli.NVFP4, "--lptune", cli.ADAPTER]
    argv = cli.build_args(request, REFERENCE)
    for flag in ("--revision", "--tokenizer-revision"):
        assert argv[argv.index(flag)+1] == cli.REVISIONS[cli.NVFP4]
    assert json.loads(argv[argv.index("--engram-config")+1]) == {"cpu_offload":False,"disk_offload":False}
    custom=cli.build_args(request+["--revision","my-branch"], REFERENCE)
    assert custom[custom.index("--revision")+1]=="my-branch"


@pytest.mark.parametrize("model", ["someone/custom-quant","/my/model"])
def test_weight_format_owned_by_engine(monkeypatch,tmp_path,model):
    monkeypatch.setattr(cli,"resolve",lambda _: tmp_path)
    args=cli.build_args(["serve",model,"--lptune","--quantization","awq","--load-format","auto"], REFERENCE)
    assert args[1]==model and args[args.index("--quantization")+1]=="awq"
    assert "--trust-remote-code" not in args and "--revision" not in args


def test_plugin_registration():
    entries = metadata.distribution("lptune-vllm").entry_points
    assert any(e.group == "vllm.general_plugins" and e.name == "lptune"
               and e.value == "lptune_vllm.cli:register" for e in entries)
    assert not any(e.group == "console_scripts" and e.name == "vllm" for e in entries)


@pytest.mark.parametrize("argv", [
    ["vllm", "serve", "any-model", "--port", "8500"],
    ["vllm", "bench", "--lptune", "ignored"],
    ["background-worker", "serve", cli.BASE, "--lptune", cli.ADAPTER],
])
def test_plugin_ignores_ordinary_invocations(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", argv.copy())
    monkeypatch.setattr(cli, "resolve", lambda *_: pytest.fail("unexpected resolution"))
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    cli.register()
    assert sys.argv == argv
    assert os.environ["VLLM_USE_RUST_FRONTEND"] == "1"


def test_plugin_consumes_flag_once(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["/usr/bin/vllm", "serve", cli.BASE, "--lptune=" + cli.ADAPTER])
    monkeypatch.setattr(cli.md, "version", lambda _: REFERENCE)
    monkeypatch.setattr(cli, "resolve", lambda _: tmp_path)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    cli.register()
    first = sys.argv.copy()
    cli.register()
    assert sys.argv == first and first.count("--worker-cls") == 1
    assert first[first.index("--worker-cls")+1] == cli.WORKER
    assert not any(a.startswith("--lptune") for a in first)
    assert os.environ["VLLM_USE_RUST_FRONTEND"] == "0"


def test_plugin_fails_on_unsupported_version_before_loading_bundle(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", cli.BASE, "--lptune", cli.ADAPTER])
    monkeypatch.setattr(cli.md, "version", lambda _: "unsupported")
    monkeypatch.setattr(cli, "resolve", lambda *_: pytest.fail("unexpected resolution"))
    with pytest.raises(SystemExit, match="unsupported"):
        cli.register()


@pytest.mark.parametrize("flags, strength", [
    ([], 1.0), (["--lptune-strength=0"], 0.0), (["--lptune-strength","0.5"], 0.5),
    (["--lptune-strength=1.25"], 1.25)])
def test_strength(monkeypatch, tmp_path, flags, strength):
    monkeypatch.setattr(cli, "resolve", lambda _: tmp_path)
    args = cli.build_args(["serve",cli.BASE,"--lptune",cli.ADAPTER,*flags], REFERENCE)
    assert json.loads(args[args.index("--additional-config")+1])["lptune"]["strength"] == strength
    assert all(not arg.startswith("--lptune") for arg in args)


@pytest.mark.parametrize("extra", [["--lptune-strength=nan"], ["--lptune-strength=-1"],
    ["--lptune-strength=inf"], ["--lptune-strength=1e99"], ["--lptune-strength=1","--lptune-strength=0"]])
def test_invalid_strength(extra):
    with pytest.raises(ValueError):
        cli.build_args(["serve",cli.BASE,"--lptune",cli.ADAPTER,*extra],REFERENCE)
    with pytest.raises(ValueError):
        cli.build_args(["serve",cli.BASE,*extra],REFERENCE)


@pytest.mark.parametrize("flag", ["--enable-prefix-caching", "--no-enable-prefix-caching"])
def test_explicit_cache_choice(monkeypatch, tmp_path, flag):
    monkeypatch.setattr(cli, "resolve", lambda _: tmp_path)
    argv = cli.build_args(["serve", "org/variant", "--lptune", flag], REFERENCE)
    assert argv.count(flag) == 1
    assert ("--scheduler-cls" in argv) == (flag == "--enable-prefix-caching")
    assert ("--enable-prefix-caching" in argv) == (flag == "--enable-prefix-caching")
