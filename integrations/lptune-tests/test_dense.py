"""Cross-model contracts for clean prompt reuse and release artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pytest
from latentport.lptune import bundle as b, serve, _assets as a, basalt


def test_dense_manifest():
    spec = b.spec(True)
    assert spec["bytes"] == 288 + 48 * 48 * 128 * 129 * 4
    assert len(spec["layers"]) == 48
    server = (Path(__file__).parents[1]/"llama.cpp/lptune.cpp").read_text()
    assert b.DENSE in server and b.DENSE_DIGEST in server
    assert hashlib.sha256(b.manifest(True)).hexdigest() in server
    assert f'{len(b.manifest(True))}, {spec["bytes"]}, 5120, 64, 48' in server
    assert b.DENSE_DIGEST in basalt.PATCH.read_text(encoding="utf8")
    assert "qwen4exp;qwen35" in Path(basalt.__file__).read_text()


def test_dense_files_and_identity():
    if not os.environ.get("LPTUNE_DENSE_BUNDLE"):
        pytest.skip("Set LPTUNE_DENSE_BUNDLE to test the release")
    path=Path(os.environ["LPTUNE_DENSE_BUNDLE"])
    assert b.resolve_dense(path, offline=True)==path.resolve()
    assert b.inspect_bundle(path,dense=True)==b.spec(True)
    with pytest.raises(ValueError):
        b.inspect_bundle(path)
    if os.environ.get("LPTUNE_BUNDLE"):
        with pytest.raises(ValueError):
            b.inspect_bundle(os.environ["LPTUNE_BUNDLE"], dense=True)


def test_dense_model_selection(monkeypatch,tmp_path):
    monkeypatch.setattr(a,"model_roots",lambda: [(tmp_path,1)])
    monkeypatch.setenv("LATENTPORT_HOME",str(tmp_path))
    assert a.discover(dense=True).name==a.DENSE_SHARDS[0].name
    assert a.discover().name==a.SHARDS[0].name
    assert a.model_plan(a.discover(dense=True))[1]==list(a.DENSE_SHARDS)
    assert basalt.select_pack(None,True)[0].name==basalt.DENSE_PACK.name
    for x in (b.DENSE_BASE, b.DENSE_NV, basalt.DENSE_PACK.name,a.DENSE_SHARDS[0].name):
        assert b.dense_model(x)
    assert not b.dense_model(b.BASE)


@pytest.mark.parametrize("model", [b.DENSE_BASE, b.DENSE_NV, "org/Qwen3.8-27B-GPTQ"])
def test_dense_prefix_default(monkeypatch,tmp_path,model):
    cli=pytest.importorskip("lptune_vllm.cli")
    monkeypatch.setattr(cli,"resolve_dense",lambda _:tmp_path)
    options=serve.vllm_args(8000,1.,False,model)
    assert options[options.index("--served-model-name")+1]=="qwen38"
    for argv in (options, ["serve",model,"--lptune"]):
        args=cli.build_args(argv,next(iter(cli.VERSIONS)))
        assert "--enable-prefix-caching" in args and "--scheduler-cls" in args
        assert "--engram-config" not in args
        assert args[args.index("--reasoning-parser")+1]=="qwen3"
        assert json.loads(args[args.index("--additional-config")+1])["lptune"]["sha256"]==b.DENSE_DIGEST
