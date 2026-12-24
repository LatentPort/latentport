"""Basalt launch planning without a network, compiler or GPU."""
import argparse
import subprocess

import pytest

from latentport.lptune import basalt as b, serve as s


def args(*argv):
    parser = argparse.ArgumentParser()
    s.add_arguments(parser)
    return parser.parse_args(argv)


def test_pack_discovery(tmp_path, monkeypatch):
    monkeypatch.setenv("LATENTPORT_HOME", str(tmp_path))
    monkeypatch.setattr(b.assets, "model_roots", lambda: [(tmp_path, 2)])
    (tmp_path / "Other.basalt").touch()
    (tmp_path / "Qwen4-35B.gguf").touch()
    dest, missing = b.select_pack(None)
    assert missing and dest.name == b.PACK.name and dest.is_relative_to(tmp_path)
    dest.parent.mkdir(parents=True)
    dest.touch()  # an incomplete automatic download
    assert b.select_pack(None) == (dest, True)
    pack = tmp_path / "Qwen4_35B-A3B-local.basalt"
    pack.touch()
    assert b.select_pack(None) == (pack, False)
    assert b.select_pack(tmp_path / "Other.basalt")[0].name == "Other.basalt"
    with pytest.raises(ValueError):
        b.select_pack(tmp_path / "Qwen4-35B.gguf")


def test_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(s.platform, "machine", lambda: "x86_64")
    devices = [dict(cc=8.9, free=48000), dict(cc=12.0, free=21000),
               dict(cc=12.0, free=26000, name="GPU", uuid="GPU-1", total=32000)]
    assert s.choose(devices, "Linux", "basalt") == (devices[2], "basalt")
    with pytest.raises(RuntimeError, match="SM120"):
        s.choose(devices[:1], "Windows", "basalt")
    monkeypatch.setattr(s, "gpus", lambda: devices)
    monkeypatch.setattr(b, "launch", lambda a, env, run: env["CUDA_VISIBLE_DEVICES"])
    assert s.serve(args("qwen4", "-m", str(tmp_path / "m.basalt"))) == "GPU-1"
    assert s.serve(args("qwen4", "--runtime", "basalt")) == "GPU-1"
    with pytest.raises(ValueError):
        s.serve(args("vllm", "--runtime", "basalt"))


@pytest.mark.parametrize("strength", [0, 0.5, 1, 1.5])
def test_launch(tmp_path, monkeypatch, strength):
    exe = tmp_path / "a folder" / "basalt"
    model = tmp_path / "local pack.basalt"
    model.touch()
    monkeypatch.setattr(b, "binary", lambda *_: exe)
    calls = []
    monkeypatch.setattr(b.bundle, "resolve", lambda **kw: calls.append(kw) or tmp_path)
    opts = args("basalt", "-m", str(model), "--strength", str(strength))
    cmd = b.launch(opts, {}, lambda a, c, e: c)
    assert cmd[:4] == [str(exe), "serve", "--model", str(model)]
    assert cmd.count("--lptune") == 1 and "127.0.0.1" in cmd
    assert float(cmd[cmd.index("--lptune-strength") + 1]) == strength
    assert calls == ([dict(offline=True)] if strength else [])
    assert ("--lptune-file" in cmd) == bool(strength)


def test_no_silent_native_fallback(monkeypatch, tmp_path):
    exe = tmp_path / "basalt"
    exe.touch()
    monkeypatch.setattr(b, "_probe", lambda *a: False)
    with pytest.raises(RuntimeError, match="LPTUNE_BASALT_BIN"):
        b.binary({"LPTUNE_BASALT_BIN": str(exe)}, args("basalt"))


def test_preview_does_not_install(monkeypatch, tmp_path):
    monkeypatch.setenv("LATENTPORT_HOME", str(tmp_path))
    monkeypatch.setattr(b.shutil, "which", lambda *a: None)
    monkeypatch.setattr(b, "select_pack", lambda *_: (tmp_path / b.PACK.name, True))
    assert b.launch(args("basalt", "--dry-run"), {}, None) == 0
    assert not list(tmp_path.iterdir())


def test_pinned_build_and_reuse(monkeypatch, tmp_path):
    monkeypatch.setenv("LATENTPORT_HOME", str(tmp_path))
    monkeypatch.setattr(b.shutil, "which", lambda *a: None)
    opts = args("basalt", "--check", "--yes")
    assert b.bundle.DIGEST in b.PATCH.read_text(encoding="utf-8")
    calls = []
    def build(root, env):
        calls.append(root)
        (root / "bin").mkdir(parents=True)
        for name in ["basalt", "basalt.exe"]:
            (root / "bin" / name).touch()
    monkeypatch.setattr(b.assets, "confirm", lambda *_: None)
    monkeypatch.setattr(b, "_build", build)
    monkeypatch.setattr(b.subprocess, "run", lambda *a, **kw:
                        subprocess.CompletedProcess(a, 0, b"--lptune-file Qwen3.8-27B prompt caching, one edit", b""))
    path = b.binary({}, opts)
    assert path == b.binary({}, opts) and len(calls) == 1
    assert b.REVISION[:12] in str(path)
