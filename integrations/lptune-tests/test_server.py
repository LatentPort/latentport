"""CLI negatives that cannot launch a model or perform downloads."""
import os
import subprocess
import pytest


def server(*args):
    if "LPTUNE_SERVER" not in os.environ:
        pytest.skip("set LPTUNE_SERVER")
    return subprocess.run([os.environ["LPTUNE_SERVER"],*args],capture_output=True,text=True,
                          encoding="utf-8",errors="replace",timeout=30)


def test_server_usage():
    result=server("--lptune","--help")
    assert result.returncode==0 and "--lptune [ID|DIR]" in result.stdout
    assert "Qwen4-35B" in result.stdout and "Qwen3.8-27B" in result.stdout
    assert "LPTune speculation:" in result.stdout


@pytest.mark.parametrize("method, reason", [
    ("draft-dflash2", "requires a matching"),
    ("ngram-mod", "choose one speculative method"),
    ("draft-mtp,draft-dflash2", "choose one speculative method"),
])
def test_unsupported_speculation(method, reason):
    result = server("-m", "unused.gguf", "--lptune=id", "--spec-type", method)
    assert result.returncode and reason in result.stderr + result.stdout


@pytest.mark.parametrize("args,reason",[(["--lptune="],"expected adapter"),
                                       (["--lptune=id","--lptune=dir"],"duplicate"),
                                       (["--lptune=dir","-np","2"],"requires one model")])
def test_server_negative(args,reason):
    r=server(*args)
    assert r.returncode!=0 and reason in r.stderr+r.stdout


@pytest.mark.parametrize("arg", ["nan","inf","-1","1e99","oops",""])
def test_strength_invalid(arg):
    result = server("--lptune=id","--lptune-strength="+arg,"--help")
    assert result.returncode and "nonnegative" in result.stderr


def test_strength():
    for arg in ("0","0.5","1.0","1.25"):
        result=server("--lptune-strength",arg,"--lptune=id","--help")
        assert result.returncode==0 and "--lptune-strength" in result.stdout
    assert server("--lptune-strength=1","--help").returncode
    assert server("--lptune=id","--lptune-strength=0","--lptune-strength=1","--help").returncode
