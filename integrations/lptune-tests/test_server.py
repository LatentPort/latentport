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
    result=server("--help")
    assert result.returncode==0 and "--lptune ID|DIR" in result.stdout
    assert "LPTune-Qwen4-35b-Efficient" in result.stdout


@pytest.mark.parametrize("args,reason",[(["--lptune"],"missing"),(["--lptune","--port","8888"],"expected adapter"),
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
