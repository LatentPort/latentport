"""Adapter acquisition across installed runtime formats."""
import io
from pathlib import Path
import os
import pytest

from latentport.lptune import bundle as b, _assets as a


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE",str(tmp_path/"hf"))
    monkeypatch.setenv("LATENTPORT_HOME",str(tmp_path/"lp"))
    monkeypatch.delenv("HF_HUB_OFFLINE",raising=False)
    monkeypatch.setattr(b,"__file__",str(tmp_path/"bundle.py"))
    return tmp_path


def test_download_and_reuse(isolated,monkeypatch):
    if "LPTUNE_BUNDLE" not in os.environ:
        pytest.skip("Supply a verified local adapter")
    weights=Path(os.environ["LPTUNE_BUNDLE"])/b.FILE
    seen=[]
    def request(url,timeout):
        name=url.rsplit("/",1)[-1]
        assert url.startswith("https://huggingface.co/"+b.ADAPTER+"/resolve/main/")
        seen.append(name)
        data=io.BytesIO({"config.json":b.manifest(),b.FILE:weights.read_bytes()}[name])
        data.url=url
        return data
    monkeypatch.setattr(b,"urlopen",request)
    directory=b.resolve()
    assert seen==["config.json",b.FILE]
    assert (directory/"lptune.json").read_bytes()==b.manifest()
    assert b.resolve()==b.resolve(offline=True)==directory
    assert len(seen)==2
    monkeypatch.setenv("HF_HUB_OFFLINE","1")
    a.stage_adapter(directory,isolated/"runtime")
    b.inspect_bundle(isolated/"runtime")
    (directory/"lptune.json").rename(directory/"config.json")
    a.stage_adapter(directory,isolated/"config-only")
    assert b.resolve(directory)==directory
    assert len(seen)==2


def test_bad_config_blocks_weights(isolated,monkeypatch):
    seen=[]
    def request(url,timeout):
        seen.append(url.rsplit("/",1)[-1])
        data=io.BytesIO(b"!"*len(b.manifest()))
        data.url=url
        return data
    monkeypatch.setattr(b,"urlopen",request)
    with pytest.raises(ValueError,match="metadata"):
        b.resolve()
    assert seen==["config.json"]


def test_already_bundled(isolated,monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE","1")
    old=a.BUNDLED_SERVERS["Windows"]
    monkeypatch.setattr(a,"valid",lambda file,obj:obj==old)
    monkeypatch.setattr(a,"resolve",lambda **kw:pytest.fail("unnecessary Hub download"))
    assert a.prepare_runtime(a.SERVERS["Windows"],old,True)==(old,None)


def test_declined_adapter(isolated,monkeypatch):
    monkeypatch.setattr(a,"valid",lambda file,obj:obj==a.PLUGIN)
    monkeypatch.setattr("builtins.input",lambda _: "n")
    monkeypatch.setattr(b,"urlopen",lambda *a,**kw:pytest.fail("network access"))
    with pytest.raises(RuntimeError,match="Cancelled"):
        a.prepare_runtime(a.PLUGIN,a.BUNDLED_PLUGIN,False)


def test_damaged_legacy_config_does_not_fall_through(isolated):
    (isolated/"config.json").write_bytes(b.manifest())
    (isolated/"lptune.json").write_bytes(b"{}")
    with pytest.raises(ValueError,match="manifest"):
        b.inspect_bundle(isolated)
