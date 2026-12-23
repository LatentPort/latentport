"""Launcher tests use local fixtures only."""
import hashlib
import io
import json
import struct
import pytest
from latentport.lptune import _assets as a
from latentport.lptune import serve as s


def header():
    def string(x):
        return struct.pack("<Q",len(x))+x.encode()
    return (struct.pack("<4sIQQ",b"GGUF",3,1,3)
            +string("general.architecture")+struct.pack("<I",8)+string("qwen4exp")
            +string("qwen4exp.embedding_length")+struct.pack("<II",4,2048)
            +string("qwen4exp.block_count")+struct.pack("<II",4,40))


@pytest.mark.parametrize("count",[1,2,5])
def test_model_layout(tmp_path,count):
    paths = [tmp_path/(f"my-model-{i+1:05d}-of-{count:05d}.gguf" if count>1 else "weights.gguf")
             for i in range(count)]
    for f in paths:
        f.write_bytes(header())
    assert a.discover(str(tmp_path)) == paths[0]
    assert a.discover(str(paths[-1])) == paths[0]
    plan = a.model_plan(paths[0])
    assert a.model_bytes(plan)==count*len(header())
    assert plan[1:]==([],[])
    if count>1:
        paths[-1].unlink()
        with pytest.raises(ValueError,match="Missing model"):
            a.model_plan(paths[0])


def test_explicit_model_is_owned_by_backend(tmp_path):
    f = tmp_path/"custom"
    f.write_bytes(b"backend input")
    assert a.model_plan(a.discover(str(f)))==(f,[],[])


def test_resume(tmp_path,monkeypatch):
    data = b"hello world"
    asset=a.Asset("https://example.org/file",len(data),hashlib.sha256(data).hexdigest())
    target=tmp_path/"file"
    (tmp_path/"file.part").write_bytes(data[:4])
    def respond(req,timeout):
        assert req.get_header("Range")=="bytes=4-"
        r=io.BytesIO(data[4:])
        r.url=asset.url
        r.status=206
        r.headers={"Content-Range":"bytes 4-10/11"}
        return r
    monkeypatch.setattr(a,"urlopen",respond)
    assert a.fetch(asset,target).read_bytes()==data
    assert not (tmp_path/"file.part").exists()


def test_decline(tmp_path,monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE",raising=False)
    monkeypatch.setenv("LATENTPORT_HOME",str(tmp_path))
    monkeypatch.setattr("builtins.input",lambda _:"n")
    monkeypatch.setattr(a,"urlopen",lambda *args,**kwargs: pytest.fail("network access"))
    with pytest.raises(RuntimeError,match="Cancelled"):
        a.prepare([a.PLUGIN],False)


def test_provider(tmp_path):
    config=tmp_path/"opencode.json"
    original=b'{"model":"existing","provider":{"other":{}}}'
    config.write_bytes(original)
    s.opencode(8011,config)
    s.opencode(8011,config)
    assert config.with_suffix(".json.lptune-backup").read_bytes()==original
    obj=json.loads(config.read_bytes())
    assert obj["model"]=="existing" and obj["provider"]["other"]=={}
    assert obj["provider"]["lptune"]["options"]["baseURL"]=="http://127.0.0.1:8011/v1"
    with pytest.raises(ValueError):
        s.opencode(8022,config)


def test_vllm_keeps_custom_model():
    flags=s.vllm_args(8010,0.5,True,"custom/model")
    assert flags[1]=="custom/model" and "--trust-remote-code" not in flags
    assert flags[flags.index("--lptune-strength")+1]=="0.5"


def test_download_size_follows_free_memory(monkeypatch,tmp_path):
    monkeypatch.setenv("LATENTPORT_HOME",str(tmp_path))
    monkeypatch.setattr(a,"model_roots",lambda: [])
    for gib,expected in ((32,a.COMPACT),(48,a.SHARDS)):
        plan=a.model_plan(a.discover(available=gib*2**30))
        assert plan[1]==list(expected)
        assert a.model_bytes(plan)==sum(asset.size for asset in expected)
