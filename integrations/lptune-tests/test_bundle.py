"""Run with LPTUNE_BUNDLE pointing to the separately supplied LPTune export."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from latentport.lptune.bundle import (
    ADAPTER, DIGEST, FILE, SHAPES, header, inspect_bundle, manifest, resolve, spec, transform,
)


def test_release_identity():
    from latentport.lptune import LPTune

    assert LPTune.__name__ == "LPTune"
    release = spec()
    assert release["adapter"] == ADAPTER == "latentport/LPTune-Qwen4-35b-Efficient"
    assert release["operator"] == "latentport.lptune.v1"
    assert json.loads(header()[8:])["__metadata__"]["operator"] == release["operator"]
    integrations = Path(__file__).resolve().parents[2] / "integrations"
    server = (integrations / "llama.cpp" / "lptune.cpp").read_text(encoding="utf-8")
    assert f'"{ADAPTER}"' in server
    assert f'"{DIGEST}"' in server
    assert f'"{hashlib.sha256(manifest()).hexdigest()}"' in server
    assert f'{len(manifest())}, {release["bytes"]}, 2048, 40, 32' in server
    assert 'verify(p/"lptune.json",active->manifest_bytes,active->meta)' in server
    assert f'input.seekg({len(header())})' in server
    assert DIGEST in (integrations / "lptune-vllm" / "Dockerfile").read_text(encoding="utf-8")


@pytest.fixture
def bundle():
    if "LPTUNE_BUNDLE" not in os.environ:
        pytest.skip("Set LPTUNE_BUNDLE for release tests")
    return Path(os.environ["LPTUNE_BUNDLE"])


def test_export(bundle):
    from safetensors.numpy import load_file
    info=inspect_bundle(bundle)
    assert info["bytes"]==63406368
    assert info["layers"]==[i for i in range(40) if i%4!=3]
    assert info["scaled"] is False and info["scale"]==0.07
    a=load_file(str(bundle/FILE))
    assert set(a)==set(SHAPES)
    for key,shape in SHAPES.items():
        assert list(a[key].shape)==shape
        assert a[key].dtype==np.float32 and np.isfinite(a[key]).all()


def test_reference():
    rng=np.random.default_rng(415)
    s=rng.standard_normal((1,2,3,5),dtype=np.float32)
    s[0,0,0,:]=0
    b=np.zeros_like(s)
    gain=np.ones_like(s[...,:1])
    old=s.copy()
    assert np.array_equal(transform(s,b,0*gain),s)
    result=transform(s,b,gain)
    assert np.array_equal(transform(s,b,gain,strength=0),s)
    for strength in (.5,1.0,1.25):
        np.testing.assert_allclose(transform(s,b,gain,strength=strength),s+strength*(result-s),atol=2e-7)
    for value in (-.1,float("inf"),float("nan")):
        with pytest.raises(ValueError):
            transform(s,b,gain,strength=value)
    assert np.array_equal(s,old)
    assert np.isfinite(result).all() and np.array_equal(result[0,0,0],old[0,0,0])
    assert np.allclose(np.sqrt(np.mean((result[0,1]-s[0,1])**2,axis=-1)),.07)
    with pytest.raises(ValueError):
        transform(s,b,gain.swapaxes(-1,-2))


def test_offline_corruption(bundle,tmp_path,monkeypatch):
    monkeypatch.setenv("LATENTPORT_HOME",str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE","1")
    monkeypatch.setenv("HF_HUB_CACHE",str(tmp_path/"hf"))
    with pytest.raises(FileNotFoundError):
        resolve(ADAPTER)
    target=tmp_path/"lptune"/DIGEST
    shutil.copytree(bundle,target)
    assert resolve(ADAPTER)==target
    assert resolve("latentport/LPTune-Qwen4-35B-Efficient")==target
    file=target/FILE
    with file.open("r+b") as f:
        f.seek(-1,2)
        byte=f.read(1)[0]
        f.seek(-1,2)
        f.write(bytes([byte ^ 1]))
    with pytest.raises(ValueError):
        inspect_bundle(target)
    with pytest.raises(FileNotFoundError):
        resolve(ADAPTER)


def test_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_bundle(tmp_path)


def test_embedded_bundle_precedes_cache_and_fails_closed(tmp_path, monkeypatch, bundle):
    from latentport.lptune import bundle as reader

    monkeypatch.setattr(reader, "__file__", str(tmp_path / "bundle.py"))
    monkeypatch.setattr(reader, "urlopen", lambda *_args, **_kwargs: pytest.fail("unexpected network"))
    installed = tmp_path / "adapter"
    shutil.copytree(bundle, installed)
    for name in (ADAPTER, ADAPTER.replace("35b-", "35B-")):
        assert resolve(name) == installed
    (installed / "lptune.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        resolve()
    assert resolve(bundle) == bundle.resolve()


def test_openai_chat_options():
    from latentport.lptune import THINKING_MODES, openai_chat_options

    assert openai_chat_options() == {}
    assert THINKING_MODES == ("off", "low", "high", "xhigh")
    for mode in THINKING_MODES:
        assert openai_chat_options(mode) == {"reasoning_effort": "none" if mode == "off" else mode}
    with pytest.raises(ValueError, match="effort"):
        openai_chat_options("medium")
