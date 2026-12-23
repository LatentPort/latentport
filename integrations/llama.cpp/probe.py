"""Exercise the compiled CUDA path with all 30 layers and the real LPTune weights."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def pack(a):
    return np.ascontiguousarray(a.reshape(30,16,2,*a.shape[-2:]).transpose(0,2,1,4,3))


def main():
    binary, bundle = map(Path,sys.argv[1:])
    blob=(bundle/"lptune.safetensors").read_bytes()
    if hashlib.sha256(blob).hexdigest()!="8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8":
        raise ValueError("incorrect LPTune bytes")
    data=np.frombuffer(blob,dtype="<f4",offset=288)
    b=data[:15728640].reshape(30,32,128,128)
    g=data[15728640:].reshape(30,32,128,1)
    rng=np.random.default_rng(16011)
    state=rng.standard_normal(b.shape,dtype=np.float32)
    state[0,0,0,:]=0
    state[1,1,:]*=1e-7
    rms=np.sqrt(np.mean(state*state,axis=-1,keepdims=True)+np.float32(1e-12))
    delta=b+g*(state/rms)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        d=Path(tmp)
        with (d/"w").open("wb") as f:
            pack(b).tofile(f)
            pack(g).tofile(f)
        pack(state).tofile(d/"s")
        for strength in (1.0, 0.0, 0.5, 1.25):
            expected=pack(state+np.float32(.07)*np.float32(strength)*delta)
            metrics=json.loads(subprocess.check_output([str(binary.resolve()),d/"w",d/"s",d/"out",str(strength)]))
            actual=np.fromfile(d/"out",dtype=np.float32).reshape(expected.shape)
            np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-7)
            if strength == 0:
                np.testing.assert_array_equal(actual,expected)
            print(json.dumps(dict(**metrics,max_abs_error=float(np.max(np.abs(expected-actual))),
                                  strength=strength,values=expected.size,passes=40)))


if __name__=="__main__":
    main()
