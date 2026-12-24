"""LPTune file format. Trusted hashes are shipped in the runtime, never in remote code."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen

DENSE = "latentport/LPTune-Qwen3.8-27b-Efficient"
DENSE_BASE = "Qwen/Qwen3.8-27B"
DENSE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
DENSE_NV = "nvidia/Qwen3.8-27B-NVFP4"
DENSE_NV_REVISION = "482ca0f3832238542f8f5295dde86b5f22711d80"
DENSE_DIGEST = "2f7da371c4c2ed3d7c440b36f830f39e708ab0a90a58930f6c43777384adb195"
DENSE_LAYERS = tuple(i for i in range(64) if i % 4 != 3)
DENSE_SHAPES = {"B": [48, 48, 128, 128], "G": [48, 48, 128, 1]}
ADAPTER = "latentport/LPTune-Qwen4-35b-Efficient"
BASE = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
LAYERS = tuple(i for i in range(40) if i % 4 != 3)
SHAPES = {"B": [30, 32, 128, 128], "G": [30, 32, 128, 1]}
SOURCE = "9dad877264a5f27b83a965a085cc74ed12d06eb6e86681efb015805935995d71"
FILE = "lptune.safetensors"
# Release digests cover exact, deterministic files, including their headers.
DIGEST = "8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8"
WEIGHTS = 63406080
THINKING_MODES = ("off", "low", "high", "xhigh")


def openai_chat_options(reasoning_effort=None):
    """Request native Qwen4 effort on either LPTune-enabled OpenAI-compatible server.

    Leave the server default alone if omitted. Use "off" directly with the
    Qwen4 tokenizer, but "none" on the shared OpenAI wire protocol.
    """
    if reasoning_effort is None:
        return {}
    if reasoning_effort not in THINKING_MODES:
        raise ValueError(f"Unknown Qwen4 reasoning effort. Expected one of {THINKING_MODES}")
    return {"reasoning_effort": "none" if reasoning_effort == "off" else reasoning_effort}


def sha256(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def header():
    obj = {"__metadata__": {"operator": "latentport.lptune.v1", "source": SOURCE}}
    offset = 0
    for name, shape in SHAPES.items():
        import math
        end = offset + 4 * math.prod(shape)
        obj[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    body = json.dumps(obj, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 8)
    return struct.pack("<Q", len(body)) + body


def dense_model(name):
    import re
    base = Path(name).expanduser()
    if base.is_dir() and (base/"config.json").is_file():
        try:
            doc = json.loads((base/"config.json").read_bytes())
            conf = doc.get("text_config", doc)
            return (conf.get("hidden_size"),conf.get("num_hidden_layers")) == (5120,64)
        except (OSError, ValueError, AttributeError):
            pass
    return bool(re.search(r"qwen[-_. ]?3[._-]?8[-_. ]?27b", str(name), re.I))


def spec(dense=False):
    if dense:
        return dict(spec(), adapter=DENSE, base=DENSE_BASE, revision=DENSE_REVISION,
                    source="64769470af792db0e9b03bd0b97c6682b3927d3150017656b767dd578bf06eb6",
                    layers=list(DENSE_LAYERS), shape=DENSE_SHAPES, bytes=152174880,
                    sha256=DENSE_DIGEST)
    return dict(schema=1, operator="latentport.lptune.v1", adapter=ADAPTER, source=SOURCE,
                base=BASE, revision=REVISION, layers=list(LAYERS), shape=SHAPES,
                axes=["layer", "v_head_grouped", "key", "value"], dtype="F32",
                epsilon=1e-12, scale=0.07, scaled=False, strength=1.0,
                schedule="once_before_consuming_first_generated_token",
                filename=FILE, bytes=WEIGHTS+len(header()), sha256=DIGEST)


def manifest(dense=False):
    return (json.dumps(spec(dense), indent=2, sort_keys=True) + "\n").encode()


def inspect_bundle(path, *, dense=False):
    path = Path(path)
    meta = path / "lptune.json"
    if not meta.exists():
        meta = path / "config.json"
    if meta.stat().st_size != len(manifest(dense)) or meta.read_bytes() != manifest(dense):
        raise ValueError("Incorrect LPTune manifest or incompatible runtime")
    file = path / FILE
    if file.stat().st_size != spec(dense)["bytes"] or sha256(file) != spec(dense)["sha256"]:
        raise ValueError("Invalid LPTune tensor size or SHA-256")
    return spec(dense)


def resolve(identifier=ADAPTER, *, offline=False):
    dense = str(identifier) in (DENSE,DENSE.replace("27b-", "27B-"))
    return _resolve(identifier, offline, dense)


def resolve_dense(identifier=DENSE, *, offline=False):
    return _resolve(identifier, offline, True)


def _resolve(identifier, offline, dense):
    adapter = DENSE if dense else ADAPTER
    digest = DENSE_DIGEST if dense else DIGEST
    if str(identifier) not in (adapter, adapter.replace("35b-", "35B-").replace("27b-", "27B-")):
        folder = Path(identifier).expanduser().resolve(strict=True)
        inspect_bundle(folder, dense=dense)
        return folder
    # The self-contained vLLM wheel ships these files alongside its reader.
    # A damaged embedded adapter must never silently fall back to a download.
    embedded = Path(__file__).with_name("adapter")
    if embedded.is_dir() and (not dense or (embedded/FILE).stat().st_size == spec(True)["bytes"]):
        inspect_bundle(embedded, dense=dense)
        return embedded.resolve()
    home = Path(os.getenv("LATENTPORT_HOME") or Path.home()/".cache"/"latentport")
    dest = home / "lptune" / digest
    try:
        inspect_bundle(dest, dense=dense)
        return dest.resolve()
    except (FileNotFoundError, ValueError):
        pass
    hub = Path(os.getenv("HF_HUB_CACHE") or Path(os.getenv("HF_HOME") or Path.home()/".cache/huggingface")/"hub")
    for directory in (hub / ("models--" + adapter.replace("/", "--")) / "snapshots").glob("*"):
        try:
            inspect_bundle(directory, dense=dense)
            return directory.resolve()
        except (OSError, ValueError):
            continue
    if offline or os.getenv("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "TRUE", "YES"):
        raise FileNotFoundError("LPTune unavailable or corrupted. Supply a verified local adapter folder.")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as staging:
        staging = Path(staging)
        for name, size in (("lptune.json", len(manifest(dense))), (FILE, spec(dense)["bytes"])):
            # Fetch the canonical Hub config, retaining the local name expected
            # by previously released native readers. Verify it before weights.
            remote = "config.json" if name == "lptune.json" else name
            url = f"https://huggingface.co/{adapter}/resolve/main/{remote}"
            with urlopen(url, timeout=60) as response, (staging / name).open("wb") as output:
                if not response.url.startswith("https://"):
                    raise ValueError("Expected HTTPS")
                left = size
                while left:
                    chunk = response.read(min(left, 2**20))
                    if not chunk:
                        raise ValueError("Incomplete download")
                    output.write(chunk)
                    left -= len(chunk)
                if response.read(1):
                    raise ValueError("Oversized download")
            if name == "lptune.json" and (staging / name).read_bytes() != manifest(dense):
                raise ValueError("Unrecognized LPTune metadata")
        inspect_bundle(staging, dense=dense)
        for name in (FILE, "lptune.json"):
            os.replace(staging/name, dest/name)
    inspect_bundle(dest, dense=dense)
    return dest.resolve()


def validate_strength(value):
    """Reject non-finite scales and values outside the FP32 range."""
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 3.4028234663852886e38:
        raise ValueError("LPTune strength must be a finite nonnegative FP32 number")
    return value


def transform(state, b, g, *, strength=1.0):
    """Reference operator in canonical grouped [layer, V head, K, V] order."""
    import numpy as np
    if state.shape != b.shape or g.shape != b.shape[:-1] + (1,) or state.dtype != np.float32:
        raise ValueError("Invalid recurrent layout or precision")
    strength = validate_strength(strength)
    if not strength:
        return state.copy()
    rms = np.sqrt(np.mean(state * state, axis=-1, keepdims=True) + np.float32(1e-12))
    return state + np.float32(.07) * np.float32(strength) * (b + g * (state / rms))
