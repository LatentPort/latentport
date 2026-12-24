"""LPTune file format. Trusted hashes are shipped in the runtime, never in remote code."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen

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


def spec():
    return dict(schema=1, operator="latentport.lptune.v1", adapter=ADAPTER, source=SOURCE,
                base=BASE, revision=REVISION, layers=list(LAYERS), shape=SHAPES,
                axes=["layer", "v_head_grouped", "key", "value"], dtype="F32",
                epsilon=1e-12, scale=0.07, scaled=False, strength=1.0,
                schedule="once_before_consuming_first_generated_token",
                filename=FILE, bytes=WEIGHTS+len(header()), sha256=DIGEST)


def manifest():
    return (json.dumps(spec(), indent=2, sort_keys=True) + "\n").encode()


def inspect_bundle(path):
    path = Path(path)
    meta = path / "lptune.json"
    if not meta.exists():
        meta = path / "config.json"
    if meta.stat().st_size != len(manifest()) or meta.read_bytes() != manifest():
        raise ValueError("Incorrect LPTune manifest or incompatible runtime")
    file = path / FILE
    if file.stat().st_size != spec()["bytes"] or sha256(file) != DIGEST:
        raise ValueError("Invalid LPTune tensor size or SHA-256")
    return spec()


def resolve(identifier=ADAPTER, *, offline=False):
    if str(identifier) not in (ADAPTER, ADAPTER.replace("35b-", "35B-")):
        folder = Path(identifier).expanduser().resolve(strict=True)
        inspect_bundle(folder)
        return folder
    # The self-contained vLLM wheel ships these files alongside its reader.
    # A damaged embedded adapter must never silently fall back to a download.
    embedded = Path(__file__).with_name("adapter")
    if embedded.is_dir():
        inspect_bundle(embedded)
        return embedded.resolve()
    home = Path(os.getenv("LATENTPORT_HOME") or Path.home()/".cache"/"latentport")
    dest = home / "lptune" / DIGEST
    try:
        inspect_bundle(dest)
        return dest.resolve()
    except (FileNotFoundError, ValueError):
        pass
    hub = Path(os.getenv("HF_HUB_CACHE") or Path(os.getenv("HF_HOME") or Path.home()/".cache/huggingface")/"hub")
    for directory in (hub / ("models--" + ADAPTER.replace("/", "--")) / "snapshots").glob("*"):
        try:
            inspect_bundle(directory)
            return directory.resolve()
        except (OSError, ValueError):
            continue
    if offline or os.getenv("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "TRUE", "YES"):
        raise FileNotFoundError("LPTune unavailable or corrupted. Supply a verified local adapter folder.")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as staging:
        staging = Path(staging)
        for name, size in (("lptune.json", len(manifest())), (FILE, spec()["bytes"])):
            # Fetch the canonical Hub config, retaining the local name expected
            # by previously released native readers. Verify it before weights.
            remote = "config.json" if name == "lptune.json" else name
            url = f"https://huggingface.co/{ADAPTER}/resolve/main/{remote}"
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
            if name == "lptune.json" and (staging / name).read_bytes() != manifest():
                raise ValueError("Unrecognized LPTune metadata")
        inspect_bundle(staging)
        for name in (FILE, "lptune.json"):
            os.replace(staging/name, dest/name)
    inspect_bundle(dest)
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
