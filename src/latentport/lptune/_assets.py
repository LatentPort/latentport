"""Verified local runtime cache and resumable public model downloads."""
import re
import struct
import os
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .bundle import resolve_dense, DIGEST, FILE, inspect_bundle, resolve, sha256

REV = "06c1bf24df22f0045948928730f4ac8169a81f30"
GGUF = "ggml-org/Qwen4-35B-A3B-GGUF"
RELEASE = "https://github.com/LatentPort/latentport/releases/download/lptune-v1.1.0/"
NVIDIA = "https://developer.download.nvidia.com/compute/cuda/redist/"
WIN = sys.platform == "win32"


@dataclass(frozen=True)
class Asset:
    url: str
    size: int
    digest: str

    @property
    def name(self):
        return self.url.rsplit("/", 1)[1]


SHARDS = tuple(
    Asset(f"https://huggingface.co/{GGUF}/resolve/{REV}/Qwen4-35B-A3B-Q4_K_M-{i:05d}-of-00003.gguf", size, sha)
    for i, (size, sha) in enumerate((
        (10948032, "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"),
        (27989660224, "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"),
        (4897230240, "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"),
    ), 1)
)
COMPACT = tuple(
    Asset(f"https://huggingface.co/{GGUF}/resolve/{REV}/Qwen4-35B-A3B-Q2_K-{i:05d}-of-00003.gguf", size, sha)
    for i, (size, sha) in enumerate((
        (10948256, "6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1"),
        (23459811904, "71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f"),
        (4393913760, "92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f"),
    ), 1)
)
DENSE_REV = "87410e7b9a5c21e6ca70c0c9cc5237de909fe621"
DENSE_SHARDS = (Asset(
    f"https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/{DENSE_REV}/Qwen3.8-27B-Q4_K_M.gguf",
    17442399968, "880a52af8317974f7b4b064a6bc29ff49e188b91aa218e08eea3078b6b1cc673"),)
DOWNLOADS = {items[0].name: items for items in (SHARDS,COMPACT,DENSE_SHARDS)}
BUNDLED_SERVERS = {
    "Windows": Asset(RELEASE + "LPTune-Qwen4-35b-Efficient-llama-windows-sm120.zip",
                     123889644, "6275ba40d727f83e4bdd86e529dae379e8ab9e834009196a040c777f951da495"),
    "Linux": Asset(RELEASE + "LPTune-Qwen4-35b-Efficient-llama-linux-sm89.tar.gz",
                   123132336, "4f2ff9ca62ad9b773ff7e667284d3e4f8ffbae0f0568157db6396c060455e03c"),
}
BUNDLED_PLUGIN = Asset(RELEASE + "lptune_vllm-1.1.0-py3-none-any.whl", 58910474, "2cdc07e74151274b98c4115a784fe691442acc5305cbbb2ebc1c5c86633185b1")
RUNTIME = "https://github.com/LatentPort/latentport/releases/download/lptune-v1.4.0/"
SERVERS = {
    "Windows": Asset(RUNTIME + "lptune-runtime-windows-sm120.zip",
                     61838997, "be5d7e650200f905f561da70d1a4576c875298af2cfd98caa2041ed55b4a1ac1"),
    "Linux": Asset(RUNTIME + "lptune-runtime-linux-sm89.tar.gz",
                   66967654, "f2b46c6f9280a10eb06451ee7eb3815d19f234686b640f8cd99e2db2c7c224f7"),
}
SPEC_RUNTIME = "https://github.com/LatentPort/latentport/releases/download/lptune-v1.5.0b1/"
SPEC_SERVERS = {
    "Windows": Asset(SPEC_RUNTIME + "lptune-runtime-windows-sm120.zip",
                     61830257, "2a264839f1f8f9db7e74d26255815cc1155d3d63dde4188b2d1c11959bececc0"),
    "Linux": Asset(SPEC_RUNTIME + "lptune-runtime-linux-sm89.tar.gz",
                     64034808, "a7162a262b4941d9cbaa03aa56db6ee4cd17dc30273a1867e54d1b68ec043b7f"),
}
PLUGIN = Asset(RUNTIME + "lptune_vllm-1.4.0-py3-none-any.whl", 17361,
               "b37583db6bd25cfaceebe1fad75a7c1ac4eb2c441aab2c0f7e75deb133a3fe1d")
LIBS = {
    "Linux": (
        Asset(NVIDIA + "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.0.48-archive.tar.xz",
              1487372, "30ffafae23833dafc965cf4e4d034f8553805586959328c64e2c47b3ef3bcd55"),
        Asset(NVIDIA + "libcublas/linux-x86_64/libcublas-linux-x86_64-13.0.0.19-archive.tar.xz",
              797380780, "0abd3f4d4e8104e6cb8364ae0b264bc8b326db6af53e5c1aa0d288b55bc6f181"),
    ),
    "Windows": (
        Asset(NVIDIA + "cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.0.48-archive.zip",
              2873274, "82fb29001895810ce02e88b180cbaa90607b852a7f67a63f18f202079eaa2966"),
        Asset(NVIDIA + "libcublas/windows-x86_64/libcublas-windows-x86_64-13.0.0.19-archive.zip",
              399809469, "c8fb12715b9639f51983315cc4b195e272128c675aa3766b13c4f470b892e6c8"),
    ),
}


def cache():
    return Path(os.getenv("LATENTPORT_HOME") or Path.home()/".cache"/"latentport").expanduser().absolute() / "serve"


def hf_cache():
    default = Path(os.getenv("HF_HOME") or Path(os.getenv("XDG_CACHE_HOME", Path.home()/".cache"))/"huggingface")
    return Path(os.getenv("HF_HUB_CACHE") or default/"hub").expanduser()


def confirm(reason, yes=False):
    if os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "true", "on", "yes"}:
        raise RuntimeError("Offline mode is on. Supply the missing files or disable HF_HUB_OFFLINE.")
    if yes:
        print(reason, flush=True)
        return
    try:
        ok = input(reason + "\nDownload and continue? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        ok = False
    if not ok:
        raise RuntimeError("Cancelled before downloading. For unattended serving use --yes.")


def valid(path, asset):
    return path.is_file() and path.stat().st_size == asset.size and sha256(path) == asset.digest


def fetch(asset, target):
    """Only write to our cache. Verify even a resumed transfer before making it visible."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid(target, asset):
        return target
    partial = target.with_name(target.name + ".part")
    if partial.is_symlink() or target.is_symlink():
        raise RuntimeError(f"Unexpected symlink in download cache: {target}")
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= asset.size:
            if valid(partial, asset):
                partial.replace(target)
                return target
            partial.unlink()
            offset = 0
        if shutil.disk_usage(target.parent).free < asset.size - offset:
            raise RuntimeError(f"Insufficient free space in {target.parent}. Set LATENTPORT_HOME to a larger drive.")
        request = Request(asset.url, headers={"Range": f"bytes={offset}-"} if offset else {})
        print(f"Fetching {asset.name} ({asset.size/1e9:.2f} GB) from {offset/1e9:.2f} GB", flush=True)
        try:
            with urlopen(request, timeout=90) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Insecure download redirect")
                if response.status == 200:
                    offset = 0
                elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected download range")
                with partial.open("ab" if offset else "wb") as out:
                    last = time.monotonic()
                    while data := response.read(4*1024*1024):
                        if out.tell() + len(data) > asset.size:
                            raise ValueError("Unexpected download size")
                        out.write(data)
                        if time.monotonic() - last > 10:
                            print(f"  {asset.name}  {100*out.tell()/asset.size:.1f}%", flush=True)
                            last = time.monotonic()
            if partial.stat().st_size != asset.size:
                raise OSError("Incomplete response")
        except (HTTPException, OSError) as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise RuntimeError(f"Download of {asset.name} failed ({exc}). Retry to resume.") from exc
            time.sleep(2**attempt)
            continue
        if not valid(partial, asset):
            partial.unlink()
            raise ValueError(f"Checksum failed for {asset.name}. No files installed.")
        partial.replace(target)
        return target


def artifact(asset):
    return cache() / asset.digest / asset.name


def prepare(assets, yes, extra=""):
    missing = [a for a in assets if not valid(artifact(a), a)]
    if missing or extra:
        items = [f"  {a.name} ({a.size/1e6:.1f} MB)" for a in missing]
        if extra:
            items.append("  " + extra)
        confirm(f"LPTune needs the following files in {cache()}\n" + "\n".join(items), yes)
        for asset in missing:
            fetch(asset, artifact(asset))


def prepare_runtime(runtime, previous, yes, extra="", libs=(), *, dense=False):
    """A locally built backend needs only the adapter and any missing CUDA libraries."""
    cache().mkdir(parents=True, exist_ok=True)
    reader = resolve_dense if dense else resolve
    if (runtime is not None and previous is not None and not dense
            and os.getenv("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "TRUE", "YES")
            and not valid(artifact(runtime), runtime) and valid(artifact(previous), previous)):
        print("Offline legacy runtime selected. Update online to enable prompt caching.")
        prepare([previous, *libs], yes, extra)
        return previous, None
    try:
        adapter = reader(offline=True)
    except FileNotFoundError:
        adapter = None
        extra = "\n  ".join(x for x in (extra, "LPTune adapter from Hugging Face (152.2 MB)" if dense else "LPTune adapter from Hugging Face (63.4 MB)") if x)
    prepare([runtime, *libs] if runtime is not None else libs, yes, extra)
    return runtime, adapter if adapter is not None else reader()


def stage_adapter(source, target, *, dense=False):
    """Stage only verified adapter files inside the runtime's private directory."""
    if source is None:
        inspect_bundle(target, dense=dense)
        return
    inspect_bundle(source, dense=dense)
    target.mkdir(parents=True, exist_ok=False)
    meta = source / "lptune.json"
    shutil.copyfile(meta if meta.exists() else source / "config.json", target / "lptune.json")
    shutil.copyfile(source / FILE, target / FILE)
    inspect_bundle(target, dense=dense)


def gguf_header(path):
    sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    with path.open('rb') as f:
        def read(n):
            x=f.read(n)
            if len(x)!=n:raise ValueError("Truncated GGUF")
            return x
        def u(n):return int.from_bytes(read(n),'little')
        def string():
            n=u(8)
            if n>65536:raise ValueError('Invalid GGUF string')
            return read(n).decode('utf8','replace')
        magic,version,n_tensors,n_keys=struct.unpack('<4sIQQ',read(24))
        if magic!=b'GGUF' or version not in (2,3) or not 1<=n_keys<=65536:raise ValueError("Expected a GGUF v2 or v3 model")
        header={}
        for i in range(n_keys):
            key=string()
            if key.startswith('tokenizer.') and 'general.architecture' in header:break
            kind=u(4)
            if kind in sizes:value=u(sizes[kind])
            elif kind==8:value=string()
            elif kind==9:
                subtype,n=u(4),u(8)
                if n>2000000:raise ValueError('Invalid GGUF array length')
                if subtype in sizes:f.seek(n*sizes[subtype],1)
                elif subtype==8:
                    for _ in range(n):f.seek(u(8),1)
                else:raise ValueError("Unexpected GGUF array type")
                continue
            else:raise ValueError("Unexpected GGUF data type")
            header[key]=value
        return header



def model_files(path):
    """Accept a single file or any member of a llama.cpp shard set."""
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})(\.gguf)", path.name, re.I)
    if not match:
        return [path]
    base, part, count, ext = match.groups()
    if not 1 <= int(part) <= int(count):
        raise ValueError("Invalid split model filename")
    return [path.with_name(f"{base}-{i:05d}-of-{count}{ext}") for i in range(1,int(count)+1)]


def model_roots():
    for var in ("LPTUNE_MODEL_DIR","LLAMA_CACHE","LM_STUDIO_MODELS"):
        if os.getenv(var):
            yield Path(os.environ[var]).expanduser().absolute(), 4
    yield Path.cwd(), 0
    yield Path.cwd()/"models", 3
    yield Path.home()/"models", 4
    yield Path.home()/"Models", 4
    yield Path.home()/".lmstudio"/"models", 4
    yield Path.home()/".cache"/"llama.cpp", 3
    yield cache()/"models", 3
    for snapshots in hf_cache().glob("models--*/snapshots"):
        yield snapshots, 3


def candidates(root, depth):
    if not root.is_dir():
        return
    for directory, subdirs, names in os.walk(root):
        current = Path(directory)
        if len(current.relative_to(root).parts) >= depth:
            subdirs.clear()
        for name in sorted(names):
            if name.lower().endswith(".gguf"):
                yield current/name


def discover(model=None, available=None, *, dense=False):
    # Metadata helps find a model automatically. An explicit file goes straight to the engine.
    if model:
        path = Path(model).expanduser().absolute()
        if path.is_file():
            return model_files(path)[0]
        if not path.is_dir():
            raise ValueError(f"Model path does not exist: {path}")
        roots = [(path,4)]
    else:
        roots = model_roots()
    seen, complete, partial = set(), [], []
    for root, depth in dict.fromkeys(roots):
        for candidate in candidates(root,depth):
            try:
                files = model_files(candidate)
                first = files[0]
                if first in seen:
                    continue
                seen.add(first)
                if not all(p.is_file() for p in files):
                    if first.name in DOWNLOADS and (DOWNLOADS[first.name] == DENSE_SHARDS) == dense:
                        partial.append(first)
                    continue
                h = gguf_header(first)
                arch = h.get("general.architecture","")
                if not (isinstance(arch,str) and arch.startswith("qwen35" if dense else "qwen4")
                        and h.get(arch+".embedding_length")== (5120 if dense else 2048)
                        and h.get(arch+".block_count",0)-h.get(arch+".nextn_predict_layers",0) in ((64,65) if dense else (40,41))):
                    continue
                size = sum(p.stat().st_size for p in files)
                complete.append((size,first))
            except (ValueError,OSError,OverflowError):
                continue
    if complete:
        # Prefer a local file that leaves room for cache and workspace.
        fitting = [pair for pair in complete if not available or pair[0]+2*2**30 <= available]
        return max(fitting, key=lambda p:p[0])[1] if fitting else min(complete,key=lambda p:p[0])[1]
    if partial:
        return partial[0]
    if model:
        raise ValueError("No complete compatible Qwen model found. Use -m with your GGUF file directly.")
    if dense:
        return cache()/"models"/DENSE_REV/DENSE_SHARDS[0].name
    default = COMPACT if available and available < sum(a.size for a in SHARDS)+2*2**30 else SHARDS
    return cache()/"models"/REV/default[0].name


def model_plan(first):
    files = model_files(first)
    target = cache()/"models"/(DENSE_REV if first.name==DENSE_SHARDS[0].name else REV)
    if all(p.is_file() for p in files) and (first.parent != target or first.name not in DOWNLOADS):
        return first, [], []
    shards = DOWNLOADS.get(first.name)
    if not shards or files != [first.parent/a.name for a in shards]:
        missing = next((p for p in files if not p.is_file()),first)
        raise ValueError(f"Missing model file {missing}. Place the complete set together.")
    missing, reuse = [], []
    for asset, src in zip(shards,files):
        dest = target/asset.name
        if valid(dest,asset):
            continue
        if src!=dest and src.is_file():
            if not valid(src,asset):
                raise ValueError(f"Cannot mix {src} with the default download. Supply the complete local model.")
            reuse.append((src,dest))
        else:
            missing.append(asset)
    return target/shards[0].name, missing, reuse


def model_bytes(plan):
    first, missing, reuse = plan
    if missing or reuse:
        return sum(a.size for a in DOWNLOADS[first.name])
    return sum(p.stat().st_size for p in model_files(first))


def obtain(plan):
    first, missing, reuse = plan
    first.parent.mkdir(parents=True, exist_ok=True)
    for src, dest in reuse:
        if dest.exists():
            raise RuntimeError(f"Conflicting cached file: {dest}")
        try:
            os.link(src, dest)
        except OSError:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                copy = Path(tmp)/dest.name
                shutil.copyfile(src, copy)
                copy.replace(dest)
    for asset in missing:
        fetch(asset, first.parent/asset.name)
    return first


def unpack(asset, destination, *, libraries=False):
    """Extract the pinned archive into a fresh private directory. Never follow archive links."""
    archive = artifact(asset)
    if not valid(archive, asset):
        raise ValueError(f"Missing or corrupt archive: {archive}")
    def copy(name, stream):
        if "\\" in name or ":" in name or ".." in name.split("/") or name.startswith("/"):
            raise ValueError("Invalid archive path")
        path = Path(name)
        if libraries:
            lib = path.name
            if lib.lower().endswith(".dll"):
                path = Path(lib)
            elif ".so.13." in lib:
                path = Path(lib.split(".so.13.")[0]+".so.13")
            elif any(part in lib.lower() for part in ("eula", "license", "notice")):
                path = Path(asset.name[:12]+"-"+lib)
            else:
                return
        elif asset not in (PLUGIN, BUNDLED_PLUGIN):
            path = Path(*path.parts[1:])
        if not path.parts:
            raise ValueError("Empty archive path")
        file = destination/path
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as out:
            shutil.copyfileobj(stream, out, 1024*1024)
    if archive.name.endswith((".zip",".whl")):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if not member.is_dir():
                    with z.open(member) as stream:
                        copy(member.filename, stream)
    else:
        with tarfile.open(archive, "r|*") as tar:
            for member in tar:
                if member.isfile():
                    with tar.extractfile(member) as stream:
                        copy(member.name, stream)
    if asset in BUNDLED_SERVERS.values():
        inspect_bundle(destination/"cache"/"lptune"/DIGEST)
    if asset in (SERVERS["Linux"], SPEC_SERVERS["Linux"], BUNDLED_SERVERS["Linux"]):
        (destination/"llama-server").chmod(0o700)
