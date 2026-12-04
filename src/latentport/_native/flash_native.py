"""Install the pinned upstream runtime used by Flash-Next GGUF."""
from pathlib import Path
import platform
import tarfile
import tempfile
import zipfile

from .._downloads import download
from ..errors import CapabilityError
from ..hub import bulk_home


_BASE = "https://github.com/ggml-org/llama.cpp/releases/download/"
_PACKAGES = {
    "Windows": ("llama-b12503-bin-win-cpu-x64.zip", 25521102,
                "64bee9b6fece8e66c665c40290cbb84706af23c670041d024b56a71a39859d77"),
    "Linux": ("llama-b12503-bin-ubuntu-x64.tar.gz", 23784463,
              "0d585f8a78ffdfdc4f6303a089aaa1379c15323b33483b6548c85c774a376a9d"),
}
_QWEN4_PACKAGES = {
    "Windows": ("llama-b12973-bin-win-cpu-x64.zip", 25598826,
                "617e10f8d9ad0029660fa2507c330e2141f98fb29c8712af6f4e4af7a2b3785f"),
    "Linux": ("llama-b12973-bin-ubuntu-x64.tar.gz", 23770836,
              "ab43171d0d7abe93d89c5eb87f4e0979ed1f576a151e60ffda3562d6fd347b04"),
}


def flash_library_path(options, *, qwen4=False):
    if options.library is not None:
        return Path(options.library).expanduser().resolve(strict=True)
    system = platform.system()
    packages = _QWEN4_PACKAGES if qwen4 else _PACKAGES
    build = "b12973" if qwen4 else "b12503"
    if system not in packages or platform.machine().lower() not in ("amd64", "x86_64"):
        raise CapabilityError("Pinned native GGUF distributions are available for Windows and Linux x64")
    filename, length, checksum = packages[system]
    library = "llama.dll" if system == "Windows" else "libllama.so"
    parent = bulk_home() / "native" / ("qwen4-" + build if qwen4 else "flash-" + build)
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / checksum
    present = tuple(destination.rglob(library))
    if len(present) == 1 and present[0].is_file():
        return present[0]
    archive = download({"url": _BASE + build + "/" + filename, "name": filename, "bytes": length, "sha256": checksum})
    if archive.stat().st_size != length:
        raise CapabilityError("Native GGUF runtime archive has the wrong size")
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        stage = Path(temporary) / "runtime"
        stage.mkdir()
        if system == "Windows":
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(stage)
        else:
            with tarfile.open(archive, "r:gz") as bundle:
                bundle.extractall(stage, filter="data")
        files = tuple(stage.rglob(library))
        if len(files) != 1 or not files[0].is_file():
            raise CapabilityError("The pinned native GGUF distribution lacks its main library")
        relative = files[0].relative_to(stage)
        try:
            stage.rename(destination)
        except OSError:
            if not (destination / relative).is_file():
                raise
    return destination / relative
