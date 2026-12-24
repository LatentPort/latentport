"""Build or locate the LPTune-enabled Basalt binary and serve a compatible Qwen pack."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from . import _assets as assets
from . import bundle

REVISION = "3cd814327c4cde57ce00bd5ddaaeeae29335cd0c"
SOURCE = "https://github.com/jesdga95/basalt.git"
PACK = assets.Asset(
    "https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/"
    "e986e975935d96b01f491dd9f9bf4ca9dce112d5/Qwen4-35B-A3B-NVFP4.basalt",
    34384266513,
    "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0",
)
DENSE_PACK = assets.Asset(
    "https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/"
    "531b0d26ccfb8d144b46d81a4f6ed295e75098b9/Qwen3.8-27B-QUASAR-NVFP4.basalt",
    21149505930,
    "5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba",
)
PATCH = Path(__file__).with_name("basalt.patch")


def select_pack(model, dense=False):
    pack = DENSE_PACK if dense else PACK
    if model:
        path = Path(model).expanduser().absolute()
        if not path.is_file() or path.suffix.lower() != ".basalt":
            raise ValueError("Specify a local compatible .basalt pack with -m.")
        return path, False
    dest = assets.cache() / "models" / pack.name
    for root, depth in assets.model_roots():
        if not root.is_dir():
            continue
        for directory, children, files in os.walk(root):
            if len(Path(directory).relative_to(root).parts) >= depth:
                children.clear()
            for name in sorted(files, key=lambda n: (n != pack.name, n)):
                norm = name.lower().replace("_", "-")
                if (bundle.dense_model(norm) if dense else "qwen4-35b" in norm) and norm.endswith(".basalt"):
                    path = Path(directory) / name
                    if path == dest and path.stat().st_size != pack.size:
                        continue
                    if path.is_file():
                        return path.absolute(), False
    return dest, True


def _probe(exe, env):
    test = subprocess.run([str(exe), "--help"], capture_output=True,
                          timeout=30, env=env)
    help_text = test.stdout + test.stderr
    return test.returncode == 0 and b"--lptune-file" in help_text and b"prompt caching, one edit" in help_text and b"Qwen3.8-27B" in help_text


def _compiler_env(env):
    if os.name != "nt" or shutil.which("cl", path=env.get("PATH")):
        return env
    finder = Path(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not finder.is_file():
        raise RuntimeError("Install Visual Studio C++ Build Tools with MSVC 14.44 and Windows SDK.")
    root = subprocess.check_output([str(finder), "-latest", "-prerelease", "-products", "*",
                                    "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                    "-property", "installationPath"], text=True).strip()
    vc = Path(root) / "VC"
    bat = vc / "Auxiliary/Build/vcvars64.bat"
    if not root or not bat.is_file():
        raise RuntimeError("Visual Studio x64 C++ build tools were not found.")
    version = " -vcvars_ver=14.44" if list((vc / "Tools/MSVC").glob("14.44.*")) else ""
    # Pass the install path as an environment value. Only the VS toolset setup runs in cmd.
    setup = subprocess.check_output(
        'cmd.exe /d /u /s /c "call "%LPTUNE_VCVARS%"' + version + ' >nul && set"',
        executable=env.get("COMSPEC", "cmd.exe"),
        env=dict(env, LPTUNE_VCVARS=str(bat))).decode("utf-16le")
    result = {k.upper(): v for k, v in env.items()}
    for line in setup.splitlines():
        key, _, value = line.partition("=")
        if key:
            result[key.upper()] = value
    return result


def _build(root, env):
    build_env = _compiler_env(env)
    for tool in ("git", "cmake", "ninja", "nvcc"):
        if not shutil.which(tool, path=build_env.get("PATH")):
            raise RuntimeError(f"The Basalt source build requires {tool}. Install it or set LPTUNE_BASALT_BIN.")
    root.mkdir(parents=True, exist_ok=True)

    def call(*cmd):
        subprocess.run(cmd, cwd=root, env=build_env, check=True)

    if not (root / ".git").exists():
        call("git", "init", "--quiet")
    if not (root / ".git/lptune-applied").exists():
        call("git", "fetch", "--depth=1", "--no-tags", SOURCE, REVISION)
        call("git", "checkout", "--detach", REVISION)
        call("git", "apply", "--ignore-space-change", str(PATCH.resolve()))
        (root / ".git/lptune-applied").write_text(REVISION, encoding="ascii")
    call("cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
         "-DBASALT_MODELS=qwen4exp;qwen35", "-DBUILD_TESTING=OFF")
    call("cmake", "--build", "build", "--target", "basalt", "python_env",
         "-j", str(min(8, os.cpu_count() or 2)))


def binary(env, args):
    exe = "basalt.exe" if os.name == "nt" else "basalt"
    explicit = env.get("LPTUNE_BASALT_BIN")
    if explicit:
        path = Path(explicit).expanduser().absolute()
        if not path.is_file() or not _probe(path, env):
            raise RuntimeError("LPTUNE_BASALT_BIN must point to a Basalt executable built with the LPTune prompt cache patch.")
        return path
    key = REVISION[:12] + "-" + hashlib.sha256(PATCH.read_bytes()).hexdigest()[:12]
    root = assets.cache() / "basalt" / key
    path = root / "bin" / exe
    found = shutil.which(exe)
    if path.is_file() and (root / ".ready").is_file() and _probe(path, env):
        return path
    if found and _probe(Path(found), env):
        return Path(found).absolute()
    if args.dry_run and not args.check:
        print("First use will build the pinned Basalt backend locally with CMake, Ninja and CUDA 13.")
        return path
    assets.confirm("Build Basalt with LPTune in the private runtime cache from pinned source "
                   "(Git, CMake, Ninja, CUDA 13 and a C++ compiler required).", args.yes)
    _build(root, env)
    if not _probe(path, env):
        raise RuntimeError("Built Basalt binary failed the LPTune capability check.")
    (root / ".ready").write_text(key, encoding="ascii")
    return path


def launch(args, env, run):
    exe = binary(env, args)
    print("Basalt:", exe, flush=True)
    if args.check:
        subprocess.run([str(exe), "serve", "--help"], env=env, check=True, stdout=subprocess.DEVNULL)
        print("Basalt server and LPTune flags verified.")
        return 0
    dense = getattr(args,"dense",False)
    pack = DENSE_PACK if dense else PACK
    reader = bundle.resolve_dense if dense else bundle.resolve
    model, missing = select_pack(args.model, dense)
    print("Pack:", model, f"({pack.size/1e9:.1f} GB download)" if missing else "(local)", flush=True)
    if args.dry_run:
        return 0
    flags = ["--lptune", "--lptune-strength", str(args.strength)]
    if args.strength:
        try:
            directory = reader(offline=True)
        except FileNotFoundError:
            assets.confirm("LPTune adapter.", args.yes)
            directory = reader()
        flags += ["--lptune-file", str(directory / bundle.FILE)]
    if missing:
        assets.confirm(f"Download {pack.name} ({pack.size/1e9:.1f} GB) from Hugging Face.", args.yes)
        assets.fetch(pack, model)
    return run(args, [str(exe), "serve", "--model", str(model), "--alias", "qwen38" if dense else "qwen4",
                      "--host", "127.0.0.1", "--port", str(args.port), *flags], env)
