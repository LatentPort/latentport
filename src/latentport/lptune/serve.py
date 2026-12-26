"""Two-command, user-local Qwen serving. No torch or CUDA imports at install time."""
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import _assets as assets
from . import bundle
from .bundle import ADAPTER, BASE, REVISION, validate_strength

VLLM = "0.1.dev26393+gf247de72b"
NV_MODEL = "nvidia/Qwen4-35B-A3B-NVFP4"
NV_REV = "00b1f612ea8c24739c2fc38d010d92ce54349e22"
VLLM_BASE = "vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"


def gpus():
    try:
        output = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,name,compute_cap,memory.free,memory.total,uuid",
            "--format=csv,noheader,nounits"], text=True, timeout=15, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("No usable NVIDIA driver. Check that nvidia-smi works in this terminal.") from exc
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if visible is None else visible.replace(" ", "").split(",")
    devices = []
    for index, name, cc, free, total, uuid in csv.reader(output.splitlines(), skipinitialspace=True):
        if allowed is not None and not any(s and (s == index or uuid.startswith(s)) for s in allowed):
            continue
        devices.append(dict(name=name, index=index, cc=float(cc), free=int(free), total=int(total), uuid=uuid))
    if not devices:
        raise RuntimeError("No visible NVIDIA GPU. Check CUDA_VISIBLE_DEVICES.")
    return devices


def choose(devices, system, requested):
    if system not in ("Windows", "Linux") or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("The prebuilt runtimes require Windows or Linux x64 with an NVIDIA GPU.")
    if requested == "basalt":
        eligible = [gpu for gpu in devices if gpu["cc"] == 12.0]
        if not eligible:
            raise RuntimeError("Basalt requires a Blackwell SM120 GPU on Windows or Linux x64.")
        return max(eligible, key=lambda gpu: gpu["free"]), "basalt"
    candidates = []
    for gpu in devices:
        cpp = gpu["cc"] == 12.0 if system == "Windows" else gpu["cc"] >= 8.9
        if requested != "vllm" and cpp:
            candidates.append((gpu, "llama.cpp"))
        if requested != "llama.cpp" and system == "Linux" and gpu["cc"] >= 8.9:
            candidates.append((gpu, "vllm"))
    if not candidates:
        raise RuntimeError(f"No compatible {requested} build for {system} on {devices[0]['name']}. "
                           "Use Linux with an Ada or newer NVIDIA GPU, or Windows with SM120.")
    return max(candidates, key=lambda item: (item[0]["free"],item[1]=="llama.cpp"))


def cuda_assets(system):
    if system == "Windows":
        needed = ["cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"]
        if all(any(Path(folder,lib).is_file() for folder in os.get_exec_path() if os.path.isabs(folder)) for lib in needed):
            return []
    else:
        probe = subprocess.run([sys.executable, "-c",
            "import ctypes; [ctypes.CDLL(f) for f in ('libcudart.so.13','libcublasLt.so.13','libcublas.so.13')]"],
            stderr=subprocess.DEVNULL)
        if not probe.returncode:
            return []
    return list(assets.LIBS[system])


def confirm_model(repo, revision, yes=False, *, docker=False, plugin=False):
    local = Path(repo).expanduser().exists()
    snapshot = assets.hf_cache()/("models--"+repo.replace("/","--"))/"snapshots"/(revision or "main")
    pending = []
    index = snapshot/"model.safetensors.index.json"
    try:
        names = set(json.loads(index.read_bytes())["weight_map"].values())
        complete = bool(names) and all((snapshot/name).is_file() for name in names)
    except (OSError, ValueError, KeyError, TypeError):
        complete = False
    if not local and not complete:
        pending.append(f"{repo} from Hugging Face" + (" (~47 GB)" if repo == NV_MODEL else " (~22 GB)" if repo == bundle.DENSE_NV else ""))
    if docker:
        pending.append("pinned vLLM Docker image")
    if plugin:
        pending.append("LPTune adapter")
    if pending:
        assets.confirm("Missing files: "+", ".join(pending)+".", yes)


def opencode(port, location=None, *, name="qwen4"):
    """Add a provider only when requested. Never replace an existing provider or default model."""
    root = Path(os.getenv("XDG_CONFIG_HOME") or Path.home()/".config")/"opencode"
    file = Path(location) if location else root/"opencode.json"
    alternate = file.with_suffix(".jsonc")
    if file.is_symlink() or alternate.exists():
        raise ValueError(f"Existing link or JSONC config preserved. Set the OpenCode endpoint manually to http://127.0.0.1:{port}/v1")
    file.parent.mkdir(parents=True, exist_ok=True)
    original = file.read_bytes() if file.exists() else None
    try:
        config = json.loads(original) if original is not None else {"$schema":"https://opencode.ai/config.json"}
    except ValueError as exc:
        raise ValueError(f"Could not parse {file}. Left it unchanged.") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Unexpected OpenCode configuration at {file}. Left it unchanged.")
    modern = "providers" in config
    if "provider" not in config and not modern and shutil.which("opencode"):
        try:
            text = subprocess.check_output([shutil.which("opencode"),"--version"],text=True,timeout=8,stderr=subprocess.DEVNULL)
            modern = int(text.strip().lstrip("v").split(".")[0]) >= 2
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    key = "providers" if modern else "provider"
    if not isinstance(config.setdefault(key, {}),dict):
        raise ValueError(f"Unexpected OpenCode configuration at {file}. Left it unchanged.")
    provider = {"npm":"@ai-sdk/openai-compatible", "name":"LPTune",
                "options":{"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey":"local"},
                "models":{name:{"name":("Qwen3.8-27B" if name=="qwen38" else "Qwen4")+" with LPTune"}}}
    if modern:
        provider = {"package":"@opencode/ai/providers/openai-compatible",
                    "settings":{"baseURL":f"http://127.0.0.1:{port}/v1","apiKey":"local"},
                    "models":{name:{"modelID":name}}}
    providers = config[key]
    if "lptune" in providers:
        if providers["lptune"] != provider:
            raise ValueError(f"The lptune provider in {file} has different settings. Left it unchanged.")
    else:
        providers["lptune"] = provider
        with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
            staged = Path(tmp)/"opencode.json"
            staged.write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n",encoding="utf8")
            staged.chmod(0o600)
            if original is not None:
                if file.read_bytes()!=original:
                    raise RuntimeError("OpenCode settings changed during setup. Retry.")
                backup = file.with_suffix(".json.lptune-backup")
                with backup.open("xb") as out:
                    backup.chmod(0o600)
                    out.write(original)
            elif file.exists():
                raise RuntimeError("OpenCode settings changed during setup. Retry.")
            staged.replace(file)
    print(f"OpenCode provider ready. Select lptune/{name} with /models.", flush=True)


def run(args, command, env):
    alias = "qwen38" if getattr(args,"dense",False) else "qwen4"
    if args.opencode:
        opencode(args.port, name=alias)
    print(f"Starting LPTune at http://127.0.0.1:{args.port}/v1  |  model {alias}  |  strength {args.strength:g}",flush=True)
    return subprocess.call(command, env=env)


def draft_options(args, backend, docker=False):
    method = getattr(args, "spec", None)
    model = getattr(args, "draft_model", None)
    count = getattr(args, "draft_tokens", None)
    if not method:
        if model is not None or count is not None:
            raise ValueError("--draft-model and --draft-tokens require --spec")
        return []
    if backend not in ("llama.cpp", "vllm"):
        raise ValueError("--spec is available with llama.cpp and vLLM")
    if count is None:
        count = 7 if method == "dflash2" else 1
    if count <= 0:
        raise ValueError("--draft-tokens must be positive")
    if method == "dflash2" and not model:
        raise ValueError("--spec dflash2 requires --draft-model")
    path = Path(model).expanduser().resolve() if model else None
    if backend == "llama.cpp":
        flags = ["--spec-type", "draft-" + method, "--spec-draft-n-max", str(count)]
        if path:
            if not path.is_file() or path.suffix.lower() != ".gguf":
                raise ValueError("llama.cpp requires a matching draft GGUF file")
            flags += ["--spec-draft-model", str(path)]
        return flags
    cfg = {"method": "dflash" if method == "dflash2" else "mtp", "num_speculative_tokens": count}
    if path:
        if not (path / "config.json").is_file() or (docker and any(c in str(path) for c in ":,")):
            raise ValueError("Use a local vLLM draft directory containing config.json")
        cfg["model"] = "/opt/draft" if docker else str(path)
    return ["--speculative-config", json.dumps(cfg)]


def cpp(args, gpu, system, env):
    dense = getattr(args,"dense",False)
    speculation = draft_options(args, "llama.cpp")
    override = getattr(args, "llama_server", None) or env.get("LPTUNE_LLAMA_BIN")
    external = Path(override).expanduser().resolve() if override else None
    if external and not external.is_file():
        raise ValueError("Missing LPTune llama-server executable")
    servers = assets.SPEC_SERVERS if speculation else assets.SERVERS
    server = None if external else servers[system]
    libs = cuda_assets(system)
    plan = None if args.check else assets.model_plan(assets.discover(args.model,gpu["free"]*2**20, dense=dense))
    missing = plan[1] if plan else []
    needed = sum(a.size for a in missing)
    model = f"{plan[0].name} and associated files, {needed/1e9:.2f} GB" if missing else ""
    if plan:
        print("Model:",plan[0],model or "(local)")
    if args.dry_run:
        print("CUDA runtime:", "automatic setup" if libs else "installed")
        if speculation:
            print("Speculation:", *speculation)
        return 0
    if plan and missing and gpu["free"]*2**20 < assets.model_bytes(plan):
        raise RuntimeError(f"The model files require {assets.model_bytes(plan)/1e9:.1f} GB plus context and workspace. "
                           "Use -m with a smaller compatible quant or free GPU memory. Run with --check to test the runtime alone.")
    previous = None if speculation else assets.BUNDLED_SERVERS[system]
    server, adapter = assets.prepare_runtime(server, previous, args.yes, model, libs, dense=dense)
    with tempfile.TemporaryDirectory(dir=assets.cache(),prefix="llama-") as folder:
        root = Path(folder)
        if server:
            assets.unpack(server,root)
        assets.stage_adapter(adapter, root/"cache"/"lptune"/(bundle.DENSE_DIGEST if dense else assets.DIGEST), dense=dense)
        for lib in libs:
            assets.unpack(lib,root/"cuda",libraries=True)
        if libs:
            key = "PATH" if system=="Windows" else "LD_LIBRARY_PATH"
            env[key] = os.pathsep.join(filter(None,(str(root/"cuda"),env.get(key))))
        env["LATENTPORT_HOME"] = str(root/"cache")
        exe = external or root/("llama-server.exe" if system=="Windows" else "llama-server")
        command = [str(exe),"--lptune",bundle.DENSE if dense else ADAPTER,"--lptune-strength",str(args.strength)]
        test = subprocess.run(command+["--help"], env=env, capture_output=True, timeout=60)
        if test.returncode or b"--lptune-strength" not in test.stdout:
            detail = test.stderr.decode(errors="replace").strip()[-350:]
            hint = "Check Visual C++ x64 runtime." if system=="Windows" else "Check OpenSSL 3, libgomp and your NVIDIA driver."
            raise RuntimeError(f"Server could not start ({test.returncode}). {hint} {detail}")
        if speculation and b"LPTune speculation:" not in test.stdout:
            raise RuntimeError("Rebuild llama-server with the LPTune speculative patch")
        if args.check:
            print("Verified llama.cpp, the adapter and strength support. No model loaded.")
            return 0
        first = assets.obtain(plan)
        command += ["-m",str(first),"-ngl","99","--lazy-mode","off","--load-mode","none",
                    "--fit","on",*([] if speculation else ["--override-tensor",".*=CUDA0"]),
                    "-np","1","-b","512","-ub","512",
                    "--jinja","--cache-ram","0",
                    "--host","127.0.0.1","--port",str(args.port),"--alias","qwen38" if dense else "qwen4"]
        return run(args,command+speculation+getattr(args,"extra",[]),env)


def local_vllm():
    try:
        return importlib.metadata.version("vllm")==VLLM
    except importlib.metadata.PackageNotFoundError:
        return False


def vllm_args(port, strength, container, model=NV_MODEL, revision=None, *, dense=False):
    dense = dense or bundle.dense_model(model)
    if revision is None:
        revision = {NV_MODEL: NV_REV, BASE: REVISION, bundle.DENSE_BASE: bundle.DENSE_REVISION, bundle.DENSE_NV: bundle.DENSE_NV_REVISION}.get(model)
    options = ["--trust-remote-code","--code-revision",revision] if revision and not dense else []
    return ["serve",model,"--lptune",bundle.DENSE if dense else ADAPTER,"--lptune-strength",str(strength),
            *options,"--language-model-only",
            "--enable-prompt-tokens-details","--max-model-len","auto","--max-num-batched-tokens","512",
            "--mamba-ssm-cache-dtype","float32","--cpu-offload-gb","0",
            "--gpu-memory-utilization","0.985","--served-model-name","qwen38" if dense else "qwen4",
            "--host","0.0.0.0" if container else "127.0.0.1","--port",str(8000 if container else port)]


def stage_spec_plugin(root):
    """Stage the current worker instead of downloading an older plugin wheel."""
    here = Path(__file__).resolve().parent
    worker = here / "_vllm"
    if worker.is_dir():
        # The standalone wheel uses package-relative imports.
        package = root / "lptune"
        target = package / "_vllm"
        package.mkdir()
        (package / "__init__.py").touch()
        entry = "lptune._vllm.cli"
    else:
        worker = here.parents[2] / "integrations" / "lptune-vllm" / "lptune_vllm"
        if not (worker / "worker.py").is_file():
            raise RuntimeError("Install the matching standalone lptune wheel for speculative vLLM serving")
        package = target = root / "lptune_vllm"
        entry = "lptune_vllm.cli"
    target.mkdir()
    for path in worker.glob("*.py"):
        shutil.copyfile(path, target / path.name)
    shutil.copyfile(here / "bundle.py", package / "bundle.py")
    return entry, package / "adapter"


def vllm(args, gpu, env):
    docker = not local_vllm()
    speculation = draft_options(args, "vllm", docker)
    print("Using the pinned vLLM Docker image." if docker else "Using your installed vLLM.")
    dense = getattr(args,"dense",False)
    model = args.model or (bundle.DENSE_NV if dense else NV_MODEL)
    local = Path(model).expanduser()
    if local.exists():
        local = local.absolute()
        if docker and any(c in str(local) for c in (":",",")):
            raise ValueError("Choose a Docker mount path without colons or commas.")
        model = ("/opt/model" if local.is_dir() else "/opt/model/"+local.name) if docker else str(local)
    elif re.fullmatch(r"[A-Za-z0-9_][\w.-]*(?:/[A-Za-z0-9_][\w.-]*)?",model):
        local = None
    else:
        raise ValueError("Use a local model directory or a Hugging Face repository ID.")
    revision = {NV_MODEL:NV_REV, BASE:REVISION, bundle.DENSE_BASE:bundle.DENSE_REVISION, bundle.DENSE_NV:bundle.DENSE_NV_REVISION}.get(model)
    print("Model:",local or model)
    if args.dry_run:
        if speculation:
            print("Speculation:", *speculation)
        return 0
    pull = False
    if docker:
        if not shutil.which("docker") or subprocess.call(["docker","info"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL):
            raise RuntimeError("Start Docker with NVIDIA GPU support, or use lptune serve qwen4 for llama.cpp.")
        pull = subprocess.call(["docker","image","inspect",VLLM_BASE],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)!=0
    if not args.check:
        confirm_model(str(local or model),revision,args.yes,docker=pull)
    elif pull:
        assets.confirm("The runtime check needs the pinned vLLM Docker image.",args.yes)
    plugin, adapter = assets.prepare_runtime(None if speculation else assets.PLUGIN,
                                             assets.BUNDLED_PLUGIN, args.yes, dense=dense)
    with tempfile.TemporaryDirectory(dir=assets.cache(),prefix="vllm-") as folder:
        root = Path(folder)
        if speculation:
            entry, destination = stage_spec_plugin(root)
        else:
            assets.unpack(plugin,root)
            entry, destination = "lptune_vllm.cli", root/"lptune_vllm"/"adapter"
        assets.stage_adapter(adapter, destination, dense=dense)
        flags = vllm_args(args.port,args.strength,docker,model,revision,dense=dense) + speculation
        if docker:
            if local:
                mount = f"{local}:{model}:ro"
            else:
                cache = assets.hf_cache()/("models--"+model.replace("/","--"))
                cache.mkdir(parents=True,exist_ok=True)
                mount = f"{cache.absolute()}:/tmp/hf/hub/{cache.name}"
            base = ["docker","run","--rm","--gpus","device="+gpu["uuid"],"--shm-size=5g",
                    "-p",f"127.0.0.1:{args.port}:8000","--user",f"{os.getuid()}:{os.getgid()}",
                    "-v",f"{root}:/opt/lptune:ro","-v",mount,
                    "-e","HOME=/tmp","-e","HF_HOME=/tmp/hf","-e","PYTHONPATH=/opt/lptune",
                    "-e","VLLM_NO_USAGE_STATS=1","--entrypoint","python3",VLLM_BASE]
            if speculation and args.draft_model:
                base[2:2] = ["-v", str(Path(args.draft_model).expanduser().resolve()) + ":/opt/draft:ro"]
        else:
            base = [sys.executable]
            env["PYTHONPATH"] = os.pathsep.join(filter(None,(str(root),env.get("PYTHONPATH"))))
            if "VLLM_PLUGINS" in env:
                env["VLLM_PLUGINS"] += ",lptune"
        if dense:
            env["LPTUNE_PROFILE"]="qwen38"
            if docker:
                base[2:2] = ["-e", "LPTUNE_PROFILE=qwen38"]
        env["LPTUNE_LAUNCH_CONFIRMED"]="1"
        if args.check:
            return subprocess.call(base+["-m",entry,"doctor"],env=env)
        if revision and not dense:
            print("Using pinned Qwen4 tokenizer code.",flush=True)
        module = [entry,"run","vllm"] if speculation else ["vllm.entrypoints.cli.main"]
        return run(args,base+["-m",*module,*flags],env)


def add_arguments(parser):
    parser.add_argument("target",choices=["qwen4","qwen38","llama.cpp","vllm","basalt"],help="qwen4 or qwen38 selects a compatible backend")
    parser.add_argument("--runtime",choices=["llama.cpp","vllm","basalt"],help="select a specific backend")
    parser.add_argument("--spec", choices=["dflash2", "mtp"], help="opt in to speculative decoding")
    parser.add_argument("--draft-model", help="matching local draft GGUF or vLLM model directory")
    parser.add_argument("--draft-tokens", type=int, help="maximum proposals (DFlash2 7, MTP 1)")
    parser.add_argument("--llama-server", help="path to a locally built LPTune llama-server")
    parser.add_argument("--model","-m",help="Qwen4-35B or Qwen3.8-27B GGUF file, .basalt pack, model directory or vLLM Hub ID")
    parser.add_argument("--lptune-strength","--strength",dest="strength",type=validate_strength,default=1.0)
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--yes","-y",action="store_true",help="approve required downloads")
    parser.add_argument("--dry-run",action="store_true",help="show GPU and model selection without downloads")
    parser.add_argument("--check",action="store_true",help="install and check the runtime without loading base weights")
    parser.add_argument("--opencode",action="store_true",help="add a local OpenCode provider without changing the default")


def serve(args):
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    if args.target not in ("qwen4","qwen38") and args.runtime and args.runtime!=args.target:
        raise ValueError("Conflicting runtime selections.")
    system = platform.system()
    args.dense = (args.target == "qwen38" or bool(args.model and bundle.dense_model(args.model)) or
                  getattr(args,"lptune",None) in (bundle.DENSE,bundle.DENSE.replace("27b-","27B-")))
    if args.model and args.model.lower().endswith(".gguf") and Path(args.model).expanduser().is_file():
        try:
            meta = assets.gguf_header(assets.model_files(Path(args.model).expanduser())[0])
            arch = meta.get("general.architecture","")
            args.dense |= arch.startswith("qwen35") and meta.get(arch+".embedding_length")==5120
        except (ValueError, OSError):
            pass
    requested = args.runtime or ("qwen4" if args.target == "qwen38" else args.target)
    if requested=="qwen4" and args.model:
        location = Path(args.model).expanduser()
        if location.suffix.lower() == ".basalt":
            requested = "basalt"
        elif ((location.is_dir() and (location/"config.json").is_file()
             and not any(location.glob("*.gguf"))) or
                (not location.exists() and re.fullmatch(r"[\w.-]+/[\w.-]+",args.model)
                 and not args.model.lower().endswith(".gguf"))):
            requested="vllm"
    gpu,backend = choose(gpus(),system,requested)
    if backend == "basalt":
        draft_options(args, backend)
    if backend != "llama.cpp" and getattr(args, "llama_server", None):
        raise ValueError("--llama-server requires the llama.cpp runtime")
    print(f"{gpu['name']}: {gpu['free']/1024:.1f} GiB free of {gpu['total']/1024:.1f} GiB. Selected {backend}.",flush=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu["uuid"])
    if backend == "basalt":
        from .basalt import launch
        return launch(args,env,run)
    return (cpp(args,gpu,system,env) if backend=="llama.cpp" else vllm(args,gpu,env))
