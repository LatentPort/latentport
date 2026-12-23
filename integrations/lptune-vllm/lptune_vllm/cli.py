"""vLLM general plugin and optional diagnostics. vLLM owns its console script."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
from .bundle import ADAPTER, BASE, REVISION, DIGEST, resolve, validate_strength

VERSIONS={"0.1.dev26393+gf247de72b"}
WORKER="lptune_vllm.worker.LPTuneWorker"
NVFP4 = "nvidia/Qwen4-35B-A3B-NVFP4"
REVISIONS = {BASE: REVISION, NVFP4: "00b1f612ea8c24739c2fc38d010d92ce54349e22"}


def build_args(args, version):
    flags=[v.split("=",1)[0].replace("_","-") for v in args]
    if "--lptune" not in flags:
        if "--lptune-strength" in flags:
            raise ValueError("--lptune-strength requires --lptune")
        return args
    if len(args)<2 or args[0]!="serve" or args[1] not in REVISIONS:
        raise ValueError("LPTune requires a supported Qwen4 checkpoint. Expected "+", ".join(REVISIONS))
    revision = REVISIONS[args[1]]
    if version not in VERSIONS:
        raise ValueError(f"vLLM {version} is unsupported. Use the pinned Qwen4 LPTune image.")
    for flag in ("--lptune","--lptune-strength","--additional-config","--revision","--tokenizer-revision"):
        if flags.count(flag)>1:
            raise ValueError("Duplicate "+flag)
    bad={"--worker-cls","--worker-extension-cls","--enable-prefix-caching","--speculative-config",
         "--enable-lora","--hf-overrides","--model-impl","--tokenizer","--config","--quantization",
         "-q","--model","--model-loader-extra-config","--load-format","--no-enforce-eager","--kv-transfer-config"}
    if bad.intersection(flags):
        raise ValueError("Incompatible option "+sorted(bad.intersection(flags))[0])
    parser=argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--lptune",required=True)
    parser.add_argument("--lptune-strength", "--lptune_strength", default=1.0)
    parser.add_argument("--additional-config","--additional_config",default="{}")
    parser.add_argument("--revision",default=revision)
    parser.add_argument("--tokenizer-revision","--tokenizer_revision",default=revision)
    for name,short in (("tensor-parallel-size","-tp"),("pipeline-parallel-size","-pp"),
                       ("data-parallel-size","-dp"),("max-num-seqs",None)):
        parser.add_argument(*(["--"+name,"--"+name.replace("-","_")]+([short] if short else [])),type=int,default=1)
    opt,rest=parser.parse_known_args(args)
    if opt.revision!=revision or opt.tokenizer_revision!=revision:
        raise ValueError("LPTune requires pinned Qwen4 model and tokenizer revisions")
    if (opt.tensor_parallel_size,opt.pipeline_parallel_size,opt.data_parallel_size,opt.max_num_seqs)!=(1,1,1,1):
        raise ValueError("This build supports a single GPU and a single active sequence")
    cfg=json.loads(opt.additional_config)
    if not isinstance(cfg,dict) or "lptune" in cfg:
        raise ValueError("Expected --additional-config object without reserved lptune key")
    strength = validate_strength(opt.lptune_strength)
    directory=resolve(opt.lptune)
    cfg["lptune"]={"path":str(directory),"sha256":DIGEST, "strength":strength}
    rest+=["--worker-cls",WORKER,"--additional-config",json.dumps(cfg),"--revision",revision,
           "--tokenizer-revision",revision,"--max-num-seqs","1"]
    if args[1] == NVFP4 and "--engram-config" not in flags:
        rest += ["--engram-config", '{"cpu_offload":false,"disk_offload":false}']
    for name in ("--enforce-eager","--no-enable-prefix-caching","--enable-auto-tool-choice"):
        if name not in flags:
            rest.append(name)
    for flag in ("--tool-call-parser","--reasoning-parser"):
        if flag not in flags:
            rest+=[flag,"qwen4"]
    return rest


def register():
    """Called during parser construction on the pinned vLLM release, before parse_args.

    Workers and non-CLI callers also load general plugins. Only the serve CLI
    opts in. Once consumed, the flag is absent on any subsequent plugin load.
    """
    if not sys.argv or sys.argv[1:2] != ["serve"]:
        return
    entry = Path(sys.argv[0])
    if entry.name != "vllm" and entry.parts[-4:] != ("vllm", "entrypoints", "cli", "main.py"):
        return
    args = sys.argv[1:]
    if "--help" in args or "-h" in args:
        print(f"  --lptune ID|DIR     Load {ADAPTER}, one GPU and one sequence.\n  --lptune-strength N    Scale the edit (default 1.0, zero disables it).", flush=True)
    if not any(a.split("=", 1)[0].replace("_","-") in ("--lptune","--lptune-strength") for a in args):
        return
    try:
        argv=build_args(args,md.version("vllm"))
    except (md.PackageNotFoundError,ValueError,OSError) as exc:
        raise SystemExit(f"LPTune startup failed. {exc}") from exc
    os.environ["VLLM_USE_RUST_FRONTEND"]="0"
    sys.argv[1:] = argv
    print(f"Selected {ADAPTER}. Single sequence, eager execution, prefix sharing disabled.",
          file=sys.stderr, flush=True)


def main():
    argv=sys.argv[1:]
    if argv==["doctor"]:
        v=md.version("vllm")
        resolve(offline=True)
        print(json.dumps(dict(vllm=v,compatible=v in VERSIONS,adapter=ADAPTER,sha256=DIGEST)))
        raise SystemExit(int(v not in VERSIONS))
    if argv[:2]==["run","vllm"]:
        os.execv(sys.executable,[sys.executable,"-m","vllm.entrypoints.cli.main",*argv[2:]])
    raise SystemExit("Usage: lptune doctor | run vllm serve MODEL [--lptune ID]")


if __name__=="__main__":
    main()
