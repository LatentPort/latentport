"""vLLM general plugin and optional diagnostics. vLLM owns its console script."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
from .bundle import DENSE, DENSE_BASE, DENSE_REVISION, DENSE_NV, DENSE_NV_REVISION, DENSE_DIGEST, resolve_dense, dense_model
from .bundle import ADAPTER, BASE, REVISION, DIGEST, resolve, validate_strength

VERSIONS={"0.1.dev26393+gf247de72b"}
WORKER=__package__+".worker.LPTuneWorker"
NVFP4 = "nvidia/Qwen4-35B-A3B-NVFP4"
REVISIONS = {DENSE_BASE: DENSE_REVISION, DENSE_NV: DENSE_NV_REVISION, BASE: REVISION, NVFP4: "00b1f612ea8c24739c2fc38d010d92ce54349e22"}


def speculative_args(raw):
    """Normalize the public DFlash2 spelling to vLLM's checkpoint-selected method."""
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or cfg.get("method") not in ("mtp", "dflash", "dflash2"):
        raise ValueError("LPTune supports only MTP and DFlash2 speculation")
    if cfg["method"] != "mtp":
        if not isinstance(cfg.get("model"), str) or not cfg["model"].strip():
            raise ValueError("DFlash2 requires a matching draft model")
        cfg["method"] = "dflash"
    n = cfg.get("num_speculative_tokens")
    if type(n) is not int or n <= 0:
        raise ValueError("Specify a positive integer num_speculative_tokens")
    if (cfg.get("rejection_sample_method") == "synthetic" or cfg.get("enable_adaptive_verification")
            or cfg.get("prefill_context_kv_only") or cfg.get("draft_tensor_parallel_size", 1) != 1):
        raise ValueError("LPTune requires single-GPU, non-synthetic, fixed-budget verification")
    return ["--speculative-config", json.dumps(cfg)]


def build_args(args, version):
    flags=[v.split("=",1)[0].replace("_","-") for v in args]
    if "--lptune" not in flags:
        if "--lptune-strength" in flags:
            raise ValueError("--lptune-strength requires --lptune")
        return args
    if len(args)<2 or args[0]!="serve" or not args[1] or args[1].startswith("-"):
        raise ValueError("Specify a Qwen4-35B or Qwen3.8-27B model path or Hub repository")
    revision = REVISIONS.get(args[1]) if not Path(args[1]).exists() else None
    if version not in VERSIONS:
        raise ValueError(f"vLLM {version} is unsupported. Use the pinned Qwen4 LPTune image.")
    for flag in ("--lptune","--lptune-strength","--additional-config","--revision","--tokenizer-revision",
                 "--speculative-config"):
        if flags.count(flag)>1:
            raise ValueError("Duplicate "+flag)
    bad={"--worker-cls","--worker-extension-cls","--scheduler-cls","--async-scheduling",
         "--enable-lora","--hf-overrides","--model-impl","--config",
         "--model","--no-enforce-eager","--kv-transfer-config"}
    if bad.intersection(flags):
        raise ValueError("Incompatible option "+sorted(bad.intersection(flags))[0])
    parser=argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--lptune",required=True,nargs="?",const=ADAPTER)
    parser.add_argument("--lptune-strength", "--lptune_strength", default=1.0)
    parser.add_argument("--additional-config","--additional_config",default="{}")
    parser.add_argument("--speculative-config","--speculative_config")
    parser.add_argument("--revision",default=revision)
    parser.add_argument("--tokenizer-revision","--tokenizer_revision")
    for name,short in (("tensor-parallel-size","-tp"),("pipeline-parallel-size","-pp"),
                       ("data-parallel-size","-dp"),("max-num-seqs",None)):
        parser.add_argument(*(["--"+name,"--"+name.replace("-","_")]+([short] if short else [])),type=int,default=1)
    opt,rest=parser.parse_known_args(args)
    if opt.speculative_config is not None:
        rest += speculative_args(opt.speculative_config)
        if "--no-async-scheduling" not in flags:
            rest.append("--no-async-scheduling")
    if opt.tokenizer_revision is None and "--tokenizer" not in flags:
        opt.tokenizer_revision = opt.revision
    if (opt.tensor_parallel_size,opt.pipeline_parallel_size,opt.data_parallel_size,opt.max_num_seqs)!=(1,1,1,1):
        raise ValueError("This build supports a single GPU and a single active sequence")
    cfg=json.loads(opt.additional_config)
    if not isinstance(cfg,dict) or "lptune" in cfg:
        raise ValueError("Expected --additional-config object without reserved lptune key")
    strength = validate_strength(opt.lptune_strength)
    bare = any(arg == "--lptune" and (i+1 == len(args) or args[i+1].startswith("-"))
               for i,arg in enumerate(args))
    dense = (opt.lptune in (DENSE, DENSE.replace("27b-", "27B-")) or
             (opt.lptune != ADAPTER and dense_model(opt.lptune)) or
             (bare and dense_model(args[1])))
    adapter = DENSE if dense else ADAPTER
    reader = resolve_dense if dense else resolve
    if bare:
        opt.lptune = adapter
        # Never implicitly trust a derivative's Python code.
        if (revision and opt.revision == opt.tokenizer_revision == revision
                and not {"--code-revision","--no-trust-remote-code","--tokenizer"}.intersection(flags)):
            rest.extend(["--code-revision",revision])
            if "--trust-remote-code" not in flags:
                rest.append("--trust-remote-code")
        if __package__=="lptune._vllm" and not os.getenv("LPTUNE_LAUNCH_CONFIRMED"):
            from ..serve import confirm_model
            try:
                reader(adapter,offline=True)
                need_adapter=False
            except FileNotFoundError:
                need_adapter=True
            confirm_model(args[1],opt.revision,os.getenv("LPTUNE_YES")=="1",plugin=need_adapter)
    if "--mamba-ssm-cache-dtype" not in flags:
        rest.extend(["--mamba-ssm-cache-dtype","float32"])
    directory=reader(opt.lptune)
    cfg["lptune"]={"path":str(directory),"sha256":DENSE_DIGEST if dense else DIGEST, "strength":strength}
    rest+=["--worker-cls",WORKER,"--additional-config",json.dumps(cfg),"--max-num-seqs","1"]
    if opt.revision:
        rest+=["--revision",opt.revision]
    if opt.tokenizer_revision:
        rest+=["--tokenizer-revision",opt.tokenizer_revision]
    if not dense and "--engram-config" not in flags:
        rest += ["--engram-config", '{"cpu_offload":false,"disk_offload":false}']
    if "--enable-prefix-caching" in flags and "--no-enable-prefix-caching" in flags:
        raise ValueError("Conflicting prefix cache options")
    if "--no-enable-prefix-caching" not in flags:
        if "--enable-prefix-caching" not in flags:
            rest.append("--enable-prefix-caching")
        rest += ["--scheduler-cls", __package__+".scheduler.LPTuneScheduler"]
        if "--no-async-scheduling" not in rest:
            rest.append("--no-async-scheduling")
    if "--enforce-eager" not in flags:
        rest.append("--enforce-eager")
    if "--skip-tokenizer-init" in flags:
        return rest
    if "--enable-auto-tool-choice" not in flags:
        rest.append("--enable-auto-tool-choice")
    for flag in ("--tool-call-parser","--reasoning-parser"):
        if flag not in flags:
            rest += [flag, ("qwen3_coder" if flag == "--tool-call-parser" else "qwen3") if dense else "qwen4"]
    return rest


def configure_target(argv):
    if "--speculative-config" in argv and "--additional-config" in argv:
        spec = json.loads(argv[argv.index("--speculative-config")+1])
        config = json.loads(argv[argv.index("--additional-config")+1])
        if spec.get("method") == "dflash" and config.get("lptune", {}).get("sha256") == DIGEST:
            from .qwen4 import register_config
            register_config()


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
        print(f"  --lptune [ID|DIR]     Load matching LPTune adapter, one GPU and one sequence.\n  --lptune-strength N    Scale the edit (default 1.0, zero disables it).", flush=True)
    if not any(a.split("=", 1)[0].replace("_","-") in ("--lptune","--lptune-strength") for a in args):
        return
    try:
        argv=build_args(args,md.version("vllm"))
    except (md.PackageNotFoundError,ValueError,OSError) as exc:
        raise SystemExit(f"LPTune startup failed. {exc}") from exc
    os.environ["VLLM_USE_RUST_FRONTEND"]="0"
    sys.argv[1:] = argv
    configure_target(argv)
    print(f"Selected LPTune. Single sequence, eager execution, isolated decode state.",
          file=sys.stderr, flush=True)


def main():
    argv=sys.argv[1:]
    if argv==["doctor"]:
        v=md.version("vllm")
        dense = os.getenv("LPTUNE_PROFILE") == "qwen38"
        (resolve_dense if dense else resolve)(offline=True)
        print(json.dumps(dict(vllm=v,compatible=v in VERSIONS,adapter=DENSE if dense else ADAPTER,sha256=DENSE_DIGEST if dense else DIGEST)))
        raise SystemExit(int(v not in VERSIONS))
    if argv[:2]==["run","vllm"]:
        # The private launcher stages source files without entry-point metadata.
        # Consume --lptune here, before vLLM discovers any installed plugins.
        args = build_args(argv[2:], md.version("vllm"))
        os.environ["VLLM_USE_RUST_FRONTEND"]="0"
        sys.argv = ["vllm", *args]
        configure_target(args)
        from vllm.entrypoints.cli.main import main as serve
        return serve()
    raise SystemExit("Usage: lptune doctor | run vllm serve MODEL [--lptune ID]")


if __name__=="__main__":
    main()
