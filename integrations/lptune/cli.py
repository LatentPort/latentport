"""LPTune CLI and opt-in llama-server dispatcher."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .bundle import DENSE, ADAPTER
from .serve import add_arguments, serve, opencode, gpus, choose, platform


def command_link(remove=False):
    # Never register an unconditional llama-server script in pip. That could replace
    # an existing executable in the same environment.
    here = Path(sys.argv[0]).absolute().parent
    suffix = ".exe" if os.name == "nt" else ""
    src = here/("lptune-llama-server"+suffix)
    if not src.is_file():
        raise RuntimeError("Run the pip-installed lptune command, or use lptune serve qwen4 directly.")
    target = here/("llama-server"+suffix)
    if target.is_symlink() or target.exists():
        if not target.is_file() or not target.samefile(src):
            raise RuntimeError(f"Preserved {target}. Use lptune-llama-server with --lptune instead.")
        if remove:
            target.unlink()
            print("Removed the LPTune launcher.")
            return 0
    elif remove:
        return 0
    elif os.name=="nt":
        os.link(src, target)
    else:
        target.symlink_to(src.name)
    selected = shutil.which("llama-server")
    if not selected or not Path(selected).samefile(src):
        print(f"Another command has priority. Use {target} or lptune-llama-server.")
    else:
        print("Ready. Run llama-server -m model.gguf --lptune")
    return 0


def dispatch(argv):
    if not any(x.split("=",1)[0]=="--lptune" for x in argv):
        own = Path(sys.argv[0]).resolve()
        for directory in os.get_exec_path():
            if not os.path.isabs(directory):
                continue
            found = shutil.which("llama-server",path=directory)
            if not found or Path(found).samefile(own):
                continue
            peer = Path(found).with_name("lptune-llama-server"+Path(found).suffix)
            if peer.exists() and peer.samefile(found):
                continue
            return subprocess.call([found,*argv])
        raise RuntimeError("No other llama-server found. To enable LPTune, add --lptune.")
    parser = argparse.ArgumentParser(prog="llama-server",allow_abbrev=False)
    add_arguments(parser)
    parser.add_argument("--lptune",nargs="?",const=ADAPTER,choices=[ADAPTER,DENSE,DENSE.replace("27b-","27B-"),ADAPTER.replace("35b-","35B-")])
    parser.add_argument("-ngl","--n-gpu-layers",choices=["99","all","auto"],default="99")
    parser.add_argument("--host",choices=["127.0.0.1","localhost"],default="127.0.0.1")
    args,extra=parser.parse_known_args(["llama.cpp",*argv])
    args.extra=extra
    if any(x.split("=")[0] in ("--lptune","--model","--port","--host","--override-tensor","--device","--alias","--api-key-file") for x in extra):
        raise ValueError("Incompatible llama-server arguments.")
    return serve(args)


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    parser=argparse.ArgumentParser(prog="lptune",description="Serve Qwen4 or Qwen3.8 with LPTune")
    sub=parser.add_subparsers(dest="action",required=True)
    add_arguments(sub.add_parser("serve",help="start a local OpenAI-compatible server"))
    sub.add_parser("doctor",help="identify your GPU and preferred runtime")
    cfg=sub.add_parser("opencode",help="add a local OpenCode provider")
    cfg.add_argument("--port",type=int,default=8000)
    for name in ("install","uninstall"):
        sub.add_parser(name,help=f"{name} the optional llama-server command").add_argument("backend",choices=["llama.cpp"])
    try:
        if argv[:1]==["llama-server"]:
            return dispatch(argv[1:])
        args=parser.parse_args(argv)
        if args.action=="serve":
            return serve(args)
        if args.action=="doctor":
            gpu,runtime=choose(gpus(),platform.system(),"qwen4")
            print(f"{gpu['name']}, {gpu['free']/1024:.1f} GiB free. Preferred runtime: {runtime}.")
            return 0
        if args.action=="opencode":
            if not 1<=args.port<=65535:
                raise ValueError("Port must be between 1 and 65535.")
            opencode(args.port)
            return 0
        return command_link(args.action=="uninstall")
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        print(f"LPTune: {exc}",file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def llama_server():
    return main(["llama-server",*sys.argv[1:]])
