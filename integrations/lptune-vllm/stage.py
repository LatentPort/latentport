"""Build a runtime plugin or a self-contained plugin for offline deployments."""
from pathlib import Path
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
if len(sys.argv) != 3:
    raise SystemExit("Usage: stage.py OUTPUT (VERIFIED_BUNDLE | --runtime-only)")
target=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(here.parents[1]/"src"))
from latentport.lptune.bundle import inspect_bundle, FILE
bundle=None if sys.argv[2]=="--runtime-only" else Path(sys.argv[2])
if bundle is not None:
    inspect_bundle(bundle)
if any((target/"wheels").glob("*.whl")):
    raise SystemExit("Use a fresh output directory to avoid mixing plugin versions")
src=target/"src"
src.mkdir(exist_ok=True,parents=True)
shutil.copy2(here/"pyproject.toml",src)
if bundle is not None:
    shutil.copy2(here/"Dockerfile",target)
else:
    meta=src/"pyproject.toml"
    meta.write_text(meta.read_text(encoding="utf-8").replace('version = "1.1.0"', 'version = "1.2.1"'), encoding="utf-8", newline="\n")
shutil.copytree(here/"lptune_vllm",src/"lptune_vllm",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(here.parents[1]/"src/latentport/lptune/bundle.py",src/"lptune_vllm")
shutil.copy2(here.parents[1]/"LICENSE",src)
if bundle is not None:
    adapter=src/"lptune_vllm"/"adapter"
    adapter.mkdir(exist_ok=True)
    shutil.copyfile(bundle/FILE,adapter/FILE)
    meta=bundle/"lptune.json"
    shutil.copyfile(meta if meta.exists() else bundle/"config.json",adapter/"lptune.json")
    inspect_bundle(adapter)
subprocess.run([sys.executable,"-m","build","--wheel","-o",str(target/"wheels"),str(src)],check=True)
