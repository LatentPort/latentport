"""Build a self-contained plugin with the pinned adapter and no external downloads at runtime."""
from pathlib import Path
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
if len(sys.argv) != 3:
    raise SystemExit("Usage: stage.py OUTPUT VERIFIED_BUNDLE")
target=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(here.parents[1]/"src"))
from latentport.lptune.bundle import inspect_bundle, FILE
bundle=Path(sys.argv[2])
inspect_bundle(bundle)
if any((target/"wheels").glob("*.whl")):
    raise SystemExit("Use a fresh output directory to avoid mixing plugin versions")
src=target/"src"
src.mkdir(exist_ok=True,parents=True)
shutil.copy2(here/"pyproject.toml",src)
shutil.copy2(here/"Dockerfile",target)
shutil.copytree(here/"lptune_vllm",src/"lptune_vllm",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(here.parents[1]/"src/latentport/lptune/bundle.py",src/"lptune_vllm")
shutil.copy2(here.parents[1]/"LICENSE",src)
adapter=src/"lptune_vllm"/"adapter"
adapter.mkdir(exist_ok=True)
for part in (FILE,"lptune.json"):
    shutil.copyfile(bundle/part,adapter/part)
inspect_bundle(adapter)
subprocess.run([sys.executable,"-m","build","--wheel","-o",str(target/"wheels"),str(src)],check=True)
