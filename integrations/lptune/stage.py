"""Make an independent, dependency-free lptune wheel and source distribution."""
from pathlib import Path
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
repo=here.parents[1]
stage=Path(sys.argv[1]).absolute()
pkg=stage/"lptune"
worker=pkg/"_vllm"
worker.mkdir(parents=True,exist_ok=False)
for filename in ("pyproject.toml","README.md"):
    shutil.copyfile(here/filename,stage/filename)
shutil.copyfile(repo/"LICENSE",stage/"LICENSE")
for name in ("__init__.py","adapter.py","bundle.py","serve.py","_assets.py","basalt.py","basalt.patch","basalt.LICENSE"):
    shutil.copyfile(repo/"src"/"latentport"/"lptune"/name,pkg/name)
shutil.copyfile(here/"cli.py",pkg/"cli.py")
(pkg/"__main__.py").write_text("from .cli import main\nraise SystemExit(main())\n",encoding="utf8")
for file in (here.parent/"lptune-vllm"/"lptune_vllm").glob("*.py"):
    source=file.read_text(encoding="utf8").replace("from .bundle import", "from ..bundle import")
    (worker/file.name).write_text(source,encoding="utf8",newline="\n")
subprocess.run([sys.executable,"-m","build",str(stage)],check=True)
