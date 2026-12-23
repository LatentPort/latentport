"""Smoke test the installed vllm console script offline, stopping at server dispatch."""
import json
from pathlib import Path
import runpy
import shutil
import sys
from unittest.mock import patch

from vllm.entrypoints.cli.serve import ServeSubcommand
from lptune_vllm.bundle import ADAPTER, BASE, DIGEST, REVISION, resolve

executable = shutil.which("vllm")
assert executable
sys.argv = [executable, "serve", BASE, "--port", "8172", "--lptune", ADAPTER, "--lptune-strength", "0.5"]
with patch.object(ServeSubcommand, "cmd", new=staticmethod(lambda args: captured.append(args))):
    captured = []
    try:
        runpy.run_path(executable, run_name="__main__")
    except SystemExit as exit_status:
        if exit_status.code not in (0, None):
            raise
assert len(captured) == 1
args = captured[0]
assert args.model_tag == BASE and args.port == 8172
assert args.worker_cls == "lptune_vllm.worker.LPTuneWorker"
assert args.enforce_eager and args.max_num_seqs == 1 and not args.enable_prefix_caching
assert args.revision == args.tokenizer_revision == REVISION
config = args.additional_config
if isinstance(config, str):
    config = json.loads(config)
assert config["lptune"]["strength"] == 0.5
assert config["lptune"]["sha256"] == DIGEST
assert Path(config["lptune"]["path"]) == resolve(offline=True)
print("PASS installed vllm serve, pinned adapter, worker and normal CLI arguments")
