"""Run one GPU integration probe with an installed plugin and local model configs.

The dummy loader exercises the real verifier, scheduler and state edit without
requiring production weights. Results are unsuitable for measuring quality or speed.
"""
import argparse
import json


def run():
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from lptune_vllm import cli
    from lptune_vllm.worker import draft_budget

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local Qwen4 config directory")
    parser.add_argument("--draft", help="Local DFlash2 config directory. Omit for MTP.")
    opt = parser.parse_args()
    spec = (dict(method="dflash2", model=opt.draft, num_speculative_tokens=7)
            if opt.draft else dict(method="mtp", num_speculative_tokens=2))
    argv = cli.build_args([
        "serve", opt.model, "--lptune", cli.ADAPTER, "--speculative-config", json.dumps(spec),
        "--max-model-len", "4096", "--max-num-batched-tokens", "512", "--load-format", "dummy",
        "--skip-tokenizer-init", "--language-model-only", "--gpu-memory-utilization", "0.65",
    ], vllm.__version__)
    cli.configure_target(argv)
    parser = FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers())
    args = parser.parse_args(argv)
    args.model = args.model_tag
    cfg = AsyncEngineArgs.from_cli_args(args).create_engine_config()
    assert draft_budget(cfg) == spec["num_speculative_tokens"]
    print("Resolved", type(cfg.speculative_config.speculator_config).__name__, flush=True)
    engine = LLM(
        model=opt.model, load_format="dummy", skip_tokenizer_init=True, language_model_only=True,
        max_model_len=4096, max_num_batched_tokens=512, gpu_memory_utilization=0.65,
        max_num_seqs=1, enforce_eager=True, enable_prefix_caching=True, async_scheduling=False,
        engram_config={"cpu_offload": False, "disk_offload": False}, disable_log_stats=False,
        worker_cls=cli.WORKER, scheduler_cls=argv[argv.index("--scheduler-cls")+1],
        additional_config=json.loads(argv[argv.index("--additional-config")+1]),
        mamba_ssm_cache_dtype="float32",
        speculative_config=json.loads(argv[argv.index("--speculative-config")+1]),
    )
    for length, steps in [(11, 1), (11, 10), (512, 12), (513, 15), (1088, 12),
                          (1089, 10), (1152, 12), (1153, 10), (2180, 10), (2180, 10)]:
        output, = engine.generate(
            [dict(prompt_token_ids=[42] * length)],
            SamplingParams(temperature=0, max_tokens=steps, detokenize=False, ignore_eos=True),
            use_tqdm=False,
        )
        assert len(output.outputs[0].token_ids) == steps
        print("Prompt", length, "generated", steps, "cached", output.num_cached_tokens, flush=True)
    assert 0 < output.num_cached_tokens < length
    metrics = {m.name: m.value for m in engine.get_metrics()
               if m.name.startswith("vllm:spec_decode_num_") and hasattr(m, "value")}
    print(metrics)
    assert metrics["vllm:spec_decode_num_draft_tokens"] > 0
    print("PASS", spec["method"])


if __name__ == "__main__":
    run()
