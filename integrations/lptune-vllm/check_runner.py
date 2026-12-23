import pathlib,vllm
from lptune_vllm.cli import build_args, BASE, ADAPTER
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.engine.arg_utils import AsyncEngineArgs
args=build_args(['serve',BASE,'--max-model-len','4096','--max-num-batched-tokens','512','--lptune',ADAPTER],vllm.__version__)
parser=FlexibleArgumentParser()
ServeSubcommand().subparser_init(parser.add_subparsers())
a=parser.parse_args(args)
a.model=a.model_tag
eng=AsyncEngineArgs.from_cli_args(a)
print('config request',a.worker_cls,a.enable_prefix_caching)
cfg=eng.create_engine_config()
print('engine',cfg.model_config.model,cfg.parallel_config.worker_cls,cfg.model_config.revision,cfg.model_config.tokenizer_revision,cfg.model_config.enforce_eager,cfg.cache_config.enable_prefix_caching,cfg.scheduler_config.max_num_seqs,cfg.additional_config['lptune'],cfg.cache_config.mamba_ssm_cache_dtype)
import torch
from lptune_vllm.worker import LPTuneRunner
from vllm.config import set_current_vllm_config
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
torch.cuda.set_device(0)
with set_current_vllm_config(cfg):
    init_worker_distributed_environment(cfg,rank=0,distributed_init_method="tcp://127.0.0.1:29607",local_rank=0)
    runner=LPTuneRunner(cfg,torch.device('cuda:0'))
    print('Constructed actual LPTune runner',type(runner).__name__,'torch gpu bytes',torch.cuda.memory_allocated())
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from lptune_vllm.operator import state_views
    from lptune_vllm.bundle import LAYERS
    from types import SimpleNamespace as NS
    config=cfg.model_config.hf_text_config
    torch.set_default_dtype(torch.bfloat16)
    ctx=cfg.compilation_config.static_forward_context
    with torch.device('cuda'):
        for layer_id in LAYERS:
            name=f"model.layers.{layer_id}.linear_attn"
            mod=QwenGatedDeltaNetAttention(config,vllm_config=cfg,prefix=name,gqa_interleaved_layout=False,overlap_ba_proj=True)
            if not layer_id:print("Reported state layout:",mod.get_state_shape(),mod.get_state_dtype())
            mod.kv_cache=tuple(torch.randn((3,)+tuple(shape),dtype=dtype) for shape,dtype in zip(mod.get_state_shape(),mod.get_state_dtype()))
            assert ctx[name] is mod
    views=state_views(ctx,[NS(layer_names=list(ctx))])
    untouched=[(a[1][1].clone(),a[1][0].clone()) for a in views]
    runner.lptune.apply(views,(torch.tensor([[1]],device='cuda'),))
    for i,(_,s) in enumerate(views):
        a,b=untouched[i]
        assert torch.equal(s[0],b)
        ref=a+.07*(runner.lptune.b[i]+runner.lptune.g[i].unsqueeze(1)*(a/((a*a).mean(1,keepdim=True)+1e-12).sqrt()))
        torch.testing.assert_close(s[1],ref,atol=2e-7,rtol=2e-6)
    print('PASS actual GDN module initialization, actual reported shape and dtype, cache mapping and operator. Fixture states, no base weights')
    cleanup_dist_env_and_memory()
