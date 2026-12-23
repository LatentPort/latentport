import pathlib,vllm
from lptune_vllm.cli import build_args, BASE, ADAPTER
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.engine.arg_utils import AsyncEngineArgs
args=build_args(['serve',BASE,'--lptune',ADAPTER],vllm.__version__)
parser=FlexibleArgumentParser()
ServeSubcommand().subparser_init(parser.add_subparsers())
a=parser.parse_args(args)
a.model=a.model_tag
eng=AsyncEngineArgs.from_cli_args(a)
print('config request',a.worker_cls,a.enable_prefix_caching)
cfg=eng.create_engine_config()
print('engine',cfg.model_config.model,cfg.parallel_config.worker_cls,cfg.model_config.revision,cfg.model_config.tokenizer_revision,cfg.model_config.enforce_eager,cfg.cache_config.enable_prefix_caching,cfg.scheduler_config.max_num_seqs,cfg.additional_config['lptune'],cfg.cache_config.mamba_ssm_cache_dtype)
from lptune_vllm.worker import verify_base
assert verify_base(cfg.model_config)
print("BASE CONFIG VERIFIED")
import torch, pathlib,vllm,inspect
print(vllm.__version__,torch.cuda.is_available())
from vllm.platforms import current_platform
print(current_platform)
from lptune_vllm.worker import LPTuneWorker
from lptune_vllm.operator import Operator, first_decode, state_views
from lptune_vllm.bundle import LAYERS, DIGEST
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from types import SimpleNamespace as NS
op=Operator(cfg.additional_config['lptune'],'cuda')
states=torch.randn(30,3,32,128,128,device='cuda')
snapshot=states.clone()
ctx={};groups=[]
for n,l in enumerate(LAYERS):
 layer=QwenGatedDeltaNetAttention.__new__(QwenGatedDeltaNetAttention)
 torch.nn.Module.__init__(layer)
 layer.kv_cache=(torch.zeros(3,1,device='cuda'),states[n])
 layer.gqa_interleaved_layout=False
 key=f'language_model.model.layers.{l}.linear_attn'
 ctx[key]=layer
groups=[NS(layer_names=list(ctx))]
views=state_views(ctx,groups)
op.apply(views,(torch.tensor([[2]],device='cuda'),))
s=snapshot[:,2]
expected=s+0.07*(op.b+op.g.unsqueeze(2)*(s/((s*s).mean(dim=-2,keepdim=True)+1e-12).sqrt()))
torch.testing.assert_close(states[:,2],expected,atol=2e-7,rtol=2e-6)
assert (states[:,:2]==snapshot[:,:2]).all()
print('PASS vLLM parser, installed worker, 30-layer device check, slot isolation')
import numpy as np
batch=NS(num_reqs=1,req_ids=['reqa'],idx_mapping_np=np.array([0]),num_scheduled_tokens=np.array([1]))
st=NS(prompt_len=NS(np=np.array([135])),prefill_len=NS(np=np.array([135])),num_computed_tokens_np=np.array([134]),num_computed_tokens=NS(gpu=torch.tensor([135],device='cuda')))
assert not first_decode(batch,st,set())
st.num_computed_tokens_np[0]=135
assert first_decode(batch,st,set())
assert not first_decode(batch,st,{'reqa'})
st.prefill_len.np[0]=140
try: first_decode(batch,st,set())
except RuntimeError: pass
else: raise AssertionError("preemption was not rejected")
print("Verified single-token prefill, first decode, duplicate and replay protections")
