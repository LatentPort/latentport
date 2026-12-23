import torch, pathlib,vllm,inspect
assert torch.cuda.is_available(), "A GPU is required for the vLLM operator check"
print(vllm.__version__,torch.cuda.is_available())
from vllm.platforms import current_platform
print(current_platform)
from lptune_vllm.worker import LPTuneWorker
from lptune_vllm.cli import build_args, BASE
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=build_args(['serve',BASE,'--lptune','/adapter'],vllm.__version__)
parser=FlexibleArgumentParser()
ServeSubcommand().subparser_init(parser.add_subparsers())
a=parser.parse_args(args)
print(a.worker_cls,a.enable_prefix_caching,a.additional_config,a.model_tag)
from lptune_vllm.operator import Operator, first_decode, state_views
from lptune_vllm.bundle import LAYERS, DIGEST
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from types import SimpleNamespace as NS
op=Operator(dict(path='/adapter',sha256=DIGEST),'cuda')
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

for strength in (0.0, 0.5, 1.25):
    states.copy_(snapshot)
    op = Operator(dict(path="/adapter",sha256=DIGEST,strength=strength), "cuda")
    op.apply(views,(torch.tensor([[2]],device="cuda"),))
    ref=s+(0.07*strength)*(op.b+op.g.unsqueeze(2)*(s/((s*s).mean(dim=-2,keepdim=True)+1e-12).sqrt()))
    torch.testing.assert_close(states[:,2],ref,atol=2e-7,rtol=2e-6)
    assert torch.equal(states[:,:2],snapshot[:,:2])
    if not strength:
        assert torch.equal(states,snapshot)
    print("PASS strength",strength)
