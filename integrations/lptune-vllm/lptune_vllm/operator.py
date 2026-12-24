"""No edits during prefill. A preemption is unsupported until exact replay is implemented."""
import re
from .bundle import DENSE_LAYERS, DENSE_DIGEST, LAYERS, DIGEST, inspect_bundle, FILE, validate_strength
from pathlib import Path


def state_views(context, groups, dense=False):
    heads=48 if dense else 32
    by_name={name:i for i,grp in enumerate(groups) for name in grp.layer_names}
    views={}
    for name, module in context.items():
        m=re.search(r"(?:^|\.)layers\.(\d+)\.linear_attn$",name)
        if not m:continue
        layer=int(m[1])
        if layer in views or module.__class__.__name__!="QwenGatedDeltaNetAttention":
            raise RuntimeError("Ambiguous GDN layer layout")
        if module.gqa_interleaved_layout or len(module.kv_cache)!=2:
            raise RuntimeError("Incompatible recurrent cache layout")
        s=module.kv_cache[1]
        if (s.ndim!=4 or tuple(s.shape[1:])!=(heads,128,128) or
            str(s.dtype)!="torch.float32" or tuple(s.stride()[1:])!=(16384,128,1)):
            raise RuntimeError("Expected FP32 temporal cache [block, heads, V, K]")
        views[layer]=(by_name[name],s)
    if tuple(sorted(views))!= (DENSE_LAYERS if dense else LAYERS):
        raise RuntimeError("Incompatible recurrent layers")
    return [views[k] for k in (DENSE_LAYERS if dense else LAYERS)]


def first_decode(batch, states, edited):
    if batch.num_reqs!=1:
        raise RuntimeError("Single sequence only")
    req=batch.req_ids[0]
    if req in edited:return False
    i=int(batch.idx_mapping_np[0])
    prompt=int(states.prompt_len.np[i])
    done=int(states.num_computed_tokens_np[i])
    if done<prompt:return False
    if done!=prompt or int(batch.num_scheduled_tokens[0])!=1 or int(states.prefill_len.np[i])!=prompt:
        raise RuntimeError("Unsupported resume or speculative decode")
    if int(states.num_computed_tokens.gpu[i].item())!=prompt:
        raise RuntimeError("Computed token count differs from host scheduler")
    return True


class Operator:
    def __init__(self,cfg,device):
        from safetensors.torch import load_file
        import torch
        self.strength = validate_strength(cfg.get("strength", 1.0))
        path=Path(cfg["path"])
        self.dense=cfg["sha256"]==DENSE_DIGEST
        if not self.dense and cfg["sha256"]!=DIGEST:raise RuntimeError("Mismatched LPTune worker digest")
        inspect_bundle(path, dense=self.dense)
        tensors=load_file(str(path/FILE),device="cpu")
        self.b=tensors["B"].transpose(-1,-2).contiguous().to(device)
        self.g=tensors["G"].squeeze(-1).contiguous().to(device)
        self.device=device

    def apply(self,views,table,column=0):
        if not self.strength:
            return
        from .kernel import edit
        groups = {i for i,_ in views}
        if column < 0 or any(column >= table[i].shape[1] for i in groups):
            raise RuntimeError("Missing live LPTune state column")
        indices={i:int(table[i][0,column].item()) for i in groups}
        if any(not (0<indices[i]<s.shape[0]) or s.device!=self.b.device for i,s in views):
            raise RuntimeError("Missing, reserved or nonlocal recurrent block")
        for layer,(group,state) in enumerate(views):
            edit(state[indices[group]],self.b[layer],self.g[layer], self.strength)
