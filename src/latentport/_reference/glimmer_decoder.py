"""Muse Glimmer 1.5 text execution with bounded activation memory."""
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse


def attention(q, k, v, window):
    # Flash attention aligns unequal Q/K lengths on the right. Cached keys
    # precede the new chunk, including after global attention compaction.
    n, total = q.size(2), k.size(2)
    if q.is_cuda and hasattr(torch.ops.aten, "_flash_attention_forward"):
        return torch.ops.aten._flash_attention_forward(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            None, None, n, total, 0.0, True, False,
            window_size_left=window - 1 if window else -1, window_size_right=0,
        )[0]
    delta = (torch.arange(n, device=q.device)[:, None] + total - n
             - torch.arange(total, device=q.device)[None, :])
    mask = delta >= 0
    if window:
        mask &= delta < window
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, enable_gqa=True
    ).transpose(1, 2)


class Decoder:
    def __init__(self, snapshot, device="cuda", *, options=None, nf4=False):
        self.options = options
        self.device = torch.device(device)
        path = Path(snapshot)
        self.cfg = self.config = AutoConfig.from_pretrained(path, local_files_only=True).text_config
        self.cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.text = muse.MuseGlimmerTextModel(self.cfg).eval().requires_grad_(False)
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

        def read(key):
            name = index[key]
            if name != Path(name).name or not name.endswith(".safetensors"):
                raise ValueError("Invalid Muse Glimmer weight filename")
            with safe_open(str(path / name), framework="pt", device="cpu") as shard:
                return shard.get_tensor(key)

        self.host = {}
        # Leave space for embeddings, untied output weights, KV and chunk scratch.
        keep = max(1, int((torch.cuda.mem_get_info(self.device)[0] / 2**30 - 16) / .91))
        if nf4:
            from .nf4 import quantized_linear
            keep = len(self.text.layers)
        for name, param in list(self.text.named_parameters()):
            value = read("model.language_model." + name)
            if value.shape != param.shape:
                raise ValueError(name)
            parent, field = name.rsplit(".", 1)
            module = self.text.get_submodule(parent)
            if nf4 and field == "weight" and isinstance(module, torch.nn.Linear):
                self.text.set_submodule(parent, quantized_linear(module, value, self.device))
                continue
            if name.startswith("layers.") and int(name.split(".")[1]) >= keep:
                self.host.setdefault(int(name.split(".")[1]), {})[name.split(".", 2)[2]] = value
            else:
                value = value.to(self.device)
            setattr(module, field, torch.nn.Parameter(value, requires_grad=False))
        self.text.rotary_emb = muse.MuseGlimmerTextRotaryEmbedding(self.cfg).to(self.device)
        self.output = read("lm_head.weight").to(self.device)

    @contextmanager
    def layer(self, idx):
        module = self.text.layers[idx]
        host = self.host.get(idx)
        if host:
            module.load_state_dict({k: v.to(self.device) for k, v in host.items()}, assign=True)
        try:
            yield module
        finally:
            if host:
                module.load_state_dict(host, assign=True)

    @staticmethod
    def block(layer, hidden, cache, rope):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (*x.shape[:2], -1, attn.head_dim)
        q = attn.qk_norm(attn.q_proj(x).view(shape).transpose(1, 2)) * attn.qk_scale_factor
        k = attn.qk_norm(attn.k_proj(x).view(shape).transpose(1, 2))
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        if rope is not None:
            q, k = muse.apply_rotary_pos_emb(q, k, *rope)
        k, v = cache.update(k, v, attn.layer_idx)
        y = attention(q, k, v, attn.sliding_window).flatten(2)
        y = attn.o_proj(y * torch.sigmoid(attn.gate_proj(x)))
        hidden = hidden + layer.post_attention_layernorm(y)
        return hidden + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(hidden)))

    @torch.inference_mode()
    def step(self, ids, cache, clock, *, keep_last=1):
        ids = torch.as_tensor(ids, device=self.device).reshape(1, -1)
        pos = torch.arange(clock, clock + ids.numel(), device=self.device)[None]
        hidden = self.text.embed_tokens(ids)
        rotations = self.text.rotary_emb(hidden, pos)
        for i, theta in enumerate(self.cfg.layer_rope_theta):
            with self.layer(i) as layer:
                for start in range(0, ids.numel(), 4096):
                    part = slice(start, start + 4096)
                    rope = tuple(v[:, part] for v in rotations) if theta else None
                    hidden[:, part] = self.block(layer, hidden[:, part], cache, rope)
        return self.text.norm(hidden[:, -keep_last:])

    def logits(self, hidden):
        scores = torch.nn.functional.linear(hidden, self.output) * self.cfg.output_multiplier
        cap = self.cfg.final_logit_softcapping
        return (scores / cap).tanh() * cap
