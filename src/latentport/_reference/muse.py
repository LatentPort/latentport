"""Muse Glimmer 1.5 text execution on the pinned Transformers decoder."""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
)

from .._models import MUSE_ABI
from ..codec import MuseCodec
from ..errors import CompatibilityError
from .gemma import SlidingBackend


class MuseDecoder:
    def __init__(self, snapshot, device, *, options, nf4):
        self.device = torch.device(device)
        path = Path(snapshot)
        self.cfg = self.config = AutoConfig.from_pretrained(path, local_files_only=True).text_config
        self.cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.text = MuseGlimmerTextModel(self.cfg).eval().requires_grad_(False)
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

        def tensor(key):
            with safe_open(path / index[key], framework="pt", device="cpu") as shard:
                return shard.get_tensor(key)

        # Keep the first layer and both vocabulary matrices resident. Reserve
        # working memory for attention, the retrieval bank and layer transfers.
        self.output = tensor("lm_head.weight").to(self.device)
        free = torch.cuda.mem_get_info(self.device)[0]
        resident = max(1, int((free / 2**30 - 10) / 0.93))
        if nf4:
            from .nf4 import quantized_linear
            resident = len(self.text.layers)
        for name, param in list(self.text.named_parameters()):
            weight = tensor("model.language_model." + name)
            if weight.shape != param.shape:
                raise CompatibilityError(f"Unexpected Muse tensor shape for {name}")
            parent, field = name.rsplit(".", 1)
            module = self.text.get_submodule(parent)
            if nf4 and isinstance(module, torch.nn.Linear):
                self.text.set_submodule(parent, quantized_linear(module, weight, self.device))
                continue
            if not name.startswith("layers.") or int(name.split(".")[1]) < resident:
                weight = weight.to(self.device)
            setattr(module, field, torch.nn.Parameter(weight, requires_grad=False))
        self.text.rotary_emb = MuseGlimmerTextRotaryEmbedding(self.cfg).to(self.device)
        if resident < len(self.text.layers):
            from accelerate import cpu_offload
            for layer in self.text.layers[resident:]:
                cpu_offload(layer, execution_device=self.device)

    @torch.inference_mode()
    def step(self, ids, cache, clock):
        tokens = torch.as_tensor(ids, device=self.device).reshape(1, -1)
        for chunk in tokens.split(2048, dim=1):
            positions = torch.arange(clock, clock + chunk.shape[1], device=self.device)
            output = self.text(input_ids=chunk, position_ids=positions[None], cache=cache, use_cache=True)
            clock += chunk.shape[1]
        return output.last_hidden_state[:, -1:].clone()

    def logits(self, hidden):
        scores = torch.nn.functional.linear(hidden, self.output) * self.cfg.output_multiplier
        cap = self.cfg.final_logit_softcapping
        return (scores / cap).tanh() * cap


class MuseBackend(SlidingBackend):
    state_abi = MUSE_ABI
    decoder_type = MuseDecoder
    codec_type = MuseCodec
    stop_ids = frozenset((200001, 200008))
