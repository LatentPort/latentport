"""Native Qwen4 text execution with host-backed expert and n-gram weights."""
from contextlib import contextmanager, nullcontext
import json
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, DynamicCache, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

from .._models import QWEN4_ABI
from ..codec import Codec
from ..errors import CapabilityError, StateError
from ..state import State
from .bf16 import BF16Backend
from . import cache_abi
from .flash_weights import ShardedEmbedding, Store, StreamExperts
from .live import LiveCache, LiveDecode
from .native import KERNEL_LOCK
from .rotary import configure_global_yarn

Qwen4MoeTextRotaryEmbedding = qwen.Qwen4MoeTextRotaryEmbedding

def load_weights(snapshot, *, options=None, nf4=False):
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    resident_layers = max(0, min(40, int((free_gib - 24) / 1.5)))
    quantization = None
    if nf4:
        from .flash_weights import NF4Projections
        from .nf4 import quantized_linear

        quantization = NF4Projections()
        resident_layers = 0
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).text_config
    config._attn_implementation = "sdpa"
    config._experts_implementation = "grouped_mm"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
    configure_global_yarn(model.model.rotary_emb, options)
    store = Store(snapshot)

    def source(key):
        return key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key

    for path, param in list(model.named_parameters()):
        parent, field = path.rsplit(".", 1)
        mod = model.get_submodule(parent)
        key = source(path)
        if ".ngram_embedding." in path:
            prefix = key.removesuffix(".weight") + ".shard_"
            names = sorted(
                (k for k in store.index if k.startswith(prefix)),
                key=lambda k: int(k[len(prefix) :].split(".")[0]),
            )
            model.set_submodule(parent, ShardedEmbedding(mod, [store[n] for n in names]))
        elif ".mlp.experts." in path and int(path.split(".")[2]) >= resident_layers:
            if field == "gate_up_proj":
                model.set_submodule(
                    parent, StreamExperts(mod, store[key], store[source(parent) + ".down_proj"],
                                          quantization=quantization, layer=int(path.split(".")[2]))
                )
        else:
            data = store[key]
            if data.shape != param.shape:
                raise ValueError((key, data.shape, param.shape))
            if nf4 and isinstance(mod, nn.Linear) and mod.bias is None and parent != "lm_head":
                model.set_submodule(parent, quantized_linear(mod, data, "cuda:0"))
            else:
                setattr(mod, field, nn.Parameter(data.cuda(), requires_grad=False))
    for path, buf in list(model.named_buffers()):
        parent, field = path.rsplit(".", 1)
        key = source(path)
        data = store[key] if key in store.index else buf
        setattr(model.get_submodule(parent), field, data.cuda())
    return model.eval().requires_grad_(False)




@contextmanager
def resident_experts(layer, config):
    original = layer.mlp.experts
    if not isinstance(original, StreamExperts) or original.quantization is not None:
        yield
        return
    with torch.device("meta"):
        module = qwen.Qwen4MoeTextExperts(config)
    module.gate_up_proj = nn.Parameter(original.gate.cuda(), requires_grad=False)
    module.down_proj = nn.Parameter(original.down.cuda(), requires_grad=False)
    layer.mlp.experts = module
    try:
        yield
    finally:
        layer.mlp.experts = original


class Qwen4LiveCache(LiveCache):
    new_cache = staticmethod(lambda config: DynamicCache(config=config))

    @property
    def physical(self):
        return self.cache.get_seq_length(3)

    @torch.inference_mode()
    def _append(self, ids):
        if self.failed or self.cache is None or not ids:
            raise StateError("Qwen4 append requires an open cache and nonempty input")
        prior = self.physical
        self.backend.options.check(self.clock, prior, len(ids))
        device = self.backend.device
        tokens = torch.as_tensor(ids, device=device).reshape(1, -1)
        positions = torch.arange(self.clock, self.clock+len(ids), device=device)
        text = self.model.model
        try:
            with self.backend.kernels():
                hidden = text.embed_tokens(tokens).repeat(1, 1, text.config.hc_count)
                rope = text.rotary_emb(hidden, positions.reshape(1, 1, -1).expand(3, 1, -1))
                for layer in text.layers:
                    transfer = resident_experts(layer, text.config) if len(ids) >= 128 else nullcontext()
                    with transfer:
                        for start in range(0, len(ids), 1024):
                            end = min(start+1024, len(ids))
                            mask = (torch.arange(prior+end+1, device=device)[None]
                                    if hasattr(layer, "self_attn") else None)
                            hidden[:, start:end] = layer(
                                hidden[:, start:end], position_embeddings=tuple(r[:, start:end] for r in rope),
                                attention_mask=mask, cache=self.cache, ple_input_ids=tokens[:, start:end])
                self.terminal = text.hyper_connection_mixer(hidden[:, -1:]).contiguous()
                if self.positions is not None:
                    self.positions = torch.cat((self.positions, positions))
                self.clock += len(ids)
                return self.model.lm_head(self.terminal)[:, -1]
        except BaseException:
            self.failed = True
            raise


class Qwen4Decode(LiveDecode):
    @torch.inference_mode()
    def __init__(self, live):
        self.live = live
        self.logits = live.model.lm_head(live.terminal)[:, -1]


class Qwen4Backend(BF16Backend):
    state_abi = QWEN4_ABI

    @staticmethod
    @contextmanager
    def kernels():
        with (patch.object(qwen, "torch_chunk_gated_delta_rule", chunk_gated_delta_rule),
              patch.object(qwen, "torch_recurrent_gated_delta_rule", fused_recurrent_gated_delta_rule)):
            yield

    def _model(self, identity):
        side = self._side(identity)
        with KERNEL_LOCK:
            if side not in self._models:
                path = self._path(side)
                model = load_weights(path, options=self.options, nf4=self.name == "nf4")
                model.generation_config.eos_token_id = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
                self._models[side] = model
            return self._models[side]

    def codec(self, identity):
        side = self._side(identity)
        if side not in self._codecs:
            self._codecs[side] = Codec(AutoTokenizer.from_pretrained(self.tokenizer_path, local_files_only=True),
                                             self.specs[side]["template_kwargs"])
        return self._codecs[side]

    def _extract(self, model, cache, terminal):
        values = {"H": terminal}
        for i, layer in enumerate(cache.layers):
            if hasattr(layer, "compressed_states"):
                values[f"K.{i}"], values[f"V.{i}"] = layer.keys, layer.values
                values[f"I.{i}"] = layer.compressed_states["indexer"]
                values[f"T.{i}"] = layer.compression_tails["indexer"]
            else:
                values[f"C.{i}"], values[f"R.{i}"] = layer.conv_states[0], layer.recurrent_states[0]
        ple = cache.layers[1].conv_states
        values["PLE"], values["NGRAM"] = ple[1], ple[2]
        return values

    def _cache(self, model, values, clock):
        cache = DynamicCache(config=model.config)
        for i, layer in enumerate(cache.layers):
            if hasattr(layer, "compressed_states"):
                cache_abi.assign(cache, i, "full_attention", values[f"K.{i}"], values[f"V.{i}"])
                layer.compressed_states["indexer"] = values[f"I.{i}"]
                layer.compression_tails["indexer"] = values[f"T.{i}"]
            else:
                cache_abi.assign(cache, i, "linear_attention", values[f"C.{i}"], values[f"R.{i}"])
                layer.cumulative_length_linear = torch.tensor(clock, device=layer.device)
        ple = cache.layers[1]
        for i, name in ((1, "PLE"), (2, "NGRAM")):
            ple.conv_states[i] = values[name]
            ple.conv_kernel_size[i] = values[name].shape[-1]
            ple.has_previous_state[i] = ple.is_conv_states_initialized[i] = True
        return cache

    def live(self, identity, state=None):
        return Qwen4LiveCache(self, identity, state)

    def _run(self, identity, values, clock, ids):
        parent = State(identity, clock, "context_ready", "install", _components=values) if values is not None else None
        with Qwen4LiveCache(self, identity, parent, _owned=True) as live:
            live.append(ids)
            return live.snapshot(release=True)._read_tensors()

    def first_logits(self, identity, components, clock):
        with torch.inference_mode():
            return self._model(identity).lm_head(components["H"])[:, -1]

    def begin_decode(self, identity, components, clock, *, mtp=False):
        if mtp:
            raise CapabilityError("Qwen4 text execution requires greedy or sampled decoding without MTP")
        state = State(identity, clock, "answer_ready", "install", _components=components)
        return Qwen4Decode(Qwen4LiveCache(self, identity, state, _owned=True))

