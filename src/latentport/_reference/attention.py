"""Standalone full attention with optional sliding layers and immutable forks."""
import torch
from transformers import AutoTokenizer, DynamicCache

from ..errors import CapabilityError, StateError
from ..state import State
from .bf16 import BF16Backend
from .live import LiveCache, LiveDecode
from .native import KERNEL_LOCK


class AttentionLive(LiveCache):
    new_cache = staticmethod(lambda config: DynamicCache(config=config))

    @property
    def physical(self):
        return self.cache.get_seq_length(self.geometry["types"].index("full_attention"))

    @torch.inference_mode()
    def _append(self, ids):
        if self.failed or self.cache is None or not ids:
            raise StateError("Attention cache append requires an open cache and nonempty input")
        self.backend.options.check(self.clock, self.physical, len(ids))
        try:
            self.terminal = self.model.step(ids, self.cache, self.clock).contiguous()
            if self.positions is not None:
                more = torch.arange(self.clock, self.clock + len(ids), device=self.positions.device)
                self.positions = torch.cat((self.positions, more))
            self.clock += len(ids)
            return self.model.logits(self.terminal)[:, -1]
        except BaseException:
            self.failed = True
            raise


class AttentionDecode(LiveDecode):
    @torch.inference_mode()
    def __init__(self, live):
        self.live = live
        self.logits = live.model.logits(live.terminal)[:, -1]


class AttentionBackend(BF16Backend):
    copy_on_write = True

    def _model(self, identity):
        side = self._side(identity)
        with KERNEL_LOCK:
            if side not in self._models:
                self._models[side] = self.decoder(
                    self._path(side), self.device, options=self.options, nf4=self.name == "nf4"
                )
        return self._models[side]

    def codec(self, identity):
        side = self._side(identity)
        if side not in self._codecs:
            tok = AutoTokenizer.from_pretrained(
                self._path(side, metadata_only=True), local_files_only=True
            )
            self._codecs[side] = self.codec_type(tok, self.specs[side].get("template_kwargs"))
        return self._codecs[side]

    def _extract(self, model, cache, terminal):
        values = {"H": terminal}
        for i, kind in enumerate(model.cfg.layer_types):
            prefix = "S" if kind == "sliding_attention" else ""
            values[f"{prefix}K.{i}"] = cache.layers[i].keys
            values[f"{prefix}V.{i}"] = cache.layers[i].values
        return values

    def _cache(self, model, values, clock):
        cache = DynamicCache(config=model.cfg)
        for i, kind in enumerate(model.cfg.layer_types):
            sliding = kind == "sliding_attention"
            prefix = "S" if sliding else ""
            layer = cache.layers[i]
            layer.keys, layer.values = values[f"{prefix}K.{i}"], values[f"{prefix}V.{i}"]
            layer.dtype, layer.device, layer.is_initialized = layer.keys.dtype, layer.keys.device, True
            if sliding:
                layer.cumulative_length = clock
        return cache

    def live(self, identity, state=None):
        return AttentionLive(self, identity, state)

    def _run(self, identity, values, clock, ids):
        parent = (
            State(identity, clock, "context_ready", "install", _components=values)
            if values is not None
            else None
        )
        with AttentionLive(self, identity, parent, _owned=True) as live:
            live.append(ids)
            return live.snapshot(release=True)._read_tensors()

    @torch.inference_mode()
    def first_logits(self, identity, components, clock):
        self.validate(components, clock, self._side(identity))
        return self._model(identity).logits(components["H"])[:, -1]

    def begin_decode(self, identity, components, clock, *, mtp=False):
        if mtp:
            raise CapabilityError("Attention text execution disables MTP")
        parent = State(identity, clock, "answer_ready", "decode", _components=components)
        return AttentionDecode(AttentionLive(self, identity, parent, _owned=True))
