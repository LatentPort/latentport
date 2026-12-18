"""Shortlist Muse token identities from the first layer's sliding value cache."""
import os

import torch
from torch.nn.functional import normalize

from ._combine_readout import _readout
from ._models import MUSE
from ._reference.native import KERNEL_LOCK
from .errors import StateError


def _index(decoder, vocabulary):
    weight, bias = _readout(MUSE, os.environ.get("LATENTPORT_COMBINER"))
    weight, bias = weight.to(decoder.device), bias.to(decoder.device)
    layer = decoder.text.layers[0]
    rows = []
    for ids in torch.arange(vocabulary, device=decoder.device).split(4096):
        hidden = layer.input_layernorm(decoder.text.embed_tokens(ids))
        rows.append(layer.self_attn.v_proj(hidden))
    values = torch.cat(rows)
    keys = normalize(values.float() @ weight + bias, dim=-1)
    return weight, bias, values, keys


@torch.inference_mode()
def recover_tokens(model, state):
    backend = model.backend
    cache = state._read_tensors(device=backend.device)
    backend.validate(cache, state.clock, "target")
    if "P" in cache or cache["SV.0"].shape[2] != state.clock:
        raise StateError("Muse recovery beyond the sliding window requires cached input embeddings")
    with KERNEL_LOCK:
        decoder = backend._model(model.identity)
        if not hasattr(decoder, "_value_index"):
            decoder._value_index = _index(decoder, model.codec.vocabulary_size)
        weight, bias, values, keys = decoder._value_index
    tokens = []
    for rows in cache["SV.0"][0].transpose(0, 1).flatten(1).split(64):
        rows = rows.float()
        query = normalize(rows @ weight + bias, dim=-1)
        candidates = (query @ keys.T).topk(8, dim=-1).indices
        error = (values[candidates].float() - rows[:, None]).square().mean(-1)
        error /= rows.square().mean(-1, keepdim=True).clamp_min(1e-9)
        if not bool((error.le(0.001).sum(-1) == 1).all()):
            raise StateError("LPCombine could not uniquely verify a Muse value-cache token")
        tokens.extend(candidates.gather(1, error.argmin(-1, keepdim=True)).flatten().tolist())
    return tuple(tokens)
