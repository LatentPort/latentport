"""Recover right-hand tokens from the Qwen4 BF16 attention cache."""

from copy import copy
import os

from ._combine_readout import _readout, profile
from ._models import QWEN4
from .errors import CompatibilityError, StateError


def shallow_fingerprints(text, ids, cache=None):
    from transformers import DynamicCache

    hidden = text.embed_tokens(ids).repeat(1, 1, text.config.hc_count)
    if cache is None:
        cache = DynamicCache(config=text.config)
    for layer in text.layers[:3]:
        hidden = layer(hidden, position_embeddings=None, cache=cache, ple_input_ids=ids)
    layer = text.layers[3]
    hidden, _, _ = layer.attn_hyper_connection(hidden)
    attention = layer.self_attn
    keys = attention.k_norm(attention.k_proj(hidden).unflatten(-1, (-1, attention.head_dim)))
    return attention.v_proj(hidden).float(), keys.flatten(-2).float(), cache


def features(values, keys):
    import torch
    from torch.nn.functional import normalize

    rows = torch.cat((normalize(values, dim=-1), normalize(keys, dim=-1)), dim=-1)
    first = (torch.arange(rows.size(1), device=rows.device) == 0)[None, :, None]
    return torch.cat((rows * first, rows * ~first, first.expand(rows.size(0), -1, -1)), dim=-1)


def _native_fingerprints(text, values, keys):
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import rotate_half

    positions = torch.arange(keys.size(2), device=keys.device).expand(3, 1, -1)
    cos, sin = text.rotary_emb(keys.float(), positions)
    width = cos.shape[-1]
    prefix = keys[..., :width].float()
    keys = torch.cat((prefix * cos[:, None] - rotate_half(prefix) * sin[:, None],
                      keys[..., width:].float()), dim=-1)
    return values.transpose(1, 2).flatten(2).float(), keys.transpose(1, 2).flatten(2)


def candidates(text, values, keys, weight, bias, vocabulary, count):
    import torch
    from torch.nn.functional import normalize

    table = text.embed_tokens.weight[:vocabulary]
    table = torch.cat([normalize(chunk.float(), dim=-1).to(torch.bfloat16) for chunk in table.split(8192)])
    projected = (features(values, keys)[0] @ weight.to(values.device) + bias.to(values.device)).bfloat16()
    return torch.cat([(chunk @ table.T).topk(min(count, vocabulary), dim=-1).indices
                      for chunk in projected.split(64)])


def _error(values, keys, target_values, target_keys):
    value_error = (values - target_values).square().mean(-1) / target_values.square().mean(-1).clamp_min(1e-8)
    key_error = (keys - target_keys).square().mean(-1) / target_keys.square().mean(-1).clamp_min(1e-8)
    return value_error + key_error


def _repeat_prefix(cache, batch_size):
    child = copy(cache)
    child.layers = list(cache.layers)
    for index, layer in enumerate(cache.layers[:3]):
        branch = copy(layer)
        branch.conv_states = {k: v.repeat_interleave(batch_size, dim=0) if v is not None else None
                              for k, v in layer.conv_states.items()}
        branch.recurrent_states = {k: v.repeat_interleave(batch_size, dim=0) if v is not None else None
                                    for k, v in layer.recurrent_states.items()}
        branch.cumulative_length_linear = layer.cumulative_length_linear.clone()
        for name in ("has_previous_state", "is_conv_states_initialized",
                     "is_recurrent_states_initialized", "conv_kernel_size"):
            setattr(branch, name, getattr(layer, name).copy())
        child.layers[index] = branch
    return child


def _verify(text, proposed, values, keys, tolerance, special):
    import torch

    ids = proposed[:, 0].clone()
    thresholds = values.new_full((ids.numel(),), tolerance)
    thresholds[0] = min(tolerance, 0.0003)
    start = 0
    while start < ids.numel():
        actual_v, actual_k, cache = shallow_fingerprints(text, ids[None])
        mismatch = torch.nonzero((_error(actual_v, actual_k, values, keys)[0] > thresholds)[start:]).flatten()
        if not len(mismatch):
            return ids, cache
        position = start + int(mismatch[0])
        target_v, target_k = values[0, position], keys[0, position]
        prefix = shallow_fingerprints(text, ids[None, :position])[2] if position else None
        learned = proposed[position].tolist()
        common = range(min(4096, text.embed_tokens.num_embeddings))
        frequent_starts = range(4096, min(32768, text.embed_tokens.num_embeddings)) if not position else ()
        pool = list(dict.fromkeys([*learned[:128], *special, *learned[128:2048],
                                   *common, *learned[2048:], *frequent_starts]))
        best, winner = float("inf"), None
        pool = torch.tensor(pool, device=ids.device)
        for group in (pool[:16], *pool[16:].split(128)):
            branches = _repeat_prefix(prefix, len(group)) if prefix is not None else None
            alt_v, alt_k, _ = shallow_fingerprints(text, group[:, None], cache=branches)
            errors = _error(alt_v[:, -1], alt_k[:, -1], target_v, target_k)
            best = min(best, float(errors.min()))
            close = torch.nonzero(errors <= 0.06).flatten()
            if not len(close):
                continue
            # Batched routing can change the numerical result. Confirm each
            # candidate in a single sequence containing only its verified prefix.
            for index in close[errors[close].argsort()]:
                candidate = group[index]
                sequence = torch.cat((ids[:position], candidate[None]))
                confirmed_v, confirmed_k, _ = shallow_fingerprints(text, sequence[None])
                exact = _error(confirmed_v[0, -1], confirmed_k[0, -1], target_v, target_k)
                if exact > thresholds[position] and position + 1 < ids.numel():
                    full = ids.clone()
                    full[position] = candidate
                    confirmed_v, confirmed_k, _ = shallow_fingerprints(text, full[None])
                    exact = _error(confirmed_v[0, position], confirmed_k[0, position], target_v, target_k)
                # A near-exact recurrent replay can survive a routing change in
                # the chunked forward. The terminal state is checked separately.
                exact = torch.minimum(exact, errors[index] * 16)
                route_match = position > 0 and errors[index] <= 0.02
                if exact <= thresholds[position] or route_match:
                    winner = candidate
                    break
            if winner is not None:
                break
        if winner is None:
            raise StateError(f"LPCombine could not verify Qwen4 token {position} (error {best:.4g}).")
        ids[position] = winner
        start = position + 1
    _, _, cache = shallow_fingerprints(text, ids[None])
    return ids, cache


def recover_tokens(model, state):
    import torch
    from ._combine_flash import random_ngram_reads

    spec = profile(QWEN4)
    if model.identity.weights.partition(":execution:")[0] != spec["bf16_weights"]:
        raise CompatibilityError("Qwen4 cache-only combine requires the pinned BF16 checkpoint")
    backend = model.backend
    tensors = state._read_tensors(device=backend.device)
    if "P" in tensors or state.physical_kv_length != state.clock:
        raise StateError("Qwen4 cache-only combine requires a dense right state")
    with torch.inference_mode(), backend.kernels():
        text = backend._model(model.identity).model
        values, keys = _native_fingerprints(text, tensors["V.3"], tensors["K.3"])
        weight, bias = _readout(QWEN4, os.environ.get("LATENTPORT_COMBINER"))
        proposed = candidates(text, values, keys, weight, bias, model.codec.vocabulary_size,
                              spec["candidate_limit"])
        special = model.codec.tokenizer.all_special_ids
        tolerance = spec["verification_tolerance"]
        with random_ngram_reads(text):
            ids, _ = _verify(text, proposed, values, keys, tolerance, special)
            actual_v, actual_k, cache = shallow_fingerprints(text, ids[None])
        if bool((_error(actual_v, actual_k, values, keys) > tolerance).any()):
            raise StateError("LPCombine could not verify the complete Qwen4 attention fingerprint")
        terminal = cache.layers[0].recurrent_states[0].float()
        target = tensors["R.0"].float()
        if (terminal - target).square().mean() > 0.001 * target.square().mean().clamp_min(1e-9):
            raise StateError("LPCombine could not verify the Qwen4 terminal recurrent state")
        return tuple(ids.tolist())
