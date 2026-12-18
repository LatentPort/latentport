"""LPCompact: an immutable state-to-state attention-memory operation."""
from dataclasses import replace
from time import perf_counter
from uuid import uuid4

from ..errors import CapabilityError, StateError
from .._models import (
    FLASH_ABI, FLASH_NEXT, GEMMA, GEMMA_ABI, GLIMMER, GLIMMER_ABI, GLIMMER_GGUF_ABI,
    MODEL_REVISIONS, QWEN3, QWEN3_ABI, QWEN4, QWEN4_ABI, QWEN4_GGUF_ABI, model_geometry,
)
from ..identity import CompactionInfo
from .._positions import physical_length
from .policy import budget, choose, MIN_CONTEXT


def _device(values):
    return next(value.device for name, value in values.items() if name.startswith("V."))


def compact(state, *, ratio=8, force=False, allow_unqualified=False):
    # Validate before loading the selector or materializing a disk snapshot.
    budget(0, ratio)
    if type(force) is not bool:
        raise TypeError("force must be a bool")
    repo = state.identity.repo_id
    if repo not in MODEL_REVISIONS or state.identity.backend not in ("bf16", "gguf", "nf4", "reference"):
        raise CapabilityError("LPCompact requires a supported model and state backend")
    if state.identity.revision != MODEL_REVISIONS[repo]:
        raise CapabilityError("LPCompact requires the trained base revision")
    from .compatibility import require_weights
    require_weights(state.identity, allow_unqualified=allow_unqualified)
    if repo == QWEN4 and state.identity.state_abi == QWEN4_GGUF_ABI and state.identity.backend == "gguf":
        return _compact_sequence(state, ratio, force)
    if repo == GLIMMER:
        if state.identity.backend == "gguf" and state.identity.state_abi == GLIMMER_GGUF_ABI:
            return _compact_sequence(state, ratio, force)
        if state.identity.backend not in ("bf16", "nf4") or state.identity.state_abi != GLIMMER_ABI:
            raise CapabilityError("Muse Glimmer requires its complete sliding and global attention state")
    is_flash = repo == FLASH_NEXT
    if is_flash and (state.identity.state_abi != FLASH_ABI or state.identity.backend != "bf16"):
        raise CapabilityError("Flash-Next requires its complete BF16 indexed state")
    if repo == QWEN4 and (state.identity.state_abi != QWEN4_ABI or state.identity.backend not in ("bf16", "nf4")):
        raise CapabilityError("Qwen4 requires its complete indexed state")
    if repo == QWEN3 and (state.identity.state_abi != QWEN3_ABI or state.identity.backend != "bf16"):
        raise CapabilityError("Qwen3 requires its complete BF16 attention state")
    if repo == GEMMA and (state.identity.state_abi != GEMMA_ABI or state.identity.backend != "bf16"):
        raise CapabilityError("Gemma 4 requires its complete BF16 sliding and global attention state")
    if repo not in (QWEN4, QWEN3, GEMMA, GLIMMER, FLASH_NEXT) and state.identity.state_abi not in ("qwen3.5.complete-hybrid.v1",
                                        "llama.cpp.b19cbe9.qwen3.5.complete-hybrid.bf16.v2"):
        raise CapabilityError("LPCompact requires a supported complete hybrid-state layout")
    from .._reference.native import validate_components
    from ..state import INPUT_EMBEDDINGS
    import torch
    values = state._read_tensors()
    geometry = model_geometry(repo)
    validate_components(values, state.clock, "target", geometry=geometry, native_precision=state.identity.backend == "gguf")
    physical = physical_length(values, state.clock)
    target = budget(physical, ratio)
    if (not force and physical < geometry.get("minimum_context", MIN_CONTEXT)) or target == physical:
        return state
    device = _device(values)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    sync()
    started = perf_counter()
    from .weights import score
    with torch.inference_mode():
        scores = score(values, repo)
        if is_flash or repo == QWEN4:
            from ..flash_next import _blocks
            indices = _blocks(torch.tensor(scores, device=device), max(target, 1024 + physical % 4))
            target = indices.numel()
        else:
            indices = torch.tensor(choose(scores, target), device=device, dtype=torch.long)
        # Unchanged tensors share immutable storage, just like State.fork().
        # All backend writes already materialize a private working copy.
        out = {name: value.index_select(2, indices.to(value.device)) if name.startswith(("K.", "V.")) else value
               for name, value in values.items()}
        if is_flash or repo == QWEN4:
            for name, value in values.items():
                if name.startswith("I."):
                    rows = indices if is_flash else indices[::4] // 4
                    out[name] = value.index_select(1, rows.to(value.device))
        positions = values["P"] if "P" in values else torch.arange(state.clock, device=device)
        out["P"] = positions.index_select(0, indices.to(positions.device))
    validate_components(out, state.clock, "target", geometry=geometry, native_precision=state.identity.backend == "gguf")
    sync()
    elapsed = perf_counter() - started
    kv_before = sum(v.numel() * v.element_size() for k, v in values.items() if k.startswith(("K.", "V.", "SK.", "SV.")))
    kv_after = sum(v.numel() * v.element_size() for k, v in out.items() if k.startswith(("K.", "V.", "SK.", "SV.")))
    protected = 1024 + physical % 4 if is_flash or repo == QWEN4 else 1024
    info = CompactionInfo("LPCompact", "0.1", ratio, physical, target, state.clock,
                          kv_before, kv_after, elapsed, max(0, target - protected), target <= protected)
    embeddings = state._input_embeddings()
    if embeddings is not None:
        out[INPUT_EMBEDDINGS] = embeddings
    return replace(state, _components=out, _snapshot=None, _disk_index=None,
                   state_id=uuid4().hex, parent_id=state.state_id, shares_storage=True,
                   origin="compaction", compaction=info)


def _compact_sequence(state, ratio, force):
    import numpy as np
    import torch
    from .._models import feature_layers
    from ..state import INPUT_EMBEDDINGS
    from .weights import score

    repo = state.identity.repo_id
    if repo == GLIMMER:
        from .._native.glimmer_state import KV_LAYERS, GlimmerArchive as SequenceArchive
    else:
        from .._native.qwen4_state import KV_LAYERS, SequenceArchive
    geometry = model_geometry(repo)
    values = state._read_tensors(device="cpu")
    archive = SequenceArchive(values["sequence"].numpy())
    positions = archive.positions
    if (("P" in values and not np.array_equal(values["P"].numpy(), positions))
            or len(positions) != state.physical_kv_length or positions.max() != state.clock - 1):
        raise StateError("GGUF positions differ from the saved sequence")
    physical = len(positions)
    target = budget(physical, ratio)
    if (not force and physical < MIN_CONTEXT) or target == physical:
        return state

    started = perf_counter()
    order = positions.argsort()
    features = {}
    for layer in feature_layers(repo):
        rows = archive.attention.values[KV_LAYERS.index(layer)].values()
        shape = physical, geometry["kv_heads"], geometry["head_dim"]
        features[f"V.{layer}"] = torch.from_numpy(rows[order].reshape(shape)).transpose(0, 1).unsqueeze(0)
    protected = 1024
    with torch.inference_mode():
        scores = score(features, repo)
        if repo == QWEN4:
            from ..flash_next import _blocks
            protected += physical % 4
            selected = _blocks(torch.tensor(scores), max(target, protected)).numpy()
        else:
            selected = choose(scores, target)
    indices = order[selected]
    raw = torch.from_numpy(archive.compact(indices))
    out = {**values, "sequence": raw, "P": torch.from_numpy(positions[indices].astype(np.int64))}
    embeddings = state._input_embeddings()
    if embeddings is not None:
        out[INPUT_EMBEDDINGS] = embeddings
    retained = len(indices)
    kv_bytes = sum(rows.data.nbytes for rows in (*archive.attention.keys, *archive.attention.values))
    local = 0
    if repo == GLIMMER:
        local = sum(rows.data.nbytes for rows in (*archive.sliding.keys, *archive.sliding.values))
    info = CompactionInfo("LPCompact", "0.1", ratio, physical, retained, state.clock, kv_bytes + local,
                          kv_bytes // physical * retained + local, perf_counter() - started,
                          max(0, retained - protected), retained <= protected)
    return replace(state, _components=out, _snapshot=None, _disk_index=None,
                   state_id=uuid4().hex, parent_id=state.state_id, shares_storage=True,
                   origin="compaction", compaction=info)
