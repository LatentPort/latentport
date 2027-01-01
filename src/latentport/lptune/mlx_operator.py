"""Experimental LPTune tensor operator for MLX.

This module does not load a model, manage its state, or hook a decode loop.
Callers own the cache and must verify the exact adapter, checkpoint, recurrent
layout and first-continuation boundary before using the operator in inference.
MLX is optional and imported only when the function is called.
"""
from .bundle import spec, validate_strength


def transform_mlx(state, b, g, *, strength=1.0):
    """Apply the canonical LPTune correction on an MLX CPU or GPU stream.

    Inputs are grouped [V head, K, V] or [layer, V head, K, V].
    Bias and gain are FP32, with gain singleton on the V axis. Cache
    dtype may be FP32, FP16 or BF16; computation is FP32 and the
    output is cast back to that dtype. Inputs are not modified.
    """
    import mlx.core as mx

    strength = validate_strength(strength)
    if not all(isinstance(x, mx.array) for x in (state, b, g)):
        raise ValueError("LPTune MLX requires MLX arrays")
    if (state.ndim not in (3, 4) or any(n <= 0 for n in state.shape)
            or state.shape != b.shape or g.shape != b.shape[:-1] + (1,)):
        raise ValueError("Invalid LPTune recurrent geometry")
    if (state.dtype not in (mx.float32, mx.float16, mx.bfloat16)
            or b.dtype != mx.float32 or g.dtype != mx.float32):
        raise ValueError("Invalid LPTune recurrent precision")
    if strength == 0:
        # Match the native continuation operator: a disabled edit is a no-op.
        return state

    contract = spec()
    x = state.astype(mx.float32)
    epsilon = mx.array(contract["epsilon"], dtype=mx.float32)
    scale = mx.array(contract["scale"], dtype=mx.float32)
    weight = mx.array(strength, dtype=mx.float32)
    feature = x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + epsilon)
    return (x + (scale * weight) * (b + g * feature)).astype(state.dtype)


def transform_mlx_cache(state, b, g, *, strength=1.0):
    """Translate one MLX-LM GatedDeltaNet state into the canonical layout.

    MLX-LM's recurrent state uses [batch, V head, V, K], whereas
    the LPTune bundle uses [V head, K, V] for an individual layer.
    The transposition is material even when K and V have equal size.
    Only a single populated sequence is supported.
    """
    import mlx.core as mx

    strength = validate_strength(strength)
    if not isinstance(state, mx.array) or state.ndim != 4 or state.shape[0] != 1:
        raise ValueError("Expected a single MLX recurrent cache in [1, head, V, K] order")
    if not isinstance(b, mx.array) or not isinstance(g, mx.array):
        raise ValueError("Expected MLX adapter tensors")
    canonical = state[0].swapaxes(-1, -2)
    edited = transform_mlx(canonical, b, g, strength=strength)
    if strength == 0:
        return state
    return edited.swapaxes(-1, -2)[None]


class MLXLPTune:
    """Load a verified upstream LPTune bundle for explicit per-layer edits.

    This does not intercept a model's generation. The caller must first qualify
    the exact model and invoke the edit once at the first-continuation boundary.
    Bundle loading is local-only: resolve/download is a separate explicit step.
    """

    def __init__(self, path, *, dense=False, strength=1.0):
        from pathlib import Path
        import mlx.core as mx
        from .bundle import FILE, inspect_bundle

        if type(dense) is not bool:
            raise ValueError("dense must be a bool")
        self.strength = validate_strength(strength)
        path = Path(path)
        profile = inspect_bundle(path, dense=dense)
        tensors = mx.load(str(path / FILE), format="safetensors")
        if set(tensors) != {"B", "G"}:
            raise ValueError("Unexpected LPTune adapter tensors")
        for key, array in tensors.items():
            if list(array.shape) != profile["shape"][key] or array.dtype != mx.float32:
                raise ValueError("Incompatible LPTune adapter geometry")
        self._bias, self._gain = tensors["B"], tensors["G"]
        self.layers = tuple(profile["layers"])
        self._index = {layer: index for index, layer in enumerate(self.layers)}

    def edit(self, layer, state):
        if type(layer) is not int or layer not in self._index:
            raise ValueError("LPTune adapter does not cover this recurrent layer")
        index = self._index[layer]
        return transform_mlx_cache(state, self._bias[index], self._gain[index],
                                   strength=self.strength)
