"""One LPTune operator for all native reasoning modes.

The caller owns the model and cache. Nothing in this module renders chat messages,
selects a reasoning effort or keeps a conversation in the adapter.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .bundle import ADAPTER, FILE, LAYERS, DENSE_LAYERS, resolve, spec, validate_strength




class LPTune:
    """Verified FP32 LPTune adapter for a single sequence at a time."""

    def __init__(self, identifier=ADAPTER, *, device="cpu", offline=False, strength=1.0):
        from safetensors.torch import load_file

        self.strength = validate_strength(strength)
        path = resolve(identifier, offline=offline)
        weights = load_file(str(Path(path) / FILE), device=str(device))
        self._bias = weights["B"]
        self._gain = weights["G"]
        layers = DENSE_LAYERS if self._bias.shape[0] == 48 else LAYERS
        self._index = {number: index for index, number in enumerate(layers)}
        self._scale = spec()["scale"]
        self._epsilon = spec()["epsilon"]

    def _edit(self, index, original):
        import torch

        if (not isinstance(original, torch.Tensor) or
                tuple(original.shape) != (1, *self._bias.shape[1:]) or
                not original.is_floating_point()):
            raise ValueError("LPTune requires populated state matching the adapter")
        if original.device != self._bias.device:
            raise ValueError("Load LPTune on the recurrent cache device")
        if not self.strength:
            return original
        state = original.detach().float()
        feature = state * torch.rsqrt(state.square().mean(dim=-1, keepdim=True) + self._epsilon)
        return (state + (self._scale * self.strength) * (self._bias[index] + self._gain[index] * feature)).to(original.dtype)

    @contextmanager
    def continuation(self, cache):
        """Enter after native prefill and sampling, only if the first token will be consumed.

        Enclose the first decode forward or the entire continuation. Use the same
        live cache across turns of one conversation. Start a clean cache for a
        different conversation. Only state index zero of each recurrent layer is
        intercepted, once. Later reads see the model's own evolving state.
        """
        native = getattr(cache, "get_recurrent_state", None)
        if not callable(native) or not hasattr(cache, "__dict__"):
            raise TypeError("Expected a Qwen4 cache with get_recurrent_state")
        if getattr(native, "_lptune_active", False):
            raise RuntimeError("This cache already has an active LPTune turn")
        used = set()

        def read(layer_idx, state_idx=0):
            original = native(layer_idx, state_idx=state_idx)
            if state_idx != 0 or layer_idx not in self._index or layer_idx in used:
                return original
            value = self._edit(self._index[layer_idx], original)
            used.add(layer_idx)
            return value

        read._lptune_active = True
        local = "get_recurrent_state" in vars(cache)
        cache.get_recurrent_state = read
        try:
            yield
            if len(used) != len(self._index):
                raise RuntimeError(f"Incomplete LPTune continuation, missing layers {sorted(set(self._index) - used)}")
        finally:
            if local:
                cache.get_recurrent_state = native
            else:
                del cache.get_recurrent_state

    def generate(self, model, *args, **kwargs):
        """Run one assistant response using the model's native generate().

        Use the native tokenizer's chat template to select the effort. Supports
        single-sequence eager, cached greedy or sampling generation. Call once per
        assistant response. As with generate(), pass prior cache and only the new
        input suffix for persistent multi-turn use. The model must be exclusive
        to this call while its temporary forward hook is active.
        """
        from transformers import LogitsProcessorList

        config = kwargs.get("generation_config") or model.generation_config

        def option(name, default):
            value = kwargs.get(name)
            if value is None:
                value = getattr(config, name, None)
            # Transformers 5 fills unset generation defaults inside generate().
            return default if value is None else value

        if (not option("use_cache", True) or option("num_beams", 1) != 1 or
                option("num_return_sequences", 1) != 1 or kwargs.get("assistant_model") is not None
                or option("prompt_lookup_num_tokens", None) is not None):
            raise ValueError("LPTune requires cached single-sequence generation without speculation")
        if getattr(model, "_lptune_generating", False):
            raise RuntimeError("Concurrent LPTune generation on one model is unsupported")

        # HF calls processors after prefill (including chunked prefill) and before
        # sampling. Arm on that boundary and wait for the next actual forward.
        # EOS, cancellation and first-token limits therefore perform zero edits.
        samples = 0
        started = False

        def boundary(input_ids, scores):
            nonlocal samples
            if scores.shape[0] != 1:
                raise ValueError("LPTune requires a single sequence")
            if samples and not started:
                raise RuntimeError("LPTune requires eager decoding through the model forward hook")
            samples += 1
            return scores

        def before_forward(module, inputs, options):
            nonlocal started
            if samples and not started:
                # The pinned Qwen4 forward takes "cache". Other Transformers
                # wrappers expose the same cache under "past_key_values".
                cache = options.get("cache")
                if cache is None:
                    cache = options.get("past_key_values")
                stack.enter_context(self.continuation(cache))
                started = True

        processors = LogitsProcessorList(kwargs.pop("logits_processor", None) or ())
        processors.append(boundary)
        with ExitStack() as stack:
            model._lptune_generating = True
            stack.callback(delattr, model, "_lptune_generating")
            hook = model.register_forward_pre_hook(before_forward, with_kwargs=True)
            stack.callback(hook.remove)
            result = model.generate(*args, logits_processor=processors, **kwargs)
            if not samples:
                raise RuntimeError("The generation backend did not expose a sampling boundary")
            return result
