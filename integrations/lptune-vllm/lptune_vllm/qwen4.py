"""Qwen4-35B DFlash2 attention inputs for the pinned eager vLLM runner."""
from copy import copy


def register_config():
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig as Base,
        register_model_config,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
    from .bundle import DIGEST

    class WithDFlash2(Base):
        @staticmethod
        def verify_and_update_config(config):
            spec = config.speculative_config
            tune = config.additional_config.get("lptune", {})
            if (spec is None or tune.get("sha256") != DIGEST
                    or config.parallel_config.worker_cls != __package__ + ".worker.LPTuneWorker"
                    or type(spec.speculator_config) is not DFlash2SpeculatorConfig):
                return Base.verify_and_update_config(config)
            # Keep the upstream HC, dtype, PLE and QSA checks. Its stock
            # proposer allowlist has no bridge for the attention-mix inputs.
            target = copy(config)
            target.speculative_config = None
            Base.verify_and_update_config(target)
            draft = spec.draft_model_config.hf_config.dflash_config
            if draft.get("feature_tap_mode", "attn_mix") != "attn_mix":
                raise ValueError("Qwen4 requires an attn_mix DFlash2 checkpoint")
            if not draft.get("target_layer_ids") or not draft.get("selector_top_k"):
                raise ValueError("DFlash2 requires target layer IDs and a candidate selector")

    for architecture in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration"):
        register_model_config(architecture, WithDFlash2)


def attach_inputs(model, layer_ids):
    """Collect the H-wide mixed input, not the flattened HC residual streams.

    The vLLM DFlash layer resolver has already added one to each trained
    layer ID. Hooks belong to this single eager model instance only.
    """
    layers = model.language_model.model.layers
    if (not layer_ids or len(set(layer_ids)) != len(layer_ids)
            or any(i < 0 or i >= len(layers) for i in layer_ids)):
        raise ValueError("Invalid DFlash2 target layers")
    captures = {}

    def capture(index):
        def take(module, args, kwargs):
            # Both QSA and GDN receive the projection of the four HC streams
            # as hidden_states. Capture before either module can reuse it.
            captures[index] = kwargs["hidden_states"].clone()
        return take

    def collect(module, args, output):
        if len(captures) != len(layer_ids):
            raise RuntimeError("Incomplete Qwen4 DFlash2 attention inputs")
        return output, [captures.pop(i) for i in layer_ids]

    def clear(module, args):
        captures.clear()

    model.register_forward_pre_hook(clear)
    for i in layer_ids:
        layer = layers[i]
        attention = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        attention.register_forward_pre_hook(capture(i), with_kwargs=True)
    model.register_forward_hook(collect)
