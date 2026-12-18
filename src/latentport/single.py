"""Load a model independently of any translator, using the existing Model API."""
import hashlib
from dataclasses import asdict, replace
from pathlib import Path

from .errors import CompatibilityError
from .identity import ModelIdentity
from .model import Model
from .context import (
    NATIVE_POSITIONS,
    PINNED_REVISION,
    CheckpointRotaryContext,
    GlimmerContextOptions,
    ContextOptions,
    Qwen4ContextOptions,
    execution_weights,
)
from ._models import (
    DEFAULT_MODEL,
    FLASH_NEXT,
    GEMMA,
    GLIMMER,
    MODEL_REVISIONS,
    QWEN3,
    QWEN4,
    QWEN36,
    model_geometry,
    native_positions,
)

MODEL = DEFAULT_MODEL
REVISION = PINNED_REVISION


def _weight_fingerprint(path):
    """Bind Transformers snapshots to actual tensor files, including local checkpoints."""
    files=sorted(Path(path).glob("*.safetensors"))
    if not files:
        raise CompatibilityError("Transformers loading requires safetensors model weights")
    # Identity verification can read tens of GB on a cold disk. Use the same
    # progress controls as Hub downloads rather than leaving startup silent.
    from huggingface_hub.utils import tqdm
    combined=hashlib.sha256()
    for file in tqdm(files, desc="Verifying model weight shards", unit="shard"):
        digest=hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b""):
                digest.update(block)
        combined.update(file.name.encode()+b"\0"+digest.digest())
    return combined.hexdigest()


def load_model(repo: str = MODEL, *, revision: str | None = None, backend: str = "bf16",
               model_path: str | Path | None = None, native_options=None,
               position_policy: str | None = None, max_kv_positions: int | None = None,
               max_logical_positions: int | None = None) -> Model:
    """Load a standalone checkpoint using its pinned revision by default.

    ``max_kv_positions`` bounds physical attention memory. Qwen4 and Muse Glimmer default to
    their native range of 1,048,576 for both physical and logical positions.
    Set ``max_logical_positions`` to select the logical context length before ingestion.
    ``State.compact`` retains the same position policy throughout a lineage.
    """
    from ._combine import ALIASES, load_profile
    alias = ALIASES.get(repo.casefold())
    repo = alias or repo
    if backend not in ("bf16", "nf4", "gguf"):
        raise ValueError("backend must be 'bf16', 'nf4' or 'gguf'")
    if native_options is not None and backend != "gguf":
        raise ValueError("native_options requires backend='gguf'")
    if backend == "gguf":
        from ._native.engine import NativeOptions
        if native_options is not None and not isinstance(native_options, NativeOptions):
            raise TypeError("native_options must be NativeOptions")
    if repo not in MODEL_REVISIONS:
        raise CompatibilityError(f"Unsupported standalone model: {repo}")
    policy = position_policy if position_policy is not None else getattr(native_options, "position_policy", "default")
    native_limit = native_positions(repo)
    default_capacity = native_limit if repo in (QWEN4, GLIMMER) else NATIVE_POSITIONS
    capacity = max_kv_positions if max_kv_positions is not None else getattr(native_options, "physical_limit", default_capacity)
    separate_decoder = repo in (QWEN4, QWEN3, GEMMA, GLIMMER, FLASH_NEXT)
    if max_logical_positions is None:
        max_logical_positions = getattr(native_options, "max_logical_positions", None)
    if max_logical_positions is not None:
        if type(max_logical_positions) is not int or max_logical_positions < 1:
            raise ValueError("max_logical_positions must be a positive integer")
        if max_logical_positions > native_limit and position_policy is None and policy == "default":
            policy = "yarn4" if backend == "gguf" or max_logical_positions == 4 * native_limit else "yarn"
    if separate_decoder and backend == "gguf" and policy != "default":
        raise CompatibilityError("This GGUF model requires native text positions")
    if backend == "gguf" and policy not in ("default", "yarn4"):
        raise CompatibilityError("The GGUF backend supports native or static YaRN4 positions")
    if repo == GLIMMER:
        if policy != "default":
            raise CompatibilityError("Muse Glimmer 1.5 requires native positions")
        context_type = GlimmerContextOptions
    elif repo == QWEN4:
        context_type = Qwen4ContextOptions
    else:
        context_type = CheckpointRotaryContext if separate_decoder and policy != "default" else ContextOptions
    context = context_type(policy, capacity, max_logical_positions, native_limit)
    if repo == QWEN3:
        context = replace(context, physical_limit=min(capacity, native_limit))
    if alias is not None:
        repo, profile_revision = load_profile(alias)
        if revision is None:
            revision = profile_revision
    if revision is None:
        revision = MODEL_REVISIONS[repo]
    if (repo != MODEL or backend == "nf4" or context.position_policy != "default") and revision != MODEL_REVISIONS[repo]:
        raise CompatibilityError("NF4 and extended positions require the exact pinned model revision")
    from ._dependencies import require_backend
    if repo == QWEN3 and policy == "default":
        from ._reference.qwen3 import Qwen3ContextOptions
        context = Qwen3ContextOptions(policy, context.physical_limit, max_logical_positions, native_limit)
    if repo in (GEMMA, GLIMMER, QWEN3, QWEN4):
        require_backend(backend, transformer_only=True)
    else:
        require_backend(backend)
    if repo == QWEN4 and backend != "gguf":
        try:
            from ._reference.qwen4 import Qwen4Backend
        except ImportError as exc:
            raise CompatibilityError('Install "latentport[qwen4]" or "latentport[qwen4-nf4]" for Qwen4 CUDA execution') from exc
    from .hub import model_snapshot
    geometry = model_geometry(repo)
    spec = {"repo_id": repo, "revision": revision, "metadata_files": {}, "geometry": geometry,
            "template_kwargs": {"enable_thinking": False}}
    if repo == GLIMMER:
        spec["template_kwargs"] = {"reasoning_effort": "low"}
    # Resolve pinned tokenizer metadata even when the weights are a local GGUF.
    if repo == QWEN4:
        from .hub import _snapshot
        metadata = _snapshot(repo, revision, patterns=["config.json", "tokenizer-compat/*"])
        tokenizer_path = metadata / "tokenizer-compat"
    else:
        metadata = model_snapshot(spec, metadata_only=True)
        tokenizer_path = metadata
    resolved = metadata.name
    if len(resolved) == 40 and all(c in "0123456789abcdef" for c in resolved):
        revision = spec["revision"] = resolved
    for name in ("config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        path = tokenizer_path / name if name != "config.json" else metadata / name
        if path.exists():
            key = f"tokenizer-compat/{name}" if repo == QWEN4 and name != "config.json" else name
            spec["metadata_files"][key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                            "bytes": path.stat().st_size}
    if backend in ("bf16", "nf4"):
        from ._reference.bf16 import BF16Backend
        runtime_type = Qwen4Backend if repo == QWEN4 else BF16Backend
        if repo == QWEN3:
            from ._reference.qwen3 import Qwen3Backend
            runtime_type = Qwen3Backend
        if repo == GLIMMER:
            from ._reference.glimmer import GlimmerBackend
            runtime_type = GlimmerBackend
        if repo == GEMMA:
            from ._reference.gemma import GemmaBackend
            runtime_type = GemmaBackend
        if repo == FLASH_NEXT:
            from ._reference.flash_next import FlashNextBackend
            runtime_type = FlashNextBackend
        quantization = None
        if backend == "nf4":
            from ._reference.nf4 import NF4Backend, NF4_CONFIG
            quantization = NF4_CONFIG
            if not separate_decoder:
                runtime_type = NF4Backend
            elif repo in (FLASH_NEXT, QWEN4):
                quantization = {**quantization, "expert_quantization": "nf4-on-demand"}
        if repo == QWEN36:
            from ._reference.qwen36 import Qwen36Backend
            runtime_type = Qwen36Backend
        if model_path is None:
            model_path=model_snapshot(spec,metadata_only=False)
        runtime = runtime_type({"target": model_path}, {"target": spec}, options=context, precision=backend,
                              resolver=lambda side, metadata_only=False: model_snapshot(spec, metadata_only=metadata_only))
        weights = execution_weights(backend+"-sha256:"+_weight_fingerprint(model_path), context, quantization=quantization)
    elif backend == "gguf":
        from .gguf import GGUFBackend
        from ._native.engine import Engine, GlimmerNativeOptions, NativeOptions, Qwen4NativeOptions, library_path
        if model_path is None:
            raise ValueError("GGUF execution requires model_path")
        default_size = context.physical_limit
        if context.position_policy != "yarn4":
            default_size = min(66560, default_size)
            if separate_decoder and repo not in (QWEN4, GLIMMER) and max_kv_positions is None:
                default_size = min(8192, default_size)
        option_type = {QWEN4: Qwen4NativeOptions, GLIMMER: GlimmerNativeOptions}.get(repo, NativeOptions)
        if repo in (QWEN4, GLIMMER) and max_kv_positions is not None:
            default_size = context.physical_limit
        overrides = dict(position_policy=context.position_policy, physical_limit=context.physical_limit,
                         max_logical_positions=max_logical_positions)
        if native_options is None:
            options = option_type(context_size=default_size, mtp_drafts=0, **overrides)
        elif repo in (QWEN4, GLIMMER):
            options = option_type(**(asdict(native_options) | overrides))
        else:
            options = replace(native_options, **overrides)
        if separate_decoder:
            if repo == FLASH_NEXT:
                from ._native.flash_sequence import FlashSequenceBackend as SequenceBackend
            elif repo == GLIMMER:
                from ._native.flash_sequence import GlimmerSequenceBackend as SequenceBackend
            elif repo == QWEN4:
                from ._native.flash_sequence import Qwen4SequenceBackend as SequenceBackend
            else:
                from ._native.sequence import SequenceBackend
            runtime = SequenceBackend(model_path, tokenizer_path, spec, options, context)
            weights = runtime.weights()
        else:
            library_path(options.library)
            class SingleGGUFBackend(GGUFBackend):
                def _get_native(self):
                    if self._engine is None:
                        self._engine = Engine(None, self.paths["target"], None, None, self.options)
                        self._engine.geometry["target"] = geometry
                    return self._engine
            manifest = {"models": {"target": spec}, "runtime": {"template_kwargs": {"target": spec["template_kwargs"]}}}
            runtime = SingleGGUFBackend(model_path, model_path, metadata, manifest, options=options)
            runtime.geometry["target"] = geometry
            weights = runtime.weights("target")
    template_key = "tokenizer-compat/chat_template.jinja" if repo == QWEN4 else "chat_template.jinja"
    template = spec["metadata_files"].get(template_key)
    if template is None:
        import json
        text = json.loads((tokenizer_path / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"]
        template = {"sha256": hashlib.sha256(text.encode()).hexdigest()}
    identity = ModelIdentity(repo, revision, runtime.name, weights, revision,
                             template["sha256"], runtime.state_abi)
    if repo == QWEN4 and backend != "gguf":
        runtime.tokenizer_path = tokenizer_path
    model = Model(identity, runtime, role="target")
    if revision == MODEL_REVISIONS[repo]:
        from ._combine_activation import for_model

        model._embedding_cache = for_model(runtime, identity, model_path)
    return model
