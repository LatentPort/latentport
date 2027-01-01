# Experimental Apple Silicon LPTune operator

This is a scoped numerical operator, not a supported inference backend or a model integration. It preserves the published LPTune adapter format and existing backends. It does not load a model, hook a sampler, change its cache, or download anything.

The optional Python entry point, `latentport.lptune.mlx_operator`, uses MLX FP32 arithmetic and returns the original recurrent cache precision. For direct tensors, `transform_mlx` accepts canonical [head, K, V] or [layer, head, K, V] geometry. The Apple MLX-LM GatedDeltaNet cache uses [batch, head, V, K] in its [recurrent state implementation](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/layers/recurrent.py#L69-L92); `transform_mlx_cache` performs transposition on entry and exit, with exactly one sequence. This matters even for square K/V axes.

`MLXLPTune(directory, dense=False, strength=1.0)` verifies the local upstream bundle using the existing exact manifest and SHA-256 checks, loads the allowed tensors into MLX, validates the layer/shape/dtype, and provides explicit per-layer edits. Do not pass an unqualified model merely because its tensor shapes are similar. Both model and adapter identity must be verified by the inference integration before invoking this operator.

## Reproduce the numerical tests

On Apple Silicon with Python 3.13 and macOS 26:

```sh
python3 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install 'mlx==0.33.0' 'mlx-metal==0.33.0' 'numpy==2.6.0'
PYTHONPATH=src .venv-mlx/bin/python -m unittest discover -s tests -p test_lptune_mlx.py -v
```

For the optional real adapter test, use the exact verified Qwen4 adapter directory (the small adapter only, no base model):

```sh
export LPTUNE_MLX_BUNDLE=/path/to/verified/lptune/adapter
export HF_HUB_OFFLINE=1
PYTHONPATH=src .venv-mlx/bin/python -m unittest discover -s tests -p test_lptune_mlx.py -v
```

The optional test verifies all 30 actual Qwen4 recurrent-layer corrections against upstream's NumPy reference using synthetic inputs; no model inference. The other tests cover CPU/Metal parity, non-square K/V axis transformation, cache precision and unchanged original state, zero-strength disable, invalid shapes/dtypes/strengths, missing bundle failure and no network access.

Tested on a single arm64 Apple M4 Max (macOS 26.6.2, Python 3.13.1, MLX/MLX-Metal 0.33.0 and NumPy 2.6.0): 9/9 MLX tests, including real released Qwen4 adapter on Metal, 9/9 existing lightweight distribution tests. The actual downloaded bundle was verified by the upstream pinned manifest and SHA-256; state inputs were synthetic. No base model was loaded.

## Real-model experimental smoke

The optional harness `scripts/smoke_lptune_mlx.py` exercises a separate MLX-LM 0.32.2 single-sequence greedy path on the same Mac. It requires a local model and adapter, refuses remote custom model code, requires the caller to explicitly confirm the GPU is free and opt into an unqualified local model, enforces exact dense recurrent geometry and a bounded output budget, and builds all 48 replacements before publishing them into the local working cache. It samples the first token natively; the one-token case applies zero edits. It is not a server or a production inference backend.

```sh
.venv-mlx/bin/python -m pip install 'mlx-lm==0.32.2'
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv-mlx/bin/python scripts/smoke_lptune_mlx.py \
  --model /path/to/local/qwen3.8-27b \
  --adapter /path/to/verified/dense-adapter \
  --gpu-is-free --allow-local-unqualified-model --panel --max-tokens 32
# Separately, use --reasoning-panel --max-tokens 512 for the reasoning comparison.
```

Tested on an existing public community-converted Qwen3.8-27B-oQ4e-mtp checkpoint (default 4-bit affine; MTP disabled for this harness), using the published dense LPTune adapter digest `2f7da371c4c2ed3d7c440b36f830f39e708ab0a90a58930f6c43777384adb195`. Config SHA-256 `0a38763357d93f73e6a00cb69d26de7cce23de5652be8d51ecfd20556e9889f0`; official base-weight revision not independently certified. No downloads of model weights. All prompts were synthetic and no generated code was executed.

| Paired panel | Native correct | LPTune correct | Native output tokens | LPTune output tokens |
|---|---:|---:|---:|---:|
| Exact short answers, 32-token limit | 10/10 | 10/10 | 24 | 24 |
| Reasoning, initial 192-token limit | 1/4 | 1/4 | 760 | 708 |
| Same reasoning tasks, 512-token limit | 4/4 | 4/4 | 925 | 817 |

The initial reasoning limit capped three answers in each arm, retained above as incomplete. With the larger limit, no answer was capped; all four first tokens matched; 48 recurrent edits were applied to each tuned continuation, zero to native. Warm-up and alternating order used for paired panels. Aggregate elapsed time across the four 512-token reasoning cases: 38.26 s native, 34.13 s tuned (10.8% less); tokens 11.7% fewer. Combined peak Metal memory 17.30 GB (about 16.11 GiB). The one-token run preserved the native first token and applied zero edits.

These are small diagnostic panels, not a representative coding benchmark or evidence of general quality equivalence. No throughput or speed claim extends beyond this tested checkpoint, machine, configuration, prompts and reasoning budget.

## Not yet qualified

- Official model revision provenance and additional model/quantization variants; Qwen4 actual-model inference not exercised by this harness.
- Production integration, independent same-model prompt-cache reuse, cancellation, concurrent requests, quality/throughput across a broad coding benchmark.
- Cross-model transfer, LPCompact/LPCombine, persistent native state, speculative or batched decode.
- Midium or other third-party inference engine integration.

MLX-LM's [single-sequence generator](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/generate.py#L477-L494) can schedule a subsequent model forward before yielding the first token; applying an edit after the first yielded token is therefore not a safe integration point. A continuation implementation must control the first native sample, EOS/one-token/cancellation behavior, cache ownership, rollback, and the actual next forward. Do not count the current operator tests as evidence of full model equivalence or Mac port completion.
