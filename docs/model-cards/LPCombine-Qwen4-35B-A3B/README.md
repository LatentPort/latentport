---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: latentport
tags:
- latentport
- state-combination
- kv-cache
---

# LPCombine-Qwen4-35B-A3B

Created by [Simon P. Villani](https://au.linkedin.com/in/simon-villani).

[LatentPort](https://latentport.com/#combine) · [Source](https://github.com/LatentPort/latentport) · [PyPI](https://pypi.org/project/latentport/)

LPCombine joins two independently captured Qwen4 text states in left-to-right
order. Cache-only combine recovers the right state's tokens and replays them
through the left state. Both states must share the same model identity.

## Install

| Backend | Installation | Base weights |
| --- | --- | --- |
| BF16 | `pip install "latentport[qwen4]>=0.4.16"` | Pinned Qwen checkpoint |
| NF4 | `pip install "latentport[qwen4-nf4]>=0.4.16"` | Same Qwen checkpoint, quantized by the runtime |
| GGUF | `pip install "latentport[qwen4-gguf]>=0.4.16"` | Qwen4 GGUF |

## Usage

```python
import latentport as lp

with lp.load_model("latentport/LPCombine-Qwen4-35B-A3B", backend="bf16") as model:
    left = model.prefill("Nora belongs to team X.\n")
    with model.live() as cache:
        cache.append("Team X uses the passcode cedar.\n")
        right = cache.snapshot()
    joined = model.combine(left, right, method="cache")
    with model.session(joined) as session:
        print(session.ask("What is Nora's team passcode?").text)
```

For NF4, use `backend="nf4"`. The CUDA runtime packs eligible dense projections
and streams NF4 expert projections as needed.

For GGUF, use `backend="gguf"` and pass the local GGUF as `model_path`. For a
split GGUF, pass the first shard and keep all shards in the same directory.
The default runtime uses the pinned Windows or Linux x64 CPU build. For GPU
offload, supply the llama.cpp b12977 library and `gpu_layers` through
`lp.NativeOptions`.

All three backends can recover tokens from input embedding channels saved
with each newly captured state. Earlier BF16 states use a trained readout of
the first full attention layer's keys and values. `method="tokens"` uses a
retained token history when present.

## Evaluation

The BF16 and quantized receipts compare cache-only combine against native
append using the same backend and weights. Tests remove the right state's
text and token metadata and compare logits after appending and after saving,
reloading, and continuing a combined state.
[BF16 results](runtime-validation.json) · [NF4 and GGUF results](quantized-runtime-validation.json)

## Artifacts

`model.safetensors` contains the BF16 readout. The profile configuration records
its checksum, training size, and pinned base checkpoint. Download base weights
separately. [Profile configuration](config.json) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [GGUF checkpoint](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

The readout and runtime are distributed under Apache-2.0.
