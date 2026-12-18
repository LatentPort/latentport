---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
library_name: latentport
tags:
- latentport
- state-combination
- kv-cache
---

# LPCombine-Muse-Glimmer-1.5-30B

LPCombine joins two independently captured Muse Glimmer 1.5 text states in
left-to-right order. The result is a new state that you can query, save, or
fork. Both inputs must use the same checkpoint, backend, and execution settings.

## Quick start

Install the runtime for your backend.

| Backend | Install | Base weights |
| --- | --- | --- |
| BF16 | `pip install "latentport[muse]>=0.4.18"` | Meta BF16 checkpoint |
| NF4 | `pip install "latentport[muse-nf4]>=0.4.18"` | Meta BF16 checkpoint with runtime NF4 quantization |
| GGUF | `pip install "latentport[muse]>=0.4.18"` | Local Muse Glimmer 1.5 GGUF |

```python
import latentport as lp

profile = "latentport/LPCombine-Muse-Glimmer-1.5-30B"
with lp.load_model(profile, backend="nf4") as model:
    model.codec.template_kwargs.update(reasoning_effort="low")
    left = model.prefill("Nora belongs to team X.\n")
    with model.live() as cache:
        cache.append("Team X uses the passcode cedar.\n")
        right = cache.snapshot()
    joined = model.combine(left, right, method="cache")
    with model.session(joined) as session:
        answer = session.ask(
            "What is Nora's team passcode? Reply with the single word.",
            max_new_tokens=1024,
        )
        response = model.codec.decode(answer.token_ids, special=True)
        if answer.finished and "to=user<|message|>" in response:
            print(response.rsplit("to=user<|message|>", 1)[1].removesuffix("<|eot|>").strip())
```

For BF16 use `backend="bf16"`. The runtime can stream decoder layers from
host memory on a single GPU. For GGUF pass `backend="gguf"` and
`model_path="/path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf"`. The default GGUF
loader installs llama.cpp b12977 for Windows or Linux x64 CPUs. For CUDA
offload, pass `native_options=lp.NativeOptions(library="/path/to/libllama.so", gpu_layers=-1)`
with the corresponding b12977 CUDA build.

## Cache-only recovery

The BF16 and NF4 readout projects first-layer attention values from 256 to
96 dimensions. It retrieves candidates from the loaded model's vocabulary
and verifies each candidate against the original value vectors. After the
first sliding window rolls over, the runtime recovers tokens from input
embedding channels saved with the state. GGUF uses these channels throughout.
The runtime replays the recovered tokens through the left state.

`method="tokens"` uses a recorded token history. The default `method="auto"`
uses that history when available and otherwise selects cache-only recovery.

## Training and validation

The shared readout was trained on paired BF16 and NF4 projections on an
NVIDIA L40S. It retrieved the correct first candidate for all 4,096 held-out
tokens in each format.

In 19 cache-only comparisons, the joined state produced exactly the same
logits as native append on the same backend, both immediately and after
saving, reloading and appending a suffix. The four short cases on each
backend also matched on five generated tokens. The long case used a
2,051-token right state.

| Backend | Short cases | Long case |
| --- | ---: | ---: |
| BF16 | 4/4 | 1/1 |
| NF4 | 4/4 | 1/1 |
| GGUF Q4_K_M on CUDA | 4/4 | 1/1 |
| GGUF Q4_K_M on CPU | 4/4 | Untested |

On NF4 we also compared complete generated token sequences for two-part
lookup, arithmetic and Python evaluation prompts. With a budget of 1,024
tokens, the joined and native runs matched token for token in all six
comparisons. Both answered all three correctly at `low` reasoning effort.
At the model's default `xhigh` setting both answered arithmetic and Python
correctly and reached the generation budget before finishing the lookup.
This small sample checks behavior on the specific prompts below.

[Training metrics](training.json) · [Runtime checks and prompts](runtime-validation.json)

The readout is in `model.safetensors`. The profile pins its checksum and the
upstream checkpoint revision. [Profile](config.json) · [Meta base weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) · [GGUF weights](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)

Created by Simon P. Villani. [LatentPort](https://latentport.com/#combine) · [Runtime source](https://github.com/LatentPort/latentport) · [PyPI](https://pypi.org/project/latentport/)
