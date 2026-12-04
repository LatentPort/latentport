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
order. The learned readout estimates token embeddings from the first full
attention layer's keys and values. The runtime verifies candidates against
the right cache, then replays the recovered tokens through the left state.

## Usage

```sh
pip install "latentport[qwen4]>=0.4.15"
```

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

The profile uses the pinned BF16 text checkpoint and native positions.
Both states must share the same model identity. Cache-only recovery requires
a dense right state and aborts if a token fails verification.
`method="tokens"` uses retained replay tokens when present.

## Evaluation

The [validation results](runtime-validation.json) record candidate recall on
held-out samples and cache-only combines compared with native append.
Tests remove the right state's text and token metadata before combination.

## Artifacts

`model.safetensors` contains the learned readout. [Profile configuration](config.json)
records its checksum, training size, and pinned base checkpoint.
The base-model weights are available separately from [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B).

The readout and runtime are distributed under Apache-2.0.
