---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
library_name: latentport
tags:
- kv-cache
- state-compaction
- muse-glimmer
---

# LPCompact-Muse-Glimmer-1.5-30B

**Created by [Simon P. Villani](https://au.linkedin.com/in/simon-villani).**

[GitHub](https://github.com/LatentPort/latentport) | [PyPI](https://pypi.org/project/latentport/) | [Installation](https://github.com/LatentPort/latentport/blob/main/docs/installation.md) | [API](https://github.com/LatentPort/latentport/blob/main/docs/api.md)

## Overview

A learned attention-memory compaction selector for **meta-models/Muse-Glimmer-1.5-30B**, exposed through `state.compact()`. It scores values from layers 3, 15 and 31. LatentPort retains selected positions in all 13 global attention layers, preserves the 39 sliding windows and continues from the original logical clock.

## Compatibility

Use LatentPort 0.4.19 or later with Python 3.11+ and CUDA PyTorch. Install `latentport[muse]` for BF16 and GGUF or `latentport[muse-nf4]` for NF4. The selector supports single-sequence text. Pass Meta’s [INT4 Q4_K file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) as `model_path` for GGUF. The runtime uses llama.cpp b12977. See the [installation guide](https://github.com/LatentPort/latentport/blob/main/docs/compaction.md#muse-glimmer-15-30b) for CUDA setup.

## Usage

Install the runtime and backend dependencies using the installation guide above. Set `history` to the context you want to retain.

```python
import latentport as lp

history = "The project codename is Juniper."  # Replace with your long context.
with lp.load_model("meta-models/Muse-Glimmer-1.5-30B", backend="bf16") as model:
    state = model.prefill(history)
    compacted = state.compact()
    answer = model.session(compacted).ask("What is the project codename?")
    print(answer.text)
```

Short histories are unchanged by default. Normal activation starts at 65,536 physical positions. The default ratio is 8. Pass `ratio=4` to retain more memory. The policy preserves the first and last 512 positions, with a 1,024-position floor. Use session-level capacity controls when reserving room for more input. The result supports append, save/load and fork.

## Evaluation

We compared full and compacted BF16 memory using Transformers 5.17.0 on eight probes for each of eight independent histories per length. A response counts as correct when every greedy token matches the expected answer, including the end-of-turn token. The rapid evaluation uses a fixed subset of the original held-out evaluation seeds. Each of four task families has one familiar-format and one held-out-format history at each length. The final column counts answers solved by both models among those solved with full memory.

| History tokens | Full memory | 8× compaction | Full-memory answers retained |
| ---: | ---: | ---: | ---: |
| 65,536 | 57/64 | 57/64 | 56/57 |
| 131,072 | 59/64 | 61/64 | 58/59 |

| Task, both lengths combined | Full memory | 8× compaction | Lost after compaction | Gained after compaction |
| --- | ---: | ---: | ---: | ---: |
| Repository function lookup | 32/32 | 32/32 | 0 | 0 |
| Latest decision | 32/32 | 32/32 | 0 | 0 |
| Structured record lookup | 32/32 | 32/32 | 0 | 0 |
| Two-hop document lookup | 20/32 | 22/32 | 2 | 4 |

On a separate 65,537-token history, we asked one question per task on each backend before and after 8× compaction, saving and reloading the compacted state first. All six supporting records were outside the protected ends. With sliding windows included, total KV storage dropped by about 80% on each backend. Each backend ran on one NVIDIA L40S with LatentPort 0.4.19 and Transformers 5.26.0.

| Backend | Global positions retained | Full memory | Restored compacted memory |
| --- | ---: | ---: | ---: |
| BF16 | 8,192 | 4/4 | 4/4 |
| NF4 | 8,192 | 4/4 | 4/4 |
| GGUF INT4 Q4_K | 8,192 | 4/4 | 4/4 |

Results are from one training seed and these synthetic retrieval tasks. Exact answers depend on the base model and the history.

## Limitations

Compaction can discard useful evidence. The requested ratio applies to global KV positions. Local windows and base weights remain in memory. Results cover synthetic text retrieval with one training seed. The native window is 1,048,576 logical positions. Image, video, speculative decoding and bridge transfer of compacted states are outside this evaluation.

## Artifacts and provenance

`model.safetensors` contains the selector, and `config.json` records architecture, policy and checkpoint fingerprints. Base-model weights are separate.

The frozen BF16 base supplied all features and attention-derived supervision. A record-label warm-up used 16 independent 16K histories and 256 AdamW updates. Utility training used 32 additional histories spanning 16K, 32K, 64K and 128K, 32 disjoint study questions per history and 1,024 updates. Labels estimate the change in a head's value-space output when a historical entry is removed. The deployed selector takes state tensors alone.

## License

The selector and LatentPort code are licensed under Apache-2.0. See [LICENSE](LICENSE). Meta’s base model and runtime dependencies retain their upstream licenses.
