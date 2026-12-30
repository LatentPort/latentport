[![LPTune by LatentPort. Efficient reasoning. Zero weight changes.](https://raw.githubusercontent.com/LatentPort/latentport/main/docs/assets/lptune-banner.png)](https://latentport.com/lptune)

[latentport.com](https://latentport.com) · [simon@latentport.com](mailto:simon@latentport.com)

**LPTune is a free, open-source method that helps coding agents solve tasks with fewer output tokens.** That can mean less time waiting for a fix and lower costs when you pay per token. After the model chooses its first token, LPTune makes one learned adjustment to its live recurrent memory before generation continues. Your prompt and the model’s weights stay unchanged.

LPTune works with llama.cpp, vLLM and Basalt.

# LatentPort

**LatentPort makes LLM internal states programmable.**

**Created by [Simon P. Villani](https://au.linkedin.com/in/simon-villani).**

Capture a model's working memory as a reusable snapshot. Use it to continue
inference, transfer memory to a compatible model, compact attention memory,
combine contexts, or branch and save state for later use.

<p align="center">
  <img src="https://raw.githubusercontent.com/LatentPort/latentport/main/docs/assets/latentport-ascii.gif" alt="LatentPort: programmable model state" width="640">
</p>

[Website](https://latentport.com) | [Get started](#get-started) | [State operations](#state-operations) | [Supported transformations](#supported-transformations) | [vLLM](integrations/vllm/README.md) | [LPTune](docs/lptune/README.md) | [Cookbook](docs/cookbook.md) | [API](docs/api.md)

![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)
[![PyPI](https://img.shields.io/pypi/v/latentport)](https://pypi.org/project/latentport/)

## LPTune

| Supported model | Server ID | Output token savings | Comparison |
| --- | --- | ---: | --- |
| [Qwen4-35B-A3B](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) | `qwen4` | **37.0%** | Total across 100 matched evaluations, including failures. LPTune passed 64 and Native passed 63. |
| [Qwen3.8-27B](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient) | `qwen38` | **42.1%** | Average per task across 47 selected pairs where both passed. Output fell from 8,774 to 5,084 tokens. |

### SWE-bench Pro V2 HARD-51 · Qwen4-35B-A3B

**LPTune outperformed Swift on this run, solving 3 more issues and using 4.4% fewer output tokens per solved task.** Swift used the fewest tokens in total.

Compared with Native Qwen4, LPTune used **20.4% fewer output tokens overall** and **9.3% fewer per solved task**. LPTune solved 36 issues and Native solved 41.

| Model | Passed | Pass rate | Total output tokens | Output tokens per solved task |
|---|---:|---:|---:|---:|
| Native Qwen4 | 41/51 | 80.4% | 1,663,827 | 40,581 |
| **Qwen4 + LPTune** | **36/51** | **70.6%** | **1,324,615** | **36,795** |
| [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) | 33/51 | 64.7% | 1,270,308 | 38,494 |

We ran all 51 issues in [SWE-bench Pro V2 HARD-51](https://github.com/scaleapi/SWE-bench_Pro-os/tree/66f92766bba642462d4bbe5479e83f91f9211862/v2) once per model at **High** reasoning effort. Each run used llama.cpp, Q4_K_M, one NVIDIA L40S, the same coding agent and the same issue tests. LPTune strength was 1.0.

Output tokens include reasoning, tool calls and final responses across **all attempts**, including failures. We divide that total by the number of passes to get tokens per solved task.

[Download the 51 per-issue results](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient/resolve/main/swe-bench-pro-v2-hard-51.csv) · [Swift Q4_K_M](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF)

[Watch Qwen4 on Open Library](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient/resolve/main/coding-demo.mp4) · [Watch Qwen3.8 on Dask](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/resolve/main/coding-demo.mp4)

### Quick start

Use Python 3.11 or later and one supported NVIDIA GPU with room for the model and its context.

```bash
pip install -U lptune
lptune serve qwen4
```

Replace `qwen4` with `qwen38` to switch models. LPTune detects your GPU, looks for local model files and asks before downloading anything missing. Point your OpenAI-compatible client at `http://127.0.0.1:8000/v1` and use the same server ID.

[Installation guide](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md) · [Runtime downloads](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.4.0)

### GitHub coding results

Both GitHub evaluations used llama.cpp with Q4_K_M on one NVIDIA L40S. **Native** means the same model with LPTune disabled. The two tables measure different outcomes.

#### Total output and task completion

**Native performance on Qwen4-35B-A3B.** LPTune passed 64 of 100 evaluations to Native’s 63, using **37.0% fewer output tokens and 42.1% less time**. At Low, both passed 18 of 28 cases and LPTune used **63.8% fewer tokens**.

| Thinking | Model | Passed | Success | Total tokens | Tokens/success | Tool calls | Total time | Token savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Native | 8/16 | 50.0% | 57,857 | 7,232 | 132 | 37m 40s | — |
| Off | **LPTune** | **9/16** | **56.3%** | 38,139 | 4,238 | 119 | 11m 10s | **34.1%** |
| Low | Native | 18/28 | 64.3% | 152,239 | 8,458 | 106 | 28m 17s | — |
| Low | **LPTune** | **18/28** | **64.3%** | 55,144 | 3,064 | 76 | 11m 07s | **63.8%** |
| High | Native | 19/28 | 67.9% | 315,187 | 16,589 | 99 | 53m 46s | — |
| High | **LPTune** | 18/28 | 64.3% | 192,248 | 10,680 | 97 | 33m 56s | **39.0%** |
| XHigh | Native | 18/28 | 64.3% | 712,185 | 39,566 | 149 | 2h 03m 11s | — |
| XHigh | **LPTune** | **19/28** | **67.9%** | 493,489 | 25,973 | 130 | 1h 24m 32s | **30.7%** |
| **All** | **Native** | **63/100** | **63.0%** | **1,237,468** | **19,642** | **486** | **4h 02m 53s** | — |
| **All** | **LPTune** | **64/100** | **64.0%** | **779,020** | **12,172** | **422** | **2h 20m 45s** | **37.0%** |

The [100 matched evaluations](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient/blob/main/evaluation.csv) cover 28 GitHub issues at strength 1.0. Each system had one attempt per issue and reasoning effort. Passing required the automated issue tests to pass.

Token savings compare total output at the same effort, including reasoning, tool calls and failed attempts. Tokens per success divide that total by the number of passes. Time includes prompt processing, generation and tool execution, excluding grading. One interrupted Native Off run counts as incomplete and contributes its recorded tokens and time.

#### Output per task when both runs passed

The [47 selected Qwen3.8-27B pairs](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/blob/main/evaluation.csv) cover 15 GitHub issues from seven repositories selected after evaluation. Each pair used the same issue, reasoning effort, coding harness and tests. Average output fell from **8,774 to 5,084 tokens per successful task**.

| Thinking | Matched successes | Native tokens/task | LPTune tokens/task | Savings |
| --- | ---: | ---: | ---: | ---: |
| Off | 7 | 1,916 | 554 | 71.1% |
| Low | 13 | 2,836 | 1,897 | 33.1% |
| Medium | 12 | 1,983 | 1,749 | 11.8% |
| XHigh | 15 | 22,554 | 12,627 | 44.0% |
| **Overall** | **47** | **8,774** | **5,084** | **42.1%** |

Each pair has equal weight. Savings use unrounded counts from every assistant turn, including tool calls. Because both runs passed in every selected pair, these figures measure output length only. This subset does not establish overall pass rates.

## Get started

Install the base package with Python 3.11 or later.

```shell
python -m pip install latentport
```

The example uses BF16. After setting up CUDA-enabled PyTorch and the CUDA build
environment, install the backend and check readiness. Platform requirements and
other backend options are in the [installation guide](docs/installation.md).

```shell
python -m pip install --no-build-isolation "latentport[bf16]"
latentport doctor --backend bf16
```

Read a prompt into working memory and use the snapshot to start a session.
LatentPort downloads the pinned model on first use if needed. Set
`LATENTPORT_HOME` to choose its cache directory.

```python
import latentport as lp

with lp.load_model("Qwen/Qwen3.5-4B", backend="bf16") as model:
    state = model.capture([("user", "The ticket is red.")])
    with model.session(state) as session:
        print(session.ask("What color is the ticket?").text)
```

## State operations

| Operation | API | Purpose |
| --- | --- | --- |
| [Capture](#get-started) | `model.capture(context)` | Read context into a reusable inference snapshot. |
| [Transfer](#transfer-working-memory) | `bridge.translate(state)` | Translate a snapshot for a compatible target model without replaying the source context. |
| [Compact](#compact-working-memory) | `state.compact()` | Reduce the attention key/value (KV) storage used by a snapshot. |
| [Combine](docs/api.md#combine) | `model.combine(left, right)` | Continue the left state by replaying the right context. |
| [Append](docs/cookbook.md#append-new-observations) | `model.append(state, text)` | Process new input from an existing state. |
| [Fork](docs/cookbook.md#prepare-once-branch-into-different-tasks) | `state.fork(2)` | Create independent branches that share immutable snapshot storage. |
| [Save / load](docs/cookbook.md#save-context-and-resume-later) | `state.save(path)` / `lp.State.load(path)` | Persist and restore a snapshot without reading the original prompt again. |

Snapshots record the exact model and runtime that created them. They contain
prompt-derived tensors and conversation text, so protect them like the original
conversation. [State ownership and persistence](docs/api.md#memory-and-ownership)

## Transfer working memory

[LPBridge quickstart and supported model pairs](https://latentport.com/lpbridge).

A bridge lets the target model continue from the source model's working memory.
Pass the bridge repository to `lp.load()` to select the model pair.
[Supported bridges](#supported-transformations)

```python
import latentport as lp

with lp.load("latentport/LPBridge-Qwen3.5-4b-Qwen3.5-9b", backend="bf16") as port:
    state = port.source.capture([("user", "The ticket is red.")])
    transferred = port.bridge.translate(state)
    with port.target.session(transferred) as session:
        print(session.ask("What color is the ticket?").text)
```

## Compact working memory

[LPCompact quickstart and benchmarks](https://latentport.com/lpcompact).

LPCompact uses a learned selector to reduce attention KV storage while preserving
original token positions, recurrent state and convolution state. After capturing
a long history, compact its snapshot and continue with the same open model.

```python
compacted = state.compact()
with model.session(compacted) as session:
    print(session.ask("What should we do next?").text)
```

By default, compaction retains one eighth of attention KV once the snapshot has
at least 65,536 retained positions. [Compaction guide](docs/compaction.md)

### Serve LPCompact with vLLM

All seven supported LPCompact base model profiles accept **BF16, NF4, and GGUF
weights** in vLLM. BF16 is the default in the stock NVIDIA image. NF4 and GGUF
require additional plugins and are experimental, with GPU qualification
pending. All three formats use BF16 compute and a BF16 KV cache. The L40S
benchmarks used BF16 weights.
[vLLM setup and model profiles](integrations/vllm/README.md)

## Supported transformations

Each bridge is directional and requires dense source state with complete alignment
metadata. Its model card specifies supported checkpoints, backends and transfer
boundaries.

| Source model | Target model | Bridge repository |
| --- | --- | --- |
| Qwen3.5-4B | Qwen3.5-9B | [`latentport/LPBridge-Qwen3.5-4b-Qwen3.5-9b`](https://huggingface.co/latentport/LPBridge-Qwen3.5-4b-Qwen3.5-9b) |
| Qwen3.5-4B | Qwen3.8-27B | [`latentport/LPBridge-Qwen3.5-4b-Qwen3.8-27b`](https://huggingface.co/latentport/LPBridge-Qwen3.5-4b-Qwen3.8-27b) |

For compaction, pass the base model ID to `lp.load_model()`. The runtime matches
the selector to the snapshot. For combination, pass an LPCombine profile ID to
`lp.load_model()` and use two snapshots from the same model and runtime.

| Base model ID | LPCompact selector | LPCompact backends | LPCombine profile ID | LPCombine backends | LPCombine legacy cache-only backends |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | [LPCompact-Qwen3.5-4B](https://huggingface.co/latentport/LPCompact-Qwen3.5-4B) | BF16, NF4, GGUF | [`latentport/LPCombine-Qwen3.5-4B`](https://huggingface.co/latentport/LPCombine-Qwen3.5-4B) | BF16, NF4, GGUF | BF16, NF4 |
| `Qwen/Qwen3.5-9B` | [LPCompact-Qwen3.5-9B](https://huggingface.co/latentport/LPCompact-Qwen3.5-9B) | BF16, NF4, GGUF | [`latentport/LPCombine-Qwen3.5-9B`](https://huggingface.co/latentport/LPCombine-Qwen3.5-9B) | BF16, NF4, GGUF | BF16, NF4 |
| `Qwen/Qwen3.8-27B` | [LPCompact-Qwen3.8-27B](https://huggingface.co/latentport/LPCompact-Qwen3.8-27B) | BF16, NF4, GGUF | [`latentport/LPCombine-Qwen3.8-27b`](https://huggingface.co/latentport/LPCombine-Qwen3.8-27b) | BF16, NF4, GGUF | NF4 |
| `Qwen/Qwen3.8-Flash-Next` | [LPCompact-Qwen3.8-Flash-Next](https://huggingface.co/latentport/LPCompact-Qwen3.8-Flash-Next) | BF16, NF4, GGUF | [`latentport/LPCombine-Qwen3.8-Flash-Next`](https://huggingface.co/latentport/LPCombine-Qwen3.8-Flash-Next) | BF16, NF4, GGUF | BF16 |
| `google/gemma-4-31B-it` | [LPCompact-Gemma-4-31B-it](https://huggingface.co/latentport/LPCompact-Gemma-4-31B-it) | BF16, NF4, GGUF | [`latentport/LPCombine-Gemma-4-31B-it`](https://huggingface.co/latentport/LPCombine-Gemma-4-31B-it) | BF16, NF4, GGUF | BF16 |
| `Qwen/Qwen3-14B` | [LPCompact-Qwen3-14B](https://huggingface.co/latentport/LPCompact-Qwen3-14B) | BF16, NF4, GGUF | [`latentport/LPCombine-Qwen3-14B`](https://huggingface.co/latentport/LPCombine-Qwen3-14B) | BF16, NF4, GGUF | BF16 |
| `Qwen/Qwen3.6-35B-A3B` | [LPCompact-Qwen3.6-35B-A3B](https://huggingface.co/latentport/LPCompact-Qwen3.6-35B-A3B) | BF16, NF4, GGUF | — | — | — |
| `Qwen/Qwen4-35B-A3B` | [LPCompact-Qwen4-35B-A3B](https://huggingface.co/latentport/LPCompact-Qwen4-35B-A3B) | BF16, NF4, GGUF | [`latentport/LPCombine-Qwen4-35B-A3B`](https://huggingface.co/latentport/LPCombine-Qwen4-35B-A3B) | BF16, NF4, GGUF | BF16 |
| `meta-models/Muse-Glimmer-1.5-30B` | [LPCompact-Muse-Glimmer-1.5-30B](https://huggingface.co/latentport/LPCompact-Muse-Glimmer-1.5-30B) | BF16, NF4, GGUF | [`latentport/LPCombine-Muse-Glimmer-1.5-30B`](https://huggingface.co/latentport/LPCombine-Muse-Glimmer-1.5-30B) | BF16, NF4, GGUF | — |

All LPCombine backends support replay from retained token IDs or from input
embeddings captured in newer snapshots. The legacy cache-only column applies to
older snapshots that lack the input-embedding cache.

For a standalone GGUF model, pass the file as `model_path`. For split
checkpoints, keep the shards together and pass the first file. Runtime
requirements depend on the model and operation. LPCompact checks exact weight
identity and requires `allow_unqualified=True` for compatible files outside its
qualification catalog.
[Compaction compatibility](docs/compaction.md#supported-weights) · [Combination API](docs/api.md#combine)

## Validation and performance

Published measurements describe specific checkpoints, hardware and workloads.

- **Transfer.** The historical resident 4B-to-27B test measured a 2.19x paired
  time-to-first-token speedup at approximately 16K tokens against the native 27B
  model. [Methodology](docs/benchmarks.md) · [Results](docs/composite-results.json)
- **Compact.** At 128K context, 8x compaction reduced attention KV from 4 GiB to
  512 MiB on Qwen3.5-4B/9B and from 8 GiB to 1 GiB on Qwen3.8-27B.
  [Compaction results](docs/lpcompact-qwen35-validation.json) · [Backend validation](docs/compaction-validation.json)

## Demos and documentation

- Chat through a supported bridge with the [chat example](examples/chat.py).
- Query two saved snapshots with the [combination example](examples/combine.py).
- Set up the native or Docker browser demo with the [installation guide](docs/installation.md).
- Try context transfer, specialist branches and repair checks in the [memory transplant demo](examples/memory_transplant/README.md).
- Explore cached conversations, branching, persistence and append in the [state demos](docs/state-demos.md).
- Find usage recipes and backend contracts in the [cookbook](docs/cookbook.md) and [API reference](docs/api.md).
- [Native integration](docs/native-abi.md) and [contributing](CONTRIBUTING.md).

Report reproducible issues at [GitHub Issues](https://github.com/LatentPort/latentport/issues).
Include `python -m latentport doctor`, exact model identities and a minimal example
with private prompts and credentials removed.

## Project

LatentPort is an independent AI research project. It began with a September 2026
paper, [LatentPort: Beyond KV Cache](https://arxiv.org/abs/2609.25053).
Research directions include learned optimisation, combination and automatic
policy selection.

[Original research code](https://github.com/mmprotest/latentport-paper) |
[Transformation models](https://huggingface.co/latentport) |
[Python package](https://pypi.org/project/latentport/)

## License

The LatentPort runtime and transformation weights are Apache-2.0. Base models
retain their upstream licenses, and llama.cpp retains its MIT license. See
[LICENSE](LICENSE) and the notices supplied with model and native downloads.
