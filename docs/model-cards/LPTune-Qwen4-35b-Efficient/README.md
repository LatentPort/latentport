---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
library_name: latentport
tags:
- qwen4
- code
- inference
- llama-cpp
- vllm
- basalt
- lptune
- qwen
- qwen4-35b-a3b
- adapter
- code-generation
- coding-agent
- tool-calling
- reasoning
- token-efficiency
- efficient-inference
- local-inference
- recurrent-state
- gated-deltanet
---

[![LPTune by LatentPort. Efficient reasoning. Zero weight changes.](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient/resolve/main/lptune-banner.png)](https://latentport.com/lptune)

[latentport.com](https://latentport.com) · [simon@latentport.com](mailto:simon@latentport.com)

# LPTune-Qwen4-35b-Efficient

**LPTune is a free, open-source method that helps coding agents solve tasks with fewer output tokens.** That can mean less time waiting for a fix and lower costs when you pay per token. After the model chooses its first token, LPTune makes one learned adjustment to its live recurrent memory before generation continues. Your prompt and the model’s weights stay unchanged.

**Native performance. LPTune used 37.0% fewer output tokens and 42.1% less time across 100 matched coding evaluations, with zero modifications to the underlying model weights. At Low reasoning effort, output tokens fell by 63.8%.**

[Get the runtime](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.3.0) · [Installation guide](https://github.com/LatentPort/latentport/blob/lptune-v1.3.0/docs/lptune/README.md) · [Evaluation data](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient/blob/main/evaluation.csv)

The same [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) adapter works with Off, Low, High and XHigh.

## How the model weights stay unchanged

Qwen4 reads the prompt and samples the first output token normally. Just before Qwen4 processes that token, LPTune updates the recurrent memory in 30 Gated DeltaNet layers. Qwen4 generates the rest of the response with its original weights and no further adapter calls.

The edit leaves the attention KV cache and convolution history untouched. On an NVIDIA L40S, the edit function took a median **0.255 ms** across 423 recorded calls in the two larger coding panels. This measures the edit alone, excluding prompt processing and generation.

## Quick start

```bash
pip install -U lptune
lptune serve qwen4
```

LPTune detects your GPU, finds a local model and asks before downloading missing files. Connect your OpenAI-compatible client to `http://127.0.0.1:8000/v1` and use model `qwen4`.

Use any Qwen4-35B model or quantization your backend can load with the Qwen4-35B recurrent architecture. LPTune works on live memory independently of the model’s weight format.

- **Your own GGUF** · `lptune serve qwen4 -m /path/to/model.gguf`
- **vLLM** · `lptune serve vllm` or `lptune serve vllm -m org/model`
- **[Basalt](https://github.com/LatentPort/latentport/tree/lptune-v1.3.0/integrations/basalt)** · `lptune serve basalt` on one NVIDIA SM120 GPU. The first run can build the pinned engine locally.
- **OpenCode** · `lptune serve qwen4 --opencode`
- **Half strength** · `lptune serve qwen4 --lptune-strength 0.5`

The default strength is `1.0`. Use `0` to leave the state unchanged. Reasoning effort stays under your control.

Use Python 3.11+ and one NVIDIA GPU with room for the model, context and workspace. See the [installation guide](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md) for hardware requirements and the `--lptune` flag in existing llama.cpp and vLLM setups.

## Prompt caching

**Prompt caching is on by default** in llama.cpp, vLLM and Basalt with LPTune 1.3.0. It works across compatible Qwen4-35B weight formats and quantizations. Keep the server running and send the full conversation on each turn. The server can reuse an exact token prefix from a saved prompt checkpoint. It processes the remaining history, including any previous reply beyond that checkpoint, before applying a fresh edit. A changed prefix, a short prompt or an evicted checkpoint can require a full prefill.

Upgrade with `pip install -U lptune` and restart your server. Rebuild manually installed engines with the current integration. The adapter weights are unchanged.

## LPTune vs Native — All evaluations combined

**100 matched evaluations across 28 distinct GitHub issues.** LPTune passed 64 cases to Native’s 63 while using **37.0% fewer output tokens and 42.1% less time.**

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

We evaluated Qwen4-35B-A3B Q4_K_M in llama.cpp on an NVIDIA L40S at strength 1.0. Each system had one attempt per issue and reasoning effort. A case passed when its automated issue tests passed. The same issue can appear at several effort levels.

Total tokens include reasoning and tool calls across all attempts, including failures. Token savings compare those totals at the same effort. Tokens per success divide total output tokens by the number of passes. Time includes prompt processing, generation and tool execution, excluding separate grading. One interrupted Native Off attempt counts as incomplete with its recorded tokens and time included.

These results describe this coding panel. Performance can vary by task, hardware and runtime.

## Files

- `lptune.safetensors` contains the FP32 state adapter (63,406,368 bytes).
- [`config.json`](./config.json) records the reference model revision, tensor layout, scaling and default strength. `lptune.json` is an identical copy for older runtimes.
- `evaluation.csv` contains the paired scores, output counts, tool calls and task times, grouped by anonymous issue ID and effort.

LPTune 1.2.1 and later fetch `config.json` and `lptune.safetensors` directly from this repository on first use. Both files are verified and cached for subsequent launches. For a manual download, run `hf download latentport/LPTune-Qwen4-35b-Efficient config.json lptune.safetensors`.

Use the adapter through the LPTune integration. Keep the base weights separate. The adapter is licensed under Apache-2.0. The base model and inference runtimes retain their own terms.

## Contact

<simon@latentport.com>
