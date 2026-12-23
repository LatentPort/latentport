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
- lptune
---

# LPTune-Qwen4-35b-Efficient

**LPTune used 37.0% fewer output tokens and 42.1% less time across 100 matched coding evaluations, with zero modifications to the underlying model weights. At Low reasoning effort, output tokens fell by 63.8%.**

[Get the runtime](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.0.0) · [Installation guide](https://github.com/LatentPort/latentport/blob/lptune-v1.0.0/docs/lptune/README.md) · [Evaluation data](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient/blob/main/evaluation.csv)

LPTune is a learned edit to the live internal state of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). It acts once per continuing assistant response, after the model has processed the prompt and selected the first token. It adds no prompt tokens. The same adapter works with Off, Low, High and XHigh.

## How the model weights stay unchanged

Qwen4 reads the prompt and samples the first output token normally. Just before Qwen4 processes that token, LPTune updates the recurrent memory in 30 Gated DeltaNet layers. Qwen4 generates the rest of the response with its original weights and no further adapter calls.

The edit leaves the attention KV cache and convolution history untouched. On an NVIDIA L40S, the edit function took a median **0.255 ms** across 423 recorded calls in the two larger coding panels. This measures the edit alone, excluding prompt processing and generation.

## Quick start

Choose **one** runtime. Both installers include the verified adapter. Supply the base model separately. Both integrations support one active sequence on one NVIDIA GPU. See the [installation guide](https://github.com/LatentPort/latentport/blob/lptune-v1.0.0/docs/lptune/README.md) for dependencies and troubleshooting.

### llama.cpp

Put all three original [Q4_K_M shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30) in one directory. Run the two lines for your platform from that directory. The first installs the LPTune build and verifies the downloaded archive. The second starts the server. The base model files alone total 32.9 GB. Allow additional GPU memory for the cache and workspace.

**Linux x86-64 · SM89 · CUDA 13 and cuBLAS**

```bash
curl -fsSL https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/lptune -o ./lptune && bash ./lptune install llama.cpp
"$HOME/.local/bin/llama-server" -m ./Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 --lptune latentport/LPTune-Qwen4-35b-Efficient
```

**Windows x64 · SM120 · CUDA 13 and cuBLAS on PATH · Visual C++ x64 runtime**

```powershell
Invoke-WebRequest -Uri 'https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/lptune.ps1' -OutFile .\lptune.ps1 -ErrorAction Stop; .\lptune.ps1 install llama.cpp
llama-server -m .\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -ngl 99 --lptune latentport/LPTune-Qwen4-35b-Efficient
```

Existing servers are preserved. If the installer reports a command conflict, use the launcher path it prints. The binaries are unsigned. [Release checksums](https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/SHA256SUMS)

### vLLM

For a fresh install use the [pinned Docker recipe](https://github.com/LatentPort/latentport/blob/lptune-v1.0.0/docs/lptune/README.md#vllm). If you already run vLLM `0.1.dev26393+gf247de72b` on Linux, install the plugin in that environment. Review the pinned [Qwen4 tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) before enabling it.

```bash
python -m pip install https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/lptune_vllm-1.0.0-py3-none-any.whl#sha256=529691f2655d6621d15cbeca478cae81e8839b3a74da4cc04bdc75683b9e08ef
vllm serve Qwen/Qwen4-35B-A3B --trust-remote-code --lptune latentport/LPTune-Qwen4-35b-Efficient
```

### Adjust strength

The optional `--lptune-strength` multiplier defaults to `1.0`. Use `0.5` for a half-strength edit or `0` to leave the state unchanged. Reasoning effort stays under your control. Token savings were measured at `1.0` only. Changing strength does not set a token budget.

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
- `lptune.json` identifies the compatible model revision, tensor layout, scaling and default strength.
- `evaluation.csv` contains the paired scores, output counts, tool calls and task times, grouped by anonymous issue ID and effort.

Use the adapter through the LPTune integration. Keep the base weights separate. The adapter is licensed under Apache-2.0. The base model and inference runtimes retain their own terms.
