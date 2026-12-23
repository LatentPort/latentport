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

**LPTune delivered 31.7% fewer output tokens on coding tasks both systems solved, reaching 62.3% fewer at low reasoning effort, with zero modifications to the underlying model weights.**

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

## Coding evaluation

We compared native Qwen4 and LPTune in llama.cpp using Q4_K_M on an NVIDIA L40S. The harness gave each system one attempt per issue and effort level, with tools and automated issue tests. There were 100 matched cases across 28 distinct GitHub issues. A case is one issue at one reasoning effort. Repeated efforts on an issue are correlated.

| Effort | Native passed | LPTune passed | Both passed | Native output tokens on shared passes | LPTune output tokens on shared passes | Change |
|---|---:|---:|---:|---:|---:|---:|
| Off | 8/16 | 9/16 | 7 | 4,028 | 8,596 | 113.4% more |
| Low | 18/28 | 18/28 | 16 | 61,680 | 23,235 | 62.3% fewer |
| High | 19/28 | 18/28 | 17 | 122,134 | 97,275 | 20.4% fewer |
| XHigh | 18/28 | 19/28 | 17 | 378,425 | 257,825 | 31.9% fewer |
| **Combined** | **63/100** | **64/100** | **57** | **566,267** | **386,931** | **31.7% fewer** |

We counted all generated tokens, including reasoning and tool calls. The headline compares the summed output tokens on the 57 cases where both systems passed. LPTune used fewer tokens in 43 of them. The Low result covers 16 shared passes. Off increased token use on its seven shared passes.

Across all attempts, including failures, Native generated 1,237,468 tokens and LPTune generated 779,020. One interrupted Native Off attempt counted as incomplete. Both systems failed that case, so it contributes nothing to the shared-pass figures. LPTune alone passed seven cases and Native alone passed six.

These measurements describe this coding panel. They do not establish equivalent capability or predict savings for other tasks, settings or runtimes. We have no comparable vLLM coding score.

## Files

- `lptune.safetensors` contains the FP32 state adapter (63,406,368 bytes).
- `lptune.json` identifies the compatible model revision, tensor layout, scaling and default strength.
- `evaluation.csv` contains the paired scores and output counts, grouped by anonymous issue ID and effort.

Use the adapter through the LPTune integration. Keep the base weights separate. The adapter is licensed under Apache-2.0. The base model and inference runtimes retain their own terms.
