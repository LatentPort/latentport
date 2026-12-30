---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: adapter
library_name: latentport
tags:
- qwen3.8
- qwen3.8-27b
- qwen
- code
- inference
- llama-cpp
- vllm
- basalt
- lptune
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

[![LPTune by LatentPort. Efficient reasoning. Zero weight changes.](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/resolve/main/lptune-banner.png)](https://latentport.com/lptune)

[latentport.com](https://latentport.com) · [simon@latentport.com](mailto:simon@latentport.com)

# LPTune-Qwen3.8-27b-Efficient

**LPTune is a free, open-source method that helps coding agents solve tasks with fewer output tokens.** That can mean less time waiting for a fix and lower costs when you pay per token. After the model chooses its first token, LPTune makes one learned adjustment to its live recurrent memory before generation continues. Your prompt and the model’s weights stay unchanged.

**42.1% fewer output tokens per successful coding task** in a selected comparison of 47 runs where both native Qwen3.8-27B and LPTune passed the same tests. Average output fell from **8,774 to 5,084 tokens**.

This adapter works with [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) in llama.cpp, vLLM and Basalt.

[Install from PyPI](https://pypi.org/project/lptune/) · [Installation guide](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md) · [Paired token counts](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/blob/main/evaluation.csv)

## Head-to-head demo · Dask CSV reader

<video controls autoplay muted loop playsinline preload="metadata" width="100%" style="max-width:960px;border-radius:12px;">
  <source src="https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/resolve/main/coding-demo.mp4" type="video/mp4">
  [Watch the replay](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/resolve/main/coding-demo.mp4)
</video>

Both agents fixed a task name collision when reading CSV files with different block sizes. LPTune used **2,623 output tokens** and Native used **3,610** on this issue.

[Watch the replay](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/resolve/main/coding-demo.mp4) · Recorded runs at 7× speed. The counters interpolate between measured turns.

## Quick start

```bash
pip install -U lptune
lptune serve qwen38
```

The launcher detects your GPU, looks for a local model and asks before downloading missing files. Connect your OpenAI-compatible client to `http://127.0.0.1:8000/v1` and select `qwen38`.

| Setup | Command |
| --- | --- |
| Local GGUF | `lptune serve qwen38 -m /path/to/model.gguf` |
| vLLM | `lptune serve qwen38 --runtime vllm` |
| Basalt | `lptune serve qwen38 --runtime basalt` |
| Half strength | `lptune serve qwen38 --strength 0.5` |
| OpenCode | `lptune serve qwen38 --opencode` |

Strength defaults to `1.0`. Set it to `0` to bypass the edit. Reasoning effort remains under your control. The adapter works across weight formats and quantizations that your backend supports with the Qwen3.8-27B recurrent layout. Use Python 3.11+ and a single supported NVIDIA GPU with space for the base model, context and workspace.

## How the model weights stay unchanged

Qwen3.8 processes the prompt and samples its first output token normally. Just before the model processes that token, LPTune edits the live recurrent memory in 48 Gated DeltaNet layers. Generation continues with the original model weights. The edit leaves attention KV and convolution history untouched.

## Output tokens per successful coding task

These examples cover 15 GitHub issues from Bokeh, Conan, Dask, Hydra, Moto, Modin and Pydantic. The comparison uses a retrospective selection of seven repositories. Each pair uses the same issue, thinking level, coding harness and repository tests. Both runs passed. The totals include every assistant turn in the successful task, including tool calls.

| Thinking | Matched successes | Native tokens/task | LPTune tokens/task | Savings |
| --- | ---: | ---: | ---: | ---: |
| Off | 7 | 1,916 | 554 | 71.1% |
| Low | 13 | 2,836 | 1,897 | 33.1% |
| Medium | 12 | 1,983 | 1,749 | 11.8% |
| XHigh | 15 | 22,554 | 12,627 | 44.0% |
| **Overall** | **47** | **8,774** | **5,084** | **42.1%** |

The evaluation used llama.cpp and Q4_K_M on one NVIDIA L40S. Each pair has equal weight. Savings use unrounded totals. These figures describe output length on shared successes. They do not establish an overall pass rate or equal capability. Results can vary by workload and reasoning effort.

## SWE-bench Pro V2 HARD-51 · Qwen4-35B-A3B

These results are for the [Qwen4 adapter](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient). We evaluated Qwen3.8 separately on the GitHub issues above.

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

## Files

- `lptune.safetensors` contains the FP32 recurrent edit, approximately 152 MB.
- `config.json` and `lptune.json` identify the same adapter, operator, layer layout and base revision.
- `evaluation.csv` provides the paired token counts shown above.
- `SHA256SUMS` lists file checksums.

The runtime fetches `config.json` and `lptune.safetensors` from this repository on first use and verifies both files. The base model is downloaded separately. For manual installation, run `hf download latentport/LPTune-Qwen3.8-27b-Efficient config.json lptune.json lptune.safetensors`.

## Contact

[simon@latentport.com](mailto:simon@latentport.com)
