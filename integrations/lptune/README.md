[![LPTune by LatentPort. Efficient reasoning. Zero weight changes.](https://raw.githubusercontent.com/LatentPort/latentport/main/docs/assets/lptune-banner.png)](https://latentport.com/lptune)

[latentport.com](https://latentport.com) · [simon@latentport.com](mailto:simon@latentport.com)

# LPTune

**LPTune is a free, open-source method that helps coding agents solve tasks with fewer output tokens.** That can mean less time waiting for a fix and lower costs when you pay per token. After the model chooses its first token, LPTune makes one learned adjustment to its live recurrent memory before generation continues. Your prompt and the model’s weights stay unchanged.

LPTune works with llama.cpp, vLLM and Basalt.

| Supported model | Server ID | Output token savings | Comparison |
| --- | --- | ---: | --- |
| [Qwen4-35B-A3B](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) | `qwen4` | **37.0%** | Total across 100 matched evaluations, including failures. LPTune passed 64 and Native passed 63. |
| [Qwen3.8-27B](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient) | `qwen38` | **42.1%** | Average per task across 47 selected pairs where both passed. Output fell from 8,774 to 5,084 tokens. |

## SWE-bench Pro V2 HARD-51 · Qwen4-35B-A3B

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

## Quick start

Use Python 3.11 or later and one supported NVIDIA GPU with room for the model and its context.

```bash
pip install -U lptune
lptune serve qwen4
```

Replace `qwen4` with `qwen38` to switch models. LPTune detects your GPU, looks for local model files and asks before downloading anything missing. Point your OpenAI-compatible client at `http://127.0.0.1:8000/v1` and use the same server ID.

| To change | Add to the serve command |
| --- | --- |
| Runtime | `--runtime llama.cpp`, `--runtime vllm` or `--runtime basalt` |
| Local model | `-m /path/to/model.gguf`, `-m /path/to/model.basalt` or `-m /path/to/model-folder` |
| Edit strength | `--strength 0.5` for half strength. The default is `1.0` and `0` bypasses the edit. |
| OpenCode | `--opencode` to add a local provider without changing your default |

[Installation guide](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md) · [Runtime downloads](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.4.0)

## GitHub coding results

Both GitHub evaluations used llama.cpp with Q4_K_M on one NVIDIA L40S. **Native** means the same model with LPTune disabled. The two tables measure different outcomes.

### Total output and task completion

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

### Output per task when both runs passed

The [47 selected Qwen3.8-27B pairs](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient/blob/main/evaluation.csv) cover 15 GitHub issues from seven repositories selected after evaluation. Each pair used the same issue, reasoning effort, coding harness and tests. Average output fell from **8,774 to 5,084 tokens per successful task**.

| Thinking | Matched successes | Native tokens/task | LPTune tokens/task | Savings |
| --- | ---: | ---: | ---: | ---: |
| Off | 7 | 1,916 | 554 | 71.1% |
| Low | 13 | 2,836 | 1,897 | 33.1% |
| Medium | 12 | 1,983 | 1,749 | 11.8% |
| XHigh | 15 | 22,554 | 12,627 | 44.0% |
| **Overall** | **47** | **8,774** | **5,084** | **42.1%** |

Each pair has equal weight. Savings use unrounded counts from every assistant turn, including tool calls. Because both runs passed in every selected pair, these figures measure output length only. This subset does not establish overall pass rates.

## Runtime requirements

Use any model variant or quantization your backend can load with the matching recurrent architecture. The adapter edits live memory independently of the weight format. Reasoning effort and edit strength are separate controls.

The first launch fetches the selected adapter from Hugging Face when needed. All three backends use the same verified adapter files. Existing self-contained installations keep working offline. The server listens on localhost. The base models and runtimes download separately and retain their own licenses.

vLLM uses Linux with a compatible installation or a pinned Docker environment with NVIDIA GPU support. [Basalt](https://github.com/LatentPort/latentport/tree/main/integrations/basalt) requires a single NVIDIA SM120 GPU and a CUDA 13 build environment.
