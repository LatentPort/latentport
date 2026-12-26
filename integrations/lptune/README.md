[![LPTune by LatentPort. Efficient reasoning. Zero weight changes.](https://raw.githubusercontent.com/LatentPort/latentport/main/docs/assets/lptune-banner.png)](https://latentport.com/lptune)

[latentport.com](https://latentport.com) · [simon@latentport.com](mailto:simon@latentport.com)

# LPTune

**LPTune is a free, open-source method that helps coding agents solve tasks with fewer output tokens.** That can mean less time waiting for a fix and lower costs when you pay per token. After the model chooses its first token, LPTune makes one learned adjustment to its live recurrent memory before generation continues. Your prompt and the model’s weights stay unchanged.

LPTune works with llama.cpp, vLLM and Basalt.

| Supported model | Server ID | Output token savings | Comparison |
| --- | --- | ---: | --- |
| [Qwen4-35B-A3B](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) | `qwen4` | **37.0%** | Total across 100 matched evaluations, including failures. LPTune passed 64 and Native passed 63. |
| [Qwen3.8-27B](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient) | `qwen38` | **42.1%** | Average per task across 47 selected pairs where both passed. Output fell from 8,774 to 5,084 tokens. |

## Quick start

Use Python 3.11 or later and one supported NVIDIA GPU with room for the model and its context.

```bash
python -m pip install "lptune==1.5.0b1"
lptune serve qwen4
```

Replace `qwen4` with `qwen38` to switch models. LPTune detects your GPU, looks for local model files and asks before downloading anything missing. Point your OpenAI-compatible client at `http://127.0.0.1:8000/v1` and use the same server ID.

| To change | Add to the serve command |
| --- | --- |
| Runtime | `--runtime llama.cpp`, `--runtime vllm` or `--runtime basalt` |
| Speculative decoding (preview) | `--spec mtp` or `--spec dflash2 --draft-model PATH` on llama.cpp and vLLM. Set the proposal limit with `--draft-tokens N`. |
| Local model | `-m /path/to/model.gguf`, `-m /path/to/model.basalt` or `-m /path/to/model-folder` |
| Edit strength | `--strength 0.5` for half strength. The default is `1.0` and `0` bypasses the edit. |
| OpenCode | `--opencode` to add a local provider without changing your default |

**1.5.0b1 is a preview.** For Qwen4 with embedded MTP weights, try `lptune serve qwen4 --runtime llama.cpp -m target.gguf --spec mtp`. For DFlash2, replace `--spec mtp` with `--spec dflash2 --draft-model draft.gguf`. The launcher selects the matching server. Linux vLLM uses the pinned runtime and a local draft directory.

The preview has generated text with real Qwen4 weights on llama.cpp. The vLLM GPU checks used synthetic weights and the real adapter. Full-weight vLLM results, Qwen3.8 speculation and speed gains remain unverified. The coding results below predate this preview.

**Prompt caching is on by default** in all three backends across compatible model variants and quantizations. Keep the server running and send the full conversation on each turn. The server reuses a matching prompt checkpoint when available and processes the rest of the history before the next edit.

[Installation guide](https://github.com/LatentPort/latentport/blob/lptune-v1.5.0b1/docs/lptune/README.md) · [Runtime downloads](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.5.0b1)

## Coding results

Both evaluations used llama.cpp with Q4_K_M on one NVIDIA L40S. **Native** means the same model with LPTune disabled. The two tables measure different outcomes.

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

Each pair has equal weight. Savings use unrounded counts from every assistant turn, including tool calls. Because both runs passed in every selected pair, these figures measure output length only. Overall pass rates and caching speedups cannot be inferred from this subset.

## Runtime requirements

Use any model variant or quantization your backend can load with the matching recurrent architecture. The adapter edits live memory independently of the weight format. Reasoning effort and edit strength are separate controls.

The first launch fetches the selected adapter from Hugging Face when needed. All three backends share a verified adapter cache. Existing self-contained installations keep working offline. The server listens on localhost. The base models and runtimes download separately and retain their own licenses.

vLLM uses Linux with a compatible installation or a pinned Docker environment with NVIDIA GPU support. [Basalt](https://github.com/LatentPort/latentport/tree/main/integrations/basalt) requires a single NVIDIA SM120 GPU and a CUDA 13 build environment.
