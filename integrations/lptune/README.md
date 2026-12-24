# LPTune

## LPTune for Qwen3.8-27B

[Get the Qwen3.8 adapter](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient) and use it with llama.cpp, vLLM or Basalt. The learned edit operates once per continuing response on 48 layers of recurrent memory. The prompt and model weights stay unchanged.

```bash
pip install -U lptune
lptune serve qwen38
```

Use model `qwen38` at `http://127.0.0.1:8000/v1`. Specify `-m /path/to/model.gguf` for a local quantization, `--runtime vllm` for vLLM or `--runtime basalt` for Basalt. Set `--strength 0.5` to halve the edit. The default is 1.0. Prompt caching is enabled by default across compatible model variants and quantizations in all three backends.

## LPTune for Qwen4-35B

**Native performance.** Run [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) with a learned edit to live internal state. Qwen4’s weights remain unchanged.

## Quick start

Use Python 3.11+ and a single NVIDIA GPU with enough free memory.

```bash
pip install -U lptune
lptune serve qwen4
```

LPTune detects your GPU, finds compatible local model files and asks before downloading anything missing. Use any Qwen4-35B model or quantization your backend can load with the Qwen4-35B recurrent architecture. Automatic model downloads are about 28–35 GB, plus GPU memory for the context and workspace. After startup, point an OpenAI-compatible client at `http://127.0.0.1:8000/v1` and use model `qwen4`.

- **Adjust the edit** with `lptune serve qwen4 --lptune-strength 0.5`. The default is `1.0`. Zero leaves the state unchanged.
- **Use local files** with `lptune serve qwen4 -m /path/to/model-folder`.
- **Select vLLM** with `lptune serve vllm` on Linux. It uses the supported local build or a pinned Docker environment with NVIDIA GPU support.
- **Use [Basalt](https://github.com/LatentPort/latentport/tree/lptune-v1.2.0/integrations/basalt)** with `lptune serve basalt` on a single SM120 GPU. The launcher asks before it builds a private copy from pinned source with Git, CMake, Ninja, CUDA 13 and a host C++ compiler. Use `-m path/to/model.basalt` or let the launcher find or download the 34.4 GB NVFP4 pack.
- **Configure OpenCode** with `lptune serve qwen4 --opencode`. Select `lptune/qwen4` in OpenCode.

[llama.cpp, vLLM and Basalt setup and troubleshooting](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md)

**Prompt caching is on by default** in llama.cpp, vLLM and Basalt since LPTune 1.3.0. It works across compatible Qwen4-35B weight formats and quantizations. Keep the server running and send the full conversation on each turn. The server can reuse an exact token prefix from a saved prompt checkpoint. It processes the remaining history, including any previous reply beyond that checkpoint, before applying a fresh edit. A changed prefix, a short prompt or an evicted checkpoint can require a full prefill.

The first launch downloads the adapter configuration and weights from Hugging Face when needed. All three backends reuse the same verified adapter cache. Existing self-contained installations keep working offline.

The default vLLM models use pinned Qwen4 tokenizer code. Serving stays on localhost. Model and runtime downloads are separate from the Python package. The inference servers and base model retain their own licenses.
