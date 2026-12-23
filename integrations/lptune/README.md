# LPTune

**Native performance.** Run [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) with a learned edit to live internal state. Qwen4’s weights remain unchanged.

## Quick start

Use Python 3.11+ and a single NVIDIA GPU with enough free memory. The coding evaluation used a 48 GB L40S.

```bash
pip install lptune
lptune serve qwen4
```

LPTune detects your GPU, finds compatible local model files and asks before downloading anything missing. Use any Qwen4-35B model or quantization your backend can load with the Qwen4-35B recurrent architecture. Automatic model downloads are about 28–33 GB, plus GPU memory for the context and workspace. After startup, point an OpenAI-compatible client at `http://127.0.0.1:8000/v1` and use model `qwen4`.

- **Adjust the edit** with `lptune serve qwen4 --lptune-strength 0.5`. The default is `1.0`. Zero leaves the state unchanged.
- **Use local files** with `lptune serve qwen4 -m /path/to/model-folder`.
- **Select vLLM** with `lptune serve vllm` on Linux. It uses the supported local build or a pinned Docker environment with NVIDIA GPU support.
- **Configure OpenCode** with `lptune serve qwen4 --opencode`. Select `lptune/qwen4` in OpenCode.

[Existing llama.cpp and vLLM users, hardware requirements and troubleshooting](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md)

The default vLLM models use pinned Qwen4 tokenizer code. Serving stays on localhost. Model and runtime downloads are separate from the Python package. The inference servers and base model retain their own licenses.
