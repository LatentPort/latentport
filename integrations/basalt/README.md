# LPTune for Basalt

LPTune runs Qwen4-35B-A3B through [Basalt](https://github.com/jesdga95/basalt/tree/3cd814327c4cde57ce00bd5ddaaeeae29335cd0c) on a single NVIDIA SM120 GPU. It uses the [published adapter](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient). Model weights stay unchanged.

## Qwen3.8-27B

Run `lptune serve qwen38 --runtime basalt` for the [Qwen3.8-27B adapter](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient). This selects the 21.1 GB dense Basalt pack and edits 48 recurrent layers once per continuing response. Use `qwen38` as the model alias. Clean prompt checkpoints are on by default. A custom pack can be passed with `-m`.

## Qwen4-35B server

Install or update LPTune with Python 3.11 or later, then start the server.

```bash
pip install -U lptune
lptune serve basalt
```

To use an existing model pack at half strength, run `lptune serve qwen4 -m /path/to/Qwen4-35B-A3B-NVFP4.basalt --strength 0.5`.

The OpenAI-compatible endpoint is `http://127.0.0.1:8000/v1`. Use model `qwen4`. In chat requests, use `reasoning_effort` values `none`, `low`, `high` or `xhigh`. The default edit strength is 1.0. Set `--strength 0` to bypass the edit. The launcher adds no output cap. Basalt controls the context window and reasoning budget.

The first launch asks before building the engine, downloading the adapter or downloading the 34.4 GB NVFP4 pack. Set `LPTUNE_MODEL_DIR` to search another directory. `LATENTPORT_HOME` controls the private runtime cache. An installed stock Basalt stays in place. The launcher checks for support, then builds a private copy when needed. Use `lptune serve basalt --check` to install and check the runtime separately.

The source build needs Windows or Linux x64, Git, CMake, Ninja, a CUDA 13 toolkit with cuBLAS, and a compatible C++ compiler. On Windows, install the Visual Studio C++ tools and Windows SDK. Basalt sets up its Python environment using uv. The engine decides memory placement. Allow room for host memory and the context in addition to VRAM.

## Existing Basalt installations

Point `LPTUNE_BASALT_BIN` to a patched binary to skip compilation. To build your own, apply [basalt.patch](../../src/latentport/lptune/basalt.patch) to the commit linked above, then build the `basalt` and `python_env` CMake targets with `"-DBASALT_MODELS=qwen4exp;qwen35"`. The patch includes portions of Basalt under its [MIT license](../../src/latentport/lptune/basalt.LICENSE).

```bash
basalt serve --model /path/to/model.basalt --alias qwen4 --host 127.0.0.1 --port 8000 \
  --lptune --lptune-file /path/to/lptune.safetensors --lptune-strength 1
```

With `--lptune` alone the direct CLI expects `lptune.safetensors` beside the model pack. Use Basalt's own server options for additional controls such as a larger context. The integration checks the adapter digest, model geometry and GPU count. This integration targets text and tool requests in serve mode.

## Where the edit runs

Qwen4 samples its first token normally. At the first continuation the server edits the active slot's 30 recurrent matrices on the GPU. It does this before verification, outside captured graph replay. It leaves convolution history, attention KV and draft weights untouched. A response that stops after the first token never invokes the edit. Resuming a reply after a thinking-budget split does not apply it again.

Prompt caching is enabled with `--lptune`. Basalt restores a matching prompt checkpoint and reads the rest of the history. It never uses the previous response’s edited live state as a new prompt. The server runs one sequence at a time. It samples the first output token normally, then permits speculative decoding once the edit has run. Rebuild older custom binaries with the new patch, including any executable selected with `LPTUNE_BASALT_BIN`.

## Verification

Run `python integrations/basalt/check_server.py` against a dedicated, idle instance. It checks first-token requests, completion, streaming and tool-call arguments. Pass `--engine-log PATH` to verify the edit count, and `--zero` if running with strength zero. It only sends loopback requests and does not execute generated code or tools.

To compare the state layouts, run the following from the runtime repository, with `BASALT` set to the patched source tree. The parity test compares each FP32 element to the llama.cpp operator and checks that convolution storage is preserved.

```bash
nvcc -std=c++17 -arch=sm_120 -O3 -I"$BASALT/include" -Iintegrations/llama.cpp \
  integrations/basalt/kernel_parity.cu integrations/llama.cpp/lptune.cu \
  "$BASALT/src/models/qwen4exp/kernels/lptune.cu" -o parity
./parity /path/to/lptune.safetensors
```
