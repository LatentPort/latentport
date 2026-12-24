# LPTune

## LPTune for Qwen3.8-27B

[Get the Qwen3.8 adapter](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient) and use it with llama.cpp, vLLM or Basalt. The learned edit operates once per continuing response on 48 layers of recurrent memory. The prompt and model weights stay unchanged.

```bash
pip install -U lptune
lptune serve qwen38
```

Use model `qwen38` at `http://127.0.0.1:8000/v1`. Specify `-m /path/to/model.gguf` for a local quantization, `--runtime vllm` for vLLM or `--runtime basalt` for Basalt. Set `--strength 0.5` to halve the edit. The default is 1.0. Prompt caching is enabled by default across compatible model variants and quantizations in all three backends.

The default Qwen3.8 downloads are a 17.4 GB Q4_K_M GGUF, a 21.9 GB NVIDIA NVFP4 checkpoint with vLLM, or a 21.1 GB Basalt pack. Use a supported NVIDIA GPU with room for the model, active context and workspace. The vLLM launcher uses automatic context sizing. The Basalt build needs an SM120 GPU. Existing integrated servers can also use `llama-server -m Qwen3.8-27B-Q4_K_M.gguf --lptune` and `vllm serve Qwen/Qwen3.8-27B --lptune`. Specify `--lptune latentport/LPTune-Qwen3.8-27b-Efficient` for a custom vLLM repository with a different name.

## LPTune for Qwen4-35B-A3B

[Model and results](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) · [Release downloads](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.4.0) · [llama.cpp source](../../integrations/llama.cpp) · [vLLM source](../../integrations/lptune-vllm) · [Basalt source](../../integrations/basalt)

**Native performance.** LPTune makes a learned edit to live internal state once per continuing assistant response. It leaves the underlying model weights and prompt unchanged. In 100 matched coding evaluations with llama.cpp, LPTune passed 64 and Native passed 63. LPTune used **37.0% fewer output tokens and 42.1% less time**. At Low it used **63.8% fewer output tokens**. See the [complete results](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient#lptune-vs-native-all-evaluations-combined).

## Quick start

```bash
pip install lptune
lptune serve qwen4
```

LPTune detects your GPU, finds a local model and asks before downloading missing files. Connect your OpenAI-compatible client to `http://127.0.0.1:8000/v1` and use model `qwen4`.

Use any Qwen4-35B model or quantization your backend can load with the Qwen4-35B recurrent architecture. LPTune works on live memory independently of the model’s weight format.

- **Your own GGUF** · `lptune serve qwen4 -m /path/to/model.gguf`
- **Basalt** · `lptune serve basalt` or `lptune serve qwen4 -m /path/to/model.basalt`. See the [Basalt setup and build requirements](../../integrations/basalt).
- **vLLM** · `lptune serve vllm` or `lptune serve vllm -m org/model`
- **OpenCode** · `lptune serve qwen4 --opencode`
- **Half strength** · `lptune serve qwen4 --lptune-strength 0.5`

The default strength is `1.0`. Use `0` to leave the state unchanged. Reasoning effort stays under your control.

Use Python 3.11+ and one NVIDIA GPU with room for the model, context and workspace. See the [installation guide](https://github.com/LatentPort/latentport/blob/main/docs/lptune/README.md) for hardware requirements and the `--lptune` flag in existing llama.cpp and vLLM setups.

## Basalt

On Windows or Linux x64 with one NVIDIA SM120 GPU, install the CUDA 13 toolkit, Git, CMake, Ninja and a compatible C++ compiler. Then run

```bash
pip install -U lptune
lptune serve basalt
```

The launcher looks for a compatible Basalt executable. If needed, it asks before building the pinned engine in your private cache. It also asks before downloading the model pack or adapter. The first build can take several minutes. Repeating the same command reuses the installation. To select a local pack, use `lptune serve basalt -m /path/to/model.basalt`.

See the [Basalt guide](../../integrations/basalt) for direct engine flags and compiler requirements.

## Local models and downloads

The Python launcher downloads the adapter directly from [Hugging Face](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) on first use. It checks `config.json` against the expected configuration before accepting `lptune.safetensors`. The same cache works with llama.cpp, vLLM and Basalt. Older verified bundles remain usable offline. The original `lptune.json` filename is retained for compatibility.

The launcher searches the working directory, common model folders, the Hugging Face cache, LM Studio and the LPTune cache. Set `LPTUNE_MODEL_DIR` to add your models folder. For split GGUFs, keep the files together and pass any shard to `-m`. Use a directory or a Hugging Face model ID with vLLM. Explicit local files take priority.

If no local model is found, the default llama.cpp download is about 28–33 GB depending on free GPU memory. The default vLLM download is about 47 GB. Allow additional space for runtime files and GPU memory for context. Automatic setup uses Windows x64 with an NVIDIA SM120 GPU or Linux x64 with NVIDIA Ada or newer for llama.cpp. Use a CUDA 13 compatible driver and the Visual C++ runtime on Windows. Linux requires OpenSSL 3 and libgomp. The launcher locates or downloads CUDA user-space libraries. Drivers and Docker are system prerequisites.

- Show the GPU and model choice with `lptune serve qwen4 --dry-run`. Check runtime setup without loading weights with `lptune serve qwen4 --check`.
- Set `LATENTPORT_HOME` for a different runtime cache. Use `--yes` to preapprove downloads. The default GGUF download resumes after interruption and verifies each shard.
- Use `--port 8080` to change the local port. The launcher binds to loopback. OpenCode setup adds the provider `lptune/qwen4` and preserves your existing default.
- If you use the main Python package, `pip install -U latentport` gives you `latentport serve llama.cpp` and `latentport serve vllm`.

## llama.cpp

To use the familiar command after installing `lptune`, enable the optional launcher once.

```bash
lptune install llama.cpp
llama-server -m model.gguf --lptune
```

The launcher delegates ordinary requests to your existing server. It preserves existing executables. If another command takes priority, use `lptune-llama-server -m model.gguf --lptune`. Remove only the optional launcher with `lptune uninstall llama.cpp`. The packaged llama.cpp server accepts the same bare flag directly. Stock binaries need the integration.

## vLLM

`lptune serve vllm` selects a matching local vLLM installation or starts a pinned container on Linux with Docker and NVIDIA GPU support. For an existing vLLM `0.1.dev26393+gf247de72b` environment, install `lptune` in the same environment. The plugin registers automatically.

```bash
vllm serve Qwen/Qwen4-35B-A3B --lptune
```

The shortcut uses pinned tokenizer code for the default Qwen and NVIDIA repositories. Custom models keep their own loading, revision and quantization options. Review custom code before enabling remote code execution. To build a self-contained image with the adapter, run `docker build -f integrations/lptune-vllm/Dockerfile.release -t lptune-vllm integrations/lptune-vllm`. Start it with `docker run --rm --gpus device=0 --shm-size=5g -p 127.0.0.1:8000:8000 lptune-vllm`.

## Prompt caching

**Prompt caching is on by default** in llama.cpp, vLLM and Basalt with LPTune 1.4.0. It works across compatible Qwen4-35B and Qwen3.8-27B weight formats and quantizations. Keep the server running and send the full conversation on each turn. The server can reuse an exact token prefix from a saved prompt checkpoint. It processes the remaining history, including any previous reply beyond that checkpoint, before applying a fresh edit. A changed prefix, a short prompt or an evicted checkpoint can require a full prefill.

The cache contains clean prompt state. The edited decode state belongs to the current request. This keeps a fork or retry from inheriting an earlier edit. Different prefill batch boundaries can change rounding and generated text.

- **llama.cpp** restores a matching prompt checkpoint in the active slot. The server reports reused tokens in `timings.cache_n`. Set `cache_prompt` to `false` for a cold request.
- **vLLM** shares eligible prefix blocks. The final prompt block and the generated tail have private cache keys. Check the `vllm:prefix_cache_hits_total` counter on the metrics endpoint. Direct vLLM users can opt out with `--no-enable-prefix-caching`.
- **Basalt** restores matching prompt checkpoints. It starts speculative decoding after the first token. Live edited state and saved conversations stay out of prompt reuse.

Upgrade with `pip install -U lptune` and restart the server. For manual installations, rebuild from this release or install the matching plugin. Cached model weights and the adapter stay unchanged.

## Behavior

The three integrations use one active sequence on one GPU. They apply the edit once at the start of each continuing assistant response. Set `--lptune-strength` independently of reasoning effort. The OpenAI-compatible API accepts `reasoning_effort` values `none`, `low`, `high` and `xhigh`. The adapter leaves the first token and base weights unchanged. The model and inference runtimes retain their own licenses.

## Building from source

Use a clean checkout of the [release tag](https://github.com/LatentPort/latentport/tree/lptune-v1.4.0). Install the project locally with its development dependencies and Python `build`. Download `lptune.json` and `lptune.safetensors` into one directory, referred to here as `BUNDLE`. The runtime verifies the manifest and tensor hashes.

- **Linux** · Run `bash integrations/llama.cpp/build-linux.sh BUILD` with CMake, a compatible C++ toolchain, CUDA 13 development headers, OpenSSL development files and Python. Set `CUDA_ARCH` to your device target. Run `python integrations/llama.cpp/package.py BUILD/llama BUILD/build/bin/llama-server BUNDLE OUTPUT`.
- **Windows** · Run `.\integrations\llama.cpp\build-windows.ps1 -BuildFolder BUILD` from an x64 developer shell with Ninja and CUDA 13. Use a supported MSVC toolchain such as 14.44. Run `python integrations/llama.cpp/package.py BUILD/llama BUILD/win/bin/llama-server.exe BUNDLE OUTPUT --launcher BUILD/launcher.exe`.
- **vLLM** · Run `python integrations/lptune-vllm/stage.py OUTPUT BUNDLE`. Install the wheel in `OUTPUT/wheels` or build the staged container with `docker build OUTPUT`.

Each build needs a new output folder. The llama.cpp scripts verify the upstream archive for commit `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` before applying the patch. For local tests set `LPTUNE_BUNDLE` to the verified adapter directory and `LPTUNE_SERVER` to the patched executable. Install the wheel and run `python -m pytest integrations/lptune-tests`. Run vLLM checks with `python -P integrations/lptune-vllm/check_install.py` to load the installed package.
