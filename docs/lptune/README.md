# LPTune for Qwen4-35B-A3B

[Model and results](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) · [Release downloads](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.0.0) · [llama.cpp source](../../integrations/llama.cpp) · [vLLM source](../../integrations/lptune-vllm)

LPTune makes a learned edit to live internal state once per continuing assistant response. It leaves the underlying model weights and prompt unchanged. In our llama.cpp coding evaluation it used **31.7% fewer output tokens on the 57 cases both systems solved**, reaching **62.3% fewer on 16 shared successes at Low**. Overall, LPTune solved 64 of 100 cases and Native solved 63. See the [model card](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient#coding-evaluation) for the complete results, including increased token use at Off.

## Before you start

Use one NVIDIA GPU with enough memory for the whole model and its cache. Each integration serves one active sequence and includes the verified FP32 adapter. Obtain Qwen4 separately. Use the runtime builds below to enable `--lptune`. The general LatentPort Python package is unnecessary for serving.

Set `--lptune-strength` at server startup. It accepts a finite nonnegative multiplier. Omit it for the evaluated default **1.0**. A value of `0.5` halves the edit and `0` skips the state change while retaining the integration's runtime settings. To restore the ordinary server path, omit both LPTune flags. Larger values can degrade responses. A half-strength edit does not imply half the token savings.

Use the same adapter at every reasoning effort. Set `reasoning_effort` in each chat request to `none` (Off), `low`, `high` or `xhigh`. Leaving it out retains the native default. Each request processes its own supplied history. The server edits the live state after selecting the first token and before processing it. It does not reuse edited prefixes between requests.

## llama.cpp

Place all three original `Q4_K_M` files from [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30) together. Point `-m` at shard 1. Merged GGUFs and other quants do not pass the shard checks. The model files alone occupy 32.9 GB. Plan for additional cache and workspace memory. The evaluation used a 48 GB L40S.

Run the two commands for your platform in a writable directory. Adjust the model path in the second command. The installer downloads the matching archive when absent and verifies the archive and its contents. For offline setup, download the archive alongside the installer. The binaries are unsigned. The release includes `SHA256SUMS`.

### Linux x86-64, SM89

Use Bash, curl, CUDA 13 with cuBLAS, OpenSSL 3 and a compatible NVIDIA driver.

```bash
curl -fsSL https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/lptune -o ./lptune && bash ./lptune install llama.cpp
"$HOME/.local/bin/llama-server" -m "$HOME/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" -ngl 99 --lptune latentport/LPTune-Qwen4-35b-Efficient
```

The installer places a link in `~/.local/bin` if free. If that directory is missing from PATH or an existing command has priority, use the absolute launcher path printed by the installer. Remove the link with `bash ./lptune uninstall llama.cpp`.

### Windows x64, SM120

Use PowerShell, an NVIDIA driver, CUDA 13 with cuBLAS on PATH and the Microsoft Visual C++ x64 runtime. Adapt the model path for your machine. Check available memory first, as GPU architecture alone does not guarantee enough VRAM.

```powershell
Invoke-WebRequest -Uri 'https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/lptune.ps1' -OutFile .\lptune.ps1 -ErrorAction Stop; .\lptune.ps1 install llama.cpp
llama-server -m "H:\Models\Qwen4\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" -ngl 99 --lptune latentport/LPTune-Qwen4-35b-Efficient
```

The installer adds its launcher directory to your current session and user PATH. Use `-SessionOnly` for a temporary PATH change. Run `.\lptune.ps1 uninstall llama.cpp` to remove the command path. Both launchers preserve an existing server and forward unmodified requests to it when available.

## vLLM

The `lptune-vllm` wheel is a separate plugin from LatentPort's KV compaction package. Install it in the environment that owns the `vllm` command. It supports **vLLM 0.1.dev26393+gf247de72b** on Linux with CUDA. The worker relies on that build's internal state layout and rejects other versions. Prefer an isolated environment. If you use `VLLM_PLUGINS`, include `lptune`. Review the pinned [Qwen4 tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) before enabling `--trust-remote-code`.

```bash
python -m pip install https://github.com/LatentPort/latentport/releases/download/lptune-v1.0.0/lptune_vllm-1.0.0-py3-none-any.whl#sha256=529691f2655d6621d15cbeca478cae81e8839b3a74da4cc04bdc75683b9e08ef
vllm serve Qwen/Qwen4-35B-A3B --trust-remote-code --lptune latentport/LPTune-Qwen4-35b-Efficient --lptune-strength 1.0
```

For a fresh installation, Docker can supply the exact vLLM build. With the NVIDIA container runtime and a compatible GPU, use the pinned recipe below. It verifies the wheel and adapter. This example uses [NVIDIA NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) for a smaller memory footprint. The full precision checkpoint needs more memory.

```bash
docker build -t lptune-vllm:1.0.0 https://raw.githubusercontent.com/LatentPort/latentport/lptune-v1.0.0/integrations/lptune-vllm/Dockerfile.release
docker run --rm --gpus device=0 --shm-size=5g -p 127.0.0.1:8000:8000 -v "$HOME/.cache/huggingface:/root/.cache/huggingface" lptune-vllm:1.0.0 serve nvidia/Qwen4-35B-A3B-NVFP4 --trust-remote-code --language-model-only --max-model-len 32768 --max-num-batched-tokens 512 --mamba-ssm-cache-dtype float32 --cpu-offload-gb 0 --lptune latentport/LPTune-Qwen4-35b-Efficient
```

The plugin pins the model and tokenizer revisions and requires eager execution without prefix sharing, speculation or LoRA. It defaults to GPU-resident Engram embeddings for NVFP4. Adjust the context and GPU memory reservation to your free VRAM. Check `lptune doctor` and look for `30/30 verified layers` at worker startup. Uninstall with `python -m pip uninstall lptune-vllm`.

We checked the installed vLLM CLI, tokenizer, CUDA state layout and edit at multiple strengths. These are integration checks. The coding results come from llama.cpp.

## Building from source

Use a clean checkout of the [release tag](https://github.com/LatentPort/latentport/tree/lptune-v1.0.0). Install the project locally with its development dependencies and Python `build`. Download `lptune.json` and `lptune.safetensors` into one directory, referred to here as `BUNDLE`. The runtime verifies the manifest and tensor hashes.

- **Linux** · Run `bash integrations/llama.cpp/build-linux.sh BUILD` with CMake, a compatible C++ toolchain, CUDA 13 development headers, OpenSSL development files and Python. Set `CUDA_ARCH` to your device target. Run `python integrations/llama.cpp/package.py BUILD/llama BUILD/build/bin/llama-server BUNDLE OUTPUT`.
- **Windows** · Run `.\integrations\llama.cpp\build-windows.ps1 -BuildFolder BUILD` from an x64 developer shell with Ninja and CUDA 13. Use a supported MSVC toolchain such as 14.44. Run `python integrations/llama.cpp/package.py BUILD/llama BUILD/win/bin/llama-server.exe BUNDLE OUTPUT --launcher BUILD/launcher.exe`.
- **vLLM** · Run `python integrations/lptune-vllm/stage.py OUTPUT BUNDLE`. Install the wheel in `OUTPUT/wheels` or build the staged container with `docker build OUTPUT`.

Each build needs a new output folder. The llama.cpp scripts verify the upstream archive for commit `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` before applying the patch. For local tests set `LPTUNE_BUNDLE` to the verified adapter directory and `LPTUNE_SERVER` to the patched executable. Install the wheel and run `python -m pytest integrations/lptune-tests`. Run vLLM checks with `python -P integrations/lptune-vllm/check_install.py` to load the installed package.
