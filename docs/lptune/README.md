# LPTune

**LPTune helps coding agents use fewer output tokens without changing the model’s weights or your prompt.** It works with llama.cpp, vLLM and Basalt.

The model reads the prompt and samples the first token normally. If the response continues, LPTune applies one learned edit to the model’s live recurrent memory. The model then generates the rest of the response on its own.

| Supported model | Server ID | Output token savings | Comparison |
| --- | --- | ---: | --- |
| [Qwen4-35B-A3B](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient) | `qwen4` | **37.0%** | Total across 100 matched evaluations, including failures. LPTune passed 64 and Native passed 63. |
| [Qwen3.8-27B](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient) | `qwen38` | **42.1%** | Average per task across 47 selected pairs where both passed. Output fell from 8,774 to 5,084 tokens. |

[Preview downloads](https://github.com/LatentPort/latentport/releases/tag/lptune-v1.5.0b1) · [llama.cpp source](../../integrations/llama.cpp) · [vLLM source](../../integrations/lptune-vllm) · [Basalt source](../../integrations/basalt)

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
| Local model | `-m /path/to/model.gguf`, `-m /path/to/model.basalt` or `-m /path/to/model-folder` |
| Edit strength | `--strength 0.5` for half strength. The default is `1.0` and `0` bypasses the edit. |
| OpenCode | `--opencode` to add a local provider without changing your default |

Use any model variant or quantization your backend can load with the matching recurrent architecture. The adapter edits live memory independently of the weight format. Reasoning effort and edit strength are separate controls.

## Basalt

On Windows or Linux x64 with one NVIDIA SM120 GPU, install the CUDA 13 toolkit, Git, CMake, Ninja and a compatible C++ compiler. Add `--runtime basalt` to your serve command.

The launcher checks for a compatible Basalt executable. If needed, it asks before building the pinned engine in your private cache. It also asks before downloading the model pack or adapter. The first build can take several minutes. Repeating the same command reuses the installation. To select a local pack, add `-m /path/to/model.basalt`.

See the [Basalt guide](../../integrations/basalt) for direct engine flags and compiler requirements.

## Local models and downloads

The Python launcher downloads the selected adapter directly from Hugging Face on first use. It checks `config.json` against the expected configuration before accepting `lptune.safetensors`. The same cache works with llama.cpp, vLLM and Basalt. Older verified bundles remain usable offline. The original `lptune.json` filename is retained for compatibility.

The launcher searches the working directory, common model folders, the Hugging Face cache, LM Studio and the LPTune cache. Set `LPTUNE_MODEL_DIR` to add your models folder. For split GGUFs, keep the files together and pass any shard to `-m`. Use a directory or a Hugging Face model ID with vLLM. Explicit local files take priority.

If no local model is found, the launcher offers a download. Approximate sizes depend on the runtime and available GPU memory.

| Model | llama.cpp | vLLM | Basalt |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 28–33 GB | 47 GB | 34.4 GB |
| Qwen3.8-27B | 17.4 GB | 21.9 GB | 21.1 GB |

Allow additional space for runtime files and GPU memory for context. Automatic setup uses Windows x64 with an NVIDIA SM120 GPU or Linux x64 with NVIDIA Ada or newer for llama.cpp. Use a CUDA 13 compatible driver and the Visual C++ runtime on Windows. Linux requires OpenSSL 3 and libgomp. The launcher locates or downloads CUDA user-space libraries. Drivers and Docker are system prerequisites.

- Show the GPU and model choice with `lptune serve qwen4 --dry-run`. Check runtime setup without loading weights with `lptune serve qwen4 --check`.
- Set `LATENTPORT_HOME` for a different runtime cache. Use `--yes` to preapprove downloads. The default GGUF download resumes after interruption and verifies each shard.
- Use `--port 8080` to change the local port. The launcher binds to loopback. OpenCode setup adds `lptune/qwen4` or `lptune/qwen38` and preserves your existing default.
- If you use the main Python package, `pip install -U latentport` gives you `latentport serve llama.cpp` and `latentport serve vllm`.

## llama.cpp

To use the familiar command after installing `lptune`, enable the optional launcher once.

```bash
lptune install llama.cpp
llama-server -m model.gguf --lptune
```

The launcher delegates ordinary requests to your existing server. It preserves existing executables. If another command takes priority, use `lptune-llama-server -m model.gguf --lptune`. Remove only the optional launcher with `lptune uninstall llama.cpp`. The packaged llama.cpp server accepts the same bare flag directly. Stock binaries need the integration.

## vLLM

Add `--runtime vllm` to the serve command. LPTune selects a matching local vLLM installation or starts a pinned container on Linux with Docker and NVIDIA GPU support. For an existing vLLM `0.1.dev26393+gf247de72b` environment, install `lptune` in the same environment. The plugin registers automatically.

```bash
vllm serve Qwen/Qwen4-35B-A3B --lptune
```

Use the matching Hugging Face model ID, for example `Qwen/Qwen3.8-27B`. For a custom repository with a different name, specify the adapter explicitly with `--lptune latentport/LPTune-Qwen3.8-27b-Efficient` or `--lptune latentport/LPTune-Qwen4-35b-Efficient`.

The shortcut uses pinned tokenizer code for the default Qwen and NVIDIA repositories. Custom models keep their own loading, revision and quantization options. Review custom code before enabling remote code execution. To build a self-contained image with the adapter, run `docker build -f integrations/lptune-vllm/Dockerfile.release -t lptune-vllm integrations/lptune-vllm`. Start it with `docker run --rm --gpus device=0 --shm-size=5g -p 127.0.0.1:8000:8000 lptune-vllm`.

## Speculative decoding preview

Choose one method with `--spec mtp` or `--spec dflash2`. Omit the option for the existing llama.cpp or vLLM behavior. Use one NVIDIA GPU, one active sequence and a target checkpoint that fits alongside its drafter and context. Start with Qwen4-35B-A3B. Qwen3.8-27B speculative generation still needs validation.

Install the preview wheel as shown above. With `--spec`, the launcher downloads and verifies the matching llama.cpp runtime for Windows SM120 or Linux SM89. To use your own build, pass its path with `--llama-server` or set `LPTUNE_LLAMA_BIN`. For a source installation, build the wheel with `python integrations/lptune/stage.py STAGE` and install the wheel in `STAGE/dist`.

```bash
lptune serve qwen4 --runtime llama.cpp -m target.gguf --spec mtp --draft-tokens 2
lptune serve qwen4 --runtime llama.cpp -m target.gguf --spec dflash2 --draft-model draft.gguf
lptune serve qwen4 --runtime vllm -m ./target --spec mtp --draft-tokens 2
lptune serve qwen4 --runtime vllm -m ./target --spec dflash2 --draft-model ./draft
```

MTP defaults to one proposal and requires the target's MTP weights. If exported separately, point `--draft-model` to a compatible sidecar. DFlash2 defaults to seven proposals and requires a matching DFlash2 checkpoint. For llama.cpp, use a draft GGUF. For vLLM, use a local model directory with `config.json` and weights. For Qwen4 choose an `attn_mix` draft with a candidate selector. The launcher leaves draft selection and download to you.

For a Qwen4 draft trained on mixed attention inputs, check that the GGUF has `dflash.target_feature_tap=attn_input`. Older conversions can omit it and reduce acceptance. When converting a draft from its original weights, use the pinned llama.cpp converter with `--target-model-dir` pointing to the Qwen4 target directory.

For direct use with the patched llama.cpp server, add `--lptune --spec-type draft-mtp --spec-draft-n-max 2` or `--lptune --spec-type draft-dflash2 --spec-draft-model draft.gguf --spec-draft-n-max 7`. In vLLM `0.1.dev26393+gf247de72b`, install the matching LPTune wheel and use one of these commands.

```bash
vllm serve Qwen/Qwen4-35B-A3B --lptune --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
vllm serve Qwen/Qwen4-35B-A3B --lptune --speculative-config '{"method":"dflash","model":"./draft","num_speculative_tokens":7}'
```

The plugin accepts `dflash2` as an alias for vLLM's `dflash` and checks that the checkpoint resolves to DFlash2. Its Qwen4 extension collects the mixed attention inputs required by the draft. vLLM runs eagerly with synchronous scheduling. ReplaySSM, synthetic acceptance and adaptive verification are unsupported. The draft can propose multiple tokens, but LPTune edits the live target state only once at the first decode step. The saved prompt stays clean. Changing the batch shape or prefix reuse can change greedy output. Measure acceptance and speed for your weights and workload separately from the published coding results.

To exercise the vLLM scheduler with dummy weights, install the standalone worker from `python integrations/lptune-vllm/stage.py WORKER --runtime-only` in a separate pinned environment. Run `python -P integrations/lptune-vllm/check_speculative.py ./target` for MTP and add `--draft ./draft` for DFlash2. The check needs a GPU and the real adapter. It verifies drafting and prefix reuse. It does not measure generation quality.

## Prompt caching

**Prompt caching is on by default** in llama.cpp, vLLM and Basalt. It works across compatible Qwen4-35B and Qwen3.8-27B weight formats and quantizations. Keep the server running and send the full conversation on each turn. The server can reuse an exact token prefix from a saved prompt checkpoint. It processes the remaining history, including any previous reply beyond that checkpoint, before applying a fresh edit. A changed prefix, a short prompt or an evicted checkpoint can require a full prefill.

The cache contains clean prompt state. The edited decode state belongs to the current request. This keeps a fork or retry from inheriting an earlier edit. Different prefill batch boundaries can change rounding and generated text.

- **llama.cpp** restores a matching prompt checkpoint in the active slot. The server reports reused tokens in `timings.cache_n`. Set `cache_prompt` to `false` for a cold request.
- **vLLM** shares eligible prefix blocks. The final prompt block and the generated tail have private cache keys. Check the `vllm:prefix_cache_hits_total` counter on the metrics endpoint. Direct vLLM users can opt out with `--no-enable-prefix-caching`.
- **Basalt** restores matching prompt checkpoints. It starts speculative decoding after the first token. Live edited state and saved conversations stay out of prompt reuse.

After installing the preview, restart the server. For manual installations, rebuild from this release or install the matching plugin. Cached model weights and the adapter stay unchanged.

## Behavior

The three integrations use one active sequence on one GPU. They apply the edit once at the start of each continuing assistant response. Set `--lptune-strength` independently of reasoning effort. Use `reasoning_effort` in the OpenAI-compatible API to select an effort supported by your model and backend. The adapter leaves the first token and base weights unchanged. The model and inference runtimes retain their own licenses.

## Building from source

Use a clean checkout of this revision for speculative decoding. The [older release tag](https://github.com/LatentPort/latentport/tree/lptune-v1.4.0) predates these changes. Install the project locally with its development dependencies and Python `build`. Download `lptune.json` and `lptune.safetensors` into one directory, referred to here as `BUNDLE`. The runtime verifies the manifest and tensor hashes.

- **Linux** · Run `bash integrations/llama.cpp/build-linux.sh BUILD` with CMake, a compatible C++ toolchain, CUDA 13 development headers, OpenSSL development files and Python. Set `CUDA_ARCH` to your device target. Run `python integrations/llama.cpp/package.py BUILD/llama BUILD/build/bin/llama-server BUNDLE OUTPUT`.
- **Windows** · Run `.\integrations\llama.cpp\build-windows.ps1 -BuildFolder BUILD` from an x64 developer shell with Ninja and CUDA 13. Use a supported MSVC toolchain such as 14.44. Run `python integrations/llama.cpp/package.py BUILD/llama BUILD/win/bin/llama-server.exe BUNDLE OUTPUT --launcher BUILD/launcher.exe`.
- **vLLM** · Run `python integrations/lptune-vllm/stage.py OUTPUT BUNDLE`. Install the wheel in `OUTPUT/wheels` or build the staged container with `docker build OUTPUT`.

Each build needs a new output folder. The llama.cpp scripts verify the upstream archive for commit `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` before applying the patch. For local tests set `LPTUNE_BUNDLE` to the verified adapter directory and `LPTUNE_SERVER` to the patched executable. Install the wheel and run `python -m pytest integrations/lptune-tests`. Run vLLM checks with `python -P integrations/lptune-vllm/check_install.py` to load the installed package.
