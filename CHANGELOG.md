# Changelog

## 0.4.20

- Added local Qwen4 serving with LPTune, GPU detection, automatic setup and verified, resumable model downloads.
- Added optional OpenCode provider setup and configurable edit strength.

## 0.4.19

- Add Muse Glimmer 1.5 30B text compaction through `load_model()` and `State.compact()` for BF16, NF4 and Meta's INT4 Q4_K GGUF.
- Preserve Glimmer's sliding windows and original token positions while compacting global attention.

## 0.4.18

- Add LPCombine for Muse Glimmer 1.5 30B with BF16, NF4 and GGUF text execution.
- Add a trained readout shared by the BF16 and NF4 first-layer value caches.

## 0.4.17

- Add Qwen4-35B-A3B NF4 and official Q4_K_M GGUF LPCompact through the standard model and state APIs.
- Document BF16, NF4 and GGUF qualification for LPCompact model releases.

## 0.4.16

- Add Qwen4-35B-A3B LPCombine with token replay and cache-only recovery on BF16, NF4, and GGUF.
- Recover tokens from cached input embeddings in newly captured Qwen4 states. Support earlier BF16 states with the trained attention readout.
- Add Qwen4 NF4 expert and dense projections and a pinned llama.cpp runtime for Qwen4 GGUF.
- Align the Qwen4 installation extra with the Hub client required by Transformers 5.26.

## 0.4.15

- Default Qwen4-35B-A3B to its native 1,048,576-position logical context and KV capacity. Snapshots saved with the previous default remain compatible.
- Enable opt-in extended Qwen4-35B-A3B BF16 positions through `max_logical_positions` and static YaRN.

## 0.4.14

- Add BF16 text LPCompact for Qwen4-35B-A3B through the standard model and state APIs. Preserve QSA blocks, the unfinished index tail, recurrent state, and original positions.

## 0.4.13

- Expose a tensor-only LPCompact selector API for external runtimes.
- Add the separately packaged `latentport-vllm` integration for the LPCompact model catalog.

## 0.4.12

- Add Qwen3.6-35B-A3B LPCompact for BF16, NF4, and pinned Q4 and Q8 GGUF weights through the standard model and state APIs.

## 0.4.11

- Enable cache-only LPCombine for all six profiles on BF16, NF4 and GGUF.
- Preserve cached input embeddings through resident snapshots, forks, save/load and LPCompact.
- Load LPCombine profile manifests from Hugging Face, with packaged manifests available offline.

## 0.4.10

- Add NF4 and native GGUF execution for LPCombine on Qwen3-14B, Gemma-4-31B-it and Qwen3.8-Flash-Next.
- Preserve complete native GGUF sequences across capture, combination, save and reload, including split GGUF checkpoints.

## 0.4.9

- Add LPCombine profiles for Qwen3.5-4B, Qwen3.5-9B, Gemma-4-31B-it, Qwen3-14B and Qwen3.8-Flash-Next.
- Add learned cache readouts for Qwen3.5-4B, Qwen3.5-9B and Flash-Next, plus first-layer projection verification for Gemma and Qwen3.
- Use the existing `combine()` API and saved-state command with every profile.

## 0.4.8

- Add LPCombine for Qwen3.8-27B through `Model.combine()`, `State.combine()`, `Session.combine()`, and the `latentport combine` command.
- BF16, NF4 and GGUF replay a retained right-hand token stream. NF4 also supports verified cache-only reconstruction with the published readout.
- Resident sessions can opt into recording their token stream with `retain_replay=True`.

## 0.4.7

- Add Qwen3-14B BF16 LPCompact through the standard model, state and session APIs with native positions and 32K activation.

## 0.4.6

- Add standalone BF16 text inference and LPCompact for Gemma 4 31B IT. Global attention uses the learned selector and sliding attention retains its native window.

## 0.4.5

- Preserve the authoritative native working cache when parking fails during snapshot allocation.
- Cache GGUF tokenizers only after all compatibility probes pass, including retries.
- Reject token IDs outside int32 and native vocabulary bounds before modifying caches.
- Preserve Unicode text across bounded generation calls, forks and snapshot restoration.
- Check compaction base-weight fingerprints against an offline pinned catalog; unknown weights require explicit `allow_unqualified=True` and still enforce revision and ABI checks.

- Standardize public model cards and operation examples while preserving creator attribution and checkpoint-specific evaluation results.
- Replace internal experiment labels with descriptive names in public documentation, metadata and private runtime attributes.
- Repair native installation after removal of the GitHub release by hosting the exact checksum-verified archives on Hugging Face.

## 0.4.4

- Use the standard standalone model, state and session APIs for Qwen3.8-Flash-Next BF16 compaction.

## 0.4.3

- Add `compact_flash_next_cache` for the pinned Qwen3.8-Flash-Next BF16
  Transformers text cache. The child retains original logical positions,
  sparse indexer keys and independent recurrent, convolution and n-gram state.

## 0.4.2

- Use the same capture/translate/ask workflow and composite conversation API for
  every supported bridge, with checkpoint-specific question boundaries handled
  by the runtime. Add common repository, backend and context flags to the chat example.
- Organize the README around state operations, with one transfer recipe, one
  compaction recipe and a shared catalog of supported transformations.
- Preserve prominent creator attribution and align Docker wheel paths with the release version.

## 0.4.1

- Support the Qwen3.5-4B to Qwen3.5-9B step-64 bridge with BF16, NF4 and Q4_K_M GGUF query handoff.

- Restore request boundaries after failed ordinary and composite asks. Emit tokens
  only after backend commit, and report failed streams with `GenerationInterrupted`.
- Protect translation inputs with private tensor storage and give `Port` sole
  ownership of its shared runtime; model views close independently.
- Reject invalid exact token IDs and explicitly mark incomplete handoff transcripts.
- Write v2 snapshots with manifest integrity receipts; trusted v1 snapshots require
  explicit `allow_legacy=True` when loading.
- Preserve resident handles on no-op transforms, add session compaction token
  reservations, and enforce the trained revision for the default compaction model.
- Repair compact example backend options and MTP allocation in the chat example.

## 0.4.0

- Load standalone Qwen3.5-4B and Qwen3.5-9B by model ID and compact their
  immutable states with dedicated learned selectors. Model identity selects
  the pinned base revision, complete-state geometry and selector checksum.

## 0.2.1

- Move native-runtime downloads to a dedicated Hugging Face repository with
  immutable revision pins and the original SHA-256 checksums.
- Present LPCompact as LatentPort's compaction feature and retire its separate
  GitHub product release. Upgrade from 0.2.0 before a fresh native installation.

## 0.2.0

- Lightweight PyPI package with GGUF/BF16 backend extras and dependency-aware diagnostics.
- Packaged browser demo with automatic runtime setup, model caching, disk checks,
  Docker-compatible binding, and a headless verification command.
- Versioned native installation and pinned Windows CUDA runtime components.
- External GGUF manifests with immutable revisions/checksums and standard HF cache reuse.
- GGUF/BF16 container build targets, package CI, and manual Trusted Publishing workflows.
- Existing model pins remain unchanged pending external-model GPU qualification.

## 0.1.0.dev1

- Composite sessions now default to `cached_handoff`: translate the initial prompt once,
  then keep the 27B state for follow-up turns. Select `policy="strict"` explicitly for
  reader synchronization and translation on every turn.
- Accept valid GGUF files stored as extensionless Hugging Face cache blobs; check the
  file signature instead of rejecting a resolved path without a `.gguf` suffix.
- Pinned public downloads for the tested Q4_K_M model pair and Windows native runtime.
- Installation diagnostics, composite examples, cookbook and qualified support matrix.

## 0.1.0.dev0

Initial development wheel. Superseded by dev1 for direct Hub-cache execution and the
new default conversation policy. Existing immutable artifact URLs remain available.
