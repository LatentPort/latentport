"""Apply only to a clean (or already patched) copy of the pinned llama.cpp tarball."""
import sys
import shutil
from pathlib import Path

PIN = "80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7"
TAR_SHA256 = "d238011a44862d4c160cccbd4929a4174d6d76f061298cbc001e8568e9abd43c"
HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
server = root / "tools/server"
cuda = root / "ggml/src/ggml-cuda"


def patch(path, old, new):
    text = path.read_text("utf8")
    if new in text:
        return
    if text.count(old) != 1:
        raise SystemExit(f"Unsupported upstream checkout {path} {old!r}")
    path.write_text(text.replace(old, new), encoding="utf8", newline="\n")


for name in ["lptune.cpp", "lptune.h", "lptune.cu"]:
    shutil.copyfile(HERE / name, server / name)
patch(server / "CMakeLists.txt", "target_link_libraries(${TARGET} PRIVATE vendor::hash)", """target_link_libraries(${TARGET} PRIVATE vendor::hash)
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
add_library(lptune-gpu STATIC lptune.cu)
set_target_properties(lptune-gpu PROPERTIES CUDA_STANDARD 17)
target_sources(server-context PRIVATE lptune.cpp)
target_include_directories(server-context PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(server-context PRIVATE lptune-gpu CUDA::cudart)
if(WIN32)
    target_link_libraries(server-context PRIVATE bcrypt)
else()
    find_package(OpenSSL REQUIRED)
    target_link_libraries(server-context PRIVATE OpenSSL::Crypto)
endif()""")
for path in [server / "server.cpp", server / "server-context.cpp"]:
    if '#include "lptune.h"' not in path.read_text("utf8"):
        path.write_text('#include "lptune.h"\n'+path.read_text("utf8"), encoding="utf8", newline="\n")
patch(server / "server.cpp", "    // own arguments required by this example", """    try { lptune::arguments(argc, argv); }
    catch (const std::exception & ex) { fprintf(stderr, "%s\\n", ex.what()); return 1; }
    // own arguments required by this example""")
patch(server / "server.cpp", "    if (role_type != SERVER_ROLE_ROUTER && !params.service_sock.empty()) {", """    try { lptune::configure(params, role_type == SERVER_ROLE_INSTANCE); }
    catch (const std::exception & ex) { SRV_ERR("%s\\n", ex.what()); return false; }
    if (role_type != SERVER_ROLE_ROUTER && !params.service_sock.empty()) {""")
ctx = server / "server-context.cpp"
patch(ctx, "        if (!spec && params_base.speculative.has_synth()) {", """        if (lptune::enabled() && !spec && params_base.speculative.need_n_rs_seq() > 0) {
            SRV_ERR("%s", "LPTune: requested drafter failed to initialize\\n");
            return false;
        }
        if (!spec && params_base.speculative.has_synth()) {""")
# The Qwen replay kernel defers committing ubatches of 2..n_rs_seq+1
# tokens. End prefill with a singleton so all prompt state is committed
# before checkpointing and editing, even on a short cached suffix.
patch(ctx, "                        // get next token to process", """                        if (lptune::enabled() && llama_n_rs_seq(ctx_tgt) > 0 &&
                                slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                                batch.size() > n_tokens_prev && slot.prompt.n_tokens() + 1 == slot.task->n_tokens()) {
                            break;
                        }
                        // get next token to process""")
patch(ctx, "        const auto output_limits = server_output_limits(params_base);", """        if (lptune::enabled()) {
            try { lptune::prepare(params_base.model.path); }
            catch (const std::exception & ex) { SRV_ERR("%s\\n", ex.what()); return false; }
        }
        const auto output_limits = server_output_limits(params_base);""")
patch(ctx, "        vocab = llama_model_get_vocab(model_tgt);", """        if (lptune::enabled()) {
            try { lptune::check(ctx_tgt); }
            catch (const std::exception & ex) { SRV_ERR("%s\\n", ex.what()); return false; }
        }
        vocab = llama_model_get_vocab(model_tgt);""")
# The last live state may include the edit even if the client cancelled before
# consuming any tokens. A matching token prefix alone is never sufficient.
old_guard = "if (!lptune::enabled() && slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {"
guard = old_guard.replace("!lptune::enabled() && ", "")
if old_guard in ctx.read_text("utf8"):
    patch(ctx, old_guard, guard)
patch(ctx, "const auto n_cache_reuse = slot.task->params.n_cache_reuse;",
      "const auto n_cache_reuse = lptune::enabled() ? 0 : slot.task->params.n_cache_reuse;")
patch(ctx, "auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);",
      """auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);
                                if (lptune::enabled()) {
                                    // Never reuse a generated tail. Recover the exact unedited recurrent,
                                    // convolution and PLE state, leaving the matching attention KV in place.
                                    reuse = {};
                                    if (params_base.n_ctx_checkpoints > 0 && !input_tokens.has_mtmd &&
                                            !slot.prompt.tokens.has_mtmd && slot.task->type == SERVER_TASK_TYPE_COMPLETION) {
                                        for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
                                            const auto & cp = **it;
                                            if (cp.n_tokens <= 0 || cp.n_tokens > n_prefix ||
                                                cp.n_tokens >= slot.task->n_tokens() ||
                                                cp.pos_max + 1 != cp.n_tokens || cp.pos_min != cp.pos_max) {
                                                continue;
                                            }
                                            reuse.ckpt = *it;
                                            reuse.n_past = cp.n_tokens;
                                            reuse.pos_next = cp.pos_max + 1;
                                            break;
                                        }
                                    }
                                }""")
patch(ctx, "if (cur.id_task != -1) {", "if (!lptune::enabled() && cur.id_task != -1) {")
# Do not split a prompt merely to create a checkpoint. Save at natural batch
# boundaries near its end, and at the prefill/decode boundary before the edit.
patch(ctx, "bool do_checkpoint = params_base.n_ctx_checkpoints > 0;",
      "bool do_checkpoint = !lptune::enabled() && params_base.n_ctx_checkpoints > 0;")
patch(ctx, "if (do_checkpoint) {\n                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);",
      """if (lptune::enabled() && params_base.n_ctx_checkpoints > 0 && slot.task->params.cache_prompt &&
                            !slot.task->is_stateless() && !input_tokens.has_mtmd &&
                            slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                            n_tokens_start > 0 && pos_max + 1 == n_tokens_start && pos_min == pos_max &&
                            (near_prompt_end || is_last_user_message) &&
                            (slot.prompt.checkpoints.empty() || slot.prompt.checkpoints.back()->n_tokens < n_tokens_start)) {
                        do_checkpoint = true;
                    }
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);""")
patch(ctx, "            if (slot.state == SLOT_STATE_DONE_PROMPT) {\n                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING)", """            const bool edit_after_sample = lptune::enabled() && slot.state == SLOT_STATE_DONE_PROMPT;
            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING)""")
patch(ctx, """            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept""", """            if (edit_after_sample && slot.stats.n_gen == 1 && !llama_vocab_is_eog(vocab, id)) {
                if (params_base.n_ctx_checkpoints > 0 && slot.task->params.cache_prompt &&
                        !slot.task->is_stateless() && !slot.prompt.tokens.has_mtmd &&
                        slot.task->type == SERVER_TASK_TYPE_COMPLETION) {
                    const auto mem = llama_get_memory(ctx_tgt);
                    const auto lo = llama_memory_seq_pos_min(mem, slot.id);
                    const auto hi = llama_memory_seq_pos_max(mem, slot.id);
                    if (lo == hi && hi + 1 == slot.prompt.n_tokens()) {
                        create_checkpoint(slot, 0, lo, hi);
                    }
                }
                lptune::apply(ctx_tgt, slot.id);
            }
            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept""")
# Keep the reference IQ4_NL kernel for the 128-column Qwen4 PLE tables.
patch(cuda/"getrows.cu", '#include "convert.cuh"', '''#include "convert.cuh"
static __device__ __forceinline__ void lptune_iq4(const void * vx, int64_t ib, int iqs, float2 & v) {
    const block_iq4_nl & b = static_cast<const block_iq4_nl *>(vx)[ib];
    float d = b.d;
    uint8_t q = b.qs[iqs];
    v.x = d * kvalues_iq4nl[q & 15];
    v.y = d * kvalues_iq4nl[q >> 4];
}''')
patch(cuda/"getrows.cu", "        case GGML_TYPE_IQ4_NL:", """        case GGML_TYPE_IQ4_NL:
            if (ne00 == 128) {
                get_rows_cuda_q<QK4_NL, 2, lptune_iq4>(src0_d, src1_d, dst_d,
                    ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
                break;
            }""")
patch(cuda/"ggml-cuda.cu","                    case GGML_TYPE_IQ4_NL:\n                    case GGML_TYPE_MXFP4:", """                    case GGML_TYPE_IQ4_NL:
                        return op->src[0]->ne[0] == 128 || op->src[0]->ne[0] % QK_K == 0;
                    case GGML_TYPE_MXFP4:""")
