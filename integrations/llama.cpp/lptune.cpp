#include "lptune.h"
#include "common.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#include <process.h>
#else
#include <openssl/evp.h>
#include <unistd.h>
#include <sys/wait.h>
#include <spawn.h>
extern char **environ;
#endif

namespace lptune {
namespace fs = std::filesystem;
namespace {
struct profile {
    const char * id;
    const char * sha;
    const char * meta;
    int manifest_bytes, tensor_bytes, width, layers, heads;
};
constexpr profile q4 = {
    "latentport/LPTune-Qwen4-35b-Efficient",
    "8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8",
    "314cc44fb2488398b748f3ed39b0fedf724af279f1cab84664f9bae8fc63068c",
    1029, 63406368, 2048, 40, 32
};
constexpr profile q38 = {
    "latentport/LPTune-Qwen3.8-27b-Efficient",
    "2f7da371c4c2ed3d7c440b36f830f39e708ab0a90a58930f6c43777384adb195",
    "5dd5bb2ec6b961cb5e3bdabacde5aac4c92ffe070a5510893840c1dcf26f97a6",
    1174, 152174880, 5120, 64, 48
};
const profile * active = &q4;
std::string selected;
float strength = 1.0f;
bool prepared = false;
void require(bool ok, const std::string & error) {
    if (!ok) { throw std::runtime_error("LPTune: " + error); }
}

void verify(const fs::path & path, uintmax_t size, const std::string & expected) {
    require(fs::is_regular_file(path) && fs::file_size(path) == size, "missing file or size mismatch " + path.string());
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "cannot open " + path.string());
    unsigned char hash[32];
    std::vector<unsigned char> buf(1024*1024);
#ifdef _WIN32
    BCRYPT_HASH_HANDLE h{};
    require(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE,&h,nullptr,0,nullptr,0,0)==0,"BCrypt init");
#else
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> h(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(h && EVP_DigestInit_ex(h.get(),EVP_sha256(),nullptr)==1,"EVP init");
#endif
    while (file.read((char *)buf.data(),buf.size()) || file.gcount()) {
#ifdef _WIN32
        require(BCryptHashData(h,buf.data(),(ULONG)file.gcount(),0)==0,"BCrypt update");
#else
        require(EVP_DigestUpdate(h.get(),buf.data(),file.gcount())==1,"EVP update");
#endif
    }
    require(file.eof(),"read failure " + path.string());
#ifdef _WIN32
    require(BCryptFinishHash(h,hash,32,0)==0,"BCrypt finish");
    BCryptDestroyHash(h);
#else
    require(EVP_DigestFinal_ex(h.get(),hash,nullptr)==1,"EVP finish");
#endif
    char hex[65]{};
    for (int i=0;i<32;i++) { snprintf(hex+2*i,3,"%02x",hash[i]); }
    require(expected==hex,"wrong SHA-256 for " + path.string());
}

void fetch(const fs::path & output, const char * name, const char * limit) {
    const std::string url = std::string("https://huggingface.co/")+active->id+"/resolve/main/"+name;
#ifdef _WIN32
    wchar_t sys[MAX_PATH];
    const auto count = GetSystemDirectoryW(sys, MAX_PATH);
    require(count && count<MAX_PATH,"Windows system directory");
    const auto cmd = fs::path(sys)/"curl.exe";
    const auto quoted = L"\"" + output.wstring() + L"\"";
    auto rc = _wspawnl(_P_WAIT, cmd.c_str(), L"curl.exe", L"-q", L"-fsSL", L"--proto", L"=https",
                       L"--proto-redir", L"=https", L"--max-filesize", fs::path(limit).c_str(),
                       L"-o", quoted.c_str(), std::wstring(url.begin(),url.end()).c_str(), (wchar_t *)nullptr);
    require(rc==0,"Hub download failed; supply a verified local adapter folder");
#else
    const char *args[] = {"curl","-q","-fsSL","--proto","=https","--proto-redir","=https",
                          "--max-filesize",limit,"-o",output.c_str(),url.c_str(),nullptr};
    pid_t child;
    int status;
    require(posix_spawn(&child,"/usr/bin/curl",nullptr,nullptr,const_cast<char **>(args),environ)==0 &&
            waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0,
            "Hub download failed; supply a verified local adapter folder");
#endif
}
void verify_folder(const fs::path & p) {
    verify(p/"lptune.json",active->manifest_bytes,active->meta);
    verify(p/"lptune.safetensors",active->tensor_bytes,active->sha);
}
fs::path resolve() {
    if (selected!=active->id) { verify_folder(selected); return selected; }
    const auto home = std::getenv("LATENTPORT_HOME");
    const auto user = std::getenv(
#ifdef _WIN32
        "USERPROFILE"
#else
        "HOME"
#endif
    );
    require(home || user,"set LATENTPORT_HOME or pass a local folder");
    auto parent = (home ? fs::path(home) : fs::path(user)/".cache"/"latentport")/"lptune";
    auto dest = parent/active->sha;
    if (fs::exists(dest)) { verify_folder(dest); return dest; }
    const char * offline = std::getenv("HF_HUB_OFFLINE");
    require(!offline || std::string(offline)=="0","offline cache miss; supply a local folder");
    fs::create_directories(parent);
    const auto tmp = parent/("lptune-part-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(tmp),"cannot create adapter download directory");
    try {
        fetch(tmp/"lptune.json","config.json",std::to_string(active->manifest_bytes).c_str());
        verify(tmp/"lptune.json",active->manifest_bytes,active->meta);
        fetch(tmp/"lptune.safetensors","lptune.safetensors",std::to_string(active->tensor_bytes).c_str());
        verify_folder(tmp);
        std::error_code ec;
        fs::rename(tmp,dest,ec);
        if (ec) { verify_folder(dest); fs::remove_all(tmp); }
    } catch (...) { fs::remove_all(tmp); throw; }
    return dest;
}
llama_memory_recurrent * recurrent(llama_context * ctx) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    require(hybrid!=nullptr,"requires hybrid memory");
    auto * r = hybrid->get_mem_recr();
    // The pinned Qwen replay path has one committed GDN plane. Snapshot
    // rollback uses a different layout and is deliberately excluded.
    require(r && r->size==1 && (r->n_rs_seq == 0 || r->rs_replay) &&
            r->s_l.size()>=(size_t) active->layers, "requires one committed recurrent state plane");
    return r;
}
}
bool enabled() { return !selected.empty(); }
void arguments(int & argc, char ** argv) {
    bool has_strength = false;
    int next = 1;
    for (int i=1;i<argc;++i) {
        std::string arg(argv[i]);
        if (arg=="--help" || arg=="-h") {
            fprintf(stdout,"  --lptune [ID|DIR]    Enable LPTune on Qwen4-35B or Qwen3.8-27B. One GPU, one slot.\n");
            fprintf(stdout,"  LPTune speculation: --spec-type draft-mtp or draft-dflash2 with a matching draft.\n");
        }
        if (arg=="--help" || arg=="-h") {
            fprintf(stdout,"  --lptune-strength N    Scale the edit (default 1.0, zero disables it).\n");
        }
        if (arg=="--lptune-strength" || arg.rfind("--lptune-strength=",0)==0) {
            require(!has_strength,"duplicate --lptune-strength");
            has_strength = true;
            if (arg=="--lptune-strength") {
                require(++i<argc,"missing --lptune-strength value");
                arg=argv[i];
            } else { arg=arg.substr(std::strlen("--lptune-strength=")); }
            char * end = nullptr;
            errno = 0;
            strength = std::strtof(arg.c_str(), &end);
            require(!arg.empty() && !errno && end==arg.c_str()+arg.size() &&
                    std::isfinite(strength) && strength>=0 &&
                    arg.find_first_not_of("0123456789+-.eE")==std::string::npos,
                    "--lptune-strength requires a finite nonnegative number");
        } else if (arg=="--lptune" || arg.rfind("--lptune=",0)==0) {
            require(!enabled(),"duplicate --lptune");
            if (arg=="--lptune") {
                selected=(i+1<argc && argv[i+1][0]!='-') ? argv[++i] : "@auto";
            } else { selected=arg.substr(9); }
            require(enabled() && selected[0]!='-',"expected adapter ID or directory");
        } else { argv[next++]=argv[i]; }
    }
    require(!has_strength || enabled(),"--lptune-strength requires --lptune");
    argc=next;
    argv[argc]=nullptr;
}
void configure(common_params & p, bool instance) {
    if (!enabled()) { return; }
    require(instance && p.n_parallel<=1 && p.slot_save_path.empty() && !p.ctx_shift &&
            p.lora_adapters.empty() && !p.speculative.has_synth(),
            "requires one model slot without state restore, context shift, LoRA or synthetic acceptance");
    auto & spec = p.speculative;
    // --spec-type appends to the default NONE entry in this revision.
    auto type = COMMON_SPECULATIVE_TYPE_NONE;
    for (const auto t : spec.types) {
        if (t == COMMON_SPECULATIVE_TYPE_NONE) continue;
        require(type == COMMON_SPECULATIVE_TYPE_NONE &&
                (t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2),
                "choose one speculative method: draft-mtp or draft-dflash2");
        type = t;
    }
    require(type != COMMON_SPECULATIVE_TYPE_NONE || !spec.has_dft(), "unexpected draft model");
    require(type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || spec.has_dft(),
            "draft-dflash2 requires a matching --spec-draft-model GGUF");
    require(type == COMMON_SPECULATIVE_TYPE_NONE || spec.draft.n_max > 0,
            "speculation requires a positive --spec-draft-n-max");
    p.n_parallel=1;
    // Reuse only clean, in-slot prefill checkpoints. Do not persist a generated
    // state in the external prompt store or move non-contiguous token chunks.
    p.cache_disk_path.clear();
    p.cache_ram_mib=0;
    p.cache_ram_explicit=true;
    p.n_cache_reuse=0;
    if (!p.cache_prompt) { p.n_ctx_checkpoints = 0; }
    if (p.n_ctx_checkpoints > 4) { p.n_ctx_checkpoints = 4; }
}
void prepare(const std::string &) {
    if (prepared) { return; }
    if (selected == "@auto") return;  // Select by the loaded architecture in check().
    if (selected == "latentport/LPTune-Qwen4-35B-Efficient") selected = q4.id;
    if (selected == "latentport/LPTune-Qwen3.8-27B-Efficient") selected = q38.id;
    if (selected == q38.id || (selected != q4.id &&
            fs::file_size(fs::path(selected)/"lptune.safetensors") == (uintmax_t)q38.tensor_bytes)) active = &q38;
    auto dir = resolve();
    const int heads = active->heads;
    const int count = active->layers * 3 / 4;
    const int n = count * heads * 128 * 128;
    std::ifstream input(dir/"lptune.safetensors",std::ios::binary);
    std::vector<float> src(n+n/128), dst(src.size());
    input.seekg(288);
    require(bool(input.read((char*)src.data(),src.size()*sizeof(float))),"incomplete adapter");
    for (int l=0;l<count;l++) for (int h=0;h<heads;h++) for (int k=0;k<128;k++) {
        const int tiled = (l*heads+h)*128+k;
        const int grouped = (l*heads+(h%16)*(heads/16)+h/16)*128+k;
        dst[n+tiled]=src[n+grouped];
        for (int v=0;v<128;v++) { dst[(l*heads+h)*128*128+v*128+k]=src[grouped*128+v]; }
    }
    upload(dst);
    prepared=true;
}
void check(llama_context * ctx) {
    const auto * model = llama_get_model(ctx);
    if (selected == "@auto") {
        selected = llama_model_n_layer(model)==64 ? q38.id : q4.id;
        active = llama_model_n_layer(model)==64 ? &q38 : &q4;
    }
    const int d = active->heads * 128 * 128;
    require(llama_model_n_embd(model)==active->width && llama_model_n_layer(model)==active->layers,
            "incompatible model and LPTune recurrent layout");
    auto r = recurrent(ctx);
    for (int i=0;i<active->layers;i++) {
        auto s = r->s_l.at(i);
        if (i%4==3) { require(!s,"unexpected linear layer"); continue; }
        require(s && s->type==GGML_TYPE_F32 && s->ne[0]==d && ggml_nelements(s)==d &&
                ggml_is_contiguous(s) && s->buffer && !ggml_backend_buffer_is_host(s->buffer),
                "all FP32 SSM layers must reside on CUDA; check available VRAM and -ngl");
    }
    prepare("");
    fprintf(stderr,"%s verified %s %d/%d CUDA FP32 strength=%.8g per-response, one slot, prefill checkpoint isolation\n",active->id,active->sha,active->layers*3/4,active->layers*3/4,strength);
}
void apply(llama_context * ctx,int seq) {
    llama_synchronize(ctx);
    auto *r = recurrent(ctx);
    require(prepared && seq==0 && r->used==1 && r->cells.at(0).tail==0 &&
            r->cells.at(0).has_seq_id(0) && r->cells.at(0).pos>=0,"wrong recurrent owner");
    require(r->cells.at(0).rs_pend == 0 && r->rs_idx.at(0) == 0,
            "prompt state has pending replay or rollback at the LPTune edit");
    float * live[48];
    int j=0;
    for (int i=0;i<active->layers;i++) if (i%4!=3) { live[j++]=(float*)r->s_l.at(i)->data; }
    const auto t0=std::chrono::steady_clock::now();
    edit(live, strength);
    const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    fprintf(stderr,"%s applied slot=%d layers=%d edit_ms=%.4f\n",active->id,seq,j,elapsed);
}
}
