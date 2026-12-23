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
constexpr auto id = "latentport/LPTune-Qwen4-35b-Efficient";
constexpr auto sha = "8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8";
constexpr auto meta = "314cc44fb2488398b748f3ed39b0fedf724af279f1cab84664f9bae8fc63068c";
constexpr int d = 32*128*128, n = 30*d;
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
    const std::string url = std::string("https://huggingface.co/")+id+"/resolve/main/"+name;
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
    verify(p/"lptune.json",1029,meta);
    verify(p/"lptune.safetensors",63406368,sha);
}
fs::path resolve() {
    if (selected!=id && selected!="latentport/LPTune-Qwen4-35B-Efficient") { verify_folder(selected); return selected; }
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
    auto dest = parent/sha;
    if (fs::exists(dest)) { verify_folder(dest); return dest; }
    const char * offline = std::getenv("HF_HUB_OFFLINE");
    require(!offline || std::string(offline)=="0","offline cache miss; supply a local folder");
    fs::create_directories(parent);
    const auto tmp = parent/("lptune-part-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(tmp),"cannot create adapter download directory");
    try {
        fetch(tmp/"lptune.json","lptune.json","1029");
        verify(tmp/"lptune.json",1029,meta);
        fetch(tmp/"lptune.safetensors","lptune.safetensors","63406368");
        verify_folder(tmp);
        std::error_code ec;
        fs::rename(tmp,dest,ec);
        if (ec) { verify_folder(dest); fs::remove_all(tmp); }
    } catch (...) { fs::remove_all(tmp); throw; }
    return dest;
}
llama_memory_recurrent * recurrent(llama_context * ctx) {
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    require(hybrid!=nullptr,"requires Qwen4 hybrid memory");
    auto * r = hybrid->get_mem_recr();
    require(r && r->size==1 && !r->n_rs_seq && !r->rs_replay && r->s_l.size()>=40,
            "requires one sequence without rollback or replay");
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
            fprintf(stdout,"  --lptune ID|DIR    Enable LPTune-Qwen4-35b-Efficient on Qwen4 Q4_K_M. One GPU, one slot.\n");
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
                require(++i<argc,"missing --lptune argument");
                selected=argv[i];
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
            p.lora_adapters.empty() && !p.speculative.has_dft() && !p.speculative.has_synth() &&
            p.speculative.types==std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE},
            "requires one model without parallel slots, state restore, context shift, LoRA or speculation");
    p.n_parallel=1;
    p.cache_prompt=false;
    p.cache_ram_mib=0;
    p.cache_ram_explicit=true;
    p.n_cache_reuse=0;
    p.n_ctx_checkpoints=0;
}
void prepare(const std::string & model) {
    if (prepared) { return; }
    auto path = fs::path(model);
    auto name = path.filename().string();
    auto pos = name.rfind("-00001-of-00003.gguf");
    require(pos!=std::string::npos && pos+20==name.size(),"select shard 1 of the certified ggml-org Q4_K_M set");
    fprintf(stderr,"LPTune checking model shards and adapter integrity\n");
    verify(path,10948032ULL,"3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c");
    verify(path.parent_path()/(name.substr(0,pos)+"-00002-of-00003.gguf"),27989660224ULL,
           "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634");
    verify(path.parent_path()/(name.substr(0,pos)+"-00003-of-00003.gguf"),4897230240ULL,
           "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7");
    auto dir = resolve();
    std::ifstream input(dir/"lptune.safetensors",std::ios::binary);
    std::vector<float> src(n+n/128), dst(src.size());
    input.seekg(288);
    require(bool(input.read((char*)src.data(),src.size()*sizeof(float))),"incomplete adapter");
    for (int l=0;l<30;l++) for (int h=0;h<32;h++) for (int k=0;k<128;k++) {
        const int tiled = (l*32+h)*128+k;
        const int grouped = (l*32+(h%16)*2+h/16)*128+k;
        dst[n+tiled]=src[n+grouped];
        for (int v=0;v<128;v++) { dst[(l*32+h)*128*128+v*128+k]=src[grouped*128+v]; }
    }
    upload(dst);
    prepared=true;
}
void check(llama_context * ctx) {
    auto r = recurrent(ctx);
    for (int i=0;i<40;i++) {
        auto s = r->s_l.at(i);
        if (i%4==3) { require(!s,"unexpected linear layer"); continue; }
        require(s && s->type==GGML_TYPE_F32 && s->ne[0]==d && ggml_nelements(s)==d &&
                ggml_is_contiguous(s) && s->buffer && !ggml_backend_buffer_is_host(s->buffer),
                "all 30 FP32 SSM layers must reside on CUDA; check available VRAM and -ngl");
    }
    fprintf(stderr,"LPTune-Qwen4-35b-Efficient verified %s 30/30 CUDA FP32 strength=%.8g per-response, one slot, cache reuse disabled\n",sha,strength);
}
void apply(llama_context * ctx,int seq) {
    llama_synchronize(ctx);
    auto *r = recurrent(ctx);
    require(prepared && seq==0 && r->used==1 && r->cells.at(0).tail==0 &&
            r->cells.at(0).has_seq_id(0) && r->cells.at(0).pos>=0,"wrong recurrent owner");
    float * live[30];
    int j=0;
    for (int i=0;i<40;i++) if (i%4!=3) { live[j++]=(float*)r->s_l.at(i)->data; }
    const auto t0=std::chrono::steady_clock::now();
    edit(live, strength);
    const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    fprintf(stderr,"LPTune-Qwen4-35b-Efficient applied slot=%d layers=%d edit_ms=%.4f\n",seq,j,elapsed);
}
}
