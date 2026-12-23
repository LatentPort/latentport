// Compile against the original llama.cpp LPTune CUDA implementation as the oracle.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <vector>
#include <stdexcept>
#include "lptune.h"
#include "basalt/models/qwen4exp/kernels/lptune.hpp"

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

int main(int argc,char** argv) {
    if (argc != 2) return 2;
    constexpr size_t layer = 32*128*128, N = 30*layer, stride = layer+8192*3;
    constexpr size_t A=N+N/128;
    std::ifstream f(argv[1],std::ios::binary);
    std::vector<float> src(A), packed(A), native(N), live(30*stride, -999.f), ref(N), got(live.size());
    f.seekg(288);
    if (!f.read((char*)src.data(),A*sizeof(float))) return 3;
    for (size_t l=0;l<30;l++) for (size_t t=0;t<32;t++) for (size_t k=0;k<128;k++) {
        size_t row=(l*32+(t%16)*2+t/16)*128+k;
        packed[N+(l*32+t)*128+k]=src[N+row];
        for (size_t v=0;v<128;v++) {
            size_t j=((l*32+t)*128+v)*128+k;
            packed[j]=src[row*128+v];
            const float x=k==0 ? 0.f : float(int((j*431+v*37+l*11)%4001)-2000)*0.00017f;
            live[l*stride+(k*32+t)*128+v]=native[j]=x;
        }
    }
    lptune::upload(packed);
    float *dref, *dstate, *dw;
    check(cudaMalloc(&dref,N*4));check(cudaMalloc(&dstate,live.size()*4));check(cudaMalloc(&dw,A*4));
    check(cudaMemcpy(dw,src.data(),A*4,cudaMemcpyHostToDevice));
    float* views[30]; for(int l=0;l<30;++l)views[l]=dref+l*layer;
    for (float strength : {0.f,0.5f,1.f,1.5f}) {
        check(cudaMemcpy(dref,native.data(),N*4,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dstate,live.data(),live.size()*4,cudaMemcpyHostToDevice));
        lptune::edit(views,strength);
        check(basalt::models::qwen4exp::lptune_apply(dstate,stride,dw,strength,nullptr));
        check(cudaMemcpy(ref.data(),dref,N*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(),dstate,got.size()*4,cudaMemcpyDeviceToHost));
        double maxerr=0, rms=0, delta=0;
        for(size_t l=0;l<30;l++){
            bool changed=false;
            for(size_t h=0;h<32;h++)for(size_t k=0;k<128;k++)for(size_t v=0;v<128;v++){
                size_t a=l*stride+(k*32+h)*128+v, b=((l*32+h)*128+v)*128+k;
                double err=std::abs(double(got[a])-ref[b]);
                if(!std::isfinite(err) || err>1e-6) return 4;
                maxerr=std::max(maxerr,err);rms+=err*err;
                if(got[a]!=live[a])changed=true;
                delta+=std::abs(double(got[a])-live[a]);
            }
            if(changed!=(strength!=0.f))return 5;
            for(size_t q=layer;q<stride;++q) if(got[l*stride+q]!=-999.f) return 6;
        }
        std::printf("strength=%.2f values=%zu max_abs_error=%.10g rms_error=%.10g mean_abs_edit=%.10g conv=unchanged\n",
                    strength,N,maxerr,sqrt(rms/N),delta/N);
    }
    check(cudaFree(dw));check(cudaFree(dstate));check(cudaFree(dref));
    return 0;
}
