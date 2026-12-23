// Offline GPU exercise of the exact serving kernel. Input is the verified export.
#include "lptune.h"
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <stdexcept>
constexpr int size_layer=32*128*128, n=size_layer*30;
int main(int argc, char **argv) {
    if (argc!=4 && argc!=5) return 2;
    std::vector<float> w(n+n/128), s(n), times;
    std::ifstream in(argv[1],std::ios::binary);
    std::ifstream state(argv[2],std::ios::binary);
    if (!in.read((char*)w.data(),w.size()*4) || !state.read((char*)s.data(),n*4)) return 3;
    lptune::upload(w);
    float *base = nullptr;
    if (cudaMalloc(&base,n*4)!=cudaSuccess) return 4;
    float *ptrs[30];
    for (int i=0;i<30;i++) ptrs[i]=base+i*size_layer;
    for (int i=0;i<45;i++) {
        if (cudaMemcpy(base,s.data(),n*4,cudaMemcpyHostToDevice)!=cudaSuccess) return 5;
        auto t0=std::chrono::steady_clock::now();
        lptune::edit(ptrs, argc==5 ? std::stof(argv[4]) : 1.0f);
        if (i>=5) times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count());
    }
    if (cudaMemcpy(s.data(),base,n*4,cudaMemcpyDeviceToHost)!=cudaSuccess) return 6;
    cudaFree(base);
    std::sort(times.begin(),times.end());
    std::cout << "{\"median_ms\":" << (times[19]+times[20])/2 << ",\"p95_ms\":" << times[37] << "}\n";
    std::ofstream out(argv[3],std::ios::binary);
    return out.write((char*)s.data(),n*4) ? 0 : 7;
}
