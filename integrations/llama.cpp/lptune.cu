#include "lptune.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace lptune {
namespace {
constexpr int dim = 128;
int heads = 0, count = 0;
float * weights = nullptr;
int gpu = -1;
struct live_state { float * layers[48]; };

void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string("LPTune CUDA error ") + cudaGetErrorString(code));
    }
}

// Consecutive threads read consecutive keys. Each thread reduces all values for one key.
__global__ void apply_lptune(live_state states, const float * b, const float * g, float scale) {
    const int heads = gridDim.x, layer = heads * dim * dim;
    int l = blockIdx.y, h = blockIdx.x, k = threadIdx.x;
    int off = h * dim * dim + k;
    float * s = states.layers[l] + off;
    const float * bias = b + l * layer + off;
    float gain = g[(l * heads + h) * dim + k];
    float sum = 0.f;
    #pragma unroll 8
    for (int v = 0; v < dim; ++v) {
        float x = s[v * dim];
        sum += x * x;
    }
    float rms = sqrtf(sum * (1.f / dim) + 1.e-12f);
    #pragma unroll 8
    for (int v = 0; v < dim; ++v) {
        float old = s[v * dim];
        s[v * dim] = old + scale * (bias[v * dim] + gain * (old / rms));
    }
}
}

void upload(const std::vector<float> & packed) {
    if (weights) throw std::runtime_error("LPTune is already loaded");
    if (packed.size() == 48 * 48 * dim * (dim + 1)) {
        heads = count = 48;
    } else if (packed.size() == 30 * 32 * dim * (dim + 1)) {
        heads = 32;
        count = 30;
    } else {
        throw std::runtime_error("LPTune tensor count mismatch");
    }
    cuda_check(cudaGetDevice(&gpu));
    if (!weights) {
        cuda_check(cudaMalloc(&weights, packed.size() * sizeof(float)));
    }
    cuda_check(cudaMemcpy(weights, packed.data(), packed.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void edit(float ** states, float strength) {
    if (strength == 0.f) return;
    live_state s;
    int current = -1;
    cuda_check(cudaGetDevice(&current));
    if (!weights || current != gpu) { throw std::runtime_error("LPTune requires one CUDA device"); }
    for (int i = 0; i < count; ++i) {
        cudaPointerAttributes a{};
        cuda_check(cudaPointerGetAttributes(&a, states[i]));
        if (a.type != cudaMemoryTypeDevice || a.device != gpu) {
            throw std::runtime_error("LPTune requires all recurrent matrices on one CUDA device");
        }
        s.layers[i] = states[i];
    }
    apply_lptune<<<dim3(heads, count), dim>>>(s, weights, weights + heads * dim * dim * count, 0.07f * strength);
    cuda_check(cudaGetLastError());
    cuda_check(cudaStreamSynchronize(nullptr));
}
}
