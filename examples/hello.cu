// The smallest limbox program: a square root computed on the GPU.
// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>

#include <cstdio>

#include <limbox/io.hpp>
#include <limbox/limbox.hpp>

using Real = limbox::Float<6>;  // 192 bits

__global__ void square_root(Real* out) { *out = limbox::sqrt(Real(2.0)); }

int main() {
    Real* device = nullptr;
    Real result;
    if (cudaMalloc(&device, sizeof(Real)) != cudaSuccess) return 1;
    square_root<<<1, 1>>>(device);
    if (cudaMemcpy(&result, device, sizeof(Real), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    cudaFree(device);
    std::printf("%s\n", limbox::to_string(result, 50).c_str());
}
