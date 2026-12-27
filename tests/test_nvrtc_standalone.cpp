// limbox alone, compiled at run time with NVRTC, against the host.
// SPDX-License-Identifier: MIT
#include <cstring>

#include <limbox/limbox.hpp>

#include "nvrtc_program.hpp"
#include "nvrtc_standalone_kernel.cuh"

int main() {
    const CUmodule module = rtc::compile(
        "#include <limbox/limbox.hpp>\n#include \"nvrtc_standalone_kernel.cuh\"\n"
        "extern \"C\" __global__ void run(int n, double* out) {\n"
        "    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (i < n) standalone_compute(i, out + standalone_results * i);\n"
        "}\n",
        {LIMBOX_INCLUDE, CUDA_INCLUDE, TEST_INCLUDE});
    CUfunction kernel;
    rtc::check(cuModuleGetFunction(&kernel, module, "run"), "cuModuleGetFunction");

    int n = 64;
    std::vector<double> gpu(standalone_results * n), host(standalone_results * n);
    CUdeviceptr buffer;
    rtc::check(cuMemAlloc(&buffer, gpu.size() * sizeof(double)), "cuMemAlloc");
    void* args[] = {&n, &buffer};
    rtc::check(cuLaunchKernel(kernel, 1, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr), "cuLaunchKernel");
    rtc::check(cuCtxSynchronize(), "cuCtxSynchronize");
    rtc::check(cuMemcpyDtoH(gpu.data(), buffer, gpu.size() * sizeof(double)), "cuMemcpyDtoH");

    for (int i = 0; i < n; ++i) standalone_compute(i, &host[standalone_results * i]);
    int differences = 0;
    for (size_t k = 0; k < gpu.size(); ++k)
        differences += std::memcmp(&gpu[k], &host[k], sizeof(double)) != 0;
    std::printf("%zu values, %d differ\n", gpu.size(), differences);
    return differences != 0;
}
