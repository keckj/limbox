// limbox and Eigen compiled at run time with NVRTC, against the host.
// SPDX-License-Identifier: MIT
#include <cstring>

#include "nvrtc_kernel.cuh"
#include "nvrtc_program.hpp"

int main() {
    const CUmodule module = rtc::compile(
        "#include <limbox/eigen.hpp>\n#include \"nvrtc_kernel.cuh\"\n"
        "extern \"C\" __global__ void run(int n, double* out) {\n"
        "    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (i < n) compute(i, out + results * i);\n"
        "}\n",
        {LIMBOX_INCLUDE, EIGEN_INCLUDE, CUDA_INCLUDE, TEST_INCLUDE});
    CUfunction kernel;
    rtc::check(cuModuleGetFunction(&kernel, module, "run"), "cuModuleGetFunction");

    int n = 64;
    std::vector<double> gpu(results * n), host(results * n);
    CUdeviceptr buffer;
    rtc::check(cuMemAlloc(&buffer, gpu.size() * sizeof(double)), "cuMemAlloc");
    void* args[] = {&n, &buffer};
    rtc::check(cuLaunchKernel(kernel, 1, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr), "cuLaunchKernel");
    rtc::check(cuCtxSynchronize(), "cuCtxSynchronize");
    rtc::check(cuMemcpyDtoH(gpu.data(), buffer, gpu.size() * sizeof(double)), "cuMemcpyDtoH");

    for (int i = 0; i < n; ++i) compute(i, &host[results * i]);
    int differences = 0;
    for (size_t k = 0; k < gpu.size(); ++k)
        differences += std::memcmp(&gpu[k], &host[k], sizeof(double)) != 0;
    std::printf("%zu values, %d differ; residual of the Hilbert system %.3g\n", gpu.size(), differences, host[10]);
    return differences != 0;
}
