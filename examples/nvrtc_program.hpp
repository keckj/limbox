// Compiles CUDA source at run time with NVRTC and loads it with the driver API.
// SPDX-License-Identifier: MIT
#pragma once

#include <cuda.h>
#include <nvrtc.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace rtc {

inline void check(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* text = "unknown error";
    cuGetErrorString(r, &text);
    std::fprintf(stderr, "%s: %s\n", what, text);
    std::exit(1);
}

// Creates a context on the first device, once.
inline void init() {
    static CUcontext context = nullptr;
    if (context) return;
    check(cuInit(0), "cuInit");
    CUdevice device;
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
    check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
}

// -I for the include directories, plus the options Eigen needs.
inline CUmodule compile(const std::string& source, const std::vector<std::string>& includes) {
    init();
    CUdevice device;
    int major = 0, minor = 0;
    check(cuCtxGetDevice(&device), "cuCtxGetDevice");
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "capability");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "capability");

    std::vector<std::string> options = {"-std=c++17", "-default-device",
                                        "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor)};
    for (const std::string& dir : includes) options.push_back("-I" + dir);
    std::vector<const char*> argv;
    for (const std::string& option : options) argv.push_back(option.c_str());

    nvrtcProgram program;
    if (nvrtcCreateProgram(&program, source.c_str(), "program.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
        std::fprintf(stderr, "nvrtcCreateProgram failed\n");
        std::exit(1);
    }
    const nvrtcResult result = nvrtcCompileProgram(program, static_cast<int>(argv.size()), argv.data());
    if (result != NVRTC_SUCCESS) {
        size_t size = 0;
        nvrtcGetProgramLogSize(program, &size);
        std::string log(size, '\0');
        nvrtcGetProgramLog(program, &log[0]);
        std::fprintf(stderr, "%s\n", log.c_str());
        std::exit(1);
    }
    size_t size = 0;
    nvrtcGetPTXSize(program, &size);
    std::string ptx(size, '\0');
    nvrtcGetPTX(program, &ptx[0]);
    nvrtcDestroyProgram(&program);

    CUmodule module;
    check(cuModuleLoadData(&module, ptx.c_str()), "cuModuleLoadData");
    return module;
}

}  // namespace rtc
