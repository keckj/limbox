// What the run time compiled examples share: source, launches and pictures.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>

#include "nvrtc_program.hpp"
#include "png.hpp"

namespace rtc {

// Compiles <name>.cuh from the examples, after the given definitions.
inline CUmodule compile_example(const std::string& name, const std::string& definitions) {
    const std::string path = std::string(EXAMPLES_INCLUDE) + "/" + name + ".cuh";
    std::ifstream file(path);
    if (!file) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream source;
    source << "#include <limbox/eigen.hpp>\n#include <limbox/limbox.hpp>\n" << definitions << file.rdbuf();
    return compile(source.str(), {LIMBOX_INCLUDE, EIGEN_INCLUDE, CUDA_INCLUDE});
}

// Runs kernel(params, first, out) over count items, in launches short enough for
// a GPU that drives a display; returns channels floats per item.
template <class Params>
std::vector<float> run(CUmodule module, const char* name, Params params, int count, int channels,
                       int batch = 16384) {
    CUfunction kernel;
    check(cuModuleGetFunction(&kernel, module, name), name);
    CUdeviceptr out;
    check(cuMemAlloc(&out, static_cast<size_t>(count) * channels * sizeof(float)), "output");
    for (int first = 0; first < count; first += batch) {
        int end = std::min(count, first + batch);
        void* args[] = {&params, &first, &end, &out};
        check(cuLaunchKernel(kernel, (end - first + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr), name);
        check(cuCtxSynchronize(), name);
    }
    std::vector<float> result(static_cast<size_t>(count) * channels);
    check(cuMemcpyDtoH(result.data(), out, result.size() * sizeof(float)), "copy");
    cuMemFree(out);
    return result;
}

inline std::uint32_t rgb(float r, float g, float b) {
    const auto byte = [](float v) { return static_cast<std::uint32_t>(std::min(255.f, std::max(0.f, v))); };
    return 0xff000000u | byte(r) | (byte(g) << 8) | (byte(b) << 16);
}

// Pictures of the same size, side by side.
inline std::vector<std::uint32_t> side_by_side(const std::vector<std::vector<std::uint32_t>>& images, int width,
                                               int height, int& total) {
    const int gap = 8, n = static_cast<int>(images.size());
    total = n * width + (n - 1) * gap;
    std::vector<std::uint32_t> pixels(static_cast<size_t>(total) * height, 0xffffffffu);
    for (int i = 0; i < n; ++i)
        for (int y = 0; y < height; ++y)
            std::copy_n(&images[i][static_cast<size_t>(y) * width], width,
                        &pixels[static_cast<size_t>(y) * total + i * (width + gap)]);
    return pixels;
}

inline void save(const std::string& path, const std::vector<std::vector<std::uint32_t>>& images, int width, int height) {
    int total = 0;
    const auto pixels = side_by_side(images, width, height, total);
    if (!fractal::write_png(path, pixels, total, height)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }
    std::printf("wrote %s\n", path.c_str());
}

}  // namespace rtc
