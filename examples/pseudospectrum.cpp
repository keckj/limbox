// Pseudospectra of non normal matrices, Eigen and limbox compiled at run time.
// Left, in double; right, with limbox::Float<4>: below 1e-16 doubles only see
// their own rounding errors.
//
//   limbox_pseudospectrum [disc|limacon|trefoil] [size] [out.png]
//   limbox_pseudospectrum "c[1] = 1; c[4] = 0.8;" [size] [out.png]
//
// The second form gives the symbol of the matrix, compiled as it is.
// SPDX-License-Identifier: MIT
#include <limbox/float.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "nvrtc_program.hpp"
#include "png.hpp"

namespace {

constexpr int order = 32;
constexpr int batch = 16384;

struct View {
    double x0, y0, step;
    int width, height;
};

std::string read_file(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

std::vector<float> render(const std::string& scalar, const std::string& terms, const View& view) {
    std::ostringstream source;
    source << "#include <limbox/eigen.hpp>\n#include <limbox/limbox.hpp>\n#include <Eigen/LU>\n"
           << "using Scalar = " << scalar << ";\n"
           << "constexpr int N = " << order << ";\n"
           << "constexpr int ITERATIONS = 6;\n"
           << "inline double to_double(double x) { return x; }\n"
           << "inline void symbol_terms(double* c) { " << terms << " }\n"
           << read_file(std::string(EXAMPLES_INCLUDE) + "/pseudospectrum.cuh");
    const CUmodule module = rtc::compile(source.str(), {LIMBOX_INCLUDE, EIGEN_INCLUDE, CUDA_INCLUDE});

    CUfunction build, solve;
    rtc::check(cuModuleGetFunction(&build, module, "build_matrix"), "build_matrix");
    rtc::check(cuModuleGetFunction(&solve, module, "sigma_min"), "sigma_min");

    const size_t scalar_bytes = scalar == "double" ? sizeof(double) : sizeof(limbox::Float<4>);
    const int pixels = view.width * view.height;
    CUdeviceptr matrix, work, out;
    rtc::check(cuMemAlloc(&matrix, order * order * scalar_bytes), "matrix");
    rtc::check(cuMemAlloc(&work, static_cast<size_t>(batch) * 4 * order * order * scalar_bytes), "workspace");
    rtc::check(cuMemAlloc(&out, pixels * sizeof(float)), "image");

    void* build_args[] = {&matrix};
    rtc::check(cuLaunchKernel(build, 1, 1, 1, 1, 1, 1, 0, nullptr, build_args, nullptr), "build_matrix");
    View v = view;
    for (int first = 0; first < pixels; first += batch) {
        void* args[] = {&matrix, &v, &first, &work, &out};
        rtc::check(cuLaunchKernel(solve, batch / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr), "sigma_min");
        rtc::check(cuCtxSynchronize(), "sigma_min");
    }
    std::vector<float> image(pixels);
    rtc::check(cuMemcpyDtoH(image.data(), out, pixels * sizeof(float)), "copy");
    cuMemFree(matrix);
    cuMemFree(work);
    cuMemFree(out);
    cuModuleUnload(module);
    return image;
}

// One hue turn every 12 decades, with a line at every decade pair.
std::uint32_t colour(float level) {
    if (!std::isfinite(level)) level = -40.f;
    const float t = std::min(1.f, std::max(0.f, -level / 36.f));
    const float band = -level / 2.f - std::floor(-level / 2.f);
    const float shade = level < -1.f && band < 0.12f ? 0.35f : 1.f;
    const float stops[6][3] = {{245, 245, 235}, {250, 190, 80}, {215, 70, 95},
                               {110, 40, 140},  {35, 80, 170},  {5, 10, 30}};
    const float s = t * 5.f;
    const int i = std::min(4, static_cast<int>(s));
    std::uint32_t rgba = 0xff000000u;
    for (int c = 0; c < 3; ++c)
        rgba |= static_cast<std::uint32_t>(shade * (stops[i][c] + (stops[i + 1][c] - stops[i][c]) * (s - i))) << (8 * c);
    return rgba;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string preset = argc > 1 ? argv[1] : "limacon";
    const int size = argc > 2 ? std::atoi(argv[2]) : 640;
    const std::string path = argc > 3 ? argv[3] : "pseudospectrum.png";

    std::string terms = preset;
    View view{-1.6, 1.6, 3.2 / size, size, size};
    if (preset == "disc") {
        terms = "c[1] = 1;";
        view = {-1.2, 1.2, 2.4 / size, size, size};
    } else if (preset == "limacon") {
        terms = "c[1] = 1; c[2] = 1;";
        view = {-1.4, 1.9, 3.8 / size, size, size};
    } else if (preset == "trefoil") {
        terms = "c[1] = 1; c[4] = 0.8;";
        view = {-2.0, 2.0, 4.0 / size, size, size};
    }

    std::vector<std::vector<float>> images;
    for (const char* scalar : {"double", "limbox::Float<4>"}) {
        const auto start = std::chrono::steady_clock::now();
        images.push_back(render(scalar, terms, view));
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::printf("%-18s %.1f s, smallest level 1e%.1f\n", scalar, elapsed.count(),
                    *std::min_element(images.back().begin(), images.back().end()));
    }

    const int gap = 8;
    std::vector<std::uint32_t> pixels(static_cast<size_t>(2 * size + gap) * size, 0xffffffffu);
    for (int side = 0; side < 2; ++side)
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                pixels[static_cast<size_t>(y) * (2 * size + gap) + x + side * (size + gap)] =
                    colour(images[side][y * size + x]);
    if (!fractal::write_png(path, pixels, 2 * size + gap, size)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 1;
    }
    std::printf("wrote %s\n", path.c_str());
}
