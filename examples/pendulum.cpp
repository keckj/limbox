// The flip map of a triple pendulum: left in double, right with
// limbox::Float<3>. Across: the first angle; up: the two others.
//
//   limbox_pendulum [size] [out.png] [seconds]
// SPDX-License-Identifier: MIT
#include "nvrtc_image.hpp"

namespace {
struct Params {
    int width, steps;
};
}  // namespace

int main(int argc, char** argv) {
    const int size = argc > 1 ? std::atoi(argv[1]) : 640;
    const std::string path = argc > 2 ? argv[2] : "pendulum.png";
    const int seconds = argc > 3 ? std::atoi(argv[3]) : 30;
    const char* definitions[2] = {
        "using Scalar = double;\n"
        "__device__ void sincos_of(double a, double& s, double& c) { sincos(a, &s, &c); }\n"
        "__device__ double to_double(double x) { return x; }\n",
        "using Scalar = limbox::Float<3>;\n"
        "__device__ void sincos_of(const Scalar& a, Scalar& s, Scalar& c) { limbox::sincos(a, s, c); }\n"};

    std::vector<std::vector<std::uint32_t>> images;
    std::vector<std::vector<float>> times;
    for (int side = 0; side < 2; ++side) {
        const CUmodule module = rtc::compile_example("pendulum", definitions[side]);
        times.push_back(rtc::run(module, "flip", Params{size, seconds * 128}, size * size, 1, 8192));
        std::vector<std::uint32_t> image(size * size);
        for (int i = 0; i < size * size; ++i) {
            const float t = times[side][i];
            if (t < 0) {
                image[i] = rtc::rgb(10, 10, 18);
                continue;
            }
            const float u = std::log(1 + t) / std::log(1.f + seconds);
            image[i] = rtc::rgb(255 - 190 * u + 60 * std::sin(19 * u), 235 * (1 - u) + 40 * std::sin(31 * u),
                                120 + 120 * std::sin(3.1f * u));
        }
        images.push_back(image);
    }
    int differ = 0;
    for (int i = 0; i < size * size; ++i) differ += times[0][i] != times[1][i];
    std::printf("flip time differs on %.2f %% of the pixels\n", 100.0 * differ / (size * size));
    rtc::save(path, images, size, size);
}
