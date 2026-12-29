// The smallest of three Lyapunov exponents, over the parameters (a, b). The
// plain product of the Jacobians loses it in double (left) and keeps it with
// limbox::Float<4> (middle). Right: the reference, a QR at every step (double).
// Last two: the error of each plain product against its reference, on a log
// scale from 1e-14 (black) to 1 (bright).
//
//   limbox_lyapunov [size] [out.png] [steps]
// SPDX-License-Identifier: MIT
#include "nvrtc_image.hpp"

namespace {
struct Params {
    double a0, b0, step;
    int width, steps;
};
}  // namespace

int main(int argc, char** argv) {
    const int size = argc > 1 ? std::atoi(argv[1]) : 640;
    const std::string path = argc > 2 ? argv[2] : "lyapunov.png";
    const int steps = argc > 3 ? std::atoi(argv[3]) : 60;
    const std::string native = "using Scalar = double;\n__device__ double to_double(double x) { return x; }\n";
    const std::string wide = "using Scalar = limbox::Float<4>;\n";
    // The two pictures, then the reference of each one: same arithmetic, same
    // orbit, with a QR at every step.
    const std::string definitions[4] = {native + "#define RENORMALIZE false\n", wide + "#define RENORMALIZE false\n",
                                        native + "#define RENORMALIZE true\n", wide + "#define RENORMALIZE true\n"};

    const Params params{2.8, 4.0, 1.2 / size, size, steps};
    std::vector<std::vector<float>> data;
    std::vector<std::vector<std::uint32_t>> images;
    for (int side = 0; side < 4; ++side) {
        const CUmodule module = rtc::compile_example("lyapunov", definitions[side]);
        data.push_back(rtc::run(module, "exponents", params, size * size, 3));
        std::vector<std::uint32_t> image(size * size);
        for (int i = 0; i < size * size; ++i) {
            const float top = data[side][3 * i], bottom = data[side][3 * i + 2];
            // Level lines every 0.25 of the smallest exponent.
            const float band = bottom * 4 - std::floor(bottom * 4);
            const float u = std::min(1.f, std::max(0.f, -bottom / 4.f)) * (0.75f + 0.25f * band);
            image[i] = top < 0 ? rtc::rgb(60 + 195 * u, 40 + 170 * u * u, 10 + 40 * u * u * u)
                               : rtc::rgb(10 + 60 * u * u, 20 + 150 * u * u, 60 + 195 * u);
        }
        if (side < 3) images.push_back(image);
    }
    const char* names[2] = {"double", "limbox::Float<4>"};
    for (int side = 0; side < 2; ++side) {
        int wrong = 0;
        std::vector<std::uint32_t> error(size * size);
        for (int i = 0; i < size * size; ++i) {
            const float e = std::fabs(data[side][3 * i + 2] - data[side + 2][3 * i + 2]);
            wrong += !(e < 0.05f);
            const float t = std::min(1.f, std::max(0.f, (std::log10(std::max(e, 1e-14f)) + 14.f) / 14.f));
            error[i] = rtc::rgb(40 + 215 * t, 20 + 180 * t * t, 20 + 60 * t);
        }
        images.push_back(error);
        std::printf("%-18s smallest exponent off by more than 0.05 on %.1f %% of the pixels\n", names[side],
                    100.0 * wrong / (size * size));
    }
    rtc::save(path, images, size, size);
}
