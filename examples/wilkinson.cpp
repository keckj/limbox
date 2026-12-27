// The Wilkinson polynomial under perturbations: left in double, right with
// limbox::Float<4>. Each frame superposes the roots of many polynomials.
//
//   limbox_wilkinson [out.mp4 | out.png] [frames] [samples]
//
// A video needs ffmpeg; a picture shows the perturbation of 1e-22.
// SPDX-License-Identifier: MIT
#include <cstring>

#include "nvrtc_image.hpp"

namespace {

constexpr int degree = 30, width = 800, height = 800;

struct Params {
    double epsilon;
    unsigned seed;
};

std::vector<std::uint32_t> splat(const std::vector<float>& roots) {
    std::vector<float> density(width * height, 0.f);
    const float x0 = -4.f, x1 = 48.f, step = (x1 - x0) / width;
    for (size_t i = 0; i + 1 < roots.size(); i += 2) {
        const float x = (roots[i] - x0) / step, y = height / 2 - roots[i + 1] / step;
        if (!(x >= 1 && x < width - 1 && y >= 1 && y < height - 1)) continue;
        // A small round dot, so that an isolated root can still be seen.
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                density[(static_cast<int>(y) + dy) * width + static_cast<int>(x) + dx] += dx && dy ? 0.25f : 1.f;
    }
    const float samples = roots.size() / (2.f * degree);
    std::vector<std::uint32_t> image(width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const float d = density[y * width + x];
            const float t = std::min(1.f, std::log1p(d) / std::log1p(samples / 16));
            image[y * width + x] = rtc::rgb(8 + 500 * t, 10 + 300 * t * t, 24 + 200 * std::sqrt(t));
        }
    // The unperturbed roots, 1 to 30.
    for (int k = 1; k <= degree; ++k) {
        const int x = static_cast<int>((k - x0) / step);
        for (int y = height / 2 - 6; y <= height / 2 + 6; ++y)
            if (std::abs(y - height / 2) > 2) image[y * width + x] = rtc::rgb(120, 220, 160);
    }
    return image;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "wilkinson.png";
    const bool video = path.size() > 4 && path.compare(path.size() - 4, 4, ".mp4") == 0;
    const int frames = video ? (argc > 2 ? std::atoi(argv[2]) : 240) : 1;
    const int samples = argc > 3 ? std::atoi(argv[3]) : 4096;

    const char* scalars[2] = {"double", "limbox::Float<4>"};
    CUmodule modules[2];
    for (int side = 0; side < 2; ++side)
        modules[side] = rtc::compile_example(
            "wilkinson", std::string("using Scalar = ") + scalars[side] +
                             ";\ninline __host__ __device__ double to_double(double x) { return x; }\n");

    FILE* ffmpeg = nullptr;
    for (int frame = 0; frame < frames; ++frame) {
        // From 1e-32 to 1e-12, on a logarithmic clock.
        const double exponent = video ? -32.0 + 20.0 * frame / std::max(1, frames - 1) : -22.0;
        std::vector<std::vector<std::uint32_t>> images;
        for (int side = 0; side < 2; ++side) {
            const Params params{std::pow(10.0, exponent), 1234u};
            images.push_back(splat(rtc::run(modules[side], "roots", params, samples, 2 * degree, 4096)));
        }
        if (!video) {
            rtc::save(path, images, width, height);
            return 0;
        }
        int total = 0;
        const auto pixels = rtc::side_by_side(images, width, height, total);
        if (!ffmpeg) {
            const std::string command = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s " +
                                        std::to_string(total) + "x" + std::to_string(height) +
                                        " -r 24 -i - -c:v libx264 -pix_fmt yuv420p -crf 20 '" + path + "'";
            ffmpeg = popen(command.c_str(), "w");
            if (!ffmpeg) return 1;
        }
        std::fwrite(pixels.data(), 4, pixels.size(), ffmpeg);
        if (frame % 24 == 0) std::printf("frame %d/%d, perturbation 1e%.1f\n", frame, frames, exponent);
    }
    return pclose(ffmpeg) != 0;
}
