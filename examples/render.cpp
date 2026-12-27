// Headless renderer: draws a view to a PNG file, or searches for a deep view.
// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <limbox/io.hpp>

#include "png.hpp"
#include "presets.hpp"
#include "renderer.hpp"

using namespace fractal;

namespace {

void usage() {
    std::puts(
        "limbox_render [--fractal name] [--re x] [--im y] [--span w] [--iter n]\n"
        "              [--size WxH] [--ss factor] [--limbs 0|2|3|4|6|8|12|16] [--out file.png]\n"
        "              [--explore target_span] [--seed n] [--deep preset] [--zoom frames]\n"
        "fractals: mandelbrot newton nova magnet collatz exponential sine tetration mcmullen flower jump mandelbox\n"
        "--zoom writes frames from the whole plane down to the view; --out is then a printf\n"
        "pattern such as zoom/%04d.png.\n"
        "--limbs 0 forces double precision, 2 FloatFloat (48 bits); the default follows the zoom depth.");
}

std::string decimal(const Coord& x, double span) {
    // Enough digits to place the view well below one pixel.
    const int digits = std::max(17, static_cast<int>(-std::log10(span)) + 10);
    return limbox::to_string(x, digits);
}

// Zooms step by step towards places where the picture has the most structure.
View explore(View view, double target, unsigned seed) {
    constexpr int w = 160, h = 90;
    Renderer renderer;
    renderer.resize(w, h);
    std::vector<Pixel> image(w * h);
    std::mt19937 rng(seed);
    const int base_iter = view.max_iter;
    const double start_span = view.span;
    int stalls = 0;
    while (view.span > target) {
        // Deeper views need more iterations.
        const double depth = std::log10(start_span / view.span);
        view.max_iter = base_iter + static_cast<int>(60 * depth);
        renderer.start(view, -1, false);
        renderer.finish();
        renderer.download(image.data());

        // Where neighbouring pixels differ. A straight edge has few such pairs,
        // a fractal one fills the window with them.
        std::vector<int> rough(w * h, 0);
        const auto differ = [](const Pixel& a, const Pixel& b) {
            return a.cls != b.cls ||
                   std::fabs(std::log1p(std::max(a.value, 0.0f)) -
                             std::log1p(std::max(b.value, 0.0f))) > 0.03;
        };
        for (int y = 0; y + 1 < h; ++y) {
            for (int x = 0; x + 1 < w; ++x) {
                const Pixel& p = image[y * w + x];
                rough[y * w + x] = differ(p, image[y * w + x + 1]) + differ(p, image[(y + 1) * w + x]);
            }
        }
        constexpr int radius = 9;
        std::vector<std::pair<double, int>> candidates;
        for (int y = h / 6; y < h - h / 6; ++y) {
            for (int x = w / 6; x < w - w / 6; ++x) {
                int score = 0, escaped = 0;
                for (int dy = -radius; dy <= radius; ++dy) {
                    for (int dx = -radius; dx <= radius; ++dx) {
                        score += rough[(y + dy) * w + x + dx];
                        escaped += image[(y + dy) * w + x + dx].cls != 0;
                    }
                }
                // Zoom on a detail, never in the middle of an undecided region.
                if (escaped < 60 || rough[y * w + x] == 0) continue;
                candidates.push_back({static_cast<double>(score), y * w + x});
            }
        }
        if (candidates.empty()) {
            // Dead end: step back and take another branch.
            view.span *= 16;
            if (++stalls > 40) break;
            continue;
        }
        const std::size_t keep = std::max<std::size_t>(1, candidates.size() / 20);
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        const int chosen = candidates[rng() % keep].second;
        const double pixel = view.span / w;
        view.re = view.re + Coord((chosen % w + 0.5 - 0.5 * w) * pixel);
        view.im = view.im - Coord((chosen / w + 0.5 - 0.5 * h) * pixel);
        view.span /= 5;
        std::fprintf(stderr, "span %.3e limbs %d iter %d (%.0f ms)\n", view.span, renderer.limbs(),
                     view.max_iter, renderer.elapsed_ms());
    }
    return view;
}

// Renders a view with ss x ss samples per pixel; empty on a CUDA error.
std::vector<std::uint32_t> render(Renderer& renderer, const View& view, int limbs, int width,
                                  int height, int ss) {
    const int w = width * ss, h = height * ss;
    renderer.resize(w, h);
    renderer.start(view, limbs, false);
    renderer.finish();

    std::uint32_t* device = nullptr;
    if (cudaMalloc(&device, sizeof(std::uint32_t) * w * h) != cudaSuccess) return {};
    renderer.colorize(device);
    std::vector<std::uint32_t> large(static_cast<std::size_t>(w) * h);
    if (cudaMemcpy(large.data(), device, sizeof(std::uint32_t) * w * h, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        return {};
    }
    cudaFree(device);

    std::vector<std::uint32_t> small(static_cast<std::size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::uint32_t sum[3] = {0, 0, 0};
            for (int j = 0; j < ss; ++j) {
                for (int i = 0; i < ss; ++i) {
                    const std::uint32_t c = large[(y * ss + j) * w + x * ss + i];
                    for (int k = 0; k < 3; ++k) sum[k] += (c >> (8 * k)) & 0xff;
                }
            }
            std::uint32_t c = 0xff000000u;
            for (int k = 0; k < 3; ++k) c |= (sum[k] / (ss * ss)) << (8 * k);
            small[y * width + x] = c;
        }
    }
    return small;
}

int bits(int limbs) { return limbs == 2 ? 48 : limbs ? 32 * limbs : 53; }

}  // namespace

int main(int argc, char** argv) {
    View view = home_view(Mandelbrot);
    int width = 1280, height = 720, ss = 2, limbs = -1;
    double target = 0;
    unsigned seed = 1;
    int frames = 0;
    std::string out, re, im;
    double span = 0;
    int iter = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        }
        if (i + 1 >= argc) {
            usage();
            return 1;
        }
        const char* v = argv[++i];
        if (a == "--fractal") {
            const int kind = kind_from_name(v);
            if (kind < 0) {
                usage();
                return 1;
            }
            view = home_view(kind);
        } else if (a == "--deep") {
            const int index = std::atoi(v);
            if (index < 0 || index >= preset_count) {
                usage();
                return 1;
            }
            view = preset_view(index);
        } else if (a == "--re") {
            re = v;
        } else if (a == "--im") {
            im = v;
        } else if (a == "--span") {
            span = std::atof(v);
        } else if (a == "--iter") {
            iter = std::atoi(v);
        } else if (a == "--size") {
            if (std::sscanf(v, "%dx%d", &width, &height) != 2) return 1;
        } else if (a == "--ss") {
            ss = std::max(1, std::atoi(v));
        } else if (a == "--limbs") {
            limbs = std::atoi(v);
            if (!supported_limbs(limbs)) {
                usage();
                return 1;
            }
        } else if (a == "--out") {
            out = v;
        } else if (a == "--zoom") {
            frames = std::atoi(v);
        } else if (a == "--explore") {
            target = std::atof(v);
        } else if (a == "--seed") {
            seed = static_cast<unsigned>(std::atoi(v));
        } else {
            usage();
            return 1;
        }
    }
    if (!re.empty()) view.re = limbox::from_string<16>(re.c_str());
    if (!im.empty()) view.im = limbox::from_string<16>(im.c_str());
    if (span > 0) view.span = span;
    if (iter > 0) view.max_iter = iter;

    if (target > 0) {
        view = explore(view, target, seed);
        std::printf("--fractal %s --re %s --im %s --span %.6g --iter %d\n",
                    kind_info(view.kind).name, decimal(view.re, view.span).c_str(),
                    decimal(view.im, view.span).c_str(), view.span, view.max_iter);
        if (out.empty()) return 0;
    }
    if (out.empty()) out = std::string(kind_info(view.kind).name) + ".png";

    Renderer renderer;
    if (frames > 1) {
        // Geometric zoom from the whole plane to the view, whose centre stays fixed.
        const View home = home_view(view.kind);
        for (int k = 0; k < frames; ++k) {
            const double t = static_cast<double>(k) / (frames - 1);
            View step = view;
            step.span = home.span * std::pow(view.span / home.span, t);
            step.max_iter = static_cast<int>(home.max_iter + t * (view.max_iter - home.max_iter));
            char name[1024];
            std::snprintf(name, sizeof(name), out.c_str(), k);
            const auto image = render(renderer, step, limbs, width, height, ss);
            if (image.empty() || !write_png(name, image, width, height)) {
                std::fprintf(stderr, "cannot write %s\n", name);
                return 1;
            }
            std::fprintf(stderr, "%s: span %.2e, %d bits\n", name, step.span, bits(renderer.limbs()));
        }
        return 0;
    }
    const auto image = render(renderer, view, limbs, width, height, ss);
    if (image.empty()) return 2;
    if (!write_png(out, image, width, height)) {
        std::fprintf(stderr, "cannot write %s\n", out.c_str());
        return 1;
    }
    std::printf("%s: %s, %d bits, %.0f ms\n", out.c_str(), kind_info(view.kind).name,
                bits(renderer.limbs()), renderer.elapsed_ms());
    return 0;
}
