// Newton fractals of your own equations, compiled at run time: left in double,
// right with limbox::Float<4>. --deep zooms by itself on the border between the
// basins.
//
//   limbox_newton_system "f = x*x + y*y - 4; g = x*y - 1;" [--deep D] [size] [out.png]
//
// Presets: cubic, circles, waves. In the equations: x, y, + - * /, sin, cos,
// exp, log, sqrt.
// SPDX-License-Identifier: MIT
#include <limbox/limbox.hpp>

#include <cstring>

#include "nvrtc_image.hpp"

namespace {

using Real = limbox::Float<4>;

template <class Scalar>
struct Params {
    Scalar x0, y0, step;
    int width;
};

struct Roots {
    std::vector<std::pair<float, float>> found;
    int index(float x, float y) {
        for (size_t i = 0; i < found.size(); ++i)
            if (std::fabs(found[i].first - x) + std::fabs(found[i].second - y) < 1e-3f) return static_cast<int>(i);
        if (found.size() >= 4096) return 0;
        found.emplace_back(x, y);
        return static_cast<int>(found.size()) - 1;
    }
};

template <class Scalar>
std::vector<float> render(CUmodule module, const Real& cx, const Real& cy, const Real& span, int size) {
    const Real half = limbox::mul_2exp(span, -1);
    const Params<Scalar> params{Scalar(), Scalar(), Scalar(), size};
    Params<Scalar> p = params;
    if constexpr (sizeof(Scalar) == sizeof(double)) {
        p.x0 = limbox::to_double(cx - half);
        p.y0 = limbox::to_double(cy + half);
        p.step = limbox::to_double(span) / size;
    } else {
        p.x0 = cx - half;
        p.y0 = cy + half;
        p.step = span / Real(size);
    }
    return rtc::run(module, "newton", p, size * size, 3);
}

std::vector<std::uint32_t> colour(const std::vector<float>& data, Roots& roots) {
    static const float hues[6][3] = {{235, 90, 80}, {70, 160, 240}, {250, 190, 60},
                                     {80, 200, 140}, {170, 110, 230}, {240, 130, 190}};
    std::vector<std::uint32_t> image(data.size() / 3);
    for (size_t i = 0; i < image.size(); ++i) {
        const float n = data[3 * i + 2];
        if (n < 0) {
            image[i] = rtc::rgb(12, 12, 16);
            continue;
        }
        const float* hue = hues[roots.index(data[3 * i], data[3 * i + 1]) % 6];
        // Smooth enough, and still readable where the counts are high.
        const float shade = 0.25f + 0.75f * std::exp(-n / 24.f) + 0.08f * (static_cast<int>(n) % 2);
        image[i] = rtc::rgb(hue[0] * shade, hue[1] * shade, hue[2] * shade);
    }
    return image;
}

// The pixel closest to the centre whose neighbour reaches another root.
bool border(const std::vector<float>& data, int size, int& px, int& py) {
    Roots roots;
    std::vector<int> basin(size * size);
    for (int i = 0; i < size * size; ++i)
        basin[i] = data[3 * i + 2] < 0 ? -1 : roots.index(data[3 * i], data[3 * i + 1]);
    long best = -1;
    for (int y = 1; y < size - 1; ++y)
        for (int x = 1; x < size - 1; ++x) {
            const int b = basin[y * size + x];
            if (b == basin[y * size + x + 1] && b == basin[(y + 1) * size + x]) continue;
            const long dx = x - size / 2, dy = y - size / 2, d = dx * dx + dy * dy;
            if (best < 0 || d < best) best = d, px = x, py = y;
        }
    return best >= 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string equations = "cubic", path = "newton_system.png";
    int size = 800, decades = 0, positional = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--deep") == 0 && i + 1 < argc)
            decades = std::atoi(argv[++i]);
        else if (positional == 0)
            equations = argv[i], ++positional;
        else if (positional == 1)
            size = std::atoi(argv[i]), ++positional;
        else
            path = argv[i];
    }
    if (equations == "cubic") equations = "f = x*x*x - 3*x*y*y - 1; g = 3*x*x*y - y*y*y;";
    if (equations == "circles") equations = "f = x*x + y*y - 4; g = x*y - 1;";
    if (equations == "waves") equations = "f = sin(x) - y; g = sin(y) - x*x + 1;";

    CUmodule modules[2];
    const char* scalars[2] = {"double", "limbox::Float<4>"};
    for (int side = 0; side < 2; ++side)
        modules[side] = rtc::compile_example(
            "newton_system", std::string("using Scalar = ") + scalars[side] +
                                 ";\ninline __host__ __device__ double to_double(double x) { return x; }\n"
                                 "#define EQUATIONS " + equations + "\n");

    Real cx(0.0), cy(0.0), span(6);
    const Real target = span / limbox::pow(Real(10), Real(decades));
    while (decades > 0 && span > target) {
        const int probe = 128;
        const auto data = render<Real>(modules[1], cx, cy, span, probe);
        int px = 0, py = 0;
        if (!border(data, probe, px, py)) break;
        const Real step = span / Real(probe);
        cx = cx + step * Real(px + 0.5 - probe / 2);
        cy = cy - step * Real(py + 0.5 - probe / 2);
        span = span / Real(6);
        if (span < target) span = target;
    }

    Roots roots;
    std::vector<std::vector<std::uint32_t>> images;
    images.push_back(colour(render<double>(modules[0], cx, cy, span, size), roots));
    images.push_back(colour(render<Real>(modules[1], cx, cy, span, size), roots));
    std::printf("width %.3g around (%.17g, %.17g), %zu roots\n", limbox::to_double(span), limbox::to_double(cx),
                limbox::to_double(cy), roots.found.size());
    rtc::save(path, images, size, size);
}
