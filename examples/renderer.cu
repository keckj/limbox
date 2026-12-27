// SPDX-License-Identifier: MIT
#include "renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace fractal {

#define FRACTAL_CHECK(call)                                                       \
    do {                                                                          \
        const cudaError_t err_ = (call);                                          \
        if (err_ != cudaSuccess) {                                                \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err_));                               \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

namespace {

constexpr int tile_size = 256;
constexpr double target_launch_ms = 12.0;
constexpr int passes[] = {8, 2, 1};
constexpr std::size_t max_state_bytes = sizeof(limbox::Complex<Coord>) + 2 * sizeof(std::int32_t);

const KindInfo infos[KindCount] = {
    {"mandelbrot", -0.6, 0.0, 3.6, 1000},
    {"newton", 0.0, 0.0, 4.0, 200},
    {"nova", -0.3, 0.0, 2.0, 300},
    {"magnet", 1.3, 0.0, 6.0, 500},
    {"collatz", 0.0, 0.0, 8.0, 300},
    {"exponential", 0.0, 0.0, 10.0, 300},
    {"sine", 0.0, 0.0, 10.0, 200},
    {"tetration", 0.0, 0.0, 9.0, 300},
    {"mcmullen", 0.0, 0.0, 3.0, 300},
    {"flower", 0.0, 0.0, 5.0, 200},
    {"jump", 0.0, 0.0, 5.0, 500},
    {"mandelbox", 0.0, 0.0, 12.0, 300},
};

__device__ float fract(float x) { return x - floorf(x); }

// Smooth cyclic palettes of the form a + b cos(2 pi (t + d)).
__device__ std::uint32_t palette(float t, float dr, float dg, float db, float light) {
    const float u = 6.2831853f * fract(t);
    const float r = light * (0.5f + 0.5f * cosf(u + dr));
    const float g = light * (0.5f + 0.5f * cosf(u + dg));
    const float b = light * (0.5f + 0.5f * cosf(u + db));
    const auto byte = [](float v) {
        return static_cast<std::uint32_t>(255.0f * fminf(fmaxf(v, 0.0f), 1.0f) + 0.5f);
    };
    return byte(r) | (byte(g) << 8) | (byte(b) << 16) | 0xff000000u;
}

__global__ void colorize_kernel(const Pixel* image, std::uint32_t* rgba, int width, int height,
                                int kind) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const Pixel p = image[y * width + x];
    std::uint32_t color = 0xff000000u;
    if (p.cls != 0) {
        const float t = 0.28f * sqrtf(fmaxf(p.value, 0.0f));
        const bool basins = kind == Newton || kind == Nova;
        if (kind == Flower) {
            const float light = 0.55f + 0.45f * cosf(2.7f * sqrtf(fmaxf(p.value, 0.0f)));
            color = palette(0.125f * (p.cls - 1) + 0.03f * t, 0.0f, 4.19f, 2.09f, light);
        } else if (basins) {
            // One hue per root, bands for the number of iterations.
            const float hue = p.cls == 1 ? 0.02f : p.cls == 2 ? 0.35f : p.cls == 3 ? 0.62f : 0.85f;
            const float light = 0.5f + 0.5f * (0.5f + 0.5f * cosf(2.7f * sqrtf(p.value)));
            color = palette(hue + 0.04f * t, 0.0f, 4.19f, 2.09f, light);
        } else if (kind == Magnet && p.cls == 2) {
            color = palette(t + 0.5f, 3.4f, 2.6f, 1.6f, 0.8f);
        } else if (kind == Collatz || kind == Exponential || kind == Tetration) {
            // Few iterations separate neighbouring regions: cycle faster.
            color = palette(0.11f * p.value, 3.14f, 3.77f, 4.40f, 1.0f);
        } else {
            color = palette(t, 3.14f, 3.77f, 4.40f, 1.0f);
        }
    }
    rgba[y * width + x] = color;
}

}  // namespace

const KindInfo& kind_info(int kind) { return infos[kind]; }

int kind_from_name(const std::string& name) {
    for (int k = 0; k < KindCount; ++k) {
        if (name == infos[k].name) return k;
    }
    return -1;
}

View home_view(int kind) {
    View v;
    v.kind = kind;
    v.re = Coord(infos[kind].re);
    v.im = Coord(infos[kind].im);
    v.span = infos[kind].span;
    v.max_iter = infos[kind].max_iter;
    return v;
}

int required_limbs(const View& view, int width) {
    const double pixel = view.span / width;
    const double magnitude = std::max({1.0, std::fabs(limbox::to_double(view.re)),
                                       std::fabs(limbox::to_double(view.im))});
    // 20 guard bits above the resolution of a pixel.
    const double bits = std::log2(magnitude / pixel) + 20.0;
    // FloatFloat is several times faster than double on a gaming GPU.
    if (bits <= 48.0) return 2;
    if (bits <= 53.0) return 0;
    for (int n : {3, 4, 6, 8, 12}) {
        if (bits <= 32.0 * n) return n;
    }
    return 16;
}

bool supported_limbs(int limbs) {
    for (int n : {0, 2, 3, 4, 6, 8, 12, 16}) {
        if (n == limbs) return true;
    }
    return false;
}

Renderer::~Renderer() {
    if (image_) cudaFree(image_);
    if (state_) cudaFree(state_);
    if (active_) cudaFree(active_);
}

void Renderer::resize(int width, int height) {
    if (!state_) {
        FRACTAL_CHECK(cudaMalloc(&state_, max_state_bytes * tile_size * tile_size));
        FRACTAL_CHECK(cudaMalloc(&active_, sizeof(std::uint32_t)));
    }
    if (width == width_ && height == height_) return;
    if (image_) FRACTAL_CHECK(cudaFree(image_));
    FRACTAL_CHECK(cudaMalloc(&image_, sizeof(Pixel) * width * height));
    FRACTAL_CHECK(cudaMemset(image_, 0, sizeof(Pixel) * width * height));
    width_ = width;
    height_ = height;
    done_ = true;
}

void Renderer::start(const View& view, int limbs, bool preview) {
    job_.kind = view.kind;
    job_.center_re = view.re;
    job_.center_im = view.im;
    job_.pixel = view.span / width_;
    job_.width = width_;
    job_.height = height_;
    job_.max_iter = view.max_iter;
    job_.state = state_;
    job_.image = image_;
    job_.active = active_;
    limbs_ = limbs < 0 ? required_limbs(view, width_) : limbs;
    preview_ = preview;
    pass_ = preview ? 0 : 2;
    chunk_ = 1;
    done_ = false;
    elapsed_ms_ = 0;
    begin_pass();
}

void Renderer::begin_pass() {
    job_.stride = passes[pass_];
    grid_w_ = (width_ + job_.stride - 1) / job_.stride;
    grid_h_ = (height_ + job_.stride - 1) / job_.stride;
    tiles_x_ = (grid_w_ + tile_size - 1) / tile_size;
    tile_count_ = tiles_x_ * ((grid_h_ + tile_size - 1) / tile_size);
    tile_ = 0;
    job_.first = true;
}

bool Renderer::step(double budget_ms) {
    using clock = std::chrono::steady_clock;
    const auto begin = clock::now();
    double spent = 0;
    while (!done_ && spent < budget_ms) {
        job_.x0 = (tile_ % tiles_x_) * tile_size;
        job_.y0 = (tile_ / tiles_x_) * tile_size;
        job_.tile_w = std::min(tile_size, grid_w_ - job_.x0);
        job_.tile_h = std::min(tile_size, grid_h_ - job_.y0);
        job_.chunk = chunk_;

        FRACTAL_CHECK(cudaMemset(active_, 0, sizeof(std::uint32_t)));
        const auto t0 = clock::now();
        switch (limbs_) {
            case 0: launch_step_0(job_); break;
            case 2: launch_step_2(job_); break;
            case 3: launch_step_3(job_); break;
            case 4: launch_step_4(job_); break;
            case 6: launch_step_6(job_); break;
            case 8: launch_step_8(job_); break;
            case 12: launch_step_12(job_); break;
            default: launch_step_16(job_); break;
        }
        std::uint32_t active = 0;
        FRACTAL_CHECK(cudaGetLastError());
        FRACTAL_CHECK(cudaMemcpy(&active, active_, sizeof(active), cudaMemcpyDeviceToHost));
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

        // Keep the launches close to the target duration.
        const double scale = std::min(2.0, std::max(0.25, target_launch_ms / std::max(ms, 0.05)));
        chunk_ = std::max(1, std::min(4096, static_cast<int>(chunk_ * scale + 0.5)));

        job_.first = false;
        if (active == 0) {
            job_.first = true;
            // A new tile has all its points alive again, start cautiously.
            chunk_ = std::max(1, chunk_ / 4);
            if (++tile_ == tile_count_) {
                if (++pass_ == 3) {
                    done_ = true;
                } else {
                    begin_pass();
                }
            }
        }
        spent = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
    }
    elapsed_ms_ += spent;
    return done_;
}

void Renderer::finish() {
    while (!step(1000.0)) {
    }
}

void Renderer::colorize(std::uint32_t* rgba) const {
    const dim3 block(32, 8);
    const dim3 grid((width_ + block.x - 1) / block.x, (height_ + block.y - 1) / block.y);
    colorize_kernel<<<grid, block>>>(image_, rgba, width_, height_, job_.kind);
    FRACTAL_CHECK(cudaGetLastError());
}

void Renderer::download(Pixel* out) const {
    FRACTAL_CHECK(cudaMemcpy(out, image_, sizeof(Pixel) * width_ * height_, cudaMemcpyDeviceToHost));
}

}  // namespace fractal
