// Progressive, tiled rendering of a view into a CUDA buffer.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <string>

#include "types.hpp"

namespace fractal {

struct View {
    int kind = Mandelbrot;
    Coord re, im;       // center
    double span = 4.0;  // width of the view in the complex plane
    int max_iter = 500;
};

struct KindInfo {
    const char* name;
    double re, im, span;
    int max_iter;
};
const KindInfo& kind_info(int kind);
int kind_from_name(const std::string& name);  // -1 if unknown
View home_view(int kind);

// Smallest supported precision that resolves the pixels of the view:
// 0 for double, otherwise a number of limbs.
int required_limbs(const View& view, int width);
bool supported_limbs(int limbs);

class Renderer {
public:
    Renderer() = default;
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    ~Renderer();

    void resize(int width, int height);
    // Restarts the rendering. limbs < 0 picks the precision automatically.
    // preview adds coarse passes, useful interactively.
    void start(const View& view, int limbs = -1, bool preview = true);
    // Computes for about budget_ms milliseconds. Returns true when finished.
    bool step(double budget_ms);
    void finish();
    // Writes width x height RGBA pixels, row 0 at the top. rgba is device memory.
    void colorize(std::uint32_t* rgba) const;
    // Copies the raw results to the host.
    void download(Pixel* out) const;

    int width() const { return width_; }
    int height() const { return height_; }
    int limbs() const { return limbs_; }
    bool done() const { return done_; }
    double elapsed_ms() const { return elapsed_ms_; }

private:
    void begin_pass();

    Job job_{};
    int limbs_ = 0;
    Pixel* image_ = nullptr;
    void* state_ = nullptr;
    std::uint32_t* active_ = nullptr;
    int width_ = 0, height_ = 0;
    int pass_ = 0;
    int grid_w_ = 0, grid_h_ = 0;
    int tiles_x_ = 0, tile_ = 0, tile_count_ = 0;
    int chunk_ = 1;
    bool preview_ = true;
    bool done_ = true;
    double elapsed_ms_ = 0;
};

}  // namespace fractal
