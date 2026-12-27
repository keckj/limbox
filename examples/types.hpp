// Data shared between the host side of the examples and the CUDA kernels.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include <limbox/limbox.hpp>

namespace fractal {

// Coordinates are always stored at the highest precision.
using Coord = limbox::Float<16>;

enum Kind : int { Mandelbrot, Newton, Nova, Magnet, Collatz, Exponential, Sine, Tetration, McMullen, Flower, Jump, Mandelbox, KindCount };

struct Pixel {
    float value;       // smoothed iteration count
    std::int32_t cls;  // 0: did not finish (interior), otherwise escape or basin id
};

struct Job {
    int kind;
    Coord center_re, center_im;
    double pixel;  // size of one image pixel in the complex plane
    int width, height;
    int stride;  // one computed point per stride x stride block
    int x0, y0;  // tile origin, in computed points
    int tile_w, tile_h;
    int max_iter;
    int chunk;  // iterations per kernel launch
    bool first;
    void* state;
    Pixel* image;
    std::uint32_t* active;  // number of points of the tile still iterating
};

// One launch per precision, implemented in kernels.cu.
void launch_step_0(const Job& job);
void launch_step_2(const Job& job);
void launch_step_3(const Job& job);
void launch_step_4(const Job& job);
void launch_step_6(const Job& job);
void launch_step_8(const Job& job);
void launch_step_12(const Job& job);
void launch_step_16(const Job& job);

}  // namespace fractal
