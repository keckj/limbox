// Iteration kernels for one precision, selected by FRACTAL_LIMBS.
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <cstdlib>

#include "formulas.hpp"

#define FRACTAL_CAT_(a, b) a##b
#define FRACTAL_CAT(a, b) FRACTAL_CAT_(a, b)

namespace fractal {
namespace {

#if FRACTAL_LIMBS == 0
using Number = double;
#elif FRACTAL_LIMBS == 2
using Number = limbox::FloatFloat;
#else
using Number = limbox::Float<FRACTAL_LIMBS>;
#endif

struct State {
    Complex<Number> z;
    std::int32_t n;
    std::int32_t done;
};

// Every launch runs at most job.chunk iterations per point so that a GPU that
// also drives a display stays responsive; the orbits live in job.state.
template <class Formula>
__global__ void step_kernel(const Job job) {
    const int tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= job.tile_w || ty >= job.tile_h) return;
    State* slot = static_cast<State*>(job.state) + ty * job.tile_w + tx;
    if (!job.first && slot->done) return;

    const int bx = (job.x0 + tx) * job.stride;
    const int by = (job.y0 + ty) * job.stride;
    const int px = min(bx + job.stride / 2, job.width - 1);
    const int py = min(by + job.stride / 2, job.height - 1);
    const Complex<Number> p = {
        Real<Number>::from(job.center_re) + Number((px + 0.5 - 0.5 * job.width) * job.pixel),
        Real<Number>::from(job.center_im) - Number((py + 0.5 - 0.5 * job.height) * job.pixel)};

    Complex<Number> z;
    int n = 0;
    if (job.first) {
        Formula::init(z, p);
    } else {
        z = slot->z;
        n = slot->n;
    }

    Pixel result = {0.0f, 0};
    bool done = false;
    for (int k = 0; k < job.chunk && !done && n < job.max_iter; ++k, ++n) {
        done = Formula::step(z, p, n, result);
    }
    if (!done && n >= job.max_iter) {
        result = {static_cast<float>(n), 0};
        done = true;
    }

    slot->z = z;
    slot->n = n;
    slot->done = done;
    if (done) {
        for (int y = by; y < min(by + job.stride, job.height); ++y) {
            for (int x = bx; x < min(bx + job.stride, job.width); ++x) {
                job.image[y * job.width + x] = result;
            }
        }
    } else {
        atomicAdd(job.active, 1u);
    }
}

template <class Formula>
void launch(const Job& job) {
    const dim3 block(32, 4);
    const dim3 grid((job.tile_w + block.x - 1) / block.x, (job.tile_h + block.y - 1) / block.y);
    step_kernel<Formula><<<grid, block>>>(job);
}

}  // namespace

void FRACTAL_CAT(launch_step_, FRACTAL_LIMBS)(const Job& job) {
    switch (job.kind) {
        case Mandelbrot: launch<MandelbrotFormula>(job); break;
        case Newton: launch<NewtonFormula>(job); break;
        case Nova: launch<NovaFormula>(job); break;
        case Magnet: launch<MagnetFormula>(job); break;
        case Collatz: launch<CollatzFormula>(job); break;
        case Exponential: launch<ExponentialFormula>(job); break;
        case Sine: launch<SineFormula>(job); break;
        case Tetration: launch<TetrationFormula>(job); break;
        case McMullen: launch<McMullenFormula>(job); break;
        case Flower: launch<FlowerFormula>(job); break;
        case Jump: launch<JumpFormula>(job); break;
        case Mandelbox: launch<MandelboxFormula>(job); break;
        default: break;
    }
}

}  // namespace fractal
