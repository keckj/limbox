# limbox

MPFR-like multiprecision floating point numbers for CUDA: header only, fixed
precision, no allocation, usable in kernels and in plain C++17.

<video autoplay loop muted playsinline poster="media/thumb/double_vs_limbox.jpg">
<source src="media/zoom_double_vs_limbox.mp4" type="video/mp4">
</video>
<figcaption>Zooming into the parameter plane of exp(z) + c down to a width of
3.5e-31: double precision on the left, limbox at up to 192 bits on the right.
</figcaption>

## Gallery

<div class="grid cards" markdown>

-   [![The Mandelbulb, ray marched](media/thumb/raymarch.jpg){ .no-zoom }](examples/raymarch.md)

    **[Mandelbulb and Mandelbox](examples/raymarch.md)**

-   [![A tetration fractal at 1e-31](media/thumb/deep_tetration.jpg){ .no-zoom }](examples/fractals.md)

    **[Twelve fractals at 1e-31](examples/fractals.md)**

-   [![A discontinuous fractal at 1e-31](media/thumb/jump.jpg){ .no-zoom }](examples/fractals.md)

    **[A discontinuous map](examples/fractals.md)**

-   [![Pseudospectrum of a matrix](media/thumb/pseudospectrum.jpg){ .no-zoom }](examples/pseudospectra.md)

    **[Pseudospectra with Eigen](examples/pseudospectra.md)**

-   [![A map of Lyapunov exponents](media/thumb/lyapunov.jpg){ .no-zoom }](examples/eigen.md)

    **[Lyapunov exponents](examples/eigen.md)**

-   [![The Lorenz system in five precisions](media/thumb/lorenz.jpg){ .no-zoom }](examples/lorenz.md)

    **[Chaotic trajectories](examples/lorenz.md)**

</div>

## In a kernel

```cpp
#include <limbox/limbox.hpp>

using Real = limbox::Float<6>;  // 6 x 32 = 192 bits of mantissa

__global__ void kernel(double* out) {
    const Real x(2.0);
    const Real y = limbox::sqrt(x) + limbox::exp(-x) / Real(3.0);
    Real s, c;
    limbox::sincos(y, s, c);
    out[threadIdx.x] = limbox::to_double(s);
}
```

## What it does

<div class="grid cards" markdown>

-   **Exactly rounded**

    `+ - * /`, `sqrt`, `cbrt` and `fma` return what MPFR returns, in five
    rounding modes, on the CPU and on the GPU.

-   **Elementary functions**

    `exp`, `log`, the trigonometric and hyperbolic functions and `pow`, at any
    of these precisions, inside a kernel.

-   **Fast**

    On an RTX 5090, 450 billion 128 bit multiplications per second.
    [Measurements](performance.md).

-   **48 bits when that is enough**

    [`FloatFloat`](guide/floatfloat.md) is several times faster than `double`
    on a consumer GPU.

-   **Works with Eigen**

    `Float<N>` is an [Eigen scalar](guide/eigen.md), including in kernels
    compiled at run time with NVRTC.

-   **Tested against MPFR**

    Every operation, in every rounding mode, on the host and on the GPU.
    [Accuracy and limits](guide/accuracy.md).

</div>

[Get started](getting-started.md){ .md-button .md-button--primary }
[See the examples](examples.md){ .md-button }
