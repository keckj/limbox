# limbox

MPFR-like multiprecision floating point numbers for CUDA: header only, fixed
precision, no allocation, usable in kernels and in plain C++17.

<video autoplay loop muted playsinline poster="media/thumb/double_vs_limbox.jpg">
<source src="media/zoom_double_vs_limbox.mp4" type="video/mp4">
</video>
<figcaption>Zooming into the parameter plane of exp(z) + c down to a width of
3.5e-31: double precision on the left, limbox at up to 192 bits on the right.
</figcaption>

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
