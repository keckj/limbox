# limbox

[![host tests](https://github.com/keckj/limbox/actions/workflows/host-tests.yml/badge.svg)](https://github.com/keckj/limbox/actions/workflows/host-tests.yml)
[![docs](https://github.com/keckj/limbox/actions/workflows/docs.yml/badge.svg)](https://keckj.github.io/limbox/)
[![release](https://img.shields.io/github/v/release/keckj/limbox)](https://github.com/keckj/limbox/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

MPFR-like multiprecision floating point numbers for CUDA: header only, fixed
precision, no allocation, usable in kernels and in plain C++17.

**[Documentation](https://keckj.github.io/limbox/)** |
**[Getting started](https://keckj.github.io/limbox/getting-started/)** |
**[Examples](https://keckj.github.io/limbox/examples/)** |
**[API](https://keckj.github.io/limbox/api/)**

![A view at 1e-31 in double precision (left) and with limbox (right)](docs/double_vs_limbox.jpg)

*The parameter plane of exp(z) + c, on a view 3.5e-31 wide: double precision
(left) and limbox at 192 bits (right).*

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

## Features

- **`limbox::Float<N>`**: `32 N` bits of mantissa and a 32 bit exponent, with
  the MPFR conventions (signed zeros, infinities, NaN) and five rounding modes.
- **Correctly rounded** `+ - * /`, `sqrt`, `cbrt`, `fma`, the same bits on the
  CPU and on the GPU.
- **Elementary functions** in kernels: exponentials, logarithms, trigonometric
  and hyperbolic functions and their inverses, `pow`, `hypot`.
- **`limbox::FloatFloat`**: a fast 48 bit pair of floats, for when `double` is
  almost enough and FP64 is slow.
- **`limbox::Complex<T>`**, decimal input and output, and
  [Eigen](https://keckj.github.io/limbox/guide/eigen/) support, including under
  NVRTC (on `main`, not yet released).

## Use it

Copy `include/limbox` into your project, or with CMake:

```cmake
add_subdirectory(limbox)               # or find_package(limbox) once installed
target_link_libraries(app PRIVATE limbox::limbox)
```

## Examples

| | |
|:-:|:-:|
| ![tetration](docs/media/thumb/deep_tetration.jpg) [Fractals](https://keckj.github.io/limbox/examples/fractals/): twelve formulas at 1e-31, with an interactive viewer | ![nova at 1e-100](docs/nova_1e-100.jpg) Nova at 1e-100 |
| ![mandelbulb](docs/media/thumb/raymarch.jpg) [Ray marching in 3D](https://keckj.github.io/limbox/examples/raymarch/): Mandelbox and Mandelbulb | ![jump](docs/media/thumb/jump.jpg) [A discontinuous map](https://keckj.github.io/limbox/examples/fractals/#jump), at 1e-31 |
| ![pseudospectrum](docs/media/thumb/pseudospectrum.jpg) [Pseudospectra](https://keckj.github.io/limbox/examples/pseudospectra/) with Eigen, down to 1e-40 | ![newton](docs/media/thumb/newton.jpg) [Newton on your equations](https://keckj.github.io/limbox/examples/eigen/#newton-on-your-own-equations), at width 6e-20 |
| ![wilkinson](docs/media/thumb/wilkinson.jpg) [Wilkinson's polynomial](https://keckj.github.io/limbox/examples/eigen/#wilkinsons-polynomial): the roots double invents | ![lyapunov](docs/media/thumb/lyapunov.jpg) [Lyapunov exponents](https://keckj.github.io/limbox/examples/eigen/#lyapunov-exponents) |

Also: [computations where `double` is completely
wrong](https://keckj.github.io/limbox/examples/pitfalls/),
[how far a chaotic trajectory can be
trusted](https://keckj.github.io/limbox/examples/lorenz/) and a [triple
pendulum](https://keckj.github.io/limbox/examples/eigen/#the-flip-map-of-a-triple-pendulum).

## Performance

RTX 5090 against MPFR on one core of an i7-9700K, on a logarithmic scale. The
GPU figures are the aggregate throughput of many independent threads, not the
latency of one operation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/perf_throughput_dark.svg">
  <img alt="Throughput from 64 to 512 bits, limbox on the GPU against MPFR" src="docs/media/perf_throughput_light.svg">
</picture>

See the [performance page](https://keckj.github.io/limbox/performance/) for the
comparison with CAMPARY, and
[FloatFloat](https://keckj.github.io/limbox/guide/floatfloat/) for the 48 bit
type.

## Accuracy and limits

- Elementary functions are evaluated with 64 extra bits and rounded once. In
  `Nearest` the error is at most about half an ulp; in rare hard cases the
  result is not the correctly rounded one but its neighbour. In directed modes
  it is on the requested side of the exact value, within one ulp of the
  correctly rounded one.
- Precision is a multiple of 32 bits, fixed at compile time.
- `sin`, `cos` and `tan` return NaN for |x| >= 2^63.
- No subnormals, no exception flags.

The details are in [Accuracy and
limits](https://keckj.github.io/limbox/guide/accuracy/).

## Tests

Operations are compared with [MPFR](https://www.mpfr.org/) on random and
adversarial operands, on the host and on the GPU.

```sh
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Needs `libmpfr-dev`; CUDA is optional (`-DLIMBOX_CUDA=OFF` to skip it).

## License

[MIT](LICENSE)
