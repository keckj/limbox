# limbox

MPFR-like multiprecision floating point numbers for CUDA: header only, fixed
precision, no allocation, usable in kernels and in plain C++17.

![A view at 1e-31 in double precision (left) and with limbox (right)](docs/double_vs_limbox.jpg)

*The parameter plane of exp(z) + c, on a view 3.5e-31 wide: double precision
(left) and limbox at 192 bits (right).*

```cpp
#include <limbox/limbox.hpp>

using Real = limbox::Float<6>;  // 6 x 32 = 192 bits of mantissa

__global__ void kernel(double* out) {
    const Real x = Real(2.0);
    const Real y = limbox::sqrt(x) + limbox::exp(-x) / Real(3.0);
    Real s, c;
    limbox::sincos(y, s, c);
    out[threadIdx.x] = limbox::to_double(s);
}
```

## What it does

- `limbox::Float<N>`: `32 N` bits of mantissa and a 32 bit exponent, with the
  MPFR conventions (mantissa in [0.5, 1), signed zeros, infinities, NaN).
- Rounding modes `Nearest`, `TowardZero`, `Up`, `Down`, `Away`.
- `add`, `sub`, `mul`, `sqr`, `div`, `sqrt`, `cbrt`, `fma`, `fms`, `mul_u32`,
  `div_u32`: correctly rounded.
- `floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac`, `fmin`, `fmax`,
  `copysign`, `mul_2exp`: exact.
- `exp`, `expm1`, `exp2`, `exp10`, `log`, `log1p`, `log2`, `log10`, `sin`,
  `cos`, `tan`, `sincos`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`,
  `tanh`, `sinhcosh`, `asinh`, `acosh`, `atanh`, `hypot`, `pow`, `pow_int`;
  constants pi, 2/pi, ln 2, ln 10.
- `limbox::Complex<T>` over `Float<N>` or `double` (`limbox/complex.hpp`):
  arithmetic, `norm`, `abs`, `arg`, `conj`, `sqrt`, `exp`, `log`, `sin`, `cos`.
- Decimal input and output on the host (`limbox/io.hpp`).

Operators (`+ - * /`, comparisons) round to nearest. The named functions take
an optional rounding mode:

```cpp
auto z = limbox::div(x, y, limbox::Round::Down);
```

### Accuracy and limits

- Elementary functions are evaluated with 64 extra bits and rounded once. They
  are not proven correctly rounded: in rare hard cases the error can reach
  about half an ulp in `Nearest`. In directed modes the error stays within one
  ulp, but the result can be on the wrong side of the exact value when that
  value is extremely close to a representable number (for instance `exp` of a
  tiny argument). Do not build interval arithmetic on them.
- `hypot`, `pow`, `pow_int`, `exp10` and `log10` can have exact results: a value
  within 2^-40 ulp of a representable number is taken to be that number.
- `sin`, `cos` and `tan` return NaN for |x| >= 2^63.
- Precision is a multiple of 32 bits, fixed at compile time. The tabulated
  constants allow `N` up to about 128 for the elementary functions (tested up
  to 32).
- Exponents are in [-(2^30 - 1), 2^30 - 1]. There are no subnormals and no
  exception flags.
- Decimal conversions are faithful (error below one ulp).

## Use it

Copy `include/limbox` into your project, or with CMake:

```cmake
add_subdirectory(limbox)               # or find_package(limbox) once installed
target_link_libraries(app PRIVATE limbox::limbox)
```

## Tests

Every operation is compared with [MPFR](https://www.mpfr.org/) on random and
adversarial operands (near cancellations, halfway cases, special values, ends
of the exponent range), in all rounding modes, both on the host and on the GPU.

```sh
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Needs `libmpfr-dev`; CUDA is optional (`-DLIMBOX_CUDA=OFF` to skip it).

## Performance

RTX 5090 against MPFR on one core of an i7-9700K, in millions of operations per
second (`build/bench/limbox_bench`). The GPU figures are the aggregate
throughput of many independent threads, not the latency of one operation.

| bits | add GPU / CPU | mul GPU / CPU | div GPU / CPU | sqrt GPU / CPU | exp GPU / CPU | sincos GPU / CPU |
|-----:|--------------:|--------------:|--------------:|---------------:|--------------:|-----------------:|
|   64 |  976600 / 121 | 1157390 / 79  |    81720 / 78 |     29430 / 70 |   3949 / 1.22 |      2677 / 1.00 |
|  128 |   573550 / 83 |  442530 / 37  |    47660 / 25 |     18940 / 10 |   2365 / 0.83 |      1435 / 0.67 |
|  256 |   313550 / 54 |  149550 / 26  |     5563 / 12 |     10130 / 6.8 |  1046 / 0.55 |       588 / 0.45 |
|  512 |   136920 / 53 |   43120 / 16  |     1952 / 8  |      2734 / 4.2 |   331 / 0.30 |       154 / 0.27 |

## Fractal examples

The examples iterate every pixel at full precision. Deep zoomers for the
Mandelbrot set usually avoid that with *perturbation theory* (one precise
reference orbit, then cheap low precision deltas). That trick relies on
formulas whose delta recurrence is simple and well conditioned. With divisions,
exponentials or trigonometric functions it becomes delicate or is simply not
implemented, and direct high precision iteration is the straightforward way.

| Key | `--fractal`   | Iteration                                      |
|----:|:--------------|:-----------------------------------------------|
|   1 | `mandelbrot`  | z² + c (the reference case)                    |
|   2 | `newton`      | Newton's method on z³ - 1                      |
|   3 | `nova`        | z - (z³ - 1) / 3z² + c                         |
|   4 | `magnet`      | ((z² + c - 1) / (2z + c - 2))²                 |
|   5 | `collatz`     | (2 + 7z - (2 + 5z) cos πz) / 4                 |
|   6 | `exponential` | exp(z) + c                                     |
|   7 | `sine`        | Julia set of (1 + 0.4i) sin z                  |

The precision follows the zoom: native `double` while it resolves the pixels,
then 96, 128, 192, 256, 384 or 512 bits.

```sh
# Interactive, CUDA and OpenGL interoperability (needs GLFW and GLEW)
./build/examples/limbox_viewer

# Without a window (needs libpng)
./build/examples/limbox_render --deep 5 --size 1920x1080 --out exp.png
./build/examples/limbox_render --fractal nova --explore 1e-40 --seed 3
```

In the viewer: wheel to zoom, drag to move, `1`-`7` to choose the fractal, `V`
for the deep views, `D` to see what double precision would give, `+`/`-` for
the iterations, `H` for the full list.

The computation is cut into short kernel launches, so the display stays
responsive when the same GPU drives the screen.

### Gallery

All views are far beyond double precision; the coordinates are in
[`examples/presets.hpp`](examples/presets.hpp).

| | |
|:-:|:-:|
| ![mandelbrot](docs/mandelbrot.jpg) mandelbrot, 1e-31 | ![newton](docs/newton.jpg) newton, 1e-31 |
| ![nova](docs/nova.jpg) nova, 1e-31 | ![magnet](docs/magnet.jpg) magnet, 1e-31 |
| ![collatz](docs/collatz.jpg) collatz, 1e-31 | ![exponential](docs/exponential.jpg) exponential, 1e-31 |
| ![sine](docs/sine.jpg) sine, 1e-31 | ![nova at 1e-100](docs/nova_1e-100.jpg) nova, 1e-100 |

As a sanity check of the automatic precision, each view above was also rendered
at 512 bits: at 1e-31 (192 bits) at most 0.01 % of the pixels differ, at 1e-100
(384 bits) 0.3 %. In double precision, 72 to 100 % of the pixels are wrong.

## License

MIT
