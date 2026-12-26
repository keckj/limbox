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
- `limbox::FloatFloat`: a fast 48 bit pair of floats, see below.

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
|-----:|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
|   64 | 1130069 / 114 | 1107270 / 74 | 78802 / 77 | 29496 / 69 | 7293 / 1.16 | 6492 / 0.93 |
|  128 | 708812 / 81 | 464440 / 37 | 47614 / 24 | 19801 / 9.5 | 4163 / 0.82 | 3729 / 0.65 |
|  256 | 380538 / 51 | 133554 / 24 | 7955 / 12 | 10356 / 6.5 | 1935 / 0.50 | 1511 / 0.42 |
|  512 | 175372 / 52 | 39298 / 15 | 2634 / 8.1 | 3018 / 4.0 | 641 / 0.28 | 362 / 0.26 |

### Against CAMPARY

[CAMPARY](https://homepages.laas.fr/mmjoldes/campary/) represents a number as
an unevaluated sum of floating point terms. Same GPU, same dependent chains,
with its fast (not certified) operators, its default. Speed of limbox divided by
speed of CAMPARY, above 1 when limbox is faster:

| limbox   | CAMPARY            |  add |  mul |  div | sqrt |
|---------:|:-------------------|-----:|-----:|-----:|-----:|
|  96 bits | 4 floats, 96 bits  |  2.3 |  3.2 |  1.1 |  0.5 |
| 128 bits | 5 floats, 120 bits |  3.1 |  3.4 |  9.6 |  6.6 |
|  96 bits | 2 doubles, 106 bits|   13 |  7.9 |  2.3 |  1.3 |
| 160 bits | 3 doubles, 159 bits|   45 |   39 |   15 |  7.1 |
| 224 bits | 4 doubles, 212 bits|   55 |   44 |  6.7 |   10 |
| 416 bits | 8 doubles, 424 bits|   86 |  105 |   22 |   24 |

The double expansions pay the FP64 rate of a consumer GPU (1/64 of FP32): on a
GPU with fast FP64 these ratios would be far smaller. CAMPARY reaches its
nominal precision within a few bits on random operands, but it does not round
correctly and has the exponent range of its base type. It is faster than limbox
for square roots around 96 bits, and far faster at 48 bits (see below).

To reproduce, get the CAMPARY sources (GPL, not part of this repository), then:

```sh
cmake -B build -DCAMPARY_DIR=/path/to/CAMPARY
cmake --build build --target limbox_vs_campary_float limbox_vs_campary_double
```

## 48 bits: FloatFloat

Below 64 bits, a pair of floats is the better tool. `limbox::FloatFloat`
(`limbox/floatfloat.hpp`) provides `+ - * /`, `sqrt`, `sqr`, `abs` and
comparisons:

| millions per second | add     | mul     | div    | sqrt   |
|:--------------------|--------:|--------:|-------:|-------:|
| `FloatFloat`        | 1997254 | 3161766 |  944952 |  787007 |
| `Float<2>`          | 1130069 | 1107270 |   78802 |   29496 |

It is a different kind of number: the exponent range of `float`, no rounding
modes, no elementary functions, and error bounds instead of correct rounding (at
most 3, 3, 5, 16 and 25/8 units of 2^-48 for add, sub, mul, div and sqrt, as
long as the result stays above 2^-100 and nothing overflows). Do not compile
with `-use_fast_math`.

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
at 512 bits: at 1e-31 (192 bits) at most 0.04 % of the pixels differ, at 1e-100
(384 bits) 1.5 %. In double precision, 72 to 100 % of the pixels are wrong.

## License

MIT
