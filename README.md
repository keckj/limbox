# limbox

MPFR-like multiprecision floating point numbers for CUDA: header only, fixed
precision, no allocation, usable in kernels and in plain C++17.

**[Documentation and examples](https://keckj.github.io/limbox/)**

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
- `limbox::Complex<T>` over `Float<N>`, `FloatFloat` or `double`
  (`limbox/complex.hpp`):
  arithmetic, `norm`, `abs`, `arg`, `conj`, `sqrt`, `exp`, `log`, `sin`, `cos`.
- Decimal input and output on the host (`limbox/io.hpp`).
- `limbox::FloatFloat`: a fast 48 bit pair of floats with its own elementary
  functions, see below.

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
|   64 | 1229778 / 114 | 957217 / 74 | 99482 / 77 | 41825 / 69 | 11806 / 1.16 | 9679 / 0.93 |
|  128 | 897633 / 81 | 431773 / 37 | 54399 / 24 | 20540 / 9.5 | 7037 / 0.82 | 5304 / 0.65 |
|  256 | 525589 / 51 | 150430 / 24 | 10180 / 12 | 9900 / 6.5 | 3039 / 0.50 | 2096 / 0.42 |
|  512 | 265646 / 52 | 40686 / 15 | 3270 / 8.1 | 3200 / 4.0 | 778 / 0.28 | 513 / 0.26 |

### Against CAMPARY

[CAMPARY](https://homepages.laas.fr/mmjoldes/campary/) represents a number as
an unevaluated sum of floating point terms. Same GPU, same dependent chains,
with its fast (not certified) operators, its default. Speed of limbox divided by
speed of CAMPARY, above 1 when limbox is faster:

| limbox   | CAMPARY            |  add |  mul |  div | sqrt |
|---------:|:-------------------|-----:|-----:|-----:|-----:|
|  96 bits | 4 floats, 96 bits  |  2.9 |  2.9 |  1.4 |  1.1 |
| 128 bits | 5 floats, 120 bits |  3.3 |  3.3 |   13 |  5.3 |
|  96 bits | 2 doubles, 106 bits|   17 |  7.9 |  2.8 |  3.0 |
| 160 bits | 3 doubles, 159 bits|   55 |   39 |   19 |  6.3 |
| 224 bits | 4 doubles, 212 bits|   72 |   42 |  6.7 |  8.3 |
| 416 bits | 8 doubles, 424 bits|  109 |   97 |   23 |   20 |

The double expansions pay the FP64 rate of a consumer GPU (1/64 of FP32): on a
GPU with fast FP64 these ratios would be far smaller. CAMPARY reaches its
nominal precision within a few bits on random operands, but it does not round
correctly and has the exponent range of its base type. At 48 bits a pair of
floats is far faster than limbox (see below).

To reproduce, get the CAMPARY sources (GPL, not part of this repository), then:

```sh
cmake -B build -DCAMPARY_DIR=/path/to/CAMPARY
cmake --build build --target limbox_vs_campary_float limbox_vs_campary_double
```

## 48 bits: FloatFloat

A gaming GPU runs FP64 at 1/64 of its FP32 rate. `limbox::FloatFloat`, an
unevaluated sum of two floats, gives about 48 bits (against 53 for `double`)
using FP32 and integers only:

| RTX 5090, millions per second | `FloatFloat` | `double` | `Float<2>` |
|:------------------------------|-------------:|---------:|-----------:|
| add                           |      1438852 |   780057 |    1229778 |
| mul                           |      1912464 |   796048 |     957217 |
| div                           |      1057461 |   108660 |      99482 |
| sqrt                          |      1186112 |   104339 |      41825 |
| exp                           |       123821 |    55224 |      11806 |
| log                           |        72066 |    28879 |      13750 |
| sincos                        |        73760 |    44975 |       9679 |

It has the functions listed above for `Float<N>` (arithmetic, rounding to
integers, elementary functions, `Complex<FloatFloat>`, decimal conversions with
`to_string` and `floatfloat_from_string`), but it is not an MPFR number:

- the exponent range is that of `float`, and the full precision needs a result
  above 2^-100;
- there are no rounding modes and no correct rounding. Errors are counted in
  units of 2^-48: the arithmetic has proven bounds of 3.01 (add, sub), 5 (mul),
  16 (div) and 25/8 (sqrt); for the elementary functions, the largest error
  observed against MPFR on random arguments is below 7, except `pow`, whose
  error grows with |y log x| (70 for x, y below 10);
- the arithmetic gives the same bits on the host and on the GPU, the elementary
  functions need not.

Do not compile with `-use_fast_math`.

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
|   8 | `tetration`   | c^c^c^..., as z ← exp(z log c)                 |
|   9 | `mcmullen`    | Julia set of z² - 1 / (16 z²)                  |
|   0 | `flower`      | Newton's method on z^8 + 15 z^4 - 16           |

The precision follows the zoom: `FloatFloat` while it resolves the pixels, then
`double`, then 96, 128, 192, 256, 384 or 512 bits.

```sh
# Interactive, CUDA and OpenGL interoperability (needs GLFW and GLEW)
./build/examples/limbox_viewer

# Without a window (needs libpng)
./build/examples/limbox_render --deep 5 --size 1920x1080 --out exp.png
./build/examples/limbox_render --fractal nova --explore 1e-40 --seed 3
```

In the viewer: wheel to zoom, drag to move, `1`-`9` and `0` to choose the fractal, `V`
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

As a sanity check of the automatic precision, each view was also rendered at 512
bits: at 1e-31 (192 bits) at most 0.5 % of the pixels differ, at 1e-100 (384
bits) 1.5 %. In double precision, 72 to 100 % of the pixels are wrong.

## Other examples

`limbox_lorenz` measures how long a chaotic trajectory can be trusted in each
precision, `limbox_pitfalls` runs three classic computations where `double` is
completely wrong. Both run on the CPU. See the
[documentation](https://keckj.github.io/limbox/examples/).

## License

MIT
