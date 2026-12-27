# API reference

Everything is in namespace `limbox`. Below, `x`, `y` and `z` are `Float<N>`, and
`rnd` is an optional [`Round`](guide/accuracy.md#rounding-modes), `Nearest` by
default.

## Headers

| Header | Content |
|:-------|:--------|
| `limbox/limbox.hpp` | `Float`, `FloatFloat`, `Complex`, all the functions, the version |
| `limbox/complex.hpp` | `Complex<T>` |
| `limbox/io.hpp` | decimal strings (host) |
| `limbox/eigen.hpp` | `Eigen::NumTraits` for `Float<N>`, see [Eigen and NVRTC](guide/eigen.md) |
| `limbox/version.hpp` | `LIMBOX_VERSION_STRING` and its parts |

## Values

| Call | Result |
|:-----|:-------|
| `Float<N>(v)`, `v` a `double`, `int`, `long`, `long long` or `unsigned long long` | `v`, rounded if needed |
| `Float<N>(x)`, `x` of another precision | `x`, rounded if needed |
| `Float<N>::zero(neg)`, `::inf(neg)`, `::nan()`, `::one()` | special values |
| `x.is_zero()`, `is_finite()`, `is_regular()`, `is_inf()`, `is_nan()`, `signbit()` | tests |
| `to_double(x)` | the nearest `double` |
| `to_int64(x)` | truncated toward zero, saturated on overflow, 0 for NaN |

`unsigned int` has no constructor of its own: cast it to `unsigned long long`.

## Arithmetic and comparisons

| Call | Notes |
|:-----|:------|
| `+ - * /`, `+= -= *= /=`, unary `-` | round to nearest |
| `add(x, y, rnd)`, `sub`, `mul`, `div` | correctly rounded |
| `sqr(x, rnd)`, `sqrt`, `cbrt` | correctly rounded |
| `fma(x, y, z, rnd)`, `fms` | `x y + z`, `x y - z`, one rounding |
| `mul_u32(x, k, rnd)`, `div_u32` | by a `uint32_t` |
| `mul_2exp(x, k, rnd)` | `x` times `2^k` |
| `neg(x)`, `abs(x)`, `copysign(x, y)` | exact |
| `floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac` | exact |
| `fmin`, `fmax`, `== != < > <= >=` | as for `double` |
| `cmp(x, y)`, `cmpabs(x, y)` | -1, 0 or 1; `cmp` gives 0 if one is NaN, `cmpabs` needs numbers |

## Elementary functions

All take an optional `rnd`. See [accuracy](guide/accuracy.md).

| Family | Functions |
|:-------|:----------|
| exponential | `exp`, `expm1`, `exp2`, `exp10` |
| logarithm | `log`, `log1p`, `log2`, `log10` |
| trigonometric | `sin`, `cos`, `tan`, `sincos(x, s, c)`, `asin`, `acos`, `atan`, `atan2(y, x)` |
| hyperbolic | `sinh`, `cosh`, `tanh`, `sinhcosh(x, s, c)`, `asinh`, `acosh`, `atanh` |
| powers | `pow(x, y)`, `pow_int(x, n)`, `hypot(x, y)` |
| constants | `const_pi<N>()`, `const_two_over_pi<N>()`, `const_ln2<N>()`, `const_ln10<N>()` |

## FloatFloat

`FloatFloat(float)`, `FloatFloat(hi, lo)` with a normalised pair,
`FloatFloat(double)`, `FloatFloat(x)` from a `Float<N>`, and `to_float<N>(f)` and
`to_double(f)` back. No rounding modes.

It has the operators and comparisons, `abs`, `neg`, `copysign`, `mul_2exp`,
`fmin`, `fmax`, `floor`, `ceil`, `round`, `trunc`, `sqr`, `sqrt`, `cbrt`,
`pow_int`, `hypot` and the elementary functions above. It does not have `add`,
`sub`, `mul`, `div`, `fma`, `fms`, `frac`, `roundeven`, `mul_u32`, `div_u32` or
`to_int64`. Error bounds: [FloatFloat](guide/floatfloat.md#accuracy).

## Complex

`Complex<T>{re, im}`, with `+ - * /`, `sqr`, `norm`, `abs`, `arg`, `conj`,
`sqrt`, `exp`, `log`, `sin`, `cos`. See [its guide](guide/complex.md).

## Decimal strings

In `limbox/io.hpp`, on the host: `to_string(x, digits)`, `from_string<N>(s)` and
`floatfloat_from_string(s)`.
