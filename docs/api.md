# API reference

Everything is in namespace `limbox`. Below, `x`, `y` and `z` are `Float<N>`, and
`rnd` is an optional [`Round`](guide/numbers.md#rounding-modes), `Nearest` by
default.

## Headers

| Header | Content |
|:-------|:--------|
| `limbox/limbox.hpp` | numbers, arithmetic, elementary functions, `FloatFloat` |
| `limbox/complex.hpp` | `Complex<T>` |
| `limbox/io.hpp` | decimal strings (host) |
| `limbox/eigen.hpp` | `Eigen::NumTraits` for `Float<N>`, see [Eigen and NVRTC](guide/eigen.md) |
| `limbox/version.hpp` | `LIMBOX_VERSION_STRING` and its parts |

## Values

| Call | Result |
|:-----|:-------|
| `Float<N>(v)`, `v` a `double` or an integer | `v`, rounded |
| `Float<N>(x)`, `x` of another precision | `x`, rounded |
| `Float<N>::zero(neg)`, `::inf(neg)`, `::nan()`, `::one()` | special values |
| `x.is_zero()`, `is_finite()`, `is_regular()`, `is_inf()`, `is_nan()`, `signbit()` | tests |
| `to_double(x)`, `to_int64(x)` | conversions |

## Arithmetic and comparisons

| Call | Notes |
|:-----|:------|
| `+ - * /`, `+= -= *= /=`, unary `-` | round to nearest |
| `add(x, y, rnd)`, `sub`, `mul`, `div` | correctly rounded |
| `sqr(x, rnd)`, `sqrt`, `cbrt` | correctly rounded |
| `fma(x, y, z, rnd)`, `fms` | `x y + z`, `x y - z`, one rounding |
| `mul_u32(x, k, rnd)`, `div_u32` | by an unsigned integer |
| `neg(x)`, `abs(x)`, `copysign(x, y)`, `mul_2exp(x, k)` | exact |
| `floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac` | exact |
| `fmin`, `fmax`, `cmp(x, y)`, `cmpabs`, `== != < > <= >=` | exact |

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

`FloatFloat(h)`, `FloatFloat(h, l)`, `FloatFloat(double)`, the operators and the
functions above without rounding modes. `to_float<N>(f)` converts to a
`Float<N>`. See [its guide](guide/floatfloat.md) for the error bounds.
