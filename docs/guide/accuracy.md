# Accuracy and rounding

These guarantees apply to `limbox::Float<N>`.
[`FloatFloat`](floatfloat.md#accuracy) has its own.

## Rounding modes

Operators round to nearest, ties to even. Named functions take an optional mode:

```cpp
using R = limbox::Float<4>;
using limbox::Round;

R a = limbox::div(R(1), R(3), Round::Down);
R b = limbox::div(R(1), R(3), Round::Up);    // a < 1/3 < b
```

| `limbox::Round` | rounds | MPFR |
|:----------------|:-------|:-----|
| `Nearest` | to the nearest, ties to even | `MPFR_RNDN` |
| `TowardZero` | toward zero | `MPFR_RNDZ` |
| `Up` | toward \(+\infty\) | `MPFR_RNDU` |
| `Down` | toward \(-\infty\) | `MPFR_RNDD` |
| `Away` | away from zero | `MPFR_RNDA` |

With \(p = 32N\) bits, a result \(r\) in range is rounded to
\(r\,(1 + \delta)\), with \(|\delta| \le 2^{-p}\) to nearest and
\(2^{1-p}\) in the directed modes.

## Correctly rounded operations

`add`, `sub`, `mul`, `sqr`, `div`, `sqrt`, `cbrt`, `fma`, `fms`, `mul_u32` and
`div_u32` return the exact value rounded in the requested mode, and fused
multiply-add rounds only once:

\[ \texttt{fma}(x, y, z, \circ) = \circ(x y + z) . \]

`floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac`, `fmin`, `fmax`, `abs`,
`neg` and `copysign` are exact, and so is `mul_2exp` while the result stays in
the exponent range.

## Elementary functions

They are computed with extra bits and rounded once. Writing \(y = f(x)\) for the
exact value and \(\hat y\) for the returned one:

- `Nearest`: \(|\hat y - y| \lesssim \tfrac12\,\mathrm{ulp}(y)\). Very close to
  a midpoint, the result can be the other neighbour of \(y\).
- Directed modes: the result is on the requested side of \(y\). It is the
  correctly rounded value or the next one in that direction.

## Enclosing a result

For an increasing function, rounding the two ends outwards encloses the image of
an interval:

\[ f([a, b]) \subseteq [\,\nabla f(a),\ \Delta f(b)\,] . \]

```cpp
const auto lower = limbox::exp(a, limbox::Round::Down);
const auto upper = limbox::exp(b, limbox::Round::Up);
```

limbox has no interval type: for a function with extrema inside the interval,
include them.

## Limits

- `sin`, `cos`, `sincos` and `tan` return NaN for \(|x| \ge 2^{63}\).
- The trigonometric and inverse trigonometric functions compile up to \(N = 133\).
- Decimal conversion is faithful and has no directed mode.
- Complex functions combine real operations: their parts are accurate, not
  correctly rounded.

## Validation

The tests compare the arithmetic and the elementary functions with MPFR on
random operands, cancellations, halfway cases, special values and the ends of
the exponent range, in every rounding mode: up to 1024 bits on the CPU and 512
on the GPU.
