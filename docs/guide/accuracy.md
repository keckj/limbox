# Accuracy and limits

## Exact operations

`add`, `sub`, `mul`, `sqr`, `div`, `sqrt`, `cbrt`, `fma`, `fms`, `mul_u32` and
`div_u32` are correctly rounded: the result is the exact value rounded in the
requested mode:

\[ \texttt{add}(x, y, \circ) = \circ(x + y), \qquad \texttt{fma}(x, y, z, \circ) = \circ(x y + z), \quad \dots \]

`floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac`, `fmin`,
`fmax`, `copysign` and `mul_2exp` are exact.

## Elementary functions

They are evaluated with 64 extra bits and rounded once. Writing \(y = f(x)\) for
the exact value and \(\hat y\) for the returned one:

- `Nearest`: \(|\hat y - y| \lesssim \tfrac12\,\mathrm{ulp}(y)\). In rare hard cases,
  very close to a midpoint, the result is the other neighbour of the exact value.
- Directed modes: the result is on the requested side of the exact value, for
  instance \(\hat y \ge y\) with `Up`, at most one unit in the last place away from
  the correctly rounded one. The two only differ when \(y\) is within about
  \(2^{-32}\) ulp of a representable number.

## Interval arithmetic

For an increasing function, \(f([a, b]) \subseteq [\,\nabla f(a),\ \Delta f(b)\,]\): round the lower bound with `Round::Down` and the upper bound with `Round::Up`:
this works with the arithmetic and with the elementary functions.

```cpp
const auto lower = limbox::exp(x, limbox::Round::Down);
const auto upper = limbox::exp(x, limbox::Round::Up);
```

limbox has no interval type: for functions that are not monotonic on the input
interval, the extrema are yours to handle.

For the arithmetic the enclosure follows from exact rounding. For the
elementary functions it relies on the error of the working value staying below
2^-32 ulp. That margin is large and the results are checked against MPFR,
including arguments chosen to sit next to a representable number.

`Float<N>` only: `FloatFloat` and complex numbers have no rounding modes, and
`from_string` always rounds to nearest (faithfully).

## Special cases

- `sin`, `cos` and `tan` return NaN for |x| >= 2^63.
- `sin`, `cos`, `tan` and `atan` do not compile above 133 limbs.
- Decimal conversions are faithful (error below one unit in the last place).

## How this is tested

Every operation is compared with MPFR on random and adversarial operands (near
cancellations, halfway cases, special values, ends of the exponent range), in
all rounding modes, on the host and on the GPU.

MPFR 4.1.0 returns some wrongly rounded square roots at 512 bits and above; the
tests compute that reference by rounding to odd at a higher precision.
