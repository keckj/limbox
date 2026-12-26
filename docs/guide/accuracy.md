# Accuracy and limits

## Exact operations

`add`, `sub`, `mul`, `sqr`, `div`, `sqrt`, `cbrt`, `fma`, `fms`, `mul_u32` and
`div_u32` are correctly rounded: the result is the exact value rounded in the
requested mode. `floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac`, `fmin`,
`fmax`, `copysign` and `mul_2exp` are exact.

## Elementary functions

They are evaluated with 64 extra bits and rounded once. **They are not proven
correctly rounded.**

- `Nearest`: in rare hard cases the error can reach about half a unit in the
  last place.
- Directed modes (`Up`, `Down`, `TowardZero`, `Away`): the result is on the
  requested side of the exact value, at most one unit in the last place away
  from the correctly rounded one. The two only differ when the exact value is
  within about 2^-32 ulp of a representable number.

## Interval arithmetic

Round the lower bound with `Round::Down` and the upper bound with `Round::Up`:
this works with the arithmetic and with the elementary functions.

```cpp
const auto lower = limbox::exp(x, limbox::Round::Down);
const auto upper = limbox::exp(x, limbox::Round::Up);
```

limbox has no interval type: for functions that are not monotonic on the input
interval, the extrema are yours to handle.

For the arithmetic the enclosure follows from exact rounding. For the
elementary functions it relies on the error of the working value staying below
2^-32 ulp. This is [proven on paper](proof.md) for every precision up to 133
limbs, assuming the arithmetic is exactly rounded (tested against MPFR, not
proven). It is not a machine checked proof.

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
