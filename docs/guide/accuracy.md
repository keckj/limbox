# Accuracy and limits

## Exact operations

`add`, `sub`, `mul`, `sqr`, `div`, `sqrt`, `cbrt`, `fma`, `fms`, `mul_u32` and
`div_u32` are correctly rounded: the result is the exact value rounded in the
requested mode. `floor`, `ceil`, `round`, `roundeven`, `trunc`, `frac`, `fmin`,
`fmax`, `copysign` and `mul_2exp` are exact.

## Elementary functions

They are evaluated with 64 extra bits and rounded once. **They are not proven
correctly rounded**:

- in rare hard cases the error can reach about half a unit in the last place in
  `Nearest`;
- in directed modes the error stays within one unit, but the result can be on
  the wrong side of the exact value when that value is extremely close to a
  representable number (for instance `exp` of a tiny argument).

!!! warning
    Do not build interval arithmetic on the elementary functions.

## Special cases

- `hypot`, `pow`, `pow_int`, `exp10` and `log10` can have exact results: a value
  within 2^-40 ulp of a representable number is taken to be that number.
- `sin`, `cos` and `tan` return NaN for |x| >= 2^63.
- Decimal conversions are faithful (error below one unit in the last place).

## How this is tested

Every operation is compared with MPFR on random and adversarial operands (near
cancellations, halfway cases, special values, ends of the exponent range), in
all rounding modes, on the host and on the GPU.

MPFR 4.1.0 returns some wrongly rounded square roots at 512 bits and above; the
tests compute that reference by rounding to odd at a higher precision.
