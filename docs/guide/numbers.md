# Numbers and rounding

## `Float<N>`

`limbox::Float<N>` has `32 N` bits of mantissa, held in `N` integers of 32 bits,
a 32 bit exponent and a sign. The precision is fixed at compile time: there is
no allocation, and a value can be copied between host and device as is.

The conventions are those of MPFR: a mantissa in [0.5, 1), signed zeros,
infinities and NaN. Exponents are in [-(2^30 - 1), 2^30 - 1]. There are no
subnormals and no exception flags.

| Type | Precision | Use |
|:-----|----------:|:----|
| `Float<2>` | 64 bits | |
| `Float<3>` | 96 bits | |
| `Float<4>` | 128 bits | quadruple precision and more |
| `Float<8>` | 256 bits | |
| `Float<16>` | 512 bits | the largest size tested on the GPU |

Any `N` works for the arithmetic. The tabulated constants allow `N` up to about
128 for the elementary functions, tested up to 32.

A finite nonzero value is

\[ x = (-1)^s \; 2^{e} \sum_{i=0}^{N-1} d_i \, 2^{32 (i - N)}, \qquad \tfrac12 \le |x|\,2^{-e} < 1 . \]

## Construction and conversion

```cpp
using Real = limbox::Float<4>;
Real a(0.1);                       // the double 0.1, exactly
Real b(42);                        // an integer
limbox::Float<8> c(a);             // widening is exact
Real d(c, limbox::Round::Up);      // narrowing rounds
double x = limbox::to_double(d);
long long n = limbox::to_int64(d);
```

To get the decimal number 0.1 at full precision, divide (`Real(1) / Real(10)`)
or [read it from a string](io.md).

## Rounding modes

Operators round to nearest. A rounding \(\circ\) to \(p = 32N\) bits satisfies,
for a result \(r\) in range,

\[ \circ(r) = r\,(1 + \delta), \qquad |\delta| \le \begin{cases} 2^{-p} & \text{to nearest,}\\ 2^{1-p} & \text{directed.} \end{cases} \]

The named functions take an optional mode:

```cpp
auto z = limbox::div(x, y, limbox::Round::Down);
```

| `limbox::Round` | MPFR |
|:----------------|:-----|
| `Nearest` (ties to even) | `MPFR_RNDN` |
| `TowardZero` | `MPFR_RNDZ` |
| `Up` | `MPFR_RNDU` |
| `Down` | `MPFR_RNDD` |
| `Away` | `MPFR_RNDA` |
