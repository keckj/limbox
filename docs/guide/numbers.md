# Choosing a precision

`limbox::Float<N>` stores \(p = 32N\) significant binary digits, about

\[ d \approx p \log_{10} 2 \approx 9.63\,N \]

decimal digits: `Float<4>` has 128 bits, about 38 digits, and `Float<8>` 256
bits, about 77 digits. The precision is part of the type, and `N` is

\[ N = \left\lceil p / 32 \right\rceil \]

for at least \(p\) bits. Cancellation, ill-conditioning and repeated rounding
all eat significant digits: repeat a calculation at a higher precision and
compare the quantities that matter.

## Keep the precision of your inputs

```cpp
#include <limbox/io.hpp>
#include <limbox/limbox.hpp>

using Real = limbox::Float<4>;

Real a(0.1);                                  // the double 0.1, exactly
Real b = Real(1) / Real(10);                  // one tenth, at 128 bits
Real c = limbox::from_string<4>("0.1");       // the same, from a string
```

The literal `0.1` is rounded to 53 bits before limbox sees it. For constants,
use integer arithmetic or decimal strings.

## Change precision

```cpp
Real x(42);                       // from a signed integer
limbox::Float<8> wide(x);         // widening is exact
Real narrow(wide, limbox::Round::Up);  // narrowing rounds

double d = limbox::to_double(x);
long long n = limbox::to_int64(x);     // truncates toward zero
```

## Decimal strings

`limbox/io.hpp` converts to and from decimal, on the host.

```cpp
std::string all = limbox::to_string(x);       // enough digits to read x back
std::string some = limbox::to_string(x, 20);  // 20 significant digits

limbox::FloatFloat f = limbox::floatfloat_from_string("0.1");
```

The conversions are faithful: the error is below one unit in the last place.

## Range and special values

A finite nonzero number is

\[ x = (-1)^s\, m\, 2^e, \qquad \tfrac12 \le m < 1, \qquad |e| \le 2^{30} - 1 . \]

There are signed zeros, infinities and NaN, no subnormals and no exception
flags. `Float<N> x;` leaves the value uninitialised, like a `double`: start from
`Real::zero()`, `Real::one()` or a number.

Rounding modes and the limits of each function are in
[Accuracy and rounding](accuracy.md).
