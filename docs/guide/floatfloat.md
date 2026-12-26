# FloatFloat, 48 bits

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
