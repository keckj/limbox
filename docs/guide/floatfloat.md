# FloatFloat, 48 bits

A gaming GPU runs FP64 at 1/64 of its FP32 rate. `limbox::FloatFloat`, an
unevaluated sum of two floats,

\[ x = x_{\text{hi}} + x_{\text{lo}}, \qquad |x_{\text{lo}}| \le \tfrac12\,\mathrm{ulp}(x_{\text{hi}}), \]

gives about 48 bits (against 53 for `double`) using FP32 and integers only:

![Throughput of FloatFloat, double and Float<2> on an RTX 5090](../media/perf_floatfloat_light.svg#only-light)
![Throughput of FloatFloat, double and Float<2> on an RTX 5090](../media/perf_floatfloat_dark.svg#only-dark)

[The numbers](../data/floatfloat.csv).

It has the functions listed above for `Float<N>` (arithmetic, rounding to
integers, elementary functions, `Complex<FloatFloat>`, decimal conversions with
`to_string` and `floatfloat_from_string`), but it is not an MPFR number:

- the exponent range is that of `float`, and the full precision needs a result
  above \(2^{-100}\);
- there are no rounding modes and no correct rounding. With
  \(u = 2^{-48}\), the computed result is \(\hat r = r\,(1 + \delta)\) with proven bounds:

    | operation | add, sub | mul | div | sqrt |
    |:--|:-:|:-:|:-:|:-:|
    | \(\lvert\delta\rvert \le\) | \(3.01\,u\) | \(5\,u\) | \(16\,u\) | \(\tfrac{25}{8}\,u\) |

    For the elementary functions, the largest error observed against MPFR on
    random arguments is below \(7u\), except `pow`, whose error grows with
    \(|y \log x|\) (\(70u\) for \(x, y < 10\));

- the arithmetic gives the same bits on the host and on the GPU, the elementary
  functions need not.

Do not compile with `-use_fast_math`.
