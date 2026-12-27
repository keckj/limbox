# FloatFloat, 48 bits

`limbox::FloatFloat` represents a number as the sum of two floats,

\[ x = x_{\text{hi}} + x_{\text{lo}}, \qquad |x_{\text{lo}}| \le \tfrac12\,\mathrm{ulp}(x_{\text{hi}}), \]

with about 48 significant bits and the exponent range of `float`. It uses FP32
and integers only, which matters on a consumer GPU, where FP64 runs at 1/64 of
the FP32 rate. On an RTX 5090 it multiplies 2.3 times as fast as `double`,
divides 9.3 times as fast and takes square roots 10.8 times as fast.

![Throughput of FloatFloat, double and Float<2> on an RTX 5090](../media/perf_floatfloat_light.svg#only-light)
![Throughput of FloatFloat, double and Float<2> on an RTX 5090](../media/perf_floatfloat_dark.svg#only-dark)

[The numbers](../data/floatfloat.csv). For more precision than `double`, use
`Float<2>` or wider.

It has the operators, comparisons, integer roundings, elementary functions,
`Complex<FloatFloat>` and decimal conversion. See the
[API](../api.md#floatfloat) for what differs from `Float<N>`.

## Accuracy

With \(u = 2^{-48}\), the computed result \(\hat r\) of an operation whose exact
result is \(r\) satisfies

\[ \left| \frac{\hat r - r}{r} \right| \le
\begin{cases}
3.01\,u & \text{addition and subtraction,} \\
5\,u & \text{multiplication,} \\
16\,u & \text{division,} \\
\tfrac{25}{8}\,u & \text{square root.}
\end{cases} \]

Full precision needs a result above \(2^{-100}\) in magnitude, without
overflow. For the elementary functions the largest error observed against MPFR
on random arguments is below \(7u\), except `pow`, whose error grows with
\(|y \log x|\) (\(70u\) for \(x, y < 10\)).

There are no rounding modes. The arithmetic gives the same bits on the host and
on the GPU; the elementary functions can differ.

!!! warning "Compilation"
    The host must round to nearest and evaluate floats in single precision
    (`FLT_EVAL_METHOD == 0`), without `-ffast-math`. Do not compile CUDA code
    with `-use_fast_math`.
