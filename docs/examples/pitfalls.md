# Cancellation and ill-conditioning

Three classic computations where rounding ruins the result, run at increasing
precisions by [`examples/host/pitfalls.cpp`](https://github.com/keckj/limbox/blob/main/examples/host/pitfalls.cpp):

```text
precision              Rump   Muller u80   Hilbert 20
exact             -0.827396     5.000000            0
FloatFloat     -5.66684e+22   100.000000         71.9
double         -1.18059e+21   100.000000         58.5
96 bits              1.1726   100.000000      0.00646
128 bits          -0.827396   100.000000      2.4e-11
192 bits          -0.827396   100.000000     6.15e-31
256 bits          -0.827396   100.000000     4.63e-51
512 bits          -0.827396     5.000000       8e-127
```

## Rump: cancellation

Terms of size \(10^{36}\) cancel almost exactly, at \(a = 77617\), \(b = 33096\):

\[ f(a, b) = 333.75\, b^6 + a^2 (11 a^2 b^2 - b^6 - 121 b^4 - 2) + 5.5\, b^8 + \frac{a}{2b} = -\frac{54767}{66192}. \]

## Muller: an unstable recurrence

\[ u_{n+1} = 108 - \frac{815 - 1500 / u_{n-1}}{u_n}, \qquad u_0 = 4, \quad u_1 = 4.25 . \]

It tends to 5, but a rounding error sends it to 100: at step 80, 256 bits have
already left, 512 bits have not yet.

## Hilbert: an ill-conditioned system

Solve \(H x = b\) by elimination, with \(H_{ij} = 1 / (i + j - 1)\) of order 20 and
\(b\) such that \(x = (1, \dots, 1)\). The column is \(\max_i |x_i - 1|\). The
condition number grows like \(\kappa(H_n) \sim e^{3.5 n}\).

## In your own computation

Run it at two precisions and compare the quantity you care about, a residual or
a known invariant. A higher precision does not repair an unstable recurrence or
an ill-conditioned problem, it pushes the failure further.

```sh
c++ -O2 -std=c++17 -Iinclude examples/host/pitfalls.cpp -o pitfalls
./pitfalls
```
