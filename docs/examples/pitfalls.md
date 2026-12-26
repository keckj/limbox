# When double is completely wrong

Not "slightly inaccurate": every printed digit is false. `limbox_pitfalls` runs
three classic computations at increasing precisions.

```text
precision              Rump   Muller u80   Hilbert 20
exact             -0.827396     5.000000            0
FloatFloat     -5.66684e+22   100.000000         71.9
double         -1.18059e+21   100.000000         36.8
96 bits              1.1726   100.000000      0.00646
128 bits          -0.827396   100.000000      2.4e-11
192 bits          -0.827396   100.000000     6.15e-31
256 bits          -0.827396   100.000000     4.63e-51
512 bits          -0.827396     5.000000       8e-127
```

## Rump

Terms of size \(10^{36}\) cancel almost exactly, at \(a = 77617\), \(b = 33096\):

\[ f(a, b) = 333.75\, b^6 + a^2 (11 a^2 b^2 - b^6 - 121 b^4 - 2) + 5.5\, b^8 + \frac{a}{2b} . \]

## Muller

\[ u_{n+1} = 108 - \frac{815 - 1500 / u_{n-1}}{u_n}, \qquad u_0 = 4, \quad u_1 = 4.25 . \]

It tends to 5, but any rounding error sends it to 100 instead: by step 80 only
512 bits still see the true limit.

## Hilbert

Solve \(H x = b\) by elimination, with \(H_{ij} = 1 / (i + j - 1)\) of order 20 and
\(b\) such that \(x = (1, \dots, 1)\). The column is \(\max_i |x_i - 1|\). The condition
number grows like \(\kappa(H_n) \sim e^{3.5 n}\).

A higher precision does not repair an unstable algorithm, it only pushes the
failure further. It is a good way to find out that an algorithm is unstable.

```sh
./build/examples/host/limbox_pitfalls
```
