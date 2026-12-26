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

- **Rump** evaluates a polynomial in two variables whose terms of size 1e36
  cancel almost exactly.
- **Muller** iterates u(n+1) = 108 - (815 - 1500 / u(n-1)) / u(n) from 4 and
  4.25. It tends to 5, but any rounding error sends it to 100 instead: by step
  80 only 512 bits still see the true limit.
- **Hilbert** solves a linear system of order 20 by elimination; the column is
  the largest error on a solution made of ones.

A higher precision does not repair an unstable algorithm, it only pushes the
failure further. It is a good way to find out that an algorithm is unstable.

```sh
./build/examples/host/limbox_pitfalls
```
