# Lorenz trajectories

The Lorenz system, the textbook case of chaos:

\[ \dot x = \sigma (y - x), \qquad \dot y = x (\rho - z) - y, \qquad \dot z = x y - \beta z . \]

From \((1, 1, 1)\), the `double` solution stays within 1 of the reference up to
\(t \approx 41\), 128 bits up to \(t = 100\), and 192 bits past the end of the
experiment, \(t = 130\).

![Time for which each precision stays within 1 of the reference](../media/lorenz_horizon_light.svg#only-light)
![Time for which each precision stays within 1 of the reference](../media/lorenz_horizon_dark.svg#only-dark)

Two trajectories that differ by a tiny amount separate exponentially,
\(\|\delta(t)\| \approx \|\delta(0)\|\, e^{\lambda t}\) with \(\lambda \approx 0.9\). A
rounding error is such an amount, \(2^{-p}\) with \(p\) bits, so the agreement
time grows linearly with the precision,

\[ t^\star \approx \frac{p \ln 2}{\lambda} . \]

Here, 32 more bits buy about 25 time units. Past \(t^\star\), the computer still
draws a Lorenz trajectory, but not the one that was asked for.

![x(t) in FloatFloat, double, 96, 128 and 192 bits](../media/lorenz.png)

<video controls loop muted playsinline preload="metadata">
<source src="../../media/lorenz.mp4" type="video/mp4">
</video>
<figcaption>double (red) and then 96 bits (blue) leave the 256 bit trajectory
(white): t = 36 to 50, then t = 72 to 86.</figcaption>

## Method and run

A Taylor series method with a step of 1/64, whose order grows with the precision
(22 to 112 terms) so that the truncation error stays below the rounding error.
The 256 bit reference is checked against a run at 320 bits. It runs on the CPU:
limbox is plain C++17 there. The source is
[`examples/host/lorenz.cpp`](https://github.com/keckj/limbox/blob/main/examples/host/lorenz.cpp).

```sh
cmake --build build --target limbox_lorenz
./build/examples/host/limbox_lorenz 130 lorenz.csv
python3 examples/host/plot_lorenz.py lorenz.csv lorenz.png lorenz.mp4
```

The plot needs NumPy, SciPy, Matplotlib and FFmpeg.
