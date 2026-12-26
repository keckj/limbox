# Trusting a chaotic trajectory

The Lorenz system is the textbook case of chaos: two trajectories that differ by
a tiny amount separate exponentially, roughly like exp(0.9 t). A rounding error
is such a tiny amount. Past some time, what the computer draws still looks like
a Lorenz trajectory, but it is not the one that was asked for.

![x(t) in FloatFloat, double, 96, 128 and 192 bits](../media/lorenz.png)

| precision | stays within 1 of the reference until |
|:----------|--------------------------------------:|
| `FloatFloat` (48 bits) | t = 41 |
| `double` (53 bits) | t = 41 |
| `Float<3>` (96 bits) | t = 77 |
| `Float<4>` (128 bits) | t = 100 |
| `Float<6>` (192 bits) | beyond t = 130 |

About 2.5 bits buy one more unit of time.

<video autoplay loop muted playsinline>
<source src="../../media/lorenz.mp4" type="video/mp4">
</video>
<figcaption>double (red) and then 96 bits (blue) leave the 256 bit trajectory
(white): t = 36 to 50, then t = 72 to 86.</figcaption>

## Method

The integrator is a Taylor series method with a step of 1/64, whose order grows
with the precision (22 to 112 terms) so that the truncation error stays below
the rounding error. The 256 bit reference is checked against a run at 320 bits.
It runs on the CPU: limbox is plain C++17 there.

```sh
./build/examples/host/limbox_lorenz 130 lorenz.csv
python3 examples/host/plot_lorenz.py lorenz.csv lorenz.png lorenz.mp4
```

```cpp
--8<-- "examples/host/lorenz.cpp:28:62"
```
