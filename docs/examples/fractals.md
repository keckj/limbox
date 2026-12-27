# Gallery of fractals

Each image is drawn by [`limbox_render`](viewer.md), for instance
`./build/examples/limbox_render --deep 5 --size 960x540 --out exp.png`.

Every pixel is iterated at full precision. Deep zoomers for the Mandelbrot set
usually avoid that with *perturbation theory*; with divisions, exponentials or
trigonometric functions it becomes delicate or is simply not implemented.

For each formula: the whole set, then a view about 31 orders of magnitude
deeper, past the reach of double precision. The coordinates are in
[`examples/presets.hpp`](https://github.com/keckj/limbox/blob/main/examples/presets.hpp).

## Mandelbrot

\[ z_{n+1} = z_n^2 + c \]

The reference case.

| whole set | 1e-31, `--deep 0` |
|:-:|:-:|
| ![mandelbrot](../media/home_mandelbrot.jpg) | ![mandelbrot at 1e-31](../media/deep_mandelbrot.jpg) |

## Newton

Newton's method on \(z^3 - 1\):

\[ z_{n+1} = z_n - \frac{z_n^3 - 1}{3 z_n^2} \]

| whole set | 1e-31, `--deep 1` |
|:-:|:-:|
| ![newton](../media/home_newton.jpg) | ![newton at 1e-31](../media/deep_newton.jpg) |

## Nova

\[ z_{n+1} = z_n - \frac{z_n^3 - 1}{3 z_n^2} + c \]

| whole set | 1e-31, `--deep 2` |
|:-:|:-:|
| ![nova](../media/home_nova.jpg) | ![nova at 1e-31](../media/deep_nova.jpg) |

## Magnet

\[ z_{n+1} = \left( \frac{z_n^2 + c - 1}{2 z_n + c - 2} \right)^{2} \]

| whole set | 1e-31, `--deep 3` |
|:-:|:-:|
| ![magnet](../media/home_magnet.jpg) | ![magnet at 1e-31](../media/deep_magnet.jpg) |

## Collatz

The \(3n + 1\) map on the complex plane:

\[ z_{n+1} = \tfrac14 \left( 2 + 7 z_n - (2 + 5 z_n) \cos \pi z_n \right) \]

| whole set | 1e-31, `--deep 4` |
|:-:|:-:|
| ![collatz](../media/home_collatz.jpg) | ![collatz at 1e-31](../media/deep_collatz.jpg) |

## Exponential

\[ z_{n+1} = e^{z_n} + c \]

| whole set | 1e-31, `--deep 5` |
|:-:|:-:|
| ![exponential](../media/home_exponential.jpg) | ![exponential at 1e-31](../media/deep_exponential.jpg) |

## Sine

Julia set of \((1 + 0.4i) \sin z\).

| whole set | 1e-31, `--deep 6` |
|:-:|:-:|
| ![sine](../media/home_sine.jpg) | ![sine at 1e-31](../media/deep_sine.jpg) |

## Tetration

The power tower \(c^{c^{c^{\cdot^{\cdot}}}}\): \(z_{n+1} = e^{z_n \log c}\).

| whole set | 1e-31, `--deep 8` |
|:-:|:-:|
| ![tetration](../media/home_tetration.jpg) | ![tetration at 1e-31](../media/deep_tetration.jpg) |

## McMullen

Julia set of \(z^2 - 1 / (16 z^2)\).

| whole set | 1e-31, `--deep 9` |
|:-:|:-:|
| ![mcmullen](../media/home_mcmullen.jpg) | ![mcmullen at 1e-31](../media/deep_mcmullen.jpg) |

## Flower

Newton's method on \(z^8 + 15 z^4 - 16\), one hue per root.

| whole set | 1e-31, `--deep 10` |
|:-:|:-:|
| ![flower](../media/home_flower.jpg) | ![flower at 1e-31](../media/deep_flower.jpg) |

## Jump

A discontinuous map: the sign of \(\mathrm{Re}\, z\) moves the point before it
is squared, which tears the set along straight cuts, at every scale.

\[ z_0 = 0, \qquad z_{n+1} = \begin{cases} (z_n + 1)^2 + c & \mathrm{Re}\, z_n < 0, \\ (z_n - 1)^2 + c & \mathrm{Re}\, z_n \ge 0. \end{cases} \]

| whole set | 1e-31, `--deep 11` |
|:-:|:-:|
| ![jump](../media/home_jump.jpg) | ![jump at 1e-31](../media/deep_jump.jpg) |

## Mandelbox slice

The plane \(z = 0\) of the [Mandelbox](raymarch.md): a box fold and a sphere fold,
two piecewise definitions per iteration.

| whole set | 1e-31, `--deep 12` |
|:-:|:-:|
| ![mandelbox](../media/home_mandelbox.jpg) | ![mandelbox at 1e-31](../media/deep_mandelbox.jpg) |

## Nova at 1e-100

384 bits, `--deep 7`.

![nova at 1e-100](../media/deep_nova_100.jpg)
