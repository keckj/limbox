# Four more examples with Eigen

Each program compiles its kernel at run time with NVRTC and
[eigen-nvrtc](https://github.com/keckj/eigen-nvrtc), once in `double` and once
with a limbox scalar, so that Eigen's solvers run unchanged in both.

```sh
git clone --depth 1 --branch 5.0.1-nvrtc https://github.com/keckj/eigen-nvrtc.git
cmake -S . -B build -DLIMBOX_EIGEN_DIR=$PWD/eigen-nvrtc
cmake --build build
```

## Wilkinson's polynomial

The roots of \(p(x) = \prod_{k=1}^{30} (x - k)\) are famously sensitive to its
coefficients. Here each coefficient gets its own relative perturbation,

\[ \tilde a_k = a_k (1 + \varepsilon u_k), \qquad u_k \in [-1, 1], \]

and the roots of 4096 such polynomials are superposed. They are the eigenvalues
of the companion matrix, balanced, then reduced by `Eigen::RealSchur`. The video
takes \(\varepsilon\) from \(10^{-32}\) to \(10^{-12}\), `double` on the left and
`limbox::Float<4>` on the right. The ticks are the integers 1 to 30.

<video controls loop muted playsinline preload="metadata">
<source src="../../media/wilkinson.mp4" type="video/mp4">
</video>

While \(\varepsilon\) is below the rounding of doubles, \(1.1 \times 10^{-16}\),
the perturbation does not exist on the left: all the samples give the same
roots, and they are wrong, on an egg in the complex plane. On the right the
roots sit on the integers, then spread as \(\varepsilon\) grows. Once the
perturbation is larger than the rounding, the two sides agree.

```sh
./build/examples/limbox_wilkinson wilkinson.mp4 240 4096
```

## Newton on your own equations

You type two equations in \(x\) and \(y\). They are pasted into the kernel,
differentiated by forward mode dual numbers, and each step of Newton's method
solves

\[ J(x, y) \begin{pmatrix} \delta x \\ \delta y \end{pmatrix} = - \begin{pmatrix} f \\ g \end{pmatrix} \]

with `partialPivLu`. The colour is the root reached, its shade the number of
iterations. Here \(f + i g = (x + iy)^3 - 1\), `double` left, `Float<4>` right:

![Newton basins of the cube roots of one](../media/newton_cubic.jpg)

`--deep 20` looks for a border between two basins and zooms on it, to a window
\(6 \times 10^{-20}\) wide. Neighbouring pixels are then closer than two
consecutive doubles:

![The same border at width 6e-20: uniform in double, a fractal in Float<4>](../media/newton_deep.jpg)

```sh
./build/examples/limbox_newton_system cubic 800 out.png
./build/examples/limbox_newton_system "f = x*x + y*y - 4; g = x*y - 1;" 800 out.png
./build/examples/limbox_newton_system "f = x*x*x - 3*x*y*y - 1; g = 3*x*x*y - y*y*y;" --deep 20
```

## The flip map of a triple pendulum

Each pixel is a pair of initial angles, the last two masses starting at the same
angle. The kernel integrates the motion with RK4, solving the \(3 \times 3\)
mass matrix with `ldlt`, and keeps the time of the first flip, up to 30 s. Dark
pixels never flip.

![Flip times, double on the left and Float<3> on the right](../media/pendulum.jpg)

Here precision makes almost no difference: the flip time changes on 0.02 % of
the pixels. In 30 s the trajectories do not diverge enough for the rounding of
doubles to show. It is an example of Eigen on a chaotic system, not of a need
for more bits.

```sh
./build/examples/limbox_pendulum 640 out.png 30
```

## Lyapunov exponents

Three logistic maps are coupled, their parameter alternating between \(a\) and
\(b\) in the order AABAB. The exponents come from the product of the Jacobians,
\(M = J_n \cdots J_1 = QR\):

\[ \lambda_i \approx \frac{1}{n} \log |R_{ii}|. \]

The textbook method factors at every step, because the plain product loses its
small directions. The picture shows the smallest exponent after 60 steps, with a
level line every 0.25: the plain product in `double` (left), the plain product
in `limbox::Float<4>` (middle), and the reference with a
`Eigen::HouseholderQR` at every step (right).

![Smallest Lyapunov exponent: naive double, naive Float<4>, reference](../media/lyapunov.jpg)

On the left the smallest exponent is off by more than 0.05 on every pixel; in
the middle, on none. More bits only move the limit: with enough steps the plain
product fails in `Float<4>` too.

```sh
./build/examples/limbox_lyapunov 800 out.png 60
```
