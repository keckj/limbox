# Wilkinson's polynomial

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

Below the rounding of doubles, \(1.1 \times 10^{-16}\), the perturbation vanishes
in `double`: the samples are identical and the left side draws the 30 roots of
the rounded polynomial, a closed curve of the complex plane. The still picture
is at \(\varepsilon = 10^{-22}\), where that is what the left side shows. On the
right, `limbox::Float<4>` keeps the small roots on the integers, while the middle
ones fan out into short spikes.

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_wilkinson
./build/examples/limbox_wilkinson wilkinson.mp4 240 4096
```
