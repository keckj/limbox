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

While \(\varepsilon\) is below the rounding of doubles, \(1.1 \times 10^{-16}\),
the perturbation does not exist on the left: all the samples give the same
roots, and they are wrong, on a closed curve of the complex plane. On the right
the roots sit on the integers, then spread as \(\varepsilon\) grows. Once the
perturbation is larger than the rounding, the two sides agree.

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_wilkinson
./build/examples/limbox_wilkinson wilkinson.mp4 240 4096
```
