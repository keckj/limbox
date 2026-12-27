# Lyapunov exponents

Three logistic maps are coupled, their parameter alternating between \(a\) and
\(b\) in the order AABAB. The exponents come from the product of the Jacobians,
\(M = J_n \cdots J_1 = QR\):

\[ \lambda_i \approx \frac{1}{n} \log |R_{ii}|. \]

The textbook method factors at every step, because the plain product loses its
small directions. The picture shows the smallest exponent after 60 steps, with a
level line every 0.25: the plain product in `double` (left), the plain product in
`limbox::Float<4>` (middle), and the reference in `double` with an
`Eigen::HouseholderQR` at every step (right).

![Smallest Lyapunov exponent: plain double, plain Float<4>, reference](../media/lyapunov.jpg)

The program compares each plain product with the factored reference of the same
precision, and counts the pixels where the smallest exponent is off by more than
0.05: all of them in `double`, none in `Float<4>`, to the printed tenth of a
percent. More bits move the limit: with enough steps the plain product fails in
`Float<4>` too.

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_lyapunov
./build/examples/limbox_lyapunov 800 out.png 60
```
