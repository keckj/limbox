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
0.05: 100.0 % of them in `double`, 0.0 % in `Float<4>`. More steps move the limit:
the plain product fails in `Float<4>` too once the orbit is long enough.

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_lyapunov
./build/examples/limbox_lyapunov 800 out.png 60
```

At 640 pixels this takes about 80 s on an RTX 5090.
