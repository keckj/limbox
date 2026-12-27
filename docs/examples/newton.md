# Newton on your own equations

You type two equations in \(x\) and \(y\). They are pasted into the kernel,
differentiated by forward mode dual numbers, and each step of Newton's method
solves

\[ J(x, y) \begin{pmatrix} \delta x \\ \delta y \end{pmatrix} = - \begin{pmatrix} f \\ g \end{pmatrix} \]

with Eigen's `partialPivLu`. The colour is the root reached, its shade the number
of iterations. Here \(f + i g = (x + iy)^3 - 1\), `double` left, `Float<4>`
right:

![Newton basins of the cube roots of one](../media/newton_cubic.jpg)

`--deep 20` looks for a border between two basins and zooms on it, to a window
\(6 \times 10^{-20}\) wide. Neighbouring pixels are then closer than two
consecutive doubles:

![The same border at width 6e-20: uniform in double, a fractal in Float<4>](../media/newton_deep.jpg)

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_newton_system
./build/examples/limbox_newton_system cubic 800 out.png
./build/examples/limbox_newton_system "f = x*x + y*y - 4; g = x*y - 1;" 800 out.png
./build/examples/limbox_newton_system "f = x*x*x - 3*x*y*y - 1; g = 3*x*x*y - y*y*y;" --deep 20
```
