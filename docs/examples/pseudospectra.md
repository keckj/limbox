# Pseudospectra, with Eigen

How small a singular value can a GPU compute? For the \(32 \times 32\) matrix of
this example, `double` cannot resolve values below about \(10^{-18}\): its picture
goes down to \(10^{-22}\), but only as rounding noise. `limbox::Float<4>` reaches
\(10^{-41}\) and follows the reference.

![log10 of the smallest singular value against |z|, in double, Float<4> and reference](../media/pseudospectrum_curve_light.svg#only-light)
![log10 of the smallest singular value against |z|, in double, Float<4> and reference](../media/pseudospectrum_curve_dark.svg#only-dark)

This is \(\log_{10} \sigma_{\min}(zI - A)\) along a radius, for \(T\) the Jordan
block; the reference has 120 digits and reaches 1e-82 at the smallest radius.
[The numbers](../data/pseudospectrum.csv).

## The problem

The \(\varepsilon\)-pseudospectrum of a matrix \(A\) is

\[ \Lambda_\varepsilon(A) = \{ z \in \mathbb{C} : \sigma_{\min}(zI - A) < \varepsilon \}. \]

The smallest singular value says how far \(A\) is from having \(z\) as an
eigenvalue. For a non normal matrix it is tiny in whole regions of the plane.
Here \(A = Q T Q\) is a dense matrix, with \(T\) banded Toeplitz of symbol
\(a(w) = \sum_{k \ge 1} c_k w^k\) and \(Q = I - 2 v v^{\mathsf T} / v^{\mathsf T} v\)
a Householder reflector. All its eigenvalues are zero.

## Pictures

The same kernel is compiled twice, in `double` (left) and with `Float<4>`
(right). Each contour line is two decades. In the middle, doubles only see their
own rounding errors.

![disc](../media/pseudospectrum_disc.jpg)

![limacon](../media/pseudospectrum_limacon.jpg)

![trefoil](../media/pseudospectrum_trefoil.jpg)

## How a pixel is computed

With \(zI - A = X + iY\), the kernel works on the real \(64 \times 64\) matrix

\[ B = \begin{pmatrix} X & -Y \\ Y & X \end{pmatrix}, \]

which has the same singular values, each twice. One LU decomposition, then
inverse iteration on \(B B^{\mathsf T}\):

\[ y_{k+1} = (B B^{\mathsf T})^{-1} \frac{y_k}{\|y_k\|}, \qquad \sigma_{\min} \approx \|y_{k+1}\|^{-1/2}. \]

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
./build/examples/limbox_pseudospectrum limacon 640 out.png
```

The presets are `disc`, `limacon` and `trefoil`. You can also give the matrix, as
the C++ that fills the diagonals of `T`:

```sh
./build/examples/limbox_pseudospectrum "c[1] = 1; c[3] = 0.6; c[5] = 0.5;" 640 out.png
```

Pixels are computed in batches of 16384, whose workspace takes about 1.5 GiB of
GPU memory with `Float<4>`. At 640 x 640 on an RTX 5090, compilation included, a
picture takes about 5 s in `double` and 14 s with `Float<4>`, measured on the RTX
5090 with the `limacon` preset.
