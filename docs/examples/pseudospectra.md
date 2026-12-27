# Pseudospectra, with Eigen and NVRTC

The \(\varepsilon\)-pseudospectrum of a matrix \(A\) is

\[ \Lambda_\varepsilon(A) = \{ z \in \mathbb{C} : \sigma_{\min}(zI - A) < \varepsilon \}. \]

The smallest singular value says how far \(A\) is from having \(z\) as an
eigenvalue. For a non normal matrix it is tiny in whole regions of the plane,
far below what doubles resolve.

Here \(A = Q T Q\) is a dense \(32 \times 32\) matrix, with \(T\) banded Toeplitz of
symbol \(a(w) = \sum_{k \ge 1} c_k w^k\) and \(Q = I - 2 v v^{\mathsf T} / v^{\mathsf T} v\) a
Householder reflector. All its eigenvalues are zero.

## How a pixel is computed

With \(zI - A = X + iY\), the kernel works on the real \(64 \times 64\) matrix

\[ B = \begin{pmatrix} X & -Y \\ Y & X \end{pmatrix}, \]

which has the same singular values, each twice. One LU decomposition, then
inverse iteration on \(B B^{\mathsf T}\):

\[ y_{k+1} = (B B^{\mathsf T})^{-1} \frac{y_k}{\|y_k\|}, \qquad \sigma_{\min} \approx \|y_{k+1}\|^{-1/2}. \]

## Pictures

The same kernel is compiled twice, in `double` (left) and with
`limbox::Float<4>` (right). Each contour line is two decades.

![disc](../media/pseudospectrum_disc.jpg)

![limacon](../media/pseudospectrum_limacon.jpg)

![trefoil](../media/pseudospectrum_trefoil.jpg)

In the middle, doubles only see their own rounding errors, around
\(10^{-18}\). `Float<4>` follows the levels down to about \(10^{-40}\), where 128 bits
run out in turn. Along a radius, for \(T\) the Jordan block:

![log10 of the smallest singular value against |z|, in double, Float<4> and reference](../media/pseudospectrum_curve_light.svg#only-light)
![log10 of the smallest singular value against |z|, in double, Float<4> and reference](../media/pseudospectrum_curve_dark.svg#only-dark)

[The numbers](../data/pseudospectrum.csv).

At 640 x 640 on an RTX 5090, compilation included: about 4 s in double, 9 to
17 s with `Float<4>`.

## Run it

The kernel is compiled at run time, with
[eigen-nvrtc](https://github.com/keckj/eigen-nvrtc), an Eigen that NVRTC accepts.

```sh
git clone --depth 1 --branch 5.0.1-nvrtc https://github.com/keckj/eigen-nvrtc.git
cmake -S . -B build -DLIMBOX_EIGEN_DIR=$PWD/eigen-nvrtc
cmake --build build --target limbox_pseudospectrum
./build/examples/limbox_pseudospectrum limacon 640 out.png
```

The presets are `disc`, `limacon` and `trefoil`. You can also give the matrix
itself, as the C++ that fills the diagonals of `T`:

```sh
./build/examples/limbox_pseudospectrum "c[1] = 1; c[3] = 0.6; c[5] = 0.5;" 640 out.png
```

## limbox as an Eigen scalar

`<limbox/eigen.hpp>` provides `NumTraits`, so that
`Eigen::Matrix<limbox::Float<4>, 6, 6>` works, with nvcc, a host compiler or
NVRTC. Under NVRTC everything in `<limbox/limbox.hpp>` compiles; `io.hpp`
(decimal strings) is host and nvcc only.

On the GPU, keep the matrices small. The example does its own LU decomposition
with Eigen expressions: `PartialPivLU` crashed at 64 x 64 in device code.
