# Eigen and NVRTC

!!! note "Development version"
    This needs the `main` branch of limbox.

## limbox as an Eigen scalar

`<limbox/eigen.hpp>` registers `Float<N>` as an Eigen scalar, for fixed size
matrices and decompositions.

```cpp
#include <limbox/eigen.hpp>
#include <limbox/limbox.hpp>
#include <Eigen/LU>

using Real = limbox::Float<4>;
using Matrix = Eigen::Matrix<Real, 6, 6>;
using Vector = Eigen::Matrix<Real, 6, 1>;

LIMBOX_HD Vector solve(const Matrix& a, const Vector& b) {
    return a.partialPivLu().solve(b);
}
```

It works with a host compiler, with `nvcc` and with NVRTC.

## Build the examples

They need the CUDA toolkit with NVRTC, libpng and
[eigen-nvrtc](https://github.com/keckj/eigen-nvrtc), a fork of Eigen that
compiles at run time.

```sh
git clone --depth 1 --branch 5.0.1-nvrtc https://github.com/keckj/eigen-nvrtc.git
cmake -S . -B build -DLIMBOX_BUILD_TESTS=OFF -DLIMBOX_EIGEN_DIR="$PWD/eigen-nvrtc"
cmake --build build --target limbox_pseudospectrum
./build/examples/limbox_pseudospectrum disc 640 disc.png
```

## Compile your own kernels at run time

NVRTC needs these options:

- `-std=c++17`,
- `-default-device`,
- the architecture of the target GPU,
- the include directories of limbox, of the CUDA toolkit (for libcu++) and, with
  Eigen, of eigen-nvrtc.

Everything except `io.hpp` compiles.
[`examples/nvrtc_program.hpp`](https://github.com/keckj/limbox/blob/main/examples/nvrtc_program.hpp)
is a complete, short compile and load helper.

## Matrix sizes on the device

Each thread needs room for its matrices and the temporaries of the
decompositions. The [pseudospectrum example](../examples/pseudospectra.md) works
on a \(64 \times 64\) matrix in a workspace in device memory, with its own LU
factorisation written with Eigen expressions, because `PartialPivLU` failed at
that size in device code. `EigenSolver` does not compile with a limbox scalar;
`RealSchur` gives the eigenvalues of a real matrix.
