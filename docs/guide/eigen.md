# Eigen and NVRTC

## limbox as an Eigen scalar

`<limbox/eigen.hpp>` provides `NumTraits` for `limbox::Float<N>`, so that
Eigen's fixed size matrices and decompositions take it as their scalar:

```cpp
#include <limbox/eigen.hpp>
#include <limbox/limbox.hpp>
#include <Eigen/LU>

using Real = limbox::Float<4>;
using Matrix = Eigen::Matrix<Real, 6, 6>;
using Vector = Eigen::Matrix<Real, 6, 1>;

__host__ __device__ Vector solve(const Matrix& a, const Vector& b) {
    return a.partialPivLu().solve(b);
}
```

It works with a host compiler, with nvcc and with NVRTC.

!!! note
    Eigen support is on the `main` branch and not yet part of a release.

## Compiling a kernel at run time

Eigen itself does not compile under NVRTC.
[eigen-nvrtc](https://github.com/keckj/eigen-nvrtc) is a fork that does. limbox
compiles under NVRTC as it is, except `io.hpp` (decimal strings), which is for
the host and nvcc.

NVRTC needs `-default-device`, the C++17 standard, and three include
directories: `limbox/include`, eigen-nvrtc and the CUDA toolkit's `include`
(for libcu++). [`examples/nvrtc_program.hpp`](https://github.com/keckj/limbox/blob/main/examples/nvrtc_program.hpp)
is a complete, short compile and load helper.

## The examples

```sh
git clone --depth 1 --branch 5.0.1-nvrtc https://github.com/keckj/eigen-nvrtc.git
cmake -S . -B build -DLIMBOX_EIGEN_DIR=$PWD/eigen-nvrtc
cmake --build build
```

See [pseudospectra](../examples/pseudospectra.md) and
[four more](../examples/eigen.md).

## Limits met so far

- Keep the matrices small: each thread holds its own on the stack. In device
  code `PartialPivLU` crashed at 64 x 64.
- `EigenSolver` does not compile with a limbox scalar: it needs
  `complex<Scalar>` from libcu++. `RealSchur` gives the eigenvalues of a real
  matrix without it.
