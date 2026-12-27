# limbox

[![host tests](https://github.com/keckj/limbox/actions/workflows/host-tests.yml/badge.svg)](https://github.com/keckj/limbox/actions/workflows/host-tests.yml)
[![release](https://img.shields.io/github/v/release/keckj/limbox)](https://github.com/keckj/limbox/releases/latest)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Header-only multiprecision floating point arithmetic for CUDA and C++17.

Use `limbox::Float<N>` when a calculation needs more than the 53 bits of
`double`. A value holds `32 * N` significant bits, the precision is fixed at
compile time and nothing is allocated. The same code runs on the CPU and inside
CUDA kernels.

**[Getting started](https://keckj.github.io/limbox/getting-started/)** |
**[Documentation](https://keckj.github.io/limbox/)** |
**[API](https://keckj.github.io/limbox/api/)** |
**[Performance](https://keckj.github.io/limbox/performance/)**

![The same fractal in double precision and at 192 bits](docs/double_vs_limbox.jpg)

The same region of $z_{n+1} = e^{z_n} + c$, $3.5 \times 10^{-31}$ wide. In
`double` (left) neighbouring pixels have identical coordinates; with `Float<6>`
(right) they stay distinct.

## Try it

```sh
git clone https://github.com/keckj/limbox.git && cd limbox
nvcc -std=c++17 -arch=native -Iinclude examples/hello.cu -o hello && ./hello
```

It computes the square root of 2 on the GPU, at 192 bits:

```text
1.4142135623730950488016887242096980785696718753769e0
```

Without a GPU, any C++17 compiler will do:

```sh
c++ -O2 -std=c++17 -Iinclude examples/host/pitfalls.cpp -o pitfalls && ./pitfalls
```

In your own project, add `include/` to the include path, or with CMake:

```cmake
add_subdirectory(limbox)
target_link_libraries(app PRIVATE limbox::limbox)
```

## In a kernel

Adding $2^{-100}$ to 1 loses the increment in `double`. At 128 bits it survives:

```cpp
#include <limbox/limbox.hpp>

using Real = limbox::Float<4>;  // 128 bits

__global__ void recover(const Real* dx, Real* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (Real(1) + dx[i]) - Real(1);
}
```

## What is available

- `Float<N>`: correctly rounded `+ - * /`, `sqrt`, `cbrt` and fused
  multiply-add, five rounding modes, signed zeros, infinities and NaN.
- Exponentials, logarithms, trigonometric and hyperbolic functions, their
  inverses and powers.
- `Complex<T>`, and `FloatFloat`, a fast 48 bit pair of floats.
- Decimal input and output on the CPU.
- On `main`, not yet released: Eigen and NVRTC support.

[Choosing a precision](https://keckj.github.io/limbox/guide/numbers/) |
[Accuracy and limits](https://keckj.github.io/limbox/guide/accuracy/)

## Performance

On an RTX 5090, 455 billion 128 bit multiplications per second across
independent threads.
[Curves, comparisons and benchmarks](https://keckj.github.io/limbox/performance/).

## Examples

- [Ray marching the Mandelbulb, down to 1e-18](https://keckj.github.io/limbox/examples/raymarch/)
- [Deep fractal zooms](https://keckj.github.io/limbox/examples/fractals/)
- [Pseudospectra with Eigen](https://keckj.github.io/limbox/examples/pseudospectra/)
- [The Lorenz system at five precisions](https://keckj.github.io/limbox/examples/lorenz/)

[All examples](https://keckj.github.io/limbox/examples/) |
[Building and testing](https://keckj.github.io/limbox/development/) |
[Changelog](CHANGELOG.md)

## License

[MIT](LICENSE)
