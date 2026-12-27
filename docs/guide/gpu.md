# Writing CUDA kernels

A `Float<N>` holds its limbs, exponent and sign inside the object: pass it by
value, keep arrays of it in device memory and copy them with `cudaMemcpy`. All
of limbox is `__host__ __device__`, except the decimal strings of `io.hpp`.

## One calculation per thread

\(a x_i + y_i\) at 128 bits:

```cpp
#include <limbox/limbox.hpp>

using Real = limbox::Float<4>;

__global__ void axpy(Real a, const Real* x, Real* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = limbox::fma(a, x[i], y[i]);
}
```

`fma` keeps the product exact until the addition and rounds once.
[`examples/hello.cu`](https://github.com/keckj/limbox/blob/main/examples/hello.cu)
shows allocation, launch and copy back.

## Choose the operation

- `sqr(x)` for \(x^2\).
- `mul_2exp(x, k)` for \(x\,2^k\).
- `mul_u32` and `div_u32` for integer factors.
- `sincos` when both are needed.

## Cost of the precision

Addition processes \(\mathcal{O}(N)\) limbs, multiplication
\(\mathcal{O}(N^2)\) limb products. On an RTX 5090, multiplication goes from 455
billion operations per second at 128 bits to 44 billion at 512 bits
([measurements](../performance.md)). Division, square root and the elementary
functions cost much more than a multiplication.

## Resources

Large temporaries raise the register and stack usage. The compiler reports them:

```sh
nvcc -std=c++17 -arch=native -Xptxas=-v -Iinclude kernel.cu -o app
```

If a kernel overflows its stack, check this report before raising
`cudaLimitStackSize`.

## Long computations

On a GPU with a watchdog, typically one that drives a display, a long kernel is
killed. The fractal renderer keeps each orbit in device memory and advances it
in short launches: see
[`examples/kernels.cu`](https://github.com/keckj/limbox/blob/main/examples/kernels.cu)
for the state and
[`examples/renderer.cu`](https://github.com/keckj/limbox/blob/main/examples/renderer.cu)
for the launches.
