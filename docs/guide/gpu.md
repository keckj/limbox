# On the GPU

Every function is `__host__ __device__`, and a `Float<N>` is a plain structure:
pass it to a kernel by value or through device memory.

## Cost of the operations

A multiplication costs about `N^2` integer multiplications, an addition about
`N`. Division and square root are several times slower than a multiplication,
and the elementary functions slower still: see the [measurements](../performance.md).

- Prefer `sqr(x)` to `x * x`, and `mul_2exp(x, k)` to a multiplication by a
  power of two.
- `mul_u32` and `div_u32` are much cheaper than a general operation.
- Only FP32 and integer arithmetic matter for speed: the few FP64 operations
  left are estimates, not the computation itself.

## Long computations

A GPU that drives a display is reset when a kernel runs for too long. Cut long
iterations into short launches and keep the state in device memory, as
[`examples/kernels.cu`](https://github.com/keckj/limbox/blob/main/examples/kernels.cu)
does.

## Stack

Large precisions use a large stack frame. If `nvcc` cannot bound it statically
(recursion in your own code, for instance), raise the limit with
`cudaDeviceSetLimit(cudaLimitStackSize, ...)`.
