// One kernel per operation and precision.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "ops.hpp"

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        const cudaError_t err_ = (call);                                                     \
        if (err_ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            std::exit(2);                                                                    \
        }                                                                                    \
    } while (0)

template <int N, int OP>
__global__ void op_kernel(const limbox::Float<N>* a, const limbox::Float<N>* b, limbox::Float<N>* out,
                          int count, limbox::Round rnd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = apply_op<N, OP>(a[i], b[i], rnd);
}

template <int N, int OP>
void launch_op(const limbox::Float<N>* a, const limbox::Float<N>* b, limbox::Float<N>* out, int count,
               limbox::Round rnd) {
    constexpr int block = 64;
    op_kernel<N, OP><<<(count + block - 1) / block, block>>>(a, b, out, count, rnd);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

template <int N, int... OPS>
void dispatch_op(int op, const limbox::Float<N>* a, const limbox::Float<N>* b, limbox::Float<N>* out,
                 int count, limbox::Round rnd, std::integer_sequence<int, OPS...>) {
    ((op == OPS ? launch_op<N, OPS>(a, b, out, count, rnd) : void()), ...);
}

// Runs `op` on device buffers.
template <int N>
void run_on_gpu(int op, const limbox::Float<N>* a, const limbox::Float<N>* b, limbox::Float<N>* out,
                int count, limbox::Round rnd);

#define LIMBOX_TEST_INSTANTIATE(N)                                                                   \
    template <>                                                                                      \
    void run_on_gpu<N>(int op, const limbox::Float<N>* a, const limbox::Float<N>* b,                 \
                       limbox::Float<N>* out, int count, limbox::Round rnd) {                        \
        dispatch_op<N>(op, a, b, out, count, rnd, std::make_integer_sequence<int, OP_COUNT>{});      \
    }
