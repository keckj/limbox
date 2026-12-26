// limbox - header-only multiprecision floating point for CUDA and C++17.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define LIMBOX_HD __host__ __device__
#define LIMBOX_INLINE __host__ __device__ __forceinline__
#define LIMBOX_NOINLINE __host__ __device__ __noinline__
// The same for functions that are not templates, which several files define.
#define LIMBOX_FUNCTION __host__ __device__ __noinline__ inline
#else
#include <cmath>
#define LIMBOX_HD
#define LIMBOX_INLINE inline __attribute__((always_inline))
#define LIMBOX_NOINLINE inline __attribute__((noinline))
#define LIMBOX_FUNCTION inline __attribute__((noinline))
#endif

// Full unrolling keeps the limbs in registers on the GPU.
#if defined(__CUDA_ARCH__)
#define LIMBOX_UNROLL _Pragma("unroll")
#elif defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#define LIMBOX_UNROLL _Pragma("GCC unroll 8")
#else
#define LIMBOX_UNROLL
#endif
