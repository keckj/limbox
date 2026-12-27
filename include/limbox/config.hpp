// limbox - header-only multiprecision floating point for CUDA and C++17.
// SPDX-License-Identifier: MIT
#pragma once

// NVRTC has no standard headers: the fixed width types come from libcu++, and
// the few std:: functions that limbox calls are the CUDA built-ins.
#if defined(__CUDACC_RTC__)
#include <cuda/std/cmath>  // NAN and INFINITY
#include <cuda/std/cstdint>
using cuda::std::int32_t;
using cuda::std::int64_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
#if !defined(HUGE_VAL)
#define HUGE_VAL (1e308 * 10)
#endif
namespace limbox {
namespace std {
using ::atan2;
using ::cbrt;
using ::fabs;
using ::floor;
using ::fma;
using ::frexp;
using ::isinf;
using ::isnan;
using ::ldexp;
using ::llrint;
using ::signbit;
using ::sqrt;
}  // namespace std
}  // namespace limbox
#else
#include <cmath>
#include <cstdint>
#endif

#if defined(__CUDACC__)
#define LIMBOX_HD __host__ __device__
#define LIMBOX_INLINE __host__ __device__ __forceinline__
#define LIMBOX_NOINLINE __host__ __device__ __noinline__
// The same for functions that are not templates, which several files define.
#define LIMBOX_FUNCTION __host__ __device__ __noinline__ inline
#else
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
