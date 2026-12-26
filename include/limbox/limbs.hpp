// Fixed size natural number primitives. Limbs are 32 bits, little endian.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "config.hpp"

namespace limbox {
namespace detail {

LIMBOX_INLINE int clz32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __clz(static_cast<int>(x));
#else
    return x == 0 ? 32 : __builtin_clz(x);
#endif
}

template <int K>
LIMBOX_INLINE void zero_n(uint32_t* r) {
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) r[i] = 0;
}

template <int K>
LIMBOX_INLINE void copy_n(uint32_t* r, const uint32_t* a) {
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) r[i] = a[i];
}

template <int K>
LIMBOX_INLINE bool is_zero_n(const uint32_t* a) {
    uint32_t acc = 0;
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) acc |= a[i];
    return acc == 0;
}

template <int K>
LIMBOX_INLINE int cmp_n(const uint32_t* a, const uint32_t* b) {
    for (int i = K - 1; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}

// r = a + b, returns the carry. r may alias a or b.
// On the GPU the carry goes through the condition code register, from one
// volatile asm statement to the next.
template <int K>
LIMBOX_INLINE uint32_t add_n(uint32_t* r, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__)
    uint32_t carry;
    asm volatile("add.cc.u32 %0,%1,%2;" : "=r"(r[0]) : "r"(a[0]), "r"(b[0]));
    LIMBOX_UNROLL
    for (int i = 1; i < K; ++i) {
        asm volatile("addc.cc.u32 %0,%1,%2;" : "=r"(r[i]) : "r"(a[i]), "r"(b[i]));
    }
    asm volatile("addc.u32 %0,0,0;" : "=r"(carry));
    return carry;
#else
    uint64_t c = 0;
    for (int i = 0; i < K; ++i) {
        c += static_cast<uint64_t>(a[i]) + b[i];
        r[i] = static_cast<uint32_t>(c);
        c >>= 32;
    }
    return static_cast<uint32_t>(c);
#endif
}

// r = a - b, returns the borrow. r may alias a or b.
template <int K>
LIMBOX_INLINE uint32_t sub_n(uint32_t* r, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__)
    uint32_t borrow;
    asm volatile("sub.cc.u32 %0,%1,%2;" : "=r"(r[0]) : "r"(a[0]), "r"(b[0]));
    LIMBOX_UNROLL
    for (int i = 1; i < K; ++i) {
        asm volatile("subc.cc.u32 %0,%1,%2;" : "=r"(r[i]) : "r"(a[i]), "r"(b[i]));
    }
    asm volatile("subc.u32 %0,0,0;" : "=r"(borrow));
    return borrow & 1u;
#else
    uint64_t borrow = 0;
    for (int i = 0; i < K; ++i) {
        uint64_t t = static_cast<uint64_t>(a[i]) - b[i] - borrow;
        r[i] = static_cast<uint32_t>(t);
        borrow = (t >> 32) & 1u;
    }
    return static_cast<uint32_t>(borrow);
#endif
}

// a += v, returns the carry.
template <int K>
LIMBOX_INLINE uint32_t add_1(uint32_t* a, uint32_t v) {
    uint64_t c = v;
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) {
        c += a[i];
        a[i] = static_cast<uint32_t>(c);
        c >>= 32;
    }
    return static_cast<uint32_t>(c);
}

// a -= v, returns the borrow.
template <int K>
LIMBOX_INLINE uint32_t sub_1(uint32_t* a, uint32_t v) {
    uint64_t borrow = v;
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) {
        uint64_t t = static_cast<uint64_t>(a[i]) - borrow;
        a[i] = static_cast<uint32_t>(t);
        borrow = (t >> 32) & 1u;
    }
    return static_cast<uint32_t>(borrow);
}

// Barrel shifter: the limb indices are static, so no array ever has to live in
// local memory on the GPU. Returns true if a non zero bit fell off.
template <int K>
LIMBOX_INLINE bool shr_n(uint32_t* a, int64_t shift) {
    if (shift <= 0) return false;
    if (shift >= 32 * static_cast<int64_t>(K)) {
        const bool lost = !is_zero_n<K>(a);
        zero_n<K>(a);
        return lost;
    }
    const int words = static_cast<int>(shift) >> 5;
    const int bits = static_cast<int>(shift) & 31;
    uint32_t lost = 0;
    LIMBOX_UNROLL
    for (int s = 1; s < K; s <<= 1) {
        if (words & s) {
            LIMBOX_UNROLL
            for (int i = 0; i < s; ++i) lost |= a[i];
            LIMBOX_UNROLL
            for (int i = 0; i < K; ++i) a[i] = (i + s < K) ? a[i + s] : 0u;
        }
    }
    if (bits) {
        lost |= a[0] << (32 - bits);
        LIMBOX_UNROLL
        for (int i = 0; i < K; ++i) {
            const uint32_t hi = (i + 1 < K) ? a[i + 1] : 0u;
            a[i] = (a[i] >> bits) | (hi << (32 - bits));
        }
    }
    return lost != 0;
}

// a <<= shift, for 0 <= shift < 32 * K.
template <int K>
LIMBOX_INLINE void shl_n(uint32_t* a, int shift) {
    const int words = shift >> 5;
    const int bits = shift & 31;
    LIMBOX_UNROLL
    for (int s = 1; s < K; s <<= 1) {
        if (words & s) {
            LIMBOX_UNROLL
            for (int i = K - 1; i >= 0; --i) a[i] = (i - s >= 0) ? a[i - s] : 0u;
        }
    }
    if (bits) {
        LIMBOX_UNROLL
        for (int i = K - 1; i >= 0; --i) {
            const uint32_t lo = (i > 0) ? a[i - 1] : 0u;
            a[i] = (a[i] << bits) | (lo >> (32 - bits));
        }
    }
}

// Number of leading zero bits, 32 * K for zero.
template <int K>
LIMBOX_INLINE int clz_n(const uint32_t* a) {
    int result = 32 * K;
    bool found = false;
    LIMBOX_UNROLL
    for (int i = K - 1; i >= 0; --i) {
        if (!found && a[i] != 0) {
            result = 32 * (K - 1 - i) + clz32(a[i]);
            found = true;
        }
    }
    return result;
}

#if defined(__CUDA_ARCH__)
// (c2 c1 c0) += a * b
LIMBOX_INLINE void mac(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t a, uint32_t b) {
    asm("mad.lo.cc.u32 %0,%3,%4,%0;\n\t"
        "madc.hi.cc.u32 %1,%3,%4,%1;\n\t"
        "addc.u32 %2,%2,0;"
        : "+r"(c0), "+r"(c1), "+r"(c2)
        : "r"(a), "r"(b));
}
#endif

// r[A + B] = a[A] * b[B]. r must not alias the operands.
template <int A, int B>
LIMBOX_INLINE void mul_nm(uint32_t* r, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__)
    // Product scanning with the hardware carry flag, about twice as fast as the
    // portable loop below.
    uint32_t c0 = 0, c1 = 0, c2 = 0;
    LIMBOX_UNROLL
    for (int k = 0; k < A + B - 1; ++k) {
        LIMBOX_UNROLL
        for (int i = 0; i < A; ++i) {
            const int j = k - i;
            if (j >= 0 && j < B) mac(c0, c1, c2, a[i], b[j]);
        }
        r[k] = c0;
        c0 = c1;
        c1 = c2;
        c2 = 0;
    }
    r[A + B - 1] = c0;
#else
    zero_n<A>(r);
    LIMBOX_UNROLL
    for (int j = 0; j < B; ++j) {
        uint64_t carry = 0;
        const uint64_t bj = b[j];
        LIMBOX_UNROLL
        for (int i = 0; i < A; ++i) {
            const uint64_t t = bj * a[i] + r[i + j] + carry;
            r[i + j] = static_cast<uint32_t>(t);
            carry = t >> 32;
        }
        r[j + A] = static_cast<uint32_t>(carry);
    }
#endif
}

// r[2K] = a[K]^2, about half the partial products of mul_nm.
template <int K>
LIMBOX_INLINE void sqr_n(uint32_t* r, const uint32_t* a) {
#if defined(__CUDA_ARCH__)
    // Cross products once, then doubled with a single shift, then the diagonal
    // added with one carry chain.
    uint32_t c0 = 0, c1 = 0, c2 = 0;
    r[0] = 0;
    LIMBOX_UNROLL
    for (int k = 1; k < 2 * K - 2; ++k) {
        LIMBOX_UNROLL
        for (int i = 0; i < K; ++i) {
            const int j = k - i;
            if (j > i && j < K) mac(c0, c1, c2, a[i], a[j]);
        }
        r[k] = c0;
        c0 = c1;
        c1 = c2;
        c2 = 0;
    }
    if constexpr (K > 1) r[2 * K - 2] = c0;
    r[2 * K - 1] = K > 1 ? c1 : 0;
    LIMBOX_UNROLL
    for (int k = 2 * K - 1; k > 0; --k) r[k] = (r[k] << 1) | (r[k - 1] >> 31);
    r[0] <<= 1;
    asm volatile("mad.lo.cc.u32 %0,%1,%1,%0;" : "+r"(r[0]) : "r"(a[0]));
    asm volatile("madc.hi.cc.u32 %0,%1,%1,%0;" : "+r"(r[1]) : "r"(a[0]));
    LIMBOX_UNROLL
    for (int i = 1; i < K; ++i) {
        asm volatile("madc.lo.cc.u32 %0,%1,%1,%0;" : "+r"(r[2 * i]) : "r"(a[i]));
        asm volatile("madc.hi.cc.u32 %0,%1,%1,%0;" : "+r"(r[2 * i + 1]) : "r"(a[i]));
    }
#else
    zero_n<2 * K>(r);
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) {
        uint64_t carry = 0;
        const uint64_t ai = a[i];
        LIMBOX_UNROLL
        for (int j = i + 1; j < K; ++j) {
            const uint64_t t = ai * a[j] + r[i + j] + carry;
            r[i + j] = static_cast<uint32_t>(t);
            carry = t >> 32;
        }
        r[i + K] = static_cast<uint32_t>(carry);
    }
    uint32_t top = 0;
    LIMBOX_UNROLL
    for (int i = 0; i < 2 * K; ++i) {
        const uint32_t v = r[i];
        r[i] = (v << 1) | top;
        top = v >> 31;
    }
    uint64_t c = 0;
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) {
        const uint64_t sq = static_cast<uint64_t>(a[i]) * a[i];
        c += static_cast<uint64_t>(r[2 * i]) + static_cast<uint32_t>(sq);
        r[2 * i] = static_cast<uint32_t>(c);
        c >>= 32;
        c += static_cast<uint64_t>(r[2 * i + 1]) + (sq >> 32);
        r[2 * i + 1] = static_cast<uint32_t>(c);
        c >>= 32;
    }
#endif
}

// floor((2^64 - 1) / d) - 2^32 for a divisor with its top bit set.
LIMBOX_INLINE uint32_t reciprocal(uint32_t d) {
    return static_cast<uint32_t>(~uint64_t(0) / d - (uint64_t(1) << 32));
}

// (u1 u0) / d for u1 < d, d normalized and v = reciprocal(d). The 64 / 32 bit
// divisions are very slow on GPUs, this needs two multiplications
// (Moller and Granlund, "Improved division by invariant integers").
LIMBOX_INLINE uint32_t div_2by1(uint32_t u1, uint32_t u0, uint32_t d, uint32_t v, uint32_t& rem) {
    const uint64_t q = static_cast<uint64_t>(v) * u1 + ((static_cast<uint64_t>(u1) << 32) | u0);
    uint32_t q1 = static_cast<uint32_t>(q >> 32) + 1u;
    uint32_t r = u0 - q1 * d;
    if (r > static_cast<uint32_t>(q)) {
        --q1;
        r += d;
    }
    if (r >= d) {
        ++q1;
        r -= d;
    }
    rem = r;
    return q1;
}

// Knuth algorithm D. u[M + 1] holds the dividend (the number in its top V limbs
// u[M - V + 1 .. M] must be below v on entry, as it is when u[M] == 0) and ends
// up holding the remainder in its low V limbs. v[V] must have its top bit set.
// q receives M - V + 1 limbs.
template <int M, int V>
LIMBOX_INLINE void divrem_normalized(uint32_t* q, uint32_t* u, const uint32_t* v) {
    if constexpr (V == 1) {
        uint64_t rem = 0;
        for (int i = M - 1; i >= 0; --i) {
            const uint64_t num = (rem << 32) | u[i];
            q[i] = static_cast<uint32_t>(num / v[0]);
            rem = num % v[0];
        }
        u[0] = static_cast<uint32_t>(rem);
    } else {
        const uint64_t base = uint64_t(1) << 32;
        const uint32_t inverse = reciprocal(v[V - 1]);
        for (int j = M - V; j >= 0; --j) {
            const uint64_t num = (static_cast<uint64_t>(u[j + V]) << 32) | u[j + V - 1];
            uint64_t qhat = base - 1;
            uint64_t rhat;
            if (u[j + V] < v[V - 1]) {
                uint32_t r = 0;
                qhat = div_2by1(u[j + V], u[j + V - 1], v[V - 1], inverse, r);
                rhat = r;
            } else {
                rhat = num - qhat * v[V - 1];
            }
            while (rhat < base && qhat * v[V - 2] > ((rhat << 32) | u[j + V - 2])) {
                --qhat;
                rhat += v[V - 1];
            }
            uint64_t borrow = 0;
            uint64_t carry = 0;
            LIMBOX_UNROLL
            for (int i = 0; i < V; ++i) {
                const uint64_t p = qhat * v[i] + carry;
                carry = p >> 32;
                const uint64_t t = static_cast<uint64_t>(u[i + j]) - static_cast<uint32_t>(p) - borrow;
                u[i + j] = static_cast<uint32_t>(t);
                borrow = (t >> 32) & 1u;
            }
            const uint64_t t = static_cast<uint64_t>(u[j + V]) - carry - borrow;
            u[j + V] = static_cast<uint32_t>(t);
            if ((t >> 32) & 1u) {
                --qhat;
                uint64_t c = 0;
                LIMBOX_UNROLL
                for (int i = 0; i < V; ++i) {
                    c += static_cast<uint64_t>(u[i + j]) + v[i];
                    u[i + j] = static_cast<uint32_t>(c);
                    c >>= 32;
                }
                u[j + V] += static_cast<uint32_t>(c);
            }
            q[j] = static_cast<uint32_t>(qhat);
        }
    }
}

}  // namespace detail
}  // namespace limbox
