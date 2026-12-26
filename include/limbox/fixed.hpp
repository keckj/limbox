// Fixed point fractions of K limbs, value in [0, 1), for the series of the
// elementary functions: no alignment, normalization or rounding at each term,
// and only the upper half of the products is computed.
// SPDX-License-Identifier: MIT
#pragma once

#include "float.hpp"

namespace limbox {
namespace detail {

// r = |x|, for |x| < 1.
template <int K>
LIMBOX_INLINE void fixed_from(uint32_t* r, const Float<K>& x) {
    if (!x.is_regular()) {
        zero_n<K>(r);
        return;
    }
    copy_n<K>(r, x.d);
    shr_n<K>(r, -static_cast<int64_t>(x.exp));
}

template <int K>
LIMBOX_INLINE Float<K> fixed_to_float(const uint32_t* a, bool negative) {
    const int lz = clz_n<K>(a);
    if (lz == 32 * K) return Float<K>::zero(negative);
    Float<K> r = Float<K>::special(Kind::Finite, negative);
    copy_n<K>(r.d, a);
    shl_n<K>(r.d, lz);
    r.exp = -lz;
    return r;
}

// (c2 c1 c0) += a * b
LIMBOX_INLINE void column_add(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    mac(c0, c1, c2, a, b);
#else
    const uint64_t p = static_cast<uint64_t>(a) * b;
    const uint64_t low = (static_cast<uint64_t>(c1) << 32) | c0;
    const uint64_t sum = low + p;
    c0 = static_cast<uint32_t>(sum);
    c1 = static_cast<uint32_t>(sum >> 32);
    c2 += sum < low ? 1u : 0u;
#endif
}

// r = a * b, truncated: the columns two limbs below the result and lower are
// not computed, so the error stays under K units of the last limb. r may alias
// a or b.
template <int K>
LIMBOX_INLINE void fixed_mul(uint32_t* r, const uint32_t* a, const uint32_t* b) {
    uint32_t t[K];
    uint32_t c0 = 0, c1 = 0, c2 = 0;
    LIMBOX_UNROLL
    for (int k = K > 1 ? K - 2 : 0; k < 2 * K - 1; ++k) {
        LIMBOX_UNROLL
        for (int i = 0; i < K; ++i) {
            const int j = k - i;
            if (j >= 0 && j < K) column_add(c0, c1, c2, a[i], b[j]);
        }
        if (k >= K) t[k - K] = c0;
        c0 = c1;
        c1 = c2;
        c2 = 0;
    }
    t[K - 1] = c0;
    copy_n<K>(r, t);
}

#if defined(__CUDACC__)
// ceil(2^64 / k) for 2 <= k < 1024, the divisors of the series. The high half of
// (rem 2^32 + limb) times this number is the exact quotient, since k^2 < 2^32.
#define LIMBOX_MU1(k) ((k) < 2 ? 0ull : ~0ull / ((k) < 2 ? 2 : (k)) + 1)
#define LIMBOX_MU4(k) LIMBOX_MU1(k), LIMBOX_MU1((k) + 1), LIMBOX_MU1((k) + 2), LIMBOX_MU1((k) + 3)
#define LIMBOX_MU16(k) LIMBOX_MU4(k), LIMBOX_MU4((k) + 4), LIMBOX_MU4((k) + 8), LIMBOX_MU4((k) + 12)
#define LIMBOX_MU64(k) LIMBOX_MU16(k), LIMBOX_MU16((k) + 16), LIMBOX_MU16((k) + 32), LIMBOX_MU16((k) + 48)
#define LIMBOX_MU256(k) LIMBOX_MU64(k), LIMBOX_MU64((k) + 64), LIMBOX_MU64((k) + 128), LIMBOX_MU64((k) + 192)
static __constant__ unsigned long long mu_table[1024] = {LIMBOX_MU256(0), LIMBOX_MU256(256), LIMBOX_MU256(512),
                                                        LIMBOX_MU256(768)};
#undef LIMBOX_MU1
#undef LIMBOX_MU4
#undef LIMBOX_MU16
#undef LIMBOX_MU64
#undef LIMBOX_MU256
#endif

// r = a / k, truncated. r may alias a.
template <int K>
LIMBOX_INLINE void fixed_div(uint32_t* r, const uint32_t* a, uint32_t k) {
#if defined(__CUDA_ARCH__)
    if (k >= 2u && k < 1024u) {
        const unsigned long long mu = mu_table[k];
        uint32_t rest = 0u;
        LIMBOX_UNROLL
        for (int i = K - 1; i >= 0; --i) {
            const unsigned long long w = (static_cast<unsigned long long>(rest) << 32) | a[i];
            const uint32_t q = static_cast<uint32_t>(__umul64hi(w, mu));
            rest = a[i] - q * k;
            r[i] = q;
        }
        return;
    }
#endif
    const int shift = clz32(k);
    const uint32_t d = k << shift;
    const uint32_t inverse = reciprocal(d);
    uint32_t rem = shift ? a[K - 1] >> (32 - shift) : 0u;
    LIMBOX_UNROLL
    for (int i = K - 1; i >= 0; --i) {
        uint32_t limb = a[i] << shift;
        if (shift && i > 0) limb |= a[i - 1] >> (32 - shift);
        r[i] = div_2by1(rem, limb, d, inverse, rem);
    }
}

}  // namespace detail
}  // namespace limbox
