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

// r = a / k, truncated. r may alias a.
template <int K>
LIMBOX_INLINE void fixed_div(uint32_t* r, const uint32_t* a, uint32_t k) {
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
