// Correctly rounded add, sub, mul, sqr, div and sqrt.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "float.hpp"

namespace limbox {

template <int N>
LIMBOX_INLINE Float<N> add(const Float<N>& a, const Float<N>& b, Round rnd = Round::Nearest) {
    if (!a.is_regular() || !b.is_regular()) {
        if (a.is_nan() || b.is_nan()) return Float<N>::nan();
        if (a.is_inf()) return (b.is_inf() && a.neg != b.neg) ? Float<N>::nan() : a;
        if (b.is_inf()) return b;
        if (a.is_zero() && b.is_zero()) {
            const bool negative = rnd == Round::Down ? (a.neg || b.neg) : (a.neg && b.neg);
            return Float<N>::zero(negative);
        }
        return a.is_zero() ? b : a;
    }
    const bool swap = cmpabs(a, b) < 0;
    const Float<N>& hi = swap ? b : a;
    const Float<N>& lo = swap ? a : b;

    // One guard limb below the mantissas.
    uint32_t x[N + 1], y[N + 1];
    x[0] = 0;
    y[0] = 0;
    detail::copy_n<N>(x + 1, hi.d);
    detail::copy_n<N>(y + 1, lo.d);
    const bool sticky = detail::shr_n<N + 1>(y, static_cast<int64_t>(hi.exp) - lo.exp);
    int64_t e = hi.exp;
    bool s = sticky;

    if (hi.neg == lo.neg) {
        if (detail::add_n<N + 1>(x, x, y)) {
            s = detail::shr_n<N + 1>(x, 1) || s;
            x[N] |= 0x80000000u;
            ++e;
        }
    } else {
        detail::sub_n<N + 1>(x, x, y);
        // The dropped bits of y make the exact result slightly smaller.
        if (sticky) detail::sub_1<N + 1>(x, 1u);
        const int lz = detail::clz_n<N + 1>(x);
        if (lz == 32 * (N + 1)) return Float<N>::zero(rnd == Round::Down);
        detail::shl_n<N + 1>(x, lz);
        e -= lz;
    }
    return detail::round_pack<N, N + 1>(hi.neg != 0, e, x, s, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> sub(const Float<N>& a, const Float<N>& b, Round rnd = Round::Nearest) {
    return add(a, neg(b), rnd);
}

template <int N>
LIMBOX_INLINE Float<N> mul(const Float<N>& a, const Float<N>& b, Round rnd = Round::Nearest) {
    const bool negative = (a.neg ^ b.neg) != 0;
    if (!a.is_regular() || !b.is_regular()) {
        if (a.is_nan() || b.is_nan()) return Float<N>::nan();
        if (a.is_inf() || b.is_inf()) {
            return (a.is_zero() || b.is_zero()) ? Float<N>::nan() : Float<N>::inf(negative);
        }
        return Float<N>::zero(negative);
    }
    uint32_t r[2 * N];
    detail::mul_nm<N, N>(r, a.d, b.d);
    int64_t e = static_cast<int64_t>(a.exp) + b.exp;
    if (!(r[2 * N - 1] >> 31)) {
        detail::shl_n<2 * N>(r, 1);
        --e;
    }
    return detail::round_pack<N, 2 * N>(negative, e, r, false, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> sqr(const Float<N>& a, Round rnd = Round::Nearest) {
    if (!a.is_regular()) {
        if (a.is_nan()) return Float<N>::nan();
        return a.is_inf() ? Float<N>::inf() : Float<N>::zero();
    }
    uint32_t r[2 * N];
    detail::sqr_n<N>(r, a.d);
    int64_t e = 2 * static_cast<int64_t>(a.exp);
    if (!(r[2 * N - 1] >> 31)) {
        detail::shl_n<2 * N>(r, 1);
        --e;
    }
    return detail::round_pack<N, 2 * N>(false, e, r, false, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> div(const Float<N>& a, const Float<N>& b, Round rnd = Round::Nearest) {
    const bool negative = (a.neg ^ b.neg) != 0;
    if (!a.is_regular() || !b.is_regular()) {
        if (a.is_nan() || b.is_nan()) return Float<N>::nan();
        if (a.is_inf()) return b.is_inf() ? Float<N>::nan() : Float<N>::inf(negative);
        if (b.is_inf()) return Float<N>::zero(negative);
        if (a.is_zero()) return b.is_zero() ? Float<N>::nan() : Float<N>::zero(negative);
        return Float<N>::inf(negative);
    }
    // q = floor(a.d * 2^(32 (N + 1)) / b.d), N + 2 limbs.
    uint32_t u[2 * N + 2];
    uint32_t q[N + 2];
    detail::zero_n<2 * N + 2>(u);
    detail::copy_n<N>(u + N + 1, a.d);
    detail::divrem_normalized<2 * N + 1, N>(q, u, b.d);
    const bool sticky = !detail::is_zero_n<N>(u);
    const int lz = detail::clz_n<N + 2>(q);
    detail::shl_n<N + 2>(q, lz);
    const int64_t e = static_cast<int64_t>(a.exp) - b.exp + 32 - lz;
    return detail::round_pack<N, N + 2>(negative, e, q, sticky, rnd);
}

// x * k, correctly rounded, much cheaper than a full product.
template <int N>
LIMBOX_INLINE Float<N> mul_u32(const Float<N>& x, uint32_t k, Round rnd = Round::Nearest) {
    if (!x.is_regular() || k == 0) {
        if (x.is_nan() || (x.is_inf() && k == 0)) return Float<N>::nan();
        return x.is_inf() ? x : Float<N>::zero(x.neg != 0);
    }
    uint32_t r[N + 1];
    detail::mul_nm<N, 1>(r, x.d, &k);
    const int lz = detail::clz_n<N + 1>(r);
    detail::shl_n<N + 1>(r, lz);
    return detail::round_pack<N, N + 1>(x.neg != 0, static_cast<int64_t>(x.exp) + 32 - lz, r, false, rnd);
}

// x / k, correctly rounded, linear in N.
template <int N>
LIMBOX_INLINE Float<N> div_u32(const Float<N>& x, uint32_t k, Round rnd = Round::Nearest) {
    if (!x.is_regular() || k == 0) {
        if (x.is_nan() || (x.is_zero() && k == 0)) return Float<N>::nan();
        if (k == 0) return Float<N>::inf(x.neg != 0);
        return x;
    }
    // Normalized divisor d, and the dividend x.d * 2^64 shifted by as much.
    const int shift = detail::clz32(k);
    const uint32_t d = k << shift;
    const uint32_t inverse = detail::reciprocal(d);
    uint32_t q[N + 2];
    uint32_t rem = shift ? x.d[N - 1] >> (32 - shift) : 0u;
    LIMBOX_UNROLL
    for (int i = N + 1; i >= 0; --i) {
        uint32_t limb = i >= 2 ? x.d[i - 2] << shift : 0u;
        if (shift && i >= 3) limb |= x.d[i - 3] >> (32 - shift);
        q[i] = detail::div_2by1(rem, limb, d, inverse, rem);
    }
    const int lz = detail::clz_n<N + 2>(q);
    detail::shl_n<N + 2>(q, lz);
    return detail::round_pack<N, N + 2>(x.neg != 0, static_cast<int64_t>(x.exp) - lz, q, rem != 0, rnd);
}

namespace detail {

// 1 / sqrt(w) for w in [0.25, 1), with a relative error of a few ulps.
template <int N>
LIMBOX_INLINE Float<N> rsqrt_approx(const Float<N>& w) {
    Float<N> r;
    if constexpr (N <= 2) {
        r = Float<N>(1.0 / std::sqrt(to_double(w)));
        if constexpr (N == 2) {
            const Float<N> residual = sub(Float<N>::one(), mul(w, sqr(r)));
            r = add(r, mul_2exp(mul(r, residual), -1));
        }
    } else {
        r = Float<N>(rsqrt_approx(Float<N / 2 + 1>(w)));
        const Float<N> residual = sub(Float<N>::one(), mul(w, sqr(r)));
        r = add(r, mul_2exp(mul(r, residual), -1));
    }
    return r;
}

}  // namespace detail

template <int N>
LIMBOX_NOINLINE Float<N> sqrt(const Float<N>& a, Round rnd = Round::Nearest) {
    if (!a.is_regular()) {
        if (a.is_zero()) return a;
        if (a.is_inf() && !a.neg) return a;
        return Float<N>::nan();
    }
    if (a.neg) return Float<N>::nan();

    // Integer square root s of X, with s on M limbs and X on 2 M limbs.
    constexpr int M = N + 1;
    uint32_t X[2 * M];
    detail::zero_n<2 * M>(X);
    detail::copy_n<N>(X + 2 * M - N, a.d);
    int64_t e = a.exp;
    if (e & 1) {
        detail::shr_n<2 * M>(X, 1);
        ++e;
    }

    // w = X / 2^(64 M), in [0.25, 1).
    Float<M> w = Float<M>::special(Kind::Finite, false);
    detail::copy_n<M>(w.d, X + M);
    w.exp = 0;
    if (!(w.d[M - 1] >> 31)) {
        detail::shl_n<M>(w.d, 1);
        w.exp = -1;
    }
    // Karp-Markstein: one Newton step on y = w r, with r = 1 / sqrt(w) known to
    // a little more than half the precision.
    const Float<M> r(detail::rsqrt_approx(Float<M / 2 + 1>(w)));
    Float<M> y = mul(w, r);
    y = add(y, mul_2exp(mul(r, sub(w, sqr(y))), -1));

    uint32_t s[M];
    if (y.exp > 0) {
        LIMBOX_UNROLL
        for (int i = 0; i < M; ++i) s[i] = 0xffffffffu;
    } else {
        detail::copy_n<M>(s, y.d);
    }

    // Exact correction so that 0 <= X - s^2 <= 2 s.
    constexpr int W = 2 * M + 1;
    uint32_t diff[W], t[W];
    detail::sqr_n<M>(t, s);
    t[2 * M] = 0;
    detail::copy_n<2 * M>(diff, X);
    diff[2 * M] = 0;
    detail::sub_n<W>(diff, diff, t);
    auto two_s_plus_1 = [&]() {
        detail::zero_n<W>(t);
        detail::copy_n<M>(t, s);
        detail::shl_n<W>(t, 1);
        t[0] |= 1u;
    };
    while (diff[2 * M] >> 31) {
        detail::sub_1<M>(s, 1u);
        two_s_plus_1();
        detail::add_n<W>(diff, diff, t);
    }
    for (;;) {
        two_s_plus_1();
        if (detail::cmp_n<W>(diff, t) < 0) break;
        detail::sub_n<W>(diff, diff, t);
        detail::add_1<M>(s, 1u);
    }
    const bool sticky = !detail::is_zero_n<W>(diff);
    return detail::round_pack<N, M>(false, e / 2, s, sticky, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> operator+(const Float<N>& a, const Float<N>& b) { return add(a, b); }
template <int N>
LIMBOX_INLINE Float<N> operator-(const Float<N>& a, const Float<N>& b) { return sub(a, b); }
template <int N>
LIMBOX_INLINE Float<N> operator*(const Float<N>& a, const Float<N>& b) { return mul(a, b); }
template <int N>
LIMBOX_INLINE Float<N> operator/(const Float<N>& a, const Float<N>& b) { return div(a, b); }
template <int N>
LIMBOX_INLINE Float<N> operator-(const Float<N>& a) { return neg(a); }
template <int N>
LIMBOX_INLINE Float<N>& operator+=(Float<N>& a, const Float<N>& b) { return a = add(a, b); }
template <int N>
LIMBOX_INLINE Float<N>& operator-=(Float<N>& a, const Float<N>& b) { return a = sub(a, b); }
template <int N>
LIMBOX_INLINE Float<N>& operator*=(Float<N>& a, const Float<N>& b) { return a = mul(a, b); }
template <int N>
LIMBOX_INLINE Float<N>& operator/=(Float<N>& a, const Float<N>& b) { return a = div(a, b); }

}  // namespace limbox
