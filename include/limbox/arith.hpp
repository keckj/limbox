// Correctly rounded add, sub, mul, sqr, div and sqrt.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "float.hpp"

namespace limbox {

namespace detail {

// a + b rounded once to N <= M limbs.
template <int N, int M>
LIMBOX_INLINE Float<N> add_rounded(const Float<M>& a, const Float<M>& b, Round rnd) {
    static_assert(N <= M, "add_rounded cannot widen");
    if (!a.is_regular() || !b.is_regular()) {
        if (a.is_nan() || b.is_nan()) return Float<N>::nan();
        if (a.is_inf()) {
            if (b.is_inf() && a.neg != b.neg) return Float<N>::nan();
            return Float<N>::inf(a.neg != 0);
        }
        if (b.is_inf()) return Float<N>::inf(b.neg != 0);
        if (a.is_zero() && b.is_zero()) {
            const bool negative = rnd == Round::Down ? (a.neg || b.neg) : (a.neg && b.neg);
            return Float<N>::zero(negative);
        }
        const Float<M>& other = a.is_zero() ? b : a;
        if constexpr (N == M) return other;
        else return convert<N, M>(other, rnd);
    }
    const bool swap = cmpabs(a, b) < 0;
    const Float<M>& hi = swap ? b : a;
    const Float<M>& lo = swap ? a : b;

    // One guard limb below the mantissas.
    uint32_t x[M + 1], y[M + 1];
    x[0] = 0;
    y[0] = 0;
    copy_n<M>(x + 1, hi.d);
    copy_n<M>(y + 1, lo.d);
    const bool sticky = shr_n<M + 1>(y, static_cast<int64_t>(hi.exp) - lo.exp);
    int64_t e = hi.exp;
    bool s = sticky;

    if (hi.neg == lo.neg) {
        if (add_n<M + 1>(x, x, y)) {
            s = shr_n<M + 1>(x, 1) || s;
            x[M] |= 0x80000000u;
            ++e;
        }
    } else {
        sub_n<M + 1>(x, x, y);
        // The dropped bits of y make the exact result slightly smaller.
        if (sticky) sub_1<M + 1>(x, 1u);
        const int lz = clz_n<M + 1>(x);
        if (lz == 32 * (M + 1)) return Float<N>::zero(rnd == Round::Down);
        shl_n<M + 1>(x, lz);
        e -= lz;
    }
    return round_pack<N, M + 1>(hi.neg != 0, e, x, s, rnd);
}

}  // namespace detail

template <int N>
LIMBOX_INLINE Float<N> add(const Float<N>& a, const Float<N>& b, Round rnd = Round::Nearest) {
    return detail::add_rounded<N, N>(a, b, rnd);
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

namespace detail {

// w of 1 or 2 limbs as a pair of floats hi + lo, without any FP64.
template <int N>
LIMBOX_INLINE void float_pair(const Float<N>& w, float& hi, float& lo) {
    uint64_t t = static_cast<uint64_t>(w.d[N - 1]) << 32;
    if constexpr (N > 1) t |= w.d[N - 2];
    const uint64_t u = t >> 2;
    const float h = static_cast<float>(u);
    const float l = static_cast<float>(static_cast<long long>(u - static_cast<uint64_t>(h)));
    const float scale = std::ldexp(1.0f, static_cast<int>(w.exp) - 62);
    hi = h * scale;
    lo = l * scale;
}

// r0 + c, with r0 in [1, 2] and c small, as a Float.
template <int N>
LIMBOX_INLINE Float<N> from_pair(float r0, float c) {
    const long long s = static_cast<long long>(r0 * 0x1p61f) + static_cast<long long>(c * 0x1p61f);
    return mul_2exp(Float<N>(s), -61);
}

// 1 / w for w in [0.5, 1], with a relative error of a few ulps.
template <int N>
LIMBOX_INLINE Float<N> recip_approx(const Float<N>& w) {
    Float<N> r;
    if constexpr (N <= 2) {
        float hi, lo;
        float_pair(w, hi, lo);
        const float r0 = 1.0f / hi;
        const float e = std::fma(-hi, r0, 1.0f) - lo * r0;
        r = from_pair<N>(r0, r0 * e);
        if constexpr (N == 2) r = add(r, mul(r, sub(Float<N>::one(), mul(w, r))));
    } else {
        r = Float<N>(recip_approx(Float<N / 2 + 1>(w)));
        r = add(r, mul(r, sub(Float<N>::one(), mul(w, r))));
    }
    return r;
}

// The Karp-Markstein approximations below, on M = N + 1 limbs for a value in
// [0.5, 2], are within a few units 2^(-32 M) of the exact result: with r and
// the first product known to a relative error e <= 2^(-16 M - 13), one step
// leaves 3 e^2 / 2 <= 2^(-32 M - 25) plus the roundings of that step, below 32
// units in all (3 observed at most). So when the guard limb of N limbs is
// farther than this margin from 0, 1/2 and 1, the approximation rounds like the
// exact value, which is then neither representable nor a midpoint, and the
// exact correction can be skipped. About one case in 16000 needs it.
inline constexpr uint32_t rounding_margin = 0x10000u;

LIMBOX_INLINE bool far_from_boundary(uint32_t guard) {
    const uint32_t tail = guard & 0x7fffffffu;
    return tail > rounding_margin && tail < 0x80000000u - rounding_margin;
}

// q = floor(a * 2^(32 (N + 1)) / b) on N + 2 limbs, for normalized mantissas a
// and b. Returns true when the division has a remainder.
// Same result as divrem_normalized, from a few multiplications instead of a
// long division: much faster on the GPU as the precision grows.
// With Shortcut, when the approximation is far from any rounding boundary, q is
// that approximation instead of the floor, with a true remainder flag: it rounds
// to the same N limbs.
template <int N, bool Shortcut = false>
LIMBOX_INLINE bool quotient_by_reciprocal(uint32_t* q, const uint32_t* a, const uint32_t* b) {
    constexpr int M = N + 1;
    Float<N> fa = Float<N>::special(Kind::Finite, false);
    Float<N> fb = fa;
    copy_n<N>(fa.d, a);
    copy_n<N>(fb.d, b);
    fa.exp = 0;
    fb.exp = 0;
    const Float<M> am(fa), bm(fb);
    // Karp-Markstein: one Newton step on y = a r, with r = 1 / b known to a
    // little more than half the precision.
    const Float<M> r(recip_approx(Float<M / 2 + 1>(fb)));
    Float<M> y = mul(am, r);
    y = add(y, mul(r, sub(am, mul(bm, y))));

    // y is in [0.5, 2]: as an integer scaled by 2^(32 M) it has M + 1 limbs.
    uint32_t s[M + 1];
    zero_n<M + 1>(s);
    copy_n<M>(s, y.d);
    if (y.exp > 0) shl_n<M + 1>(s, y.exp);
    else shr_n<M + 1>(s, -y.exp);

    // The guard limb after normalization by the caller, a shift of 31 or 32.
    if (Shortcut && s[M] <= 1u && (s[M] != 0u || (s[M - 1] >> 31) != 0u)) {
        const uint32_t guard = s[M] ? (s[1] << 31) | (s[0] >> 1) : s[0];
        if (far_from_boundary(guard)) {
            copy_n<M + 1>(q, s);
            return true;
        }
    }

    // Exact correction so that 0 <= X - s b < b.
    constexpr int W = M + 1 + N;
    uint32_t diff[W], t[W], divisor[W];
    zero_n<W>(diff);
    copy_n<N>(diff + M, a);
    zero_n<W>(divisor);
    copy_n<N>(divisor, b);
    mul_nm<M + 1, N>(t, s, b);
    sub_n<W>(diff, diff, t);
    while (diff[W - 1] >> 31) {
        sub_1<M + 1>(s, 1u);
        add_n<W>(diff, diff, divisor);
    }
    while (cmp_n<W>(diff, divisor) >= 0) {
        sub_n<W>(diff, diff, divisor);
        add_1<M + 1>(s, 1u);
    }
    copy_n<M + 1>(q, s);
    return !is_zero_n<W>(diff);
}

}  // namespace detail

// Precision, in limbs, from which the GPU divides through the reciprocal.
#ifndef LIMBOX_NEWTON_DIV_LIMBS
#define LIMBOX_NEWTON_DIV_LIMBS 7
#endif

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
#if defined(__CUDA_ARCH__)
    constexpr bool by_reciprocal = N >= LIMBOX_NEWTON_DIV_LIMBS;
#else
    constexpr bool by_reciprocal = false;
#endif
    if constexpr (N >= 2 && !by_reciprocal) {
        // Short long division: j = [a.d >= b.d] normalizes the N limb quotient
        // floor(a.d 2^(32 N - j) / b.d), and the remainder rounds it.
        const bool j = detail::cmp_n<N>(a.d, b.d) >= 0;
        uint32_t u[2 * N];
        detail::zero_n<2 * N>(u);
        detail::copy_n<N>(u + N, a.d);
        if (j) detail::shr_n<2 * N>(u, 1);
        uint32_t s[N + 1];
        detail::divrem_normalized<2 * N - 1, N>(s + 1, u, b.d);
        const bool exact = detail::is_zero_n<N>(u);
        const bool carry = (u[N - 1] >> 31) != 0;
        detail::shl_n<N>(u, 1);
        const int half = carry ? 1 : detail::cmp_n<N>(u, b.d);
        s[0] = half >= 0 ? 0x80000000u : 0u;
        const int64_t e = static_cast<int64_t>(a.exp) - b.exp + (j ? 1 : 0);
        return detail::round_pack<N, N + 1>(negative, e, s, !exact && half != 0, rnd);
    }
    // q = floor(a.d * 2^(32 (N + 1)) / b.d), N + 2 limbs.
    uint32_t q[N + 2];
    bool sticky = false;
    if constexpr (by_reciprocal) {
        sticky = detail::quotient_by_reciprocal<N, true>(q, a.d, b.d);
    } else {
        uint32_t u[2 * N + 2];
        detail::zero_n<2 * N + 2>(u);
        detail::copy_n<N>(u + N + 1, a.d);
        detail::divrem_normalized<2 * N + 1, N>(q, u, b.d);
        sticky = !detail::is_zero_n<N>(u);
    }
    const int lz = detail::clz_n<N + 2>(q);
    detail::shl_n<N + 2>(q, lz);
    const int64_t e = static_cast<int64_t>(a.exp) - b.exp + 32 - lz;
    return detail::round_pack<N, N + 2>(negative, e, q, sticky, rnd);
}

// a * b + c, correctly rounded: the product is kept exact.
template <int N>
LIMBOX_NOINLINE Float<N> fma(const Float<N>& a, const Float<N>& b, const Float<N>& c, Round rnd = Round::Nearest) {
    // A zero, infinite or NaN factor gives an exact product.
    if (!a.is_regular() || !b.is_regular()) return add(mul(a, b), c, rnd);
    if (c.is_nan() || c.is_inf()) return c;
    if (c.is_zero()) return mul(a, b, rnd);

    Float<2 * N> p = Float<2 * N>::special(Kind::Finite, (a.neg ^ b.neg) != 0);
    detail::mul_nm<N, N>(p.d, a.d, b.d);
    // The exponent may leave the range here, add_rounded brings it back.
    int64_t e = static_cast<int64_t>(a.exp) + b.exp;
    if (!(p.d[2 * N - 1] >> 31)) {
        detail::shl_n<2 * N>(p.d, 1);
        --e;
    }
    p.exp = static_cast<int32_t>(e);
    return detail::add_rounded<N, 2 * N>(p, Float<2 * N>(c), rnd);
}

// a * b - c, correctly rounded.
template <int N>
LIMBOX_INLINE Float<N> fms(const Float<N>& a, const Float<N>& b, const Float<N>& c, Round rnd = Round::Nearest) {
    return fma(a, b, neg(c), rnd);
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
        float hi, lo;
        float_pair(w, hi, lo);
#if defined(__CUDA_ARCH__)
        const float r0 = ::rsqrtf(hi);
#else
        const float r0 = 1.0f / std::sqrt(hi);
#endif
        const float p = r0 * r0;
        const float pe = std::fma(r0, r0, -p);
        const float q = hi * p;
        const float qe = std::fma(hi, p, -q);
        const float e = ((1.0f - q) - qe) - hi * pe - lo * p;
        r = from_pair<N>(r0, 0.5f * r0 * e);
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

#if defined(__SIZEOF_INT128__)
// Square root of a positive finite number of 2 or 3 limbs: a double
// approximation from a float seed, one correction from its exact residual, then
// the exact remainder. No FP64 division or square root, which are slow on most
// GPUs.
template <int N>
LIMBOX_INLINE Float<N> sqrt_small(Float<N> a, Round rnd) {
    static_assert(N == 2 || N == 3, "sqrt_small is for 2 and 3 limbs");
    using U = unsigned __int128;
    using I = __int128;
    constexpr int p = 32 * N;
    const int j = static_cast<int>(a.exp & 1);
    const int64_t e = (static_cast<int64_t>(a.exp) + j) / 2;

    U A = 0;
    LIMBOX_UNROLL
    for (int i = N - 1; i >= 0; --i) A = (A << 32) | a.d[i];

    // w = A / 2^(p + j) in [0.25, 1), r = 1 / sqrt(w), h = sqrt(w) = H / 2^53.
    a.exp = -j;
    const double w = to_double(a);
#if defined(__CUDA_ARCH__)
    double r = static_cast<double>(::rsqrtf(static_cast<float>(w)));
#else
    double r = static_cast<double>(1.0f / std::sqrt(static_cast<float>(w)));
#endif
    r = std::fma(0.5 * r, std::fma(-w * r, r, 1.0), r);
    double h = w * r;
    h = std::fma(0.5 * r, std::fma(-h, h, w), h);
    const uint64_t H = static_cast<uint64_t>(h * 0x1p53);
    // (w - h^2) 2^106 is far below 2^63: its low 64 bits are enough.
    const int64_t D = static_cast<int64_t>(static_cast<uint64_t>(A << (106 - p - j)) - H * H);
    const double c = static_cast<double>(D) * r * (N == 3 ? 0x1p-11 : 0x1p-43);

    // q is within a few units of sqrt(w) 2^p; the exact remainder fixes it.
    U q = (static_cast<U>(H) << (p - 53)) + static_cast<U>(static_cast<I>(std::llrint(c)));
    if (q >> p) q = (static_cast<U>(1) << p) - 1;
    I R = static_cast<I>((A << (p - j)) - q * q);
    while (R < 0) {
        R += static_cast<I>(2 * q - 1);
        --q;
    }
    while (R > static_cast<I>(2 * q)) {
        R -= static_cast<I>(2 * q + 1);
        ++q;
    }

    // sqrt is above q + 1/2 exactly when the remainder exceeds q; never equal.
    uint32_t s[N + 1];
    s[0] = R > static_cast<I>(q) ? 0x80000000u : 0u;
    LIMBOX_UNROLL
    for (int i = 0; i < N; ++i) s[i + 1] = static_cast<uint32_t>(q >> (32 * i));
    return round_pack<N, N + 1>(false, e, s, R != 0, rnd);
}
#endif

}  // namespace detail

template <int N>
LIMBOX_NOINLINE Float<N> sqrt(const Float<N>& a, Round rnd = Round::Nearest) {
    if (!a.is_regular()) {
        if (a.is_zero()) return a;
        if (a.is_inf() && !a.neg) return a;
        return Float<N>::nan();
    }
    if (a.neg) return Float<N>::nan();
#if defined(__SIZEOF_INT128__)
    if constexpr (N == 2 || N == 3) return detail::sqrt_small(a, rnd);
#endif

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
    if (y.exp == 0 && detail::far_from_boundary(y.d[0]))
        return detail::round_pack<N, M>(false, e / 2, y.d, true, rnd);

    uint32_t s[M];
    if (y.exp > 0) {
        LIMBOX_UNROLL
        for (int i = 0; i < M; ++i) s[i] = 0xffffffffu;
    } else if (y.exp < 0) {
        detail::zero_n<M>(s);
        s[M - 1] = 0x80000000u;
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
LIMBOX_NOINLINE Float<N> cbrt(const Float<N>& a, Round rnd = Round::Nearest) {
    if (!a.is_regular()) return a;

    // Integer cube root s of X, with s on M limbs and X on 3 M limbs.
    constexpr int M = N + 1;
    uint32_t X[3 * M];
    detail::zero_n<3 * M>(X);
    detail::copy_n<N>(X + 3 * M - N, a.d);
    int64_t e = a.exp;
    const int down = static_cast<int>(((-e) % 3 + 3) % 3);
    detail::shr_n<3 * M>(X, down);
    e += down;

    // w = X / 2^(96 M), in [1/8, 1).
    Float<M> w = Float<M>::special(Kind::Finite, false);
    detail::copy_n<M>(w.d, X + 2 * M);
    w.exp = 0;
    const int lz = detail::clz_n<M>(w.d);
    detail::shl_n<M>(w.d, lz);
    w.exp = -lz;
    // Newton iterations on y^3 = w.
    Float<M> y(std::cbrt(to_double(w)));
    for (int bits = 48; bits < 32 * M; bits = 2 * bits - 2) {
        y = div_u32(add(mul_2exp(y, 1), div(w, sqr(y))), 3u);
    }

    uint32_t s[M];
    if (y.exp > 0) {
        LIMBOX_UNROLL
        for (int i = 0; i < M; ++i) s[i] = 0xffffffffu;
    } else {
        detail::copy_n<M>(s, y.d);
    }

    // Exact correction so that 0 <= X - s^3 < 3 s^2 + 3 s + 1.
    constexpr int W = 3 * M + 1;
    uint32_t diff[W], step[W], square[2 * M], cube[3 * M];
    auto cube_of_s = [&]() {
        detail::sqr_n<M>(square, s);
        detail::mul_nm<2 * M, M>(cube, square, s);
    };
    auto next_step = [&]() {
        uint32_t t[W];
        detail::sqr_n<M>(square, s);
        detail::zero_n<W>(step);
        detail::copy_n<2 * M>(step, square);
        detail::zero_n<W>(t);
        detail::copy_n<M>(t, s);
        detail::add_n<W>(step, step, t);
        detail::copy_n<W>(t, step);
        detail::shl_n<W>(t, 1);
        detail::add_n<W>(step, step, t);
        detail::add_1<W>(step, 1u);
    };
    cube_of_s();
    detail::copy_n<3 * M>(diff, X);
    diff[3 * M] = 0;
    uint32_t wide[W];
    detail::copy_n<3 * M>(wide, cube);
    wide[3 * M] = 0;
    detail::sub_n<W>(diff, diff, wide);
    while (diff[3 * M] >> 31) {
        detail::sub_1<M>(s, 1u);
        next_step();
        detail::add_n<W>(diff, diff, step);
    }
    for (;;) {
        next_step();
        if (detail::cmp_n<W>(diff, step) < 0) break;
        detail::sub_n<W>(diff, diff, step);
        detail::add_1<M>(s, 1u);
    }
    const bool sticky = !detail::is_zero_n<W>(diff);
    return detail::round_pack<N, M>(a.neg != 0, e / 3, s, sticky, rnd);
}

// Integer rounding, exact like mpfr_floor, mpfr_ceil, mpfr_round and friends.
template <int N>
LIMBOX_INLINE Float<N> floor(const Float<N>& x) {
    const Float<N> t = trunc(x);
    if (x.neg && x.is_regular() && t != x) return sub(t, Float<N>::one());
    return t;
}

template <int N>
LIMBOX_INLINE Float<N> ceil(const Float<N>& x) {
    const Float<N> t = trunc(x);
    if (!x.neg && x.is_regular() && t != x) return add(t, Float<N>::one());
    return t;
}

// To the nearest integer, halfway cases away from zero.
template <int N>
LIMBOX_INLINE Float<N> round(const Float<N>& x) {
    const Float<N> t = trunc(x);
    if (!x.is_regular() || t == x) return t;
    Float<N> one = Float<N>::one();
    one.neg = x.neg;
    const Float<N> part = abs(sub(x, t));
    return cmp(part, mul_2exp(Float<N>::one(), -1)) >= 0 ? add(t, one) : t;
}

// To the nearest integer, halfway cases to even.
template <int N>
LIMBOX_INLINE Float<N> roundeven(const Float<N>& x) {
    const Float<N> t = trunc(x);
    if (!x.is_regular() || t == x) return t;
    Float<N> one = Float<N>::one();
    one.neg = x.neg;
    const int c = cmp(abs(sub(x, t)), mul_2exp(Float<N>::one(), -1));
    const bool odd = trunc(mul_2exp(t, -1)) != mul_2exp(t, -1);
    return c > 0 || (c == 0 && odd) ? add(t, one) : t;
}

// x - trunc(x), with the sign of x.
template <int N>
LIMBOX_INLINE Float<N> frac(const Float<N>& x) {
    if (x.is_nan()) return x;
    if (!x.is_regular()) return Float<N>::zero(x.neg != 0);
    Float<N> r = sub(x, trunc(x));
    r.neg = x.neg;
    return r;
}

// Like mpfr_min and mpfr_max: a NaN loses, and -0 is below +0.
template <int N>
LIMBOX_INLINE Float<N> fmin(const Float<N>& a, const Float<N>& b) {
    if (a.is_nan()) return b;
    if (b.is_nan()) return a;
    if (a.is_zero() && b.is_zero()) return a.neg ? a : b;
    return cmp(a, b) <= 0 ? a : b;
}

template <int N>
LIMBOX_INLINE Float<N> fmax(const Float<N>& a, const Float<N>& b) {
    if (a.is_nan()) return b;
    if (b.is_nan()) return a;
    if (a.is_zero() && b.is_zero()) return a.neg ? b : a;
    return cmp(a, b) >= 0 ? a : b;
}

template <int N>
LIMBOX_INLINE Float<N> copysign(Float<N> x, const Float<N>& y) {
    x.neg = y.neg;
    return x;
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
