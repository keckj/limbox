// Elementary functions.
//
// Everything is evaluated with LIMBOX_GUARD_LIMBS extra limbs and rounded once,
// so Round::Nearest results are correctly rounded unless the exact value falls
// within a few working ulps of a rounding boundary.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "arith.hpp"
#include "constants_data.hpp"

#ifndef LIMBOX_GUARD_LIMBS
#define LIMBOX_GUARD_LIMBS 2
#endif

namespace limbox {
namespace detail {

inline constexpr uint32_t pi_host[] = {LIMBOX_pi_LIMBS};
inline constexpr uint32_t two_over_pi_host[] = {LIMBOX_two_over_pi_LIMBS};
inline constexpr uint32_t ln2_host[] = {LIMBOX_ln2_LIMBS};
#if defined(__CUDACC__)
static __constant__ uint32_t pi_device[] = {LIMBOX_pi_LIMBS};
static __constant__ uint32_t two_over_pi_device[] = {LIMBOX_two_over_pi_LIMBS};
static __constant__ uint32_t ln2_device[] = {LIMBOX_ln2_LIMBS};
#endif

template <int N>
LIMBOX_INLINE Float<N> from_table(const uint32_t* table, int exp, Round rnd) {
    static_assert(N + 1 <= constant_limbs, "precision above the tabulated constants");
    uint32_t buf[N + 1];
    copy_n<N + 1>(buf, table + constant_limbs - (N + 1));
    return round_pack<N, N + 1>(false, exp, buf, true, rnd);
}

}  // namespace detail

#if defined(__CUDA_ARCH__)
#define LIMBOX_TABLE(name) detail::name##_device
#else
#define LIMBOX_TABLE(name) detail::name##_host
#endif

template <int N>
LIMBOX_INLINE Float<N> const_pi(Round rnd = Round::Nearest) {
    return detail::from_table<N>(LIMBOX_TABLE(pi), detail::pi_exp, rnd);
}
template <int N>
LIMBOX_INLINE Float<N> const_two_over_pi(Round rnd = Round::Nearest) {
    return detail::from_table<N>(LIMBOX_TABLE(two_over_pi), detail::two_over_pi_exp, rnd);
}
template <int N>
LIMBOX_INLINE Float<N> const_ln2(Round rnd = Round::Nearest) {
    return detail::from_table<N>(LIMBOX_TABLE(ln2), detail::ln2_exp, rnd);
}

#undef LIMBOX_TABLE

namespace detail {

LIMBOX_INLINE constexpr int isqrt_constexpr(int x) {
    int r = 0;
    while ((r + 1) * (r + 1) <= x) ++r;
    return r;
}

// exp(t) - 1 for |t| < 0.5: argument halving, Taylor series, then
// expm1(2 u) = expm1(u) (expm1(u) + 2), which does not lose precision.
template <int W>
LIMBOX_NOINLINE Float<W> expm1_series(const Float<W>& t) {
    if (!t.is_regular()) return t;
    constexpr int halvings = isqrt_constexpr(32 * W) * 2 / 3;
    const Float<W> u = mul_2exp(t, -halvings);
    Float<W> term = u;
    Float<W> sum = u;
    for (uint32_t i = 2;; ++i) {
        term = div_u32(mul(term, u), i);
        if (!term.is_regular() || term.exp < sum.exp - 32 * W) break;
        sum = add(sum, term);
    }
    const Float<W> two = mul_2exp(Float<W>::one(), 1);
    for (int i = 0; i < halvings; ++i) sum = mul(sum, add(sum, two));
    return sum;
}

// exp(x) = (1 + y) * 2^k, returns y. x must be finite with |x| < 2^30.
template <int W>
LIMBOX_INLINE Float<W> exp_split(const Float<W>& x, int64_t& k) {
    const double xd = to_double(x);
    k = static_cast<int64_t>(std::floor(xd * 1.4426950408889634 + 0.5));
    if (k == 0) return expm1_series(x);
    using R = Float<W + 1>;
    const R r = sub(R(x), mul(const_ln2<W + 1>(), R(static_cast<long long>(k))));
    return expm1_series(Float<W>(r));
}

template <int W>
LIMBOX_INLINE Float<W> exp_w(const Float<W>& x) {
    if (x.is_nan()) return x;
    if (x.is_inf()) return x.neg ? Float<W>::zero() : x;
    if (x.is_zero()) return Float<W>::one();
    if (x.exp > 30) return x.neg ? Float<W>::zero() : Float<W>::inf();
    int64_t k = 0;
    const Float<W> y = exp_split(x, k);
    return mul_2exp(add(Float<W>::one(), y), k);
}

template <int W>
LIMBOX_INLINE Float<W> expm1_w(const Float<W>& x) {
    if (!x.is_regular()) {
        if (x.is_inf() && x.neg) return neg(Float<W>::one());
        return x;
    }
    if (x.exp <= -2) return expm1_series(x);
    return sub(exp_w(x), Float<W>::one());
}

// Natural logarithm of a finite positive number: 2 atanh((m - 1) / (m + 1)).
template <int W>
LIMBOX_NOINLINE Float<W> log_w(const Float<W>& x) {
    if (x.is_nan()) return x;
    if (x.is_zero()) return Float<W>::inf(true);
    if (x.neg) return Float<W>::nan();
    if (x.is_inf()) return x;
    Float<W> m = x;
    long long e = x.exp;
    m.exp = 0;
    if (m.d[W - 1] < 0xb504f334u) {  // sqrt(1/2)
        m.exp = 1;
        --e;
    }
    const Float<W> one = Float<W>::one();
    const Float<W> z = div(sub(m, one), add(m, one));
    Float<W> sum = z;
    if (z.is_regular()) {
        const Float<W> z2 = sqr(z);
        Float<W> p = z;
        for (uint32_t i = 3;; i += 2) {
            p = mul(p, z2);
            const Float<W> term = div_u32(p, i);
            if (!term.is_regular() || term.exp < sum.exp - 32 * W) break;
            sum = add(sum, term);
        }
        sum = mul_2exp(sum, 1);
    }
    if (e == 0) return sum;
    return add(sum, mul(const_ln2<W>(), Float<W>(e)));
}

// sin and cos together, |x| < 2^63. Larger arguments give NaN.
template <int W>
LIMBOX_NOINLINE void sincos_w(const Float<W>& x, Float<W>& s, Float<W>& c) {
    if (!x.is_regular()) {
        if (x.is_zero()) {
            s = x;
            c = Float<W>::one();
        } else {
            s = c = Float<W>::nan();
        }
        return;
    }
    if (x.exp > 63) {
        s = c = Float<W>::nan();
        return;
    }
    Float<W> t = x;
    long long k = 0;
    if (x.exp > 0 || (x.exp == 0 && x.d[W - 1] > 0xc90fdaa2u)) {  // |x| > pi / 4
        using R = Float<W + 2>;
        const R xr(x);
        R q = mul(xr, const_two_over_pi<W + 2>());
        const R half = mul_2exp(R::one(), -1);
        q = add(q, q.neg ? neg(half) : half);
        k = to_int64(q);
        const R r = sub(xr, mul(mul_2exp(const_pi<W + 2>(), -1), R(k)));
        t = Float<W>(r);
    }
    Float<W> sn = t;
    Float<W> cs = Float<W>::one();
    Float<W> term = t;
    if (t.is_regular()) {
        for (uint32_t i = 2;; ++i) {
            term = div_u32(mul(term, t), i);
            if (!term.is_regular() || term.exp < t.exp - 32 * W) break;
            switch (i & 3u) {
                case 2: cs = sub(cs, term); break;
                case 3: sn = sub(sn, term); break;
                case 0: cs = add(cs, term); break;
                default: sn = add(sn, term); break;
            }
        }
    }
    switch (static_cast<int>(k & 3)) {
        case 0: s = sn; c = cs; break;
        case 1: s = cs; c = neg(sn); break;
        case 2: s = neg(sn); c = neg(cs); break;
        default: s = neg(cs); c = sn; break;
    }
}

template <int W>
LIMBOX_NOINLINE Float<W> atan2_w(const Float<W>& y, const Float<W>& x) {
    if (y.is_nan() || x.is_nan()) return Float<W>::nan();
    const bool negative = y.neg != 0;
    auto signed_pi = [negative](int mul_quarters) {
        // mul_quarters * pi / 4, with the sign of y.
        Float<W> r = const_pi<W>();
        r = mul_2exp(mul_u32(r, static_cast<uint32_t>(mul_quarters)), -2);
        return negative ? neg(r) : r;
    };
    if (y.is_inf()) {
        if (x.is_inf()) return signed_pi(x.neg ? 3 : 1);
        return signed_pi(2);
    }
    if (x.is_inf()) return x.neg ? signed_pi(4) : Float<W>::zero(negative);
    if (y.is_zero()) return x.neg ? signed_pi(4) : Float<W>::zero(negative);
    if (x.is_zero()) return signed_pi(2);

    const int64_t scale = x.exp > y.exp ? x.exp : y.exp;
    const Float<W> xs = mul_2exp(x, -scale);
    const Float<W> ys = mul_2exp(y, -scale);
    Float<W> theta(std::atan2(to_double(ys), to_double(xs)));
    // theta += tan(error), which converges cubically.
    for (int bits = 50; bits < 32 * W; bits = 3 * bits - 4) {
        Float<W> s, c;
        sincos_w(theta, s, c);
        const Float<W> num = sub(mul(ys, c), mul(xs, s));
        const Float<W> den = add(mul(xs, c), mul(ys, s));
        theta = add(theta, div(num, den));
    }
    return theta;
}

#define LIMBOX_W Float<N + LIMBOX_GUARD_LIMBS>

// Rounds a value whose magnitude is just above (or just below) 0.x * 2^exp.
// This settles the arguments where the series term is below every working bit.
template <int N, int M>
LIMBOX_INLINE Float<N> round_near(const Float<M>& x, int64_t exp, bool above, Round rnd) {
    constexpr int K = (M > N ? M : N) + 2;
    uint32_t buf[K];
    zero_n<K>(buf);
    LIMBOX_UNROLL
    for (int i = 0; i < M; ++i) buf[K - M + i] = x.d[i];
    if (!above) {
        sub_1<K>(buf, 1u);
        if (!(buf[K - 1] >> 31)) {
            shl_n<K>(buf, 1);
            --exp;
        }
    }
    return round_pack<N, K>(x.neg != 0, exp, buf, true, rnd);
}

// Rounds a working precision result. A value closer than 2^-40 ulp to an N limb
// number is taken to be that number, so that exact results (hypot(3, 4),
// pow(2, 3), ...) stay exact in the directed modes. An infinity means overflow.
template <int N>
LIMBOX_INLINE Float<N> finish(const LIMBOX_W& r, Round rnd) {
    if (r.is_inf()) return overflow<N>(r.neg != 0, rnd);
    constexpr int G = LIMBOX_GUARD_LIMBS;
    if constexpr (G >= 2) {
        if (r.is_regular()) {
            // The guard limbs are r.d[0 .. G - 1], r.d[G - 1] being the first one.
            bool zeros = r.d[G - 1] == 0u && r.d[G - 2] < 0x01000000u;
            bool ones = r.d[G - 1] == 0xffffffffu && r.d[G - 2] > 0xfeffffffu;
            if (zeros || ones) return Float<N>(r, Round::Nearest);
        }
    }
    return Float<N>(r, rnd);
}

// True when x^2 is below half an ulp of 1 at N limbs.
template <int N>
LIMBOX_INLINE bool is_tiny(const Float<N>& x) {
    return x.is_regular() && 2 * static_cast<int64_t>(x.exp) <= -32 * N - 2;
}

// sign * exp(t), rounded once.
template <int N>
LIMBOX_INLINE Float<N> exp_round(const LIMBOX_W& t, bool negative, Round rnd) {
    if (t.is_nan()) return Float<N>::nan();
    if (t.is_zero()) return negative ? neg(Float<N>::one()) : Float<N>::one();
    if (t.is_inf() || t.exp > 30) {
        if (!t.neg) return overflow<N>(negative, rnd);
        const bool away = rounds_away(rnd, negative, false, true, false);
        if (!away) return Float<N>::zero(negative);
        Float<N> tiny = Float<N>::one();
        tiny.neg = negative ? 1 : 0;
        tiny.exp = exponent_min;
        return tiny;
    }
    if (t.exp < -32 * (N + 1)) {
        Float<N> one = Float<N>::one();
        one.neg = negative ? 1 : 0;
        return round_near<N>(one, 1, !t.neg, rnd);
    }
    int64_t k = 0;
    LIMBOX_W m = add(LIMBOX_W::one(), exp_split(t, k));
    if (negative) m = neg(m);
    return mul_2exp(finish<N>(m, rnd), k, rnd);
}

}  // namespace detail

template <int N>
LIMBOX_NOINLINE Float<N> exp(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_inf()) return x.neg ? Float<N>::zero() : x;
    return detail::exp_round<N>(LIMBOX_W(x), false, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> expm1(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_zero() || x.is_nan()) return x;
    if (x.is_inf()) return x.neg ? neg(Float<N>::one()) : x;
    // x + x^2 / 2: above x in magnitude for x > 0, below for x < 0.
    if (x.exp <= -32 * N - 2) return detail::round_near<N>(x, x.exp, !x.neg, rnd);
    // -1 + exp(x) with exp(x) under the last bit of the result.
    if (x.neg && (x.exp > 30 || to_double(x) < -23.0 * N - 3.0)) {
        return detail::round_near<N>(neg(Float<N>::one()), 1, false, rnd);
    }
    return detail::finish<N>(detail::expm1_w(LIMBOX_W(x)), rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> log(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_zero()) return Float<N>::inf(true);
    if (x.neg) return Float<N>::nan();
    if (x.is_inf()) return x;
    return detail::finish<N>(detail::log_w(LIMBOX_W(x)), rnd);
}

template <int N>
LIMBOX_NOINLINE void sincos(const Float<N>& x, Float<N>& s, Float<N>& c, Round rnd = Round::Nearest) {
    if (detail::is_tiny(x)) {
        s = detail::round_near<N>(x, x.exp, false, rnd);
        c = detail::round_near<N>(Float<N>::one(), 1, false, rnd);
        return;
    }
    LIMBOX_W sw, cw;
    detail::sincos_w(LIMBOX_W(x), sw, cw);
    s = detail::finish<N>(sw, rnd);
    c = detail::finish<N>(cw, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> sin(const Float<N>& x, Round rnd = Round::Nearest) {
    Float<N> s, c;
    sincos(x, s, c, rnd);
    return s;
}

template <int N>
LIMBOX_INLINE Float<N> cos(const Float<N>& x, Round rnd = Round::Nearest) {
    Float<N> s, c;
    sincos(x, s, c, rnd);
    return c;
}

template <int N>
LIMBOX_NOINLINE Float<N> tan(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_zero()) return x;
    if (detail::is_tiny(x)) return detail::round_near<N>(x, x.exp, true, rnd);
    LIMBOX_W sw, cw;
    detail::sincos_w(LIMBOX_W(x), sw, cw);
    return detail::finish<N>(div(sw, cw), rnd);
}

// sinh and cosh together, from y = expm1(|x|).
template <int N>
LIMBOX_NOINLINE void sinhcosh(const Float<N>& x, Float<N>& sh, Float<N>& ch, Round rnd = Round::Nearest) {
    if (!x.is_regular()) {
        if (x.is_zero()) {
            sh = x;
            ch = Float<N>::one();
        } else if (x.is_inf()) {
            sh = x;
            ch = Float<N>::inf();
        } else {
            sh = ch = x;
        }
        return;
    }
    if (detail::is_tiny(x)) {
        sh = detail::round_near<N>(x, x.exp, true, rnd);
        ch = detail::round_near<N>(Float<N>::one(), 1, true, rnd);
        return;
    }
    const LIMBOX_W y = detail::expm1_w(abs(LIMBOX_W(x)));
    if (y.is_inf()) {
        sh = detail::overflow<N>(x.neg != 0, rnd);
        ch = detail::overflow<N>(false, rnd);
        return;
    }
    const LIMBOX_W one = LIMBOX_W::one();
    const LIMBOX_W e = add(y, one);
    LIMBOX_W s = mul_2exp(add(y, div(y, e)), -1);
    if (x.neg) s = neg(s);
    sh = detail::finish<N>(s, rnd);
    ch = detail::finish<N>(add(one, mul_2exp(mul(y, div(y, e)), -1)), rnd);
}

template <int N>
LIMBOX_INLINE Float<N> sinh(const Float<N>& x, Round rnd = Round::Nearest) {
    Float<N> s, c;
    sinhcosh(x, s, c, rnd);
    return s;
}

template <int N>
LIMBOX_INLINE Float<N> cosh(const Float<N>& x, Round rnd = Round::Nearest) {
    Float<N> s, c;
    sinhcosh(x, s, c, rnd);
    return c;
}

template <int N>
LIMBOX_NOINLINE Float<N> atan2(const Float<N>& y, const Float<N>& x, Round rnd = Round::Nearest) {
    if (y.is_regular() && x.is_regular() && !x.neg &&
        2 * (static_cast<int64_t>(y.exp) - x.exp + 1) <= -32 * (N + 1) - 2) {
        // atan(y / x) is just below y / x in magnitude, by less than one ulp of
        // the N + 1 limb quotient.
        Float<N + 1> ym(y), xm(x);
        ym.exp = 0;
        xm.exp = 0;
        const Float<N + 1> q = div(ym, xm, Round::TowardZero);
        using P = Float<2 * N + 2>;
        const bool exact = mul(P(q), P(xm)) == P(ym);
        return detail::round_near<N>(q, static_cast<int64_t>(q.exp) + y.exp - x.exp, !exact, rnd);
    }
    const LIMBOX_W r = detail::atan2_w(LIMBOX_W(y), LIMBOX_W(x));
    return detail::finish<N>(r, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> atan(const Float<N>& x, Round rnd = Round::Nearest) {
    return atan2(x, Float<N>::one(), rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> hypot(const Float<N>& x, const Float<N>& y, Round rnd = Round::Nearest) {
    if (x.is_inf() || y.is_inf()) return Float<N>::inf();
    if (x.is_nan() || y.is_nan()) return Float<N>::nan();
    if (x.is_zero()) return abs(y);
    if (y.is_zero()) return abs(x);
    const bool swap = cmpabs(x, y) < 0;
    const Float<N> hi = abs(swap ? y : x);
    const Float<N> lo = abs(swap ? x : y);
    const int64_t gap = static_cast<int64_t>(lo.exp) - hi.exp;
    if (2 * (gap + 1) <= -32 * N - 2) return detail::round_near<N>(hi, hi.exp, true, rnd);
    // Scaled so that the squares cannot overflow.
    const LIMBOX_W a = mul_2exp(LIMBOX_W(hi), -static_cast<int64_t>(hi.exp));
    const LIMBOX_W b = mul_2exp(LIMBOX_W(lo), -static_cast<int64_t>(hi.exp));
    return mul_2exp(detail::finish<N>(sqrt(add(sqr(a), sqr(b))), rnd), hi.exp, rnd);
}

// x^n by repeated squaring.
template <int N>
LIMBOX_NOINLINE Float<N> pow_int(const Float<N>& x, int n, Round rnd = Round::Nearest) {
    LIMBOX_W base(x);
    LIMBOX_W result = LIMBOX_W::one();
    uint32_t m = n < 0 ? 0u - static_cast<uint32_t>(n) : static_cast<uint32_t>(n);
    while (m) {
        if (m & 1u) result = mul(result, base);
        m >>= 1;
        if (m) base = sqr(base);
    }
    if (n < 0) result = div(LIMBOX_W::one(), result);
    return detail::finish<N>(result, rnd);
}

// x^y with the special values of MPFR.
template <int N>
LIMBOX_NOINLINE Float<N> pow(const Float<N>& x, const Float<N>& y, Round rnd = Round::Nearest) {
    if (y.is_zero() || (x == Float<N>::one())) return Float<N>::one();
    if (x.is_nan() || y.is_nan()) return Float<N>::nan();
    if (y.is_inf()) {
        const int c = x.is_inf() ? 1 : cmpabs(x, Float<N>::one());
        if (c == 0) return Float<N>::one();
        return (c > 0) != (y.neg != 0) ? Float<N>::inf() : Float<N>::zero();
    }
    const bool integer = trunc(y) == y;
    const bool odd = integer && trunc(mul_2exp(y, -1)) != mul_2exp(y, -1);
    const bool negative = x.neg && odd;
    if (x.is_zero()) return y.neg ? Float<N>::inf(negative) : Float<N>::zero(negative);
    if (x.is_inf()) return y.neg ? Float<N>::zero(negative) : Float<N>::inf(negative);
    // Only integer exponents keep a negative base real.
    if (x.neg && !integer) return Float<N>::nan();
    const LIMBOX_W t = mul(LIMBOX_W(y), detail::log_w(abs(LIMBOX_W(x))));
    return detail::exp_round<N>(t, negative, rnd);
}

#undef LIMBOX_W

}  // namespace limbox
