// Elementary functions.
//
// Everything is evaluated with LIMBOX_GUARD_LIMBS extra limbs and rounded once,
// so Round::Nearest results are correctly rounded unless the exact value falls
// within a few working ulps of a rounding boundary. In the directed modes the
// working value is first moved by an error margin, so that the result is always
// on the requested side of the exact value: usable for interval arithmetic.
// SPDX-License-Identifier: MIT
#pragma once

#include "arith.hpp"
#include "fixed.hpp"
#include "constants_data.hpp"
#include "math_tables.hpp"

#ifndef LIMBOX_GUARD_LIMBS
#define LIMBOX_GUARD_LIMBS 2
#endif

namespace limbox {
namespace detail {

#if !defined(__CUDACC_RTC__)
inline constexpr uint32_t pi_host[] = {LIMBOX_pi_LIMBS};
inline constexpr uint32_t two_over_pi_host[] = {LIMBOX_two_over_pi_LIMBS};
inline constexpr uint32_t ln2_host[] = {LIMBOX_ln2_LIMBS};
inline constexpr uint32_t log_table_host[] = {LIMBOX_LOG_TABLE};
inline constexpr uint32_t exp_table_host[] = {LIMBOX_EXP_TABLE};
inline constexpr uint32_t ln10_host[] = {LIMBOX_ln10_LIMBS};
#endif
#if defined(__CUDACC__)
static __constant__ uint32_t pi_device[] = {LIMBOX_pi_LIMBS};
static __constant__ uint32_t two_over_pi_device[] = {LIMBOX_two_over_pi_LIMBS};
static __constant__ uint32_t ln2_device[] = {LIMBOX_ln2_LIMBS};
static __constant__ uint32_t ln10_device[] = {LIMBOX_ln10_LIMBS};
static __constant__ uint32_t log_table_device[] = {LIMBOX_LOG_TABLE};
static __constant__ uint32_t exp_table_device[] = {LIMBOX_EXP_TABLE};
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

template <int N>
LIMBOX_INLINE Float<N> const_ln10(Round rnd = Round::Nearest) {
    return detail::from_table<N>(LIMBOX_TABLE(ln10), detail::ln10_exp, rnd);
}

#undef LIMBOX_TABLE

namespace detail {

LIMBOX_INLINE constexpr int isqrt_constexpr(int x) {
    int r = 0;
    while ((r + 1) * (r + 1) <= x) ++r;
    return r;
}

// Argument halvings before the series of expm1.
#ifndef LIMBOX_HALVINGS
#define LIMBOX_HALVINGS(bits) (::limbox::detail::isqrt_constexpr(bits) / 2)
#endif

// Entry `index` of one of the tables, for W <= LIMBOX_TABLE_LIMBS and a
// nonzero value.
template <int W>
LIMBOX_INLINE Float<W> table_at(const uint32_t* table, int index) {
    const uint32_t* entry = table + index * (LIMBOX_TABLE_LIMBS + 2);
    Float<W> r = Float<W>::special(Kind::Finite, entry[1] != 0u);
    r.exp = static_cast<int32_t>(entry[0]);
    copy_n<W>(r.d, entry + 2 + LIMBOX_TABLE_LIMBS - W);
    return r;
}

#if defined(__CUDA_ARCH__)
#define LIMBOX_TABLE(name) ::limbox::detail::name##_table_device
#else
#define LIMBOX_TABLE(name) ::limbox::detail::name##_table_host
#endif

// exp(t) - 1 for |t| < 0.5: argument halving, Taylor series, then
// expm1(2 u) = expm1(u) (expm1(u) + 2), which does not lose precision.
template <int W, int halvings = LIMBOX_HALVINGS(32 * W)>
LIMBOX_NOINLINE Float<W> expm1_series(const Float<W>& t) {
    if (!t.is_regular()) return t;
    const Float<W> u = mul_2exp(t, -halvings);
    // expm1(u) = u (1 + s), s = sum u^k / (k + 1)!
    uint32_t a[W], term[W], s[W];
    fixed_from<W>(a, u);
    fixed_div<W>(term, a, 2u);
    zero_n<W>(s);
    const bool negative = u.neg != 0;
    for (uint32_t k = 1; !is_zero_n<W>(term); ++k) {
        if (negative && !(k & 1u)) sub_n<W>(s, s, term);
        else add_n<W>(s, s, term);
        fixed_mul<W>(term, term, a);
        fixed_div<W>(term, term, k + 2u);
    }
    // For negative u the terms alternate and s holds the opposite of the sum.
    const Float<W> correction = mul(u, fixed_to_float<W>(s, negative));
    Float<W> sum = add(u, correction);
    const Float<W> two = mul_2exp(Float<W>::one(), 1);
    for (int i = 0; i < halvings; ++i) sum = mul(sum, add(sum, two));
    return sum;
}

// exp(x) = (1 + y) * 2^k, returns y. x must be finite with |x| < 2^30.
template <int W>
LIMBOX_INLINE Float<W> exp_split(const Float<W>& x, int64_t& k) {
    const double xd = to_double(x);
    using R = Float<W + 1>;
    if constexpr (W <= LIMBOX_TABLE_LIMBS) {
        // x = (k + i / 128) ln 2 + r with |i| <= 64, and 2^(i / 128) from the table.
        const int64_t j = static_cast<int64_t>(std::floor(xd * (128.0 * 1.4426950408889634) + 0.5));
        k = (j + 64) >> 7;
        if (j == 0) return expm1_series<W, 0>(x);
        const int i = static_cast<int>(j - k * 128);
        const R r = sub(R(x), mul_2exp(mul(const_ln2<W + 1>(), R(static_cast<long long>(j))), -7));
        const Float<W> y = expm1_series<W, 0>(Float<W>(r));
        if (i == 0) return y;
        const Float<W> e = table_at<W>(LIMBOX_TABLE(exp), i + LIMBOX_EXP_TABLE_LAST);
        return add(e, add(y, mul(e, y)));
    } else {
        k = static_cast<int64_t>(std::floor(xd * 1.4426950408889634 + 0.5));
        if (k == 0) return expm1_series(x);
        const R r = sub(R(x), mul(const_ln2<W + 1>(), R(static_cast<long long>(k))));
        return expm1_series(Float<W>(r));
    }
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

// atanh(z) = z + z^3 / 3 + z^5 / 5 + ..., for |z| below about 0.3.
template <int W>
LIMBOX_NOINLINE Float<W> atanh_series(const Float<W>& z) {
    if (!z.is_regular()) return z;
    uint32_t v[W], power[W], term[W], s[W];
    fixed_from<W>(v, z);
    fixed_mul<W>(v, v, v);
    copy_n<W>(power, v);
    zero_n<W>(s);
    for (uint32_t i = 3;; i += 2) {
        fixed_div<W>(term, power, i);
        if (is_zero_n<W>(term)) break;
        add_n<W>(s, s, term);
        fixed_mul<W>(power, power, v);
    }
    return add(z, mul(z, fixed_to_float<W>(s, false)));
}

// x = m 2^e with m in [sqrt(1/2), sqrt(2)): returns log(m) = log(c) + 2 atanh((m - c) / (m + c)),
// c the multiple of 1/128 nearest to m (1 above the precision of the table).
// x must be finite and positive.
template <int W>
LIMBOX_NOINLINE Float<W> log_reduced(const Float<W>& x, long long& e) {
    Float<W> m = x;
    e = x.exp;
    m.exp = 0;
    if (m.d[W - 1] < 0xb504f334u) {  // sqrt(1/2)
        m.exp = 1;
        --e;
    }
    int j = 128;
    if constexpr (W <= LIMBOX_TABLE_LIMBS) j = static_cast<int>(to_double(m) * 128.0 + 0.5);
    const Float<W> c(j * 0x1p-7);
    const Float<W> l = mul_2exp(atanh_series(div(sub(m, c), add(m, c))), 1);
    if constexpr (W <= LIMBOX_TABLE_LIMBS) {
        if (j != 128) return add(table_at<W>(LIMBOX_TABLE(log), j - LIMBOX_LOG_TABLE_FIRST), l);
    }
    return l;
}

// Natural logarithm, with the special values of log.
template <int W>
LIMBOX_INLINE Float<W> log_w(const Float<W>& x) {
    if (x.is_nan()) return x;
    if (x.is_zero()) return Float<W>::inf(true);
    if (x.neg) return Float<W>::nan();
    if (x.is_inf()) return x;
    long long e = 0;
    const Float<W> l = log_reduced(x, e);
    if (e == 0) return l;
    return add(l, mul(const_ln2<W>(), Float<W>(e)));
}

// log(1 + t) for t > -1, accurate for small t.
template <int W>
LIMBOX_INLINE Float<W> log1p_w(const Float<W>& t) {
    if (!t.is_regular()) return t;
    if (t.exp <= -1) {
        const Float<W> two = mul_2exp(Float<W>::one(), 1);
        return mul_2exp(atanh_series(div(t, add(t, two))), 1);
    }
    return log_w(add(Float<W>::one(), t));
}

// x - k pi / 2 with |result| <= pi / 4, evaluated with R limbs.
template <int R>
LIMBOX_NOINLINE Float<R> reduce_half_pi(const Float<R>& x, long long& k) {
    Float<R> q = mul(x, const_two_over_pi<R>());
    const Float<R> half = mul_2exp(Float<R>::one(), -1);
    q = add(q, q.neg ? neg(half) : half);
    k = to_int64(q);
    return sub(x, mul(mul_2exp(const_pi<R>(), -1), Float<R>(k)));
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
        const Float<W + 2> r = reduce_half_pi(Float<W + 2>(x), k);
        if (r.is_regular() && x.exp - r.exp <= 40) {
            t = Float<W>(r);
        } else {
            // x is very close to a multiple of pi / 2.
            constexpr int wide = 2 * W + 1;
            static_assert(wide < constant_limbs, "precision too high for sin, cos, tan and atan");
            t = Float<W>(reduce_half_pi(Float<wide>(x), k));
        }
    }
    Float<W> sn = t;
    Float<W> cs = Float<W>::one();
    if (t.is_regular()) {
        // cos t = 1 - c and sin t = t (1 - s), with v = t^2,
        // c = v / 2! - v^2 / 4! + ... and s = v / 3! - v^2 / 5! + ...
        uint32_t v[W], term[W], part[W], c[W], s2[W];
        fixed_from<W>(v, t);
        fixed_mul<W>(v, v, v);
        fixed_div<W>(term, v, 2u);
        zero_n<W>(c);
        zero_n<W>(s2);
        for (uint32_t i = 1; !is_zero_n<W>(term); ++i) {
            fixed_div<W>(part, term, 2u * i + 1u);
            if (i & 1u) {
                add_n<W>(c, c, term);
                add_n<W>(s2, s2, part);
            } else {
                sub_n<W>(c, c, term);
                sub_n<W>(s2, s2, part);
            }
            fixed_mul<W>(term, part, v);
            fixed_div<W>(term, term, 2u * i + 2u);
        }
        cs = sub(cs, fixed_to_float<W>(c, false));
        sn = sub(t, mul(t, fixed_to_float<W>(s2, false)));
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

// Directed rounding of a positive K limb value d * 2^exp that is off by less
// than one unit of its limb `at`, with the sign applied: the value is moved
// that far first, up when the magnitude must not be below the exact one, down
// otherwise, so that the result is on the right side.
template <int N, int K>
LIMBOX_INLINE Float<N> round_outward(bool negative, int64_t exp, const uint32_t* d, int at, Round rnd) {
    const bool away = rounds_away(rnd, negative, false, true, false);
    uint32_t buf[K];
    copy_n<K>(buf, d);
    bool sticky = !away;
    uint32_t carry = 1u;
    LIMBOX_UNROLL
    for (int i = 0; i < K; ++i) {
        if (i < at) continue;
        const uint32_t v = buf[i];
        buf[i] = away ? v + carry : v - carry;
        carry = carry && (away ? buf[i] == 0u : v == 0u) ? 1u : 0u;
    }
    if (away && carry) {
        sticky = (buf[0] & 1u) != 0u;
        shr_n<K>(buf, 1);
        buf[K - 1] |= 0x80000000u;
        ++exp;
    } else if (!away && !(buf[K - 1] >> 31)) {
        shl_n<K>(buf, 1);
        --exp;
    }
    return round_pack<N, K>(negative, exp, buf, sticky, rnd);
}

// Rounds a working precision result times 2^k, only once even when the scaled
// value underflows. An infinity means overflow.
//
// The working value is off by less than 2^-32 ulp of the result (one unit of
// its second limb from the top of the guard limbs), which is the margin of the
// directed modes. Exact results are handled by the callers.
template <int N>
LIMBOX_INLINE Float<N> finish_scaled(const LIMBOX_W& r, int64_t k, Round rnd) {
    if (r.is_inf()) return overflow<N>(r.neg != 0, rnd);
    if (!r.is_regular()) return Float<N>::special(r.kind, r.neg != 0);
    constexpr int G = LIMBOX_GUARD_LIMBS;
    static_assert(G >= 2, "the error margin needs two guard limbs");
    if (rnd == Round::Nearest) return round_pack<N, N + G>(r.neg != 0, r.exp + k, r.d, false, rnd);
    return round_outward<N, N + G>(r.neg != 0, r.exp + k, r.d, G - 1, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> finish(const LIMBOX_W& r, Round rnd) {
    return finish_scaled<N>(r, 0, rnd);
}

// True when r is so close to an N limb number that the exact value may be one.
template <int N>
LIMBOX_INLINE bool looks_exact(const LIMBOX_W& r) {
    constexpr int G = LIMBOX_GUARD_LIMBS;
    const bool zeros = r.d[G - 1] == 0u && r.d[G - 2] < 0x01000000u;
    const bool ones = r.d[G - 1] == 0xffffffffu && r.d[G - 2] > 0xfeffffffu;
    return r.is_regular() && (zeros || ones);
}

// True when the operation is exact: rounding it down and up gives the same.
template <int N>
LIMBOX_INLINE bool exact_mul(const Float<N>& a, const Float<N>& b, Float<N>& r) {
    r = mul(a, b, Round::TowardZero);
    return r == mul(a, b, Round::Away);
}

template <int N>
LIMBOX_INLINE bool exact_sqrt(const Float<N>& a, Float<N>& r) {
    r = sqrt(a, Round::TowardZero);
    return r == sqrt(a, Round::Away);
}

template <int N>
LIMBOX_INLINE bool is_power_of_two(const Float<N>& x) {
    if (!x.is_regular() || x.d[N - 1] != 0x80000000u) return false;
    for (int i = 0; i < N - 1; ++i) {
        if (x.d[i] != 0u) return false;
    }
    return true;
}

// x^y for x > 0, x != 1 or y integer, when the result is a binary number of at
// most N limbs (or a power of two out of the range): returns it, with the given
// sign, rounded once. Returns false for every other x and y.
template <int N>
LIMBOX_NOINLINE bool exact_pow(Float<N> x, Float<N> y, bool negative, Round rnd, Float<N>& r) {
    // y = a / 2^b: x must be a perfect 2^b-th power.
    while (trunc(y) != y) {
        Float<N> root;
        if (!exact_sqrt(x, root)) return false;
        x = root;
        y = mul_2exp(y, 1);
    }
    if (is_power_of_two(x)) {
        const int64_t e = static_cast<int64_t>(x.exp) - 1;
        if (e != 0 && y.exp > 31) return false;
        Float<N> one = Float<N>::one();
        one.neg = negative ? 1 : 0;
        r = mul_2exp(one, e == 0 ? 0 : e * to_int64(y), rnd);
        return true;
    }
    // The odd part of x is at least 3: the power needs more than y bits.
    if (y.neg || y.exp > 31 || to_int64(y) > 32 * N) return false;
    const int n = static_cast<int>(to_int64(y));
    Float<N> p = x;
    for (int i = 1; i < n; ++i) {
        Float<N> next;
        if (!exact_mul(p, x, next)) return false;
        p = next;
    }
    r = negative ? neg(p) : p;
    return true;
}

// 10^n for 0 <= n, when it is a number of N limbs.
template <int N>
LIMBOX_NOINLINE bool exact_pow10(long long n, Float<N>& r) {
    // 5^n has more than 2.32 n bits.
    if (n < 0 || n > 14 * N) return false;
    r = Float<N>::one();
    for (int i = 0; i < static_cast<int>(n); ++i) {
        const Float<N> next = mul_u32(r, 10u, Round::TowardZero);
        if (!(next == mul_u32(r, 10u, Round::Away))) return false;
        r = next;
    }
    return true;
}

// True when x^2 is below half an ulp of 1 at N limbs.
template <int N>
LIMBOX_INLINE bool is_tiny(const Float<N>& x) {
    return x.is_regular() && 2 * static_cast<int64_t>(x.exp) <= -32 * N - 2;
}

// sign * exp(t), rounded once.
template <int N, int M>
LIMBOX_INLINE Float<N> exp_round(const Float<M>& t, bool negative, Round rnd) {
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
    LIMBOX_W m(add(Float<M>::one(), exp_split(t, k)));
    if (negative) m = neg(m);
    return finish_scaled<N>(m, k, rnd);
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
    if (x.is_zero()) {
        s = x;
        c = Float<N>::one();
        return;
    }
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
    // exp(-|x|) is below every working bit: both are exp(|x| - ln 2).
    if (x.exp > 3 && std::fabs(to_double(x)) > 12.0 * N + 32.0) {
        using R = Float<N + LIMBOX_GUARD_LIMBS + 1>;
        const R t = sub(abs(R(x)), const_ln2<N + LIMBOX_GUARD_LIMBS + 1>());
        sh = detail::exp_round<N>(t, x.neg != 0, rnd);
        ch = detail::exp_round<N>(t, false, rnd);
        return;
    }
    const LIMBOX_W y = detail::expm1_w(abs(LIMBOX_W(x)));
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
        // atan(q) = q - q^3 / 3 + ... A quotient of N limb numbers that is not an
        // N limb number stays 2^(-64 N) away from all of them, so P limbs tell
        // on which side of a rounding boundary the result is.
        constexpr int P = 2 * N + 3;
        Float<P> ym(y), xm(x);
        ym.exp = 0;
        xm.exp = 0;
        const Float<P> q = div(ym, xm, Round::TowardZero);
        const bool exact = q == div(ym, xm, Round::Away);
        const int64_t shift = static_cast<int64_t>(y.exp) - x.exp;
        const Float<P> aq = abs(q);
        Float<P> v = q;
        bool above = !exact;
        if (!exact) {
            const Float<P> c = mul_2exp(div_u32(mul(aq, sqr(aq)), 3u), 2 * shift);
            if (c.is_regular() && c.exp > aq.exp - 32 * P) {
                v = sub(aq, c, Round::TowardZero);
                v.neg = q.neg;
            }
        }
        // v is off by less than q^4 (the next term of the series) and the
        // truncation of the quotient, relatively,
        // which may cross a boundary: in the directed modes, use the margin.
        // In nearest, v and the sticky bit settle the ties.
        if (rnd != Round::Nearest) return detail::round_outward<N, P>(v.neg != 0, v.exp + shift, v.d, 1, rnd);
        return detail::round_near<N>(v, v.exp + shift, above, rnd);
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
    const LIMBOX_W r = sqrt(add(sqr(a), sqr(b)));
    if (detail::looks_exact<N>(r)) {
        // With twice the limbs the squares are exact, and so is their sum when
        // the root can be a number of N limbs (hypot(3, 4) = 5).
        using E = Float<2 * N>;
        const E ea = mul_2exp(E(hi), -static_cast<int64_t>(hi.exp));
        const E eb = mul_2exp(E(lo), -static_cast<int64_t>(hi.exp));
        const E a2 = sqr(ea), b2 = sqr(eb);
        const E sum = add(a2, b2, Round::TowardZero);
        E root;
        if (sum == add(a2, b2, Round::Away) && detail::exact_sqrt(sum, root)) {
            return mul_2exp(Float<N>(root, rnd), hi.exp, rnd);
        }
    }
    return mul_2exp(detail::finish_scaled<N>(r, 0, rnd), hi.exp, rnd);
}

// x^n by repeated squaring, with the exponent kept apart so that nothing can
// overflow on the way.
template <int N>
LIMBOX_NOINLINE Float<N> pow_int(const Float<N>& x, int n, Round rnd = Round::Nearest) {
    if (n == 0) return Float<N>::one();
    if (x.is_nan()) return x;
    const bool negative = x.neg && (n & 1);
    if (x.is_zero()) return n < 0 ? Float<N>::inf(negative) : Float<N>::zero(negative);
    if (x.is_inf()) return n < 0 ? Float<N>::zero(negative) : Float<N>::inf(negative);

    Float<N> exact;
    if (detail::exact_pow(abs(x), Float<N>(n), negative, rnd, exact)) return exact;

    // One more limb: the error of each product is multiplied by up to |n|.
    using R = Float<N + LIMBOX_GUARD_LIMBS + 1>;
    R base = abs(R(x));
    int64_t base_exp = base.exp;
    base.exp = 0;
    R result = R::one();
    int64_t result_exp = 0;
    uint32_t m = n < 0 ? 0u - static_cast<uint32_t>(n) : static_cast<uint32_t>(n);
    while (m) {
        if (m & 1u) {
            result = mul(result, base);
            result_exp += base_exp + result.exp;
            result.exp = 0;
        }
        m >>= 1;
        if (m) {
            base = sqr(base);
            base_exp = 2 * base_exp + base.exp;
            base.exp = 0;
        }
    }
    if (n < 0) {
        result = div(R::one(), result);
        result_exp = -result_exp;
    }
    if (negative) result = neg(result);
    return detail::finish_scaled<N>(LIMBOX_W(result), result_exp, rnd);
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
    Float<N> exact;
    if (detail::exact_pow(abs(x), y, negative, rnd, exact)) return exact;
    // One more limb: |t| can reach 2^30, which costs as many bits.
    using R = Float<N + LIMBOX_GUARD_LIMBS + 1>;
    const R t = mul(R(y), detail::log_w(abs(R(x))));
    // |x| != 1 here: a zero is an underflow, on either side of 1.
    if (t.is_zero()) {
        Float<N> one = Float<N>::one();
        one.neg = negative ? 1 : 0;
        const bool above = (cmpabs(x, Float<N>::one()) > 0) != (y.neg != 0);
        return detail::round_near<N>(one, 1, above, rnd);
    }
    return detail::exp_round<N>(t, negative, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> exp2(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_inf()) return x.neg ? Float<N>::zero() : x;
    if (x.is_zero()) return Float<N>::one();
    if (x.exp > 31) {
        // Far outside the range: any value of the right sign does.
        const Float<N> far = mul_2exp(Float<N>::one(), 40);
        return detail::exp_round<N>(x.neg ? neg(far) : far, false, rnd);
    }
    // 1 + x log(2) with x log(2) far below the last bit.
    if (x.exp <= -32 * N - 2) return detail::round_near<N>(Float<N>::one(), 1, !x.neg, rnd);
    const LIMBOX_W xw(x);
    const LIMBOX_W half = mul_2exp(LIMBOX_W::one(), -1);
    const long long k = to_int64(add(xw, x.neg ? neg(half) : half));
    const LIMBOX_W f = sub(xw, LIMBOX_W(k));
    LIMBOX_W m = LIMBOX_W::one();
    if (f.is_zero()) return mul_2exp(Float<N>::one(), k, rnd);
    m = add(m, detail::expm1_series(mul(f, const_ln2<N + LIMBOX_GUARD_LIMBS>())));
    return detail::finish_scaled<N>(m, k, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> exp10(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_inf()) return x.neg ? Float<N>::zero() : x;
    if (x.is_zero()) return Float<N>::one();
    if (x.exp <= -32 * N - 4) return detail::round_near<N>(Float<N>::one(), 1, !x.neg, rnd);
    Float<N> exact;
    if (!x.neg && x.exp <= 31 && trunc(x) == x && detail::exact_pow10(to_int64(x), exact)) return exact;
    using R = Float<N + LIMBOX_GUARD_LIMBS + 1>;
    R t = mul(R(x), const_ln10<N + LIMBOX_GUARD_LIMBS + 1>());
    // Far outside the range: any value of the right sign does.
    if (x.exp > 30) t = x.neg ? neg(mul_2exp(R::one(), 40)) : mul_2exp(R::one(), 40);
    return detail::exp_round<N>(t, false, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> log2(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_zero()) return Float<N>::inf(true);
    if (x.neg) return Float<N>::nan();
    if (x.is_inf()) return x;
    if (detail::is_power_of_two(x)) return Float<N>(static_cast<long long>(x.exp) - 1);
    long long e = 0;
    const LIMBOX_W l = detail::log_reduced(LIMBOX_W(x), e);
    const LIMBOX_W r = add(div(l, const_ln2<N + LIMBOX_GUARD_LIMBS>()), LIMBOX_W(e));
    return detail::finish<N>(r, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> log10(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_zero()) return Float<N>::inf(true);
    if (x.neg) return Float<N>::nan();
    if (x.is_inf()) return x;
    const LIMBOX_W r = div(detail::log_w(LIMBOX_W(x)), const_ln10<N + LIMBOX_GUARD_LIMBS>());
    // log10(1000) = 3.
    if (x.exp > 0 && r.is_regular() && !r.neg && trunc(x) == x) {
        const long long n = static_cast<long long>(to_double(r) + 0.5);
        Float<N> power;
        if (detail::exact_pow10(n, power) && power == x) return Float<N>(n);
    }
    return detail::finish<N>(r, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> log1p(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_zero() || x.is_nan()) return x;
    if (x.is_inf()) return x.neg ? Float<N>::nan() : x;
    if (x.neg) {
        const int c = cmpabs(x, Float<N>::one());
        if (c == 0) return Float<N>::inf(true);
        if (c > 0) return Float<N>::nan();
    }
    // x - x^2 / 2: below x in magnitude for x > 0, above for x < 0.
    if (x.exp <= -32 * N - 2) return detail::round_near<N>(x, x.exp, x.neg != 0, rnd);
    return detail::finish<N>(detail::log1p_w(LIMBOX_W(x)), rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> tanh(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_zero() || x.is_nan()) return x;
    Float<N> one = Float<N>::one();
    one.neg = x.neg;
    if (x.is_inf()) return one;
    if (detail::is_tiny(x)) return detail::round_near<N>(x, x.exp, false, rnd);
    // 1 - tanh(|x|) is below every bit of the result.
    if (x.exp > 3 && std::fabs(to_double(x)) > 12.0 * N + 2.0) return detail::round_near<N>(one, 1, false, rnd);
    const LIMBOX_W y = detail::expm1_w(mul_2exp(abs(LIMBOX_W(x)), 1));
    LIMBOX_W r = div(y, add(y, mul_2exp(LIMBOX_W::one(), 1)));
    r.neg = x.neg;
    return detail::finish<N>(r, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> asin(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_zero() || x.is_nan()) return x;
    if (x.is_inf() || cmpabs(x, Float<N>::one()) > 0) return Float<N>::nan();
    if (detail::is_tiny(x)) return detail::round_near<N>(x, x.exp, true, rnd);
    const LIMBOX_W xw(x);
    const LIMBOX_W one = LIMBOX_W::one();
    const LIMBOX_W c = sqrt(mul(sub(one, xw), add(one, xw)));
    return detail::finish<N>(detail::atan2_w(xw, c), rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> acos(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.is_inf() || cmpabs(x, Float<N>::one()) > 0) return Float<N>::nan();
    if (x == Float<N>::one()) return Float<N>::zero();
    const LIMBOX_W xw(x);
    const LIMBOX_W one = LIMBOX_W::one();
    const LIMBOX_W s = sqrt(mul(sub(one, xw), add(one, xw)));
    return detail::finish<N>(detail::atan2_w(s, xw), rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> asinh(const Float<N>& x, Round rnd = Round::Nearest) {
    if (!x.is_regular()) return x;
    if (detail::is_tiny(x)) return detail::round_near<N>(x, x.exp, false, rnd);
    const LIMBOX_W a = abs(LIMBOX_W(x));
    const LIMBOX_W one = LIMBOX_W::one();
    LIMBOX_W r;
    if (x.exp > 16 * N + 40) {
        // log(2 |x|), the next term is 1 / (4 x^2).
        r = add(detail::log_w(a), const_ln2<N + LIMBOX_GUARD_LIMBS>());
    } else {
        const LIMBOX_W a2 = sqr(a);
        r = detail::log1p_w(add(a, div(a2, add(one, sqrt(add(one, a2))))));
    }
    r.neg = x.neg;
    return detail::finish<N>(r, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> acosh(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_nan()) return x;
    if (x.neg || x.is_zero() || (x.is_finite() && cmpabs(x, Float<N>::one()) < 0)) return Float<N>::nan();
    if (x.is_inf()) return x;
    if (x == Float<N>::one()) return Float<N>::zero();
    const LIMBOX_W a(x);
    LIMBOX_W r;
    if (x.exp > 16 * N + 40) {
        r = add(detail::log_w(a), const_ln2<N + LIMBOX_GUARD_LIMBS>());
    } else {
        const LIMBOX_W t = sub(a, LIMBOX_W::one());
        r = detail::log1p_w(add(t, sqrt(mul(t, add(t, mul_2exp(LIMBOX_W::one(), 1))))));
    }
    return detail::finish<N>(r, rnd);
}

template <int N>
LIMBOX_NOINLINE Float<N> atanh(const Float<N>& x, Round rnd = Round::Nearest) {
    if (x.is_zero() || x.is_nan()) return x;
    const int c = x.is_inf() ? 1 : cmpabs(x, Float<N>::one());
    if (c > 0) return Float<N>::nan();
    if (c == 0) return Float<N>::inf(x.neg != 0);
    if (detail::is_tiny(x)) return detail::round_near<N>(x, x.exp, true, rnd);
    const LIMBOX_W a = abs(LIMBOX_W(x));
    LIMBOX_W r = mul_2exp(detail::log1p_w(div(mul_2exp(a, 1), sub(LIMBOX_W::one(), a))), -1);
    r.neg = x.neg;
    return detail::finish<N>(r, rnd);
}

#undef LIMBOX_W

}  // namespace limbox
