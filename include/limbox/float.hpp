// Float<N>: binary floating point with 32 * N bits of precision.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "limbs.hpp"

namespace limbox {

enum class Round : uint8_t {
    Nearest,     // to nearest, ties to even (MPFR_RNDN)
    TowardZero,  // MPFR_RNDZ
    Up,          // toward +inf, MPFR_RNDU
    Down,        // toward -inf, MPFR_RNDD
    Away         // away from zero, MPFR_RNDA
};

enum class Kind : uint8_t { Zero, Finite, Inf, NaN };

// Same default exponent range as MPFR.
inline constexpr int32_t exponent_max = (1 << 30) - 1;
inline constexpr int32_t exponent_min = 1 - (1 << 30);

// Value of a finite number: (-1)^neg * 0.d[N-1] d[N-2] ... d[0] * 2^exp,
// with the top bit of d[N-1] set (MPFR convention, mantissa in [0.5, 1)).
// The limbs and exponent of zeros, infinities and NaNs are all zero.
template <int N>
struct Float {
    static_assert(N >= 1, "limbox::Float needs at least one limb");
    static constexpr int limbs = N;
    static constexpr int precision = 32 * N;

    uint32_t d[N];
    int32_t exp;
    uint8_t neg;
    Kind kind;

    Float() = default;

    LIMBOX_INLINE explicit Float(double x, Round rnd = Round::Nearest);
    LIMBOX_INLINE explicit Float(int x) : Float(static_cast<long long>(x)) {}
    LIMBOX_INLINE explicit Float(long x) : Float(static_cast<long long>(x)) {}
    LIMBOX_INLINE explicit Float(long long x, Round rnd = Round::Nearest);
    LIMBOX_INLINE explicit Float(unsigned long long x, Round rnd = Round::Nearest);
    template <int M>
    LIMBOX_INLINE explicit Float(const Float<M>& x, Round rnd = Round::Nearest);

    LIMBOX_INLINE bool is_zero() const { return kind == Kind::Zero; }
    LIMBOX_INLINE bool is_finite() const { return kind == Kind::Zero || kind == Kind::Finite; }
    LIMBOX_INLINE bool is_regular() const { return kind == Kind::Finite; }
    LIMBOX_INLINE bool is_inf() const { return kind == Kind::Inf; }
    LIMBOX_INLINE bool is_nan() const { return kind == Kind::NaN; }
    LIMBOX_INLINE bool signbit() const { return neg != 0; }

    static LIMBOX_INLINE Float special(Kind k, bool negative) {
        Float r;
        detail::zero_n<N>(r.d);
        r.exp = 0;
        r.neg = negative ? 1 : 0;
        r.kind = k;
        return r;
    }
    static LIMBOX_INLINE Float zero(bool negative = false) { return special(Kind::Zero, negative); }
    static LIMBOX_INLINE Float inf(bool negative = false) { return special(Kind::Inf, negative); }
    static LIMBOX_INLINE Float nan() { return special(Kind::NaN, false); }
    static LIMBOX_INLINE Float one() {
        Float r = special(Kind::Finite, false);
        r.d[N - 1] = 0x80000000u;
        r.exp = 1;
        return r;
    }
};

namespace detail {

LIMBOX_INLINE bool rounds_away(Round rnd, bool neg, bool guard, bool sticky, bool odd) {
    switch (rnd) {
        case Round::Nearest:    return guard && (sticky || odd);
        case Round::TowardZero: return false;
        case Round::Up:         return !neg && (guard || sticky);
        case Round::Down:       return neg && (guard || sticky);
        case Round::Away:       return guard || sticky;
    }
    return false;
}

template <int N>
LIMBOX_INLINE Float<N> overflow(bool neg, Round rnd) {
    const bool to_inf = rnd == Round::Nearest || rnd == Round::Away ||
                        (rnd == Round::Up && !neg) || (rnd == Round::Down && neg);
    if (to_inf) return Float<N>::inf(neg);
    Float<N> r = Float<N>::special(Kind::Finite, neg);
    LIMBOX_UNROLL
    for (int i = 0; i < N; ++i) r.d[i] = 0xffffffffu;
    r.exp = exponent_max;
    return r;
}

// Rounds the value 0.x[M-1..0] * 2^e (x normalized, M > N) to N limbs.
// `sticky` tells that the exact value is strictly above x.
template <int N, int M>
LIMBOX_INLINE Float<N> round_pack(bool neg, int64_t e, const uint32_t* x, bool sticky, Round rnd) {
    static_assert(M > N, "round_pack needs at least one guard limb");
    Float<N> r;
    r.neg = neg ? 1 : 0;
    r.kind = Kind::Finite;
    LIMBOX_UNROLL
    for (int i = 0; i < N; ++i) r.d[i] = x[M - N + i];

    const uint32_t g = x[M - N - 1];
    const bool guard = (g >> 31) != 0;
    uint32_t rest = g << 1;
    LIMBOX_UNROLL
    for (int i = 0; i < M - N - 1; ++i) rest |= x[i];
    const bool below = sticky || rest != 0;

    int64_t exp = e;
    if (rounds_away(rnd, neg, guard, below, (r.d[0] & 1u) != 0)) {
        if (add_1<N>(r.d, 1u)) {
            r.d[N - 1] = 0x80000000u;
            ++exp;
        }
    }
    if (exp > exponent_max) return overflow<N>(neg, rnd);
    if (exp < exponent_min) {
        bool away = rounds_away(rnd, neg, true, true, true);
        if (rnd == Round::Nearest) {
            // MPFR goes to the smallest number only strictly above its half.
            bool above_half = sticky || x[M - 1] != 0x80000000u;
            for (int i = 0; i < M - 1; ++i) above_half = above_half || x[i] != 0;
            away = e == exponent_min - 1 && above_half;
        }
        if (!away) return Float<N>::zero(neg);
        Float<N> tiny = Float<N>::special(Kind::Finite, neg);
        tiny.d[N - 1] = 0x80000000u;
        tiny.exp = exponent_min;
        return tiny;
    }
    r.exp = static_cast<int32_t>(exp);
    return r;
}

// Same value rounded to another precision.
template <int N, int M>
LIMBOX_INLINE Float<N> convert(const Float<M>& x, Round rnd) {
    if (!x.is_regular()) return Float<N>::special(x.kind, x.neg != 0);
    constexpr int K = (N > M ? N : M) + 1;
    uint32_t buf[K];
    zero_n<K>(buf);
    LIMBOX_UNROLL
    for (int i = 0; i < M; ++i) buf[K - M + i] = x.d[i];
    return round_pack<N, K>(x.neg != 0, x.exp, buf, false, rnd);
}

template <int N>
LIMBOX_INLINE Float<N> from_u64(uint64_t m, bool neg, int64_t exp, Round rnd) {
    // value = m * 2^exp
    if (m == 0) return Float<N>::zero(neg);
    const int hi = static_cast<int>(m >> 32);
    const int lz = hi ? clz32(static_cast<uint32_t>(hi)) : 32 + clz32(static_cast<uint32_t>(m));
    m <<= lz;
    constexpr int K = N + 2;
    uint32_t buf[K];
    zero_n<K>(buf);
    buf[K - 1] = static_cast<uint32_t>(m >> 32);
    buf[K - 2] = static_cast<uint32_t>(m);
    return round_pack<N, K>(neg, exp + 64 - lz, buf, false, rnd);
}

}  // namespace detail

template <int N>
LIMBOX_INLINE Float<N>::Float(double x, Round rnd) {
    if (std::isnan(x)) {
        *this = nan();
    } else if (std::isinf(x)) {
        *this = inf(std::signbit(x));
    } else if (x == 0.0) {
        *this = zero(std::signbit(x));
    } else {
        int e = 0;
        const double m = std::frexp(std::fabs(x), &e);
        const uint64_t mi = static_cast<uint64_t>(std::ldexp(m, 53));
        *this = detail::from_u64<N>(mi, std::signbit(x), static_cast<int64_t>(e) - 53, rnd);
    }
}

template <int N>
LIMBOX_INLINE Float<N>::Float(long long x, Round rnd) {
    const uint64_t m = x < 0 ? ~static_cast<uint64_t>(x) + 1 : static_cast<uint64_t>(x);
    *this = detail::from_u64<N>(m, x < 0, 0, rnd);
}

template <int N>
LIMBOX_INLINE Float<N>::Float(unsigned long long x, Round rnd) {
    *this = detail::from_u64<N>(x, false, 0, rnd);
}

template <int N>
template <int M>
LIMBOX_INLINE Float<N>::Float(const Float<M>& x, Round rnd) {
    *this = detail::convert<N, M>(x, rnd);
}

// Nearest double (ties to even), with gradual underflow.
template <int N>
LIMBOX_INLINE double to_double(const Float<N>& x) {
    const double sign = x.neg ? -1.0 : 1.0;
    switch (x.kind) {
        case Kind::Zero: return sign * 0.0;
        case Kind::Inf:  return sign * HUGE_VAL;
        case Kind::NaN:  return NAN;
        default: break;
    }
    uint64_t m = static_cast<uint64_t>(x.d[N - 1]) << 32;
    bool sticky = false;
    if constexpr (N >= 2) m |= x.d[N - 2];
    for (int i = 0; i < N - 2; ++i) sticky = sticky || x.d[i] != 0;
    if (x.exp > 1024) return sign * HUGE_VAL;
    if (x.exp < -1074) return sign * 0.0;
    const int p = x.exp >= -1021 ? 53 : x.exp + 1074;
    uint64_t q = p == 0 ? 0 : m >> (64 - p);
    const bool guard = ((m >> (63 - p)) & 1u) != 0;
    const bool below = sticky || (m & ((uint64_t(1) << (63 - p)) - 1)) != 0;
    if (guard && (below || (q & 1u))) ++q;
    // ldexp would saturate instead under a directed host rounding mode.
    if (x.exp == 1024 && (q >> 53)) return sign * HUGE_VAL;
    return sign * std::ldexp(static_cast<double>(q), x.exp - p);
}

template <int N>
LIMBOX_INLINE Float<N> neg(Float<N> x) {
    if (!x.is_nan()) x.neg ^= 1u;
    return x;
}

template <int N>
LIMBOX_INLINE Float<N> abs(Float<N> x) {
    x.neg = 0;
    return x;
}

// x * 2^k, exact unless the exponent leaves the range.
template <int N>
LIMBOX_INLINE Float<N> mul_2exp(Float<N> x, int64_t k, Round rnd = Round::Nearest) {
    if (!x.is_regular()) return x;
    // Any shift beyond 2^40 is as good as 2^40 and cannot overflow.
    constexpr int64_t far = int64_t(1) << 40;
    const int64_t e = static_cast<int64_t>(x.exp) + (k > far ? far : k < -far ? -far : k);
    if (e > exponent_max) return detail::overflow<N>(x.neg != 0, rnd);
    if (e < exponent_min) {
        uint32_t buf[N + 1];
        buf[0] = 0;
        detail::copy_n<N>(buf + 1, x.d);
        return detail::round_pack<N, N + 1>(x.neg != 0, e, buf, false, rnd);
    }
    x.exp = static_cast<int32_t>(e);
    return x;
}

// -1, 0 or 1 for |a| compared with |b|. Neither may be NaN.
template <int N>
LIMBOX_INLINE int cmpabs(const Float<N>& a, const Float<N>& b) {
    if (a.kind != b.kind) return static_cast<int>(a.kind) < static_cast<int>(b.kind) ? -1 : 1;
    if (a.kind != Kind::Finite) return 0;
    if (a.exp != b.exp) return a.exp < b.exp ? -1 : 1;
    return detail::cmp_n<N>(a.d, b.d);
}

// -1, 0 or 1. NaNs compare as 0 here, use the operators for IEEE semantics.
template <int N>
LIMBOX_INLINE int cmp(const Float<N>& a, const Float<N>& b) {
    if (a.is_nan() || b.is_nan()) return 0;
    if (a.is_zero() && b.is_zero()) return 0;
    if (a.is_zero()) return b.neg ? 1 : -1;
    if (b.is_zero()) return a.neg ? -1 : 1;
    if (a.neg != b.neg) return a.neg ? -1 : 1;
    const int c = cmpabs(a, b);
    return a.neg ? -c : c;
}

template <int N>
LIMBOX_INLINE bool operator==(const Float<N>& a, const Float<N>& b) {
    return !a.is_nan() && !b.is_nan() && cmp(a, b) == 0;
}
template <int N>
LIMBOX_INLINE bool operator!=(const Float<N>& a, const Float<N>& b) { return !(a == b); }
template <int N>
LIMBOX_INLINE bool operator<(const Float<N>& a, const Float<N>& b) {
    return !a.is_nan() && !b.is_nan() && cmp(a, b) < 0;
}
template <int N>
LIMBOX_INLINE bool operator>(const Float<N>& a, const Float<N>& b) { return b < a; }
template <int N>
LIMBOX_INLINE bool operator<=(const Float<N>& a, const Float<N>& b) {
    return !a.is_nan() && !b.is_nan() && cmp(a, b) <= 0;
}
template <int N>
LIMBOX_INLINE bool operator>=(const Float<N>& a, const Float<N>& b) { return b <= a; }

// Rounds toward zero to an integer.
template <int N>
LIMBOX_INLINE Float<N> trunc(Float<N> x) {
    if (!x.is_regular() || x.exp >= 32 * N) return x;
    if (x.exp <= 0) return Float<N>::zero(x.neg != 0);
    int drop = 32 * N - x.exp;
    LIMBOX_UNROLL
    for (int i = 0; i < N; ++i) {
        if (drop >= 32) {
            x.d[i] = 0;
            drop -= 32;
        } else if (drop > 0) {
            x.d[i] &= ~((1u << drop) - 1u);
            drop = 0;
        }
    }
    return x;
}

// Integer part, saturated to the int64 range. NaN gives 0.
template <int N>
LIMBOX_INLINE long long to_int64(const Float<N>& x) {
    if (x.is_nan() || x.is_zero()) return 0;
    if (x.is_inf() || x.exp > 63) return x.neg ? INT64_MIN : INT64_MAX;
    if (x.exp <= 0) return 0;
    uint64_t m = static_cast<uint64_t>(x.d[N - 1]) << 32;
    if constexpr (N >= 2) m |= x.d[N - 2];
    m >>= 64 - x.exp;
    return x.neg ? -static_cast<long long>(m) : static_cast<long long>(m);
}

}  // namespace limbox
