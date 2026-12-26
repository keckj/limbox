// Double word arithmetic on FP32: an unevaluated sum of two floats, about 48
// significant bits. Much faster than Float<2> on a GPU, but it is not an MPFR
// number: float exponent range, error bounds instead of correct rounding.
//
// Algorithms and bounds: Joldes, Muller, Popescu, "Tight and rigorous error
// bounds for basic building blocks of double-word arithmetic", 2017, and
// Lefevre, Louvet, Muller, Picot, Rideau for the square root. With u = 2^-24,
// the relative errors are at most 3 u^2 (add, sub), 5 u^2 (mul), 16 u^2 (div)
// and 25/8 u^2 (sqrt), as long as nothing overflows and the result stays above
// 2^-100, so that the low word is not denormal.
//
// The host side needs FLT_EVAL_METHOD == 0, rounding to nearest, and no
// -ffast-math. Do not compile the device side with -use_fast_math either: it
// flushes denormals and replaces sqrtf and the division by approximations.
#pragma once

#include <math.h>

#include "float.hpp"
#include "arith.hpp"

namespace limbox {

struct FloatFloat {
    float hi, lo;  // hi == fl(hi + lo)

    FloatFloat() = default;
    LIMBOX_INLINE FloatFloat(float h) : hi(h), lo(0.0f) {}
    LIMBOX_INLINE FloatFloat(float h, float l) : hi(h), lo(l) {}
    LIMBOX_INLINE explicit FloatFloat(double x)
        : hi(static_cast<float>(x)), lo(isfinite(hi) ? static_cast<float>(x - static_cast<double>(hi)) : 0.0f) {}
    template <int N>
    LIMBOX_INLINE explicit FloatFloat(const Float<N>& x) : FloatFloat(to_double(x)) {}

    LIMBOX_INLINE explicit operator double() const { return static_cast<double>(hi) + static_cast<double>(lo); }
    LIMBOX_INLINE explicit operator float() const { return hi; }
};

template <int N>
LIMBOX_INLINE Float<N> to_float(const FloatFloat& x) {
    return add(Float<N>(static_cast<double>(x.hi)), Float<N>(static_cast<double>(x.lo)));
}

namespace detail {

// s + e == a + b exactly, for |a| >= |b| or a == 0.
LIMBOX_INLINE FloatFloat quick_two_sum(float a, float b) {
    const float s = a + b;
    return FloatFloat(s, b - (s - a));
}

// s + e == a + b exactly.
LIMBOX_INLINE FloatFloat two_sum(float a, float b) {
    const float s = a + b;
    const float v = s - a;
    return FloatFloat(s, (a - (s - v)) + (b - v));
}

// The error terms of an infinite or NaN result are meaningless: keep the value
// the plain float operation gave.
LIMBOX_INLINE FloatFloat ff_finish(const FloatFloat& r, float plain) {
    return isfinite(plain) ? r : FloatFloat(plain);
}

}  // namespace detail

LIMBOX_INLINE FloatFloat operator-(const FloatFloat& x) { return FloatFloat(-x.hi, -x.lo); }

LIMBOX_INLINE FloatFloat operator+(const FloatFloat& x, const FloatFloat& y) {
    const FloatFloat s = detail::two_sum(x.hi, y.hi);
    const FloatFloat t = detail::two_sum(x.lo, y.lo);
    const FloatFloat v = detail::quick_two_sum(s.hi, s.lo + t.hi);
    return detail::ff_finish(detail::quick_two_sum(v.hi, t.lo + v.lo), x.hi + y.hi);
}

LIMBOX_INLINE FloatFloat operator-(const FloatFloat& x, const FloatFloat& y) { return x + (-y); }

LIMBOX_INLINE FloatFloat operator*(const FloatFloat& x, const FloatFloat& y) {
    const float p = x.hi * y.hi;
    const float e = fmaf(x.hi, y.hi, -p);
    const float cross = fmaf(x.lo, y.hi, fmaf(x.hi, y.lo, x.lo * y.lo));
    return detail::ff_finish(detail::quick_two_sum(p, e + cross), p);
}

LIMBOX_INLINE FloatFloat sqr(const FloatFloat& x) { return x * x; }

LIMBOX_INLINE FloatFloat operator/(const FloatFloat& x, const FloatFloat& y) {
    const float t = x.hi / y.hi;
    // r = y * t
    const float p = y.hi * t;
    const FloatFloat r =
        detail::quick_two_sum(p, fmaf(y.lo, t, fmaf(y.hi, t, -p)));
    const float d = (x.hi - r.hi) + (x.lo - r.lo);
    // An infinite divisor makes the error terms NaN while the quotient stays finite.
    if (!isfinite(t) || !isfinite(y.hi)) return FloatFloat(t);
    return detail::quick_two_sum(t, d / y.hi);
}

LIMBOX_INLINE FloatFloat sqrt(const FloatFloat& x) {
    const float s = sqrtf(x.hi);
    if (!(x.hi > 0.0f) || !isfinite(x.hi)) return FloatFloat(s);
    const float rest = x.lo + fmaf(-s, s, x.hi);
    return detail::quick_two_sum(s, rest / (2.0f * s));
}

LIMBOX_INLINE FloatFloat& operator+=(FloatFloat& x, const FloatFloat& y) { return x = x + y; }
LIMBOX_INLINE FloatFloat& operator-=(FloatFloat& x, const FloatFloat& y) { return x = x - y; }
LIMBOX_INLINE FloatFloat& operator*=(FloatFloat& x, const FloatFloat& y) { return x = x * y; }
LIMBOX_INLINE FloatFloat& operator/=(FloatFloat& x, const FloatFloat& y) { return x = x / y; }

LIMBOX_INLINE FloatFloat abs(const FloatFloat& x) { return x.hi < 0.0f ? -x : x; }

LIMBOX_INLINE bool operator==(const FloatFloat& x, const FloatFloat& y) { return x.hi == y.hi && x.lo == y.lo; }
LIMBOX_INLINE bool operator!=(const FloatFloat& x, const FloatFloat& y) { return !(x == y); }
LIMBOX_INLINE bool operator<(const FloatFloat& x, const FloatFloat& y) {
    return x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo);
}
LIMBOX_INLINE bool operator>(const FloatFloat& x, const FloatFloat& y) { return y < x; }
LIMBOX_INLINE bool operator<=(const FloatFloat& x, const FloatFloat& y) {
    return x.hi < y.hi || (x.hi == y.hi && x.lo <= y.lo);
}
LIMBOX_INLINE bool operator>=(const FloatFloat& x, const FloatFloat& y) { return y <= x; }

}  // namespace limbox
