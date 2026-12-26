// Double word arithmetic on FP32: an unevaluated sum of two floats, about 48
// significant bits. Much faster than Float<2> on a GPU, but it is not an MPFR
// number: float exponent range, error bounds instead of correct rounding.
//
// Algorithms and bounds: Joldes, Muller, Popescu, "Tight and rigorous error
// bounds for basic building blocks of double-word arithmetic", 2017, and
// Lefevre, Louvet, Muller, Picot, Rideau for the square root. With u = 2^-24,
// the relative errors are at most 3 u^2 / (1 - 4 u) (add, sub), 5 u^2 (mul), 16 u^2 (div)
// and 25/8 u^2 (sqrt), as long as the result does not overflow and stays above
// 2^-100, so that the low word is not denormal.
//
// The host side needs FLT_EVAL_METHOD == 0, rounding to nearest, and no
// -ffast-math. Do not compile the device side with -use_fast_math either: it
// flushes denormals and replaces sqrtf and the division by approximations.
#pragma once

#if !defined(__CUDACC_RTC__)
#include <math.h>
#endif

#include "float.hpp"
#include "arith.hpp"

namespace limbox {

struct FloatFloat {
    float hi, lo;  // hi == fl(hi + lo)

    FloatFloat() = default;
    // The two word constructor expects a normalized pair.
    LIMBOX_INLINE FloatFloat(float h) : hi(h), lo(0.0f) {}
    LIMBOX_INLINE FloatFloat(float h, float l) : hi(h), lo(l) {}
    LIMBOX_INLINE explicit FloatFloat(double x) : hi(static_cast<float>(x)), lo(0.0f) {
        if (isfinite(hi)) {
            const float rest = static_cast<float>(x - static_cast<double>(hi));
            // Rounding the rest can land on a half ulp of hi: renormalize.
            if (rest != 0.0f) {
                const float sum = hi + rest;
                lo = rest - (sum - hi);
                hi = sum;
            }
        }
    }
    template <int N>
    LIMBOX_INLINE explicit FloatFloat(const Float<N>& x) : FloatFloat(to_double(x)) {}

    LIMBOX_INLINE explicit operator double() const {
        return lo == 0.0f ? static_cast<double>(hi) : static_cast<double>(hi) + static_cast<double>(lo);
    }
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

LIMBOX_INLINE FloatFloat ff_add(const FloatFloat& x, const FloatFloat& y) {
    const FloatFloat s = two_sum(x.hi, y.hi);
    const FloatFloat t = two_sum(x.lo, y.lo);
    const FloatFloat v = quick_two_sum(s.hi, s.lo + t.hi);
    return quick_two_sum(v.hi, t.lo + v.lo);
}

LIMBOX_INLINE FloatFloat ff_mul(const FloatFloat& x, const FloatFloat& y) {
    const float p = x.hi * y.hi;
    const float e = fmaf(x.hi, y.hi, -p);
    const float cross = fmaf(x.lo, y.hi, fmaf(x.hi, y.lo, x.lo * y.lo));
    return quick_two_sum(p, e + cross);
}

LIMBOX_INLINE FloatFloat ff_scale(const FloatFloat& x, float power) { return FloatFloat(x.hi * power, x.lo * power); }

// Scales a result back up, to an infinity without error term if it overflows.
LIMBOX_INLINE FloatFloat ff_unscale(const FloatFloat& r, float power) {
    const float h = r.hi * power;
    return isfinite(h) ? FloatFloat(h, r.lo * power) : FloatFloat(h);
}

}  // namespace detail

LIMBOX_INLINE FloatFloat operator-(const FloatFloat& x) { return FloatFloat(-x.hi, -x.lo); }

LIMBOX_INLINE FloatFloat operator+(const FloatFloat& x, const FloatFloat& y) {
    const FloatFloat r = detail::ff_add(x, y);
    if (r.hi == 0.0f) return FloatFloat(x.hi + y.hi);  // the sign of a zero sum
    if (isfinite(r.hi + r.lo)) return r;
    if (!isfinite(x.hi) || !isfinite(y.hi)) return FloatFloat(x.hi + y.hi);
    // An intermediate overflowed: the sum itself may still be representable.
    return detail::ff_unscale(detail::ff_add(detail::ff_scale(x, 0.25f), detail::ff_scale(y, 0.25f)), 4.0f);
}

LIMBOX_INLINE FloatFloat operator-(const FloatFloat& x, const FloatFloat& y) { return x + (-y); }

LIMBOX_INLINE FloatFloat operator*(const FloatFloat& x, const FloatFloat& y) {
    const FloatFloat r = detail::ff_mul(x, y);
    if (r.hi == 0.0f) return FloatFloat(x.hi * y.hi);
    if (isfinite(r.hi + r.lo)) return r;
    if (!isfinite(x.hi) || !isfinite(y.hi)) return FloatFloat(x.hi * y.hi);
    // Beyond the reach of the scaling: a plain overflow.
    if (!isfinite((x.hi * 0.25f) * y.hi)) return FloatFloat(x.hi * y.hi);
    return detail::ff_unscale(detail::ff_mul(detail::ff_scale(x, 0.25f), y), 4.0f);
}

LIMBOX_INLINE FloatFloat sqr(const FloatFloat& x) { return x * x; }

LIMBOX_INLINE FloatFloat operator/(const FloatFloat& x, const FloatFloat& y) {
    // Tiny numerators are scaled up so that the residual does not underflow.
    const bool tiny = fabsf(x.hi) < 0x1p-90f;
    const float xh = tiny ? x.hi * 0x1p64f : x.hi;
    const float xl = tiny ? x.lo * 0x1p64f : x.lo;
    const float t = xh / y.hi;
    // Zeros, infinities, NaN, and quotients that overflow.
    if (t == 0.0f || !isfinite(t) || !isfinite(y.hi)) return FloatFloat(tiny ? t * 0x1p-64f : t);
    // xh - t y.hi is exact, and neither fused operation can overflow.
    const float d = fmaf(-t, y.hi, xh) + fmaf(-t, y.lo, xl);
    FloatFloat r = detail::quick_two_sum(t, d / y.hi);
    if (!isfinite(r.hi)) return FloatFloat(r.hi);
    return tiny ? detail::ff_scale(r, 0x1p-64f) : r;
}

LIMBOX_INLINE FloatFloat sqrt(const FloatFloat& x) {
    if (!(x.hi > 0.0f) || !isfinite(x.hi)) return FloatFloat(sqrtf(x.hi));
    const bool tiny = x.hi < 0x1p-90f;
    const FloatFloat v = tiny ? detail::ff_scale(x, 0x1p64f) : x;
    const float s = sqrtf(v.hi);
    const float rest = v.lo + fmaf(-s, s, v.hi);
    const FloatFloat r = detail::quick_two_sum(s, rest / (2.0f * s));
    return tiny ? detail::ff_scale(r, 0x1p-32f) : r;
}

LIMBOX_INLINE FloatFloat& operator+=(FloatFloat& x, const FloatFloat& y) { return x = x + y; }
LIMBOX_INLINE FloatFloat& operator-=(FloatFloat& x, const FloatFloat& y) { return x = x - y; }
LIMBOX_INLINE FloatFloat& operator*=(FloatFloat& x, const FloatFloat& y) { return x = x * y; }
LIMBOX_INLINE FloatFloat& operator/=(FloatFloat& x, const FloatFloat& y) { return x = x / y; }

LIMBOX_INLINE FloatFloat abs(const FloatFloat& x) { return signbit(x.hi) ? -x : x; }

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
