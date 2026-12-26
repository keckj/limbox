// Elementary functions, rounding helpers and complex overloads for FloatFloat.
// FP32 and integers only.
//
// The results are not correctly rounded. See the README for the measured
// errors. Unlike the arithmetic, they need not be bit identical between host
// and device, whose logf, log1pf and atan2f differ.
// SPDX-License-Identifier: MIT
#pragma once

#include "complex.hpp"
#include "floatfloat.hpp"
#include "floatfloat_tables.hpp"
#include "math.hpp"

namespace limbox {
namespace detail {

struct FFPair {
    float hi, lo;
};

inline constexpr FFPair ff_expm1_host[] = {LIMBOX_FF_EXPM1};
inline constexpr FFPair ff_sin_host[] = {LIMBOX_FF_SIN};
inline constexpr FFPair ff_cos_host[] = {LIMBOX_FF_COS};
#if defined(__CUDACC__)
static __constant__ FFPair ff_expm1_device[] = {LIMBOX_FF_EXPM1};
static __constant__ FFPair ff_sin_device[] = {LIMBOX_FF_SIN};
static __constant__ FFPair ff_cos_device[] = {LIMBOX_FF_COS};
#endif

LIMBOX_INLINE FloatFloat ff_expm1_at(int i) {
#if defined(__CUDA_ARCH__)
    return FloatFloat(ff_expm1_device[i].hi, ff_expm1_device[i].lo);
#else
    return FloatFloat(ff_expm1_host[i].hi, ff_expm1_host[i].lo);
#endif
}
LIMBOX_INLINE FloatFloat ff_sin_at(int i) {
#if defined(__CUDA_ARCH__)
    return FloatFloat(ff_sin_device[i].hi, ff_sin_device[i].lo);
#else
    return FloatFloat(ff_sin_host[i].hi, ff_sin_host[i].lo);
#endif
}
LIMBOX_INLINE FloatFloat ff_cos_at(int i) {
#if defined(__CUDA_ARCH__)
    return FloatFloat(ff_cos_device[i].hi, ff_cos_device[i].lo);
#else
    return FloatFloat(ff_cos_host[i].hi, ff_cos_host[i].lo);
#endif
}

// expm1(t) for |t| <= 1/128, relative error of a few u^2.
LIMBOX_INLINE FloatFloat ff_expm1_poly(const FloatFloat& t) {
    // The terms of degree 4 and more only need float precision.
    const float x = t.hi;
    const float tail = x * x * x * x * (0x1.555556p-5f + x * (0x1.111112p-7f + x * (0x1.6c16c2p-10f + x * 0x1.a01a02p-13f)));
    const FloatFloat t2 = t * t;
    const FloatFloat sixth(0x1.555556p-3f, -0x1.555556p-28f);
    const FloatFloat cubic = t2 * t * sixth;
    return t + (FloatFloat(0.5f * t2.hi, 0.5f * t2.lo) + (cubic + FloatFloat(tail)));
}

// x = k ln(2) + r with |r| <= ln(2) / 2, for |x| < 200.
LIMBOX_INLINE FloatFloat ff_reduce_ln2(const FloatFloat& x, int& k) {
    const float q = rintf(x.hi * 0x1.715476p+0f);
    k = static_cast<int>(q);
    // q * ln2_1 and q * ln2_2 are exact, and so is the first difference.
    const FloatFloat a = two_sum(x.hi - q * ff_ln2_1, -q * ff_ln2_2);
    const float p = q * ff_ln2_3;
    return a + (FloatFloat(x.lo) - FloatFloat(p, fmaf(q, ff_ln2_3, -p)));
}

// expm1(r) for |r| <= 0.36.
LIMBOX_INLINE FloatFloat ff_expm1_reduced(const FloatFloat& r) {
    const float q = rintf(r.hi * 64.0f);
    const int j = static_cast<int>(q);
    const FloatFloat p = ff_expm1_poly(j ? two_sum(r.hi - q * 0x1p-6f, r.lo) : r);
    if (j == 0) return p;
    const FloatFloat e = ff_expm1_at(j + 23);
    return e + (FloatFloat(1.0f) + e) * p;
}

// x 2^k without intermediate overflow or underflow.
LIMBOX_INLINE FloatFloat ff_ldexp(const FloatFloat& x, int k) {
    const int half = k / 2;
    const float a = ldexpf(1.0f, half), b = ldexpf(1.0f, k - half);
    const float h = x.hi * a * b;
    if (!isfinite(h) || h == 0.0f) return FloatFloat(h);
    return FloatFloat(h, x.lo * a * b);
}

// exp(x) 2^shift for finite |x| < 200.
LIMBOX_INLINE FloatFloat ff_exp_shift(const FloatFloat& x, int shift) {
    int k;
    const FloatFloat r = ff_reduce_ln2(x, k);
    return ff_ldexp(FloatFloat(1.0f) + ff_expm1_reduced(r), k + shift);
}

// log(1 + t) for t in [-0.3, 0.55]: one Newton step from the float logarithm.
LIMBOX_INLINE FloatFloat ff_log1p_reduced(const FloatFloat& t) {
    const float y = log1pf(t.hi);
    int k;
    const FloatFloat r = ff_reduce_ln2(FloatFloat(-y), k);
    FloatFloat e = ff_expm1_reduced(r);
    if (k) e = ff_ldexp(FloatFloat(1.0f) + e, k) - FloatFloat(1.0f);
    // c = (1 + t) exp(-y) - 1
    const FloatFloat c = t + (e + t * e);
    return FloatFloat(y) + (c - FloatFloat(0.5f * c.hi * c.hi));
}

// log(x) for finite x > 0.
LIMBOX_INLINE FloatFloat ff_log_positive(const FloatFloat& x) {
    int k;
    float m = frexpf(x.hi, &k);
    if (m < 0.75f) {
        m *= 2.0f;
        --k;
    }
    const float low = ldexpf(x.lo, -k);
    const FloatFloat t = two_sum(m - 1.0f, low);
    const FloatFloat r = ff_log1p_reduced(t);
    if (k == 0) return r;
    const float q = static_cast<float>(k);
    const float p = q * ff_ln2_3;
    // q * ln2_1 is exact.
    const FloatFloat high = two_sum(q * ff_ln2_1, q * ff_ln2_2);
    return high + (r + FloatFloat(p, fmaf(q, ff_ln2_3, -p)));
}

// acc += v (2 / pi) modulo 4, with acc a 128 bit fixed point number that has 2
// integer bits.
LIMBOX_INLINE void ff_add_quadrants(uint32_t acc[4], float v) {
    if (v == 0.0f) return;
    int e;
    const float f = ::frexpf(v, &e);
    const uint32_t m = static_cast<uint32_t>(::fabsf(f) * 0x1p24f);
    e -= 24;  // |v| = m 2^e
#if defined(__CUDA_ARCH__)
    const uint32_t* table = two_over_pi_device;
#else
    const uint32_t* table = two_over_pi_host;
#endif
    // The 128 bits of 2 / pi that start at the weight 2^-(126 + e).
    const int first = 32 * constant_limbs - 126 - e;
    const int limb = first >> 5, shift = first & 31;
    uint32_t w[4];
    for (int i = 0; i < 4; ++i) {
        const uint32_t low = limb + i < constant_limbs ? table[limb + i] : 0u;
        const uint32_t high = limb + i + 1 < constant_limbs ? table[limb + i + 1] : 0u;
        w[i] = shift ? (low >> shift) | (high << (32 - shift)) : low;
    }
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        carry += static_cast<uint64_t>(w[i]) * m;
        w[i] = static_cast<uint32_t>(carry);
        carry >>= 32;
    }
    const bool negative = f < 0.0f;
    carry = negative ? 1u : 0u;
    for (int i = 0; i < 4; ++i) {
        carry += static_cast<uint64_t>(acc[i]) + (negative ? ~w[i] : w[i]);
        acc[i] = static_cast<uint32_t>(carry);
        carry >>= 32;
    }
}

// x = k pi/2 + r with |r| <= pi/4, for any finite x. Returns r, sets k mod 4.
LIMBOX_FUNCTION FloatFloat ff_reduce_large(const FloatFloat& x, int& k) {
    uint32_t acc[4] = {0u, 0u, 0u, 0u};
    ff_add_quadrants(acc, x.hi);
    ff_add_quadrants(acc, x.lo);
    k = static_cast<int>((acc[3] + 0x20000000u) >> 30);
    acc[3] -= static_cast<uint32_t>(k) << 30;
    const bool negative = (acc[3] >> 31) != 0;
    if (negative) {
        uint64_t carry = 1;
        for (int i = 0; i < 4; ++i) {
            carry += static_cast<uint64_t>(~acc[i]);
            acc[i] = static_cast<uint32_t>(carry);
            carry >>= 32;
        }
    }
    // Two chunks of 24 bits from the leading one down.
    float part[2] = {0.0f, 0.0f};
    float weight = 0x1p-30f;  // of the lowest bit of acc[3]
    int used = 0;
    while (used < 3 && acc[3] == 0u) {
        for (int i = 3; i > 0; --i) acc[i] = acc[i - 1];
        acc[0] = 0u;
        weight *= 0x1p-32f;
        ++used;
    }
    if (acc[3] != 0u) {
        const int z = clz32(acc[3]);
        if (z) {
            for (int i = 3; i > 0; --i) acc[i] = (acc[i] << z) | (acc[i - 1] >> (32 - z));
        }
        if (z) acc[0] <<= z;
        weight = ::ldexpf(weight, -z);
        part[0] = static_cast<float>(acc[3] >> 8) * (weight * 0x1p8f);
        part[1] = static_cast<float>((acc[3] << 16 | acc[2] >> 16) & 0xffffffu) * (weight * 0x1p-16f);
    }
    const FloatFloat q = quick_two_sum(part[0], part[1]);
    const FloatFloat r = q * FloatFloat(0x1.921fb6p+0f, -0x1.777a5cp-25f);
    return negative ? -r : r;
}

}  // namespace detail

LIMBOX_INLINE bool isnan(const FloatFloat& x) { return x.hi != x.hi; }
LIMBOX_INLINE bool isinf(const FloatFloat& x) { return ::fabsf(x.hi) > 0x1.fffffep+127f; }
LIMBOX_INLINE bool isfinite(const FloatFloat& x) { return ::fabsf(x.hi) <= 0x1.fffffep+127f; }
LIMBOX_INLINE bool signbit(const FloatFloat& x) { return ::copysignf(1.0f, x.hi) < 0.0f; }
LIMBOX_INLINE double to_double(const FloatFloat& x) { return static_cast<double>(x); }
LIMBOX_INLINE FloatFloat neg(const FloatFloat& x) { return -x; }
LIMBOX_INLINE FloatFloat copysign(const FloatFloat& x, const FloatFloat& y) {
    return signbit(x) == signbit(y) ? x : -x;
}
// x 2^k.
LIMBOX_INLINE FloatFloat mul_2exp(const FloatFloat& x, int k) {
    return detail::ff_ldexp(x, k > 600 ? 600 : k < -600 ? -600 : k);
}
LIMBOX_INLINE FloatFloat fmin(const FloatFloat& x, const FloatFloat& y) {
    return isnan(y) || x < y ? x : y;
}
LIMBOX_INLINE FloatFloat fmax(const FloatFloat& x, const FloatFloat& y) {
    return isnan(y) || x > y ? x : y;
}
LIMBOX_INLINE FloatFloat floor(const FloatFloat& x) {
    const float h = ::floorf(x.hi);
    // An integer high word leaves the fraction, if any, in the low word.
    if (h == x.hi) return detail::quick_two_sum(h, ::floorf(x.lo));
    return FloatFloat(h);
}
LIMBOX_INLINE FloatFloat ceil(const FloatFloat& x) { return -floor(-x); }
LIMBOX_INLINE FloatFloat trunc(const FloatFloat& x) { return signbit(x) ? ceil(x) : floor(x); }
// Half way cases away from zero.
LIMBOX_INLINE FloatFloat round(const FloatFloat& x) {
    const FloatFloat a = abs(x);
    FloatFloat r = floor(a);
    if (a - r >= FloatFloat(0.5f)) r = r + FloatFloat(1.0f);
    return copysign(r, x);
}

LIMBOX_FUNCTION FloatFloat exp(const FloatFloat& x) {
    if (!(::fabsf(x.hi) < 110.0f)) return FloatFloat(::expf(x.hi));
    return detail::ff_exp_shift(x, 0);
}

LIMBOX_FUNCTION FloatFloat expm1(const FloatFloat& x) {
    if (x.hi == 0.0f) return x;
    if (::fabsf(x.hi) < 0.35f) return detail::ff_expm1_reduced(x);
    if (!(x.hi < 89.0f)) return FloatFloat(::expm1f(x.hi));
    if (x.hi < -60.0f) return FloatFloat(-1.0f);
    return exp(x) - FloatFloat(1.0f);
}

LIMBOX_FUNCTION FloatFloat log(const FloatFloat& x) {
    if (!(x.hi > 0.0f) || !isfinite(x)) return FloatFloat(::logf(x.hi));
    return detail::ff_log_positive(x);
}

LIMBOX_FUNCTION FloatFloat log1p(const FloatFloat& x) {
    if (x.hi == 0.0f) return x;
    if (x.hi > -0.25f && x.hi < 0.5f) return detail::ff_log1p_reduced(x);
    const FloatFloat y = FloatFloat(1.0f) + x;
    if (!(y.hi > 0.0f) || !isfinite(y)) return FloatFloat(::log1pf(x.hi));
    return detail::ff_log_positive(y);
}

LIMBOX_INLINE FloatFloat exp2(const FloatFloat& x) {
    if (!(::fabsf(x.hi) < 160.0f)) return FloatFloat(::exp2f(x.hi));
    // The integer part of the argument is exact.
    const float k = ::rintf(x.hi);
    const FloatFloat ln2(0x1.62e430p-1f, -0x1.05c610p-29f);
    return detail::ff_ldexp(exp(detail::two_sum(x.hi - k, x.lo) * ln2), static_cast<int>(k));
}

LIMBOX_INLINE FloatFloat exp10(const FloatFloat& x) {
    if (!(::fabsf(x.hi) < 48.0f)) return FloatFloat(::powf(10.0f, x.hi));
    // x ln(10) = k ln(2) + r. The product is never rounded to a pair, which
    // would cost |x ln(10)| u^2.
    const float l1 = 0x1.26bb1cp+1f, l2 = -0x1.12aabap-25f, l3 = -0x1.3e915ap-50f;
    const float k = ::rintf(x.hi * 0x1.a934f0p+1f);  // x log2(10)
    const float p = x.hi * l1;
    const float q = x.hi * l2;
    // p - k ln2_1 is exact.
    FloatFloat r = detail::two_sum(p - k * detail::ff_ln2_1, -k * detail::ff_ln2_2);
    r = r + detail::two_sum(::fmaf(x.hi, l1, -p), q);
    const float c = k * detail::ff_ln2_3;
    r = r - FloatFloat(c, ::fmaf(k, detail::ff_ln2_3, -c));
    r = r + FloatFloat(::fmaf(x.hi, l2, -q) + x.hi * l3) + FloatFloat(x.lo) * FloatFloat(l1, l2);
    return detail::ff_ldexp(FloatFloat(1.0f) + detail::ff_expm1_reduced(r), static_cast<int>(k));
}

LIMBOX_INLINE FloatFloat log2(const FloatFloat& x) {
    const FloatFloat inv(0x1.715476p+0f, 0x1.4ae0c0p-26f);
    const FloatFloat r = log(x);
    return isfinite(r) ? r * inv : r;
}

LIMBOX_INLINE FloatFloat log10(const FloatFloat& x) {
    const FloatFloat inv(0x1.bcb7b2p-2f, -0x1.5b235ep-27f);
    const FloatFloat r = log(x);
    return isfinite(r) ? r * inv : r;
}

LIMBOX_FUNCTION void sincos(const FloatFloat& x, FloatFloat& s, FloatFloat& c) {
    if (x.hi == 0.0f) {
        s = x;
        c = FloatFloat(1.0f);
        return;
    }
    if (!isfinite(x)) {
        s = c = FloatFloat(::sinf(x.hi));
        return;
    }
    int quadrant;
    FloatFloat r;
    if (::fabsf(x.hi) < 6400.0f) {
        // x = k pi/2 + r; the first five products by k are exact.
        const float k = ::rintf(x.hi * 0x1.45f306p-1f);
        quadrant = static_cast<int>(k) & 3;
        r = detail::two_sum(x.hi - k * detail::ff_half_pi_1, -k * detail::ff_half_pi_2);
        r = r + FloatFloat(x.lo);
        r = r - FloatFloat(k * detail::ff_half_pi_3);
        r = r - FloatFloat(k * detail::ff_half_pi_4);
        r = r - FloatFloat(k * detail::ff_half_pi_5);
        const float p = k * detail::ff_half_pi_6;
        r = r - FloatFloat(p, ::fmaf(k, detail::ff_half_pi_6, -p));
    } else {
        r = detail::ff_reduce_large(x, quadrant);
    }
    // r = j / 64 + t
    const FloatFloat a = abs(r);
    const float q = ::rintf(a.hi * 64.0f);
    const int j = static_cast<int>(q);
    const FloatFloat t = j ? detail::two_sum(a.hi - q * 0x1p-6f, a.lo) : a;
    const float z = t.hi * t.hi;
    const FloatFloat t2 = t * t;
    const FloatFloat sixth(0x1.555556p-3f, -0x1.555556p-28f);
    const FloatFloat st =
        t - (t2 * t * sixth - FloatFloat(t.hi * z * z * (0x1.111112p-7f - z * 0x1.a01a02p-13f)));
    // cos(t) - 1
    const FloatFloat ct = FloatFloat(z * z * (0x1.555556p-5f - z * 0x1.6c16c2p-10f)) -
                          FloatFloat(0.5f * t2.hi, 0.5f * t2.lo);
    FloatFloat sr = st, cr = FloatFloat(1.0f) + ct;
    if (j) {
        const FloatFloat sj = detail::ff_sin_at(j), cj = detail::ff_cos_at(j);
        sr = sj + (sj * ct + cj * st);
        cr = cj + (cj * ct - sj * st);
    }
    if (signbit(r)) sr = -sr;
    s = quadrant == 0 ? sr : quadrant == 1 ? cr : quadrant == 2 ? -sr : -cr;
    c = quadrant == 0 ? cr : quadrant == 1 ? -sr : quadrant == 2 ? -cr : sr;
}

LIMBOX_INLINE FloatFloat sin(const FloatFloat& x) {
    FloatFloat s, c;
    sincos(x, s, c);
    return s;
}
LIMBOX_INLINE FloatFloat cos(const FloatFloat& x) {
    FloatFloat s, c;
    sincos(x, s, c);
    return c;
}
LIMBOX_INLINE FloatFloat tan(const FloatFloat& x) {
    FloatFloat s, c;
    sincos(x, s, c);
    return s / c;
}

LIMBOX_FUNCTION FloatFloat atan2(const FloatFloat& y, const FloatFloat& x) {
    const float t = ::atan2f(y.hi, x.hi);
    // Axes, infinities and NaN.
    if (y.hi == 0.0f || x.hi == 0.0f || !isfinite(x) || !isfinite(y)) {
        if (isnan(x) || isnan(y) || (y.hi == 0.0f && !signbit(x))) return FloatFloat(t);
        const FloatFloat pi(0x1.921fb6p+1f, -0x1.777a5cp-24f);
        const float turns = ::rintf(t * 0x1.45f306p+0f);  // t / (pi / 4)
        const FloatFloat quarter(0.25f * pi.hi, 0.25f * pi.lo);
        return FloatFloat(turns) * quarter;
    }
    // Scale the point towards the unit circle.
    int k;
    ::frexpf(::fmaxf(::fabsf(x.hi), ::fabsf(y.hi)), &k);
    const FloatFloat xs = mul_2exp(x, -k), ys = mul_2exp(y, -k);
    // Tiny angles: atan(q) = q to working precision, and keeps its range.
    if (::fabsf(t) < 0x1p-40f) return y / x;
    FloatFloat s, c;
    sincos(FloatFloat(t), s, c);
    const FloatFloat delta = (ys * c - xs * s) / (xs * c + ys * s);
    return FloatFloat(t) + delta;
}

LIMBOX_INLINE FloatFloat atan(const FloatFloat& x) { return atan2(x, FloatFloat(1.0f)); }

LIMBOX_INLINE FloatFloat asin(const FloatFloat& x) {
    const FloatFloat one(1.0f);
    if (x.hi == 0.0f) return x;
    if (!(abs(x) <= one)) return FloatFloat(::asinf(2.0f));
    return atan2(x, sqrt((one - x) * (one + x)));
}
LIMBOX_INLINE FloatFloat acos(const FloatFloat& x) {
    const FloatFloat one(1.0f);
    if (!(abs(x) <= one)) return FloatFloat(::acosf(2.0f));
    if (x == one) return FloatFloat(0.0f);
    return atan2(sqrt((one - x) * (one + x)), x);
}

LIMBOX_FUNCTION void sinhcosh(const FloatFloat& x, FloatFloat& sh, FloatFloat& ch) {
    const float a = ::fabsf(x.hi);
    if (x.hi == 0.0f) {
        sh = x;
        ch = FloatFloat(1.0f);
        return;
    }
    if (!(a < 90.0f)) {
        sh = FloatFloat(::sinhf(x.hi));
        ch = FloatFloat(::coshf(x.hi));
        return;
    }
    const FloatFloat one(1.0f);
    if (a < 0.35f) {
        const FloatFloat e = detail::ff_expm1_reduced(x);
        const FloatFloat q = e / (one + e);
        sh = mul_2exp(e + q, -1);
        ch = one + mul_2exp(e * q, -1);
        return;
    }
    const FloatFloat m = abs(x);
    if (a < 20.0f) {
        const FloatFloat e = detail::ff_exp_shift(m, 0);
        const FloatFloat inv = one / e;
        sh = mul_2exp(e - inv, -1);
        ch = mul_2exp(e + inv, -1);
    } else {
        sh = ch = detail::ff_exp_shift(m, -1);
    }
    if (signbit(x)) sh = -sh;
}
LIMBOX_INLINE FloatFloat sinh(const FloatFloat& x) {
    FloatFloat s, c;
    sinhcosh(x, s, c);
    return s;
}
LIMBOX_INLINE FloatFloat cosh(const FloatFloat& x) {
    FloatFloat s, c;
    sinhcosh(x, s, c);
    return c;
}
LIMBOX_INLINE FloatFloat tanh(const FloatFloat& x) {
    if (x.hi == 0.0f || isnan(x)) return x;
    if (!(::fabsf(x.hi) < 20.0f)) return FloatFloat(::copysignf(1.0f, x.hi));
    const FloatFloat e = expm1(mul_2exp(x, 1));
    return e / (e + FloatFloat(2.0f));
}

LIMBOX_INLINE FloatFloat asinh(const FloatFloat& x) {
    if (x.hi == 0.0f || !isfinite(x)) return x;
    const FloatFloat one(1.0f), a = abs(x);
    FloatFloat r;
    if (a.hi > 0x1p30f) {
        r = log(a) + FloatFloat(0x1.62e430p-1f, -0x1.05c610p-29f);
    } else {
        const FloatFloat a2 = a * a;
        r = log1p(a + a2 / (one + sqrt(one + a2)));
    }
    return copysign(r, x);
}
LIMBOX_INLINE FloatFloat acosh(const FloatFloat& x) {
    const FloatFloat one(1.0f);
    if (!(x >= one) || !isfinite(x)) return FloatFloat(::acoshf(x.hi));
    if (x.hi > 0x1p30f) return log(x) + FloatFloat(0x1.62e430p-1f, -0x1.05c610p-29f);
    const FloatFloat t = x - one;
    return log1p(t + sqrt(t * (t + FloatFloat(2.0f))));
}
LIMBOX_INLINE FloatFloat atanh(const FloatFloat& x) {
    const FloatFloat one(1.0f), a = abs(x);
    if (x.hi == 0.0f) return x;
    if (!(a < one)) return FloatFloat(::atanhf(a == one ? x.hi : 2.0f));
    return copysign(mul_2exp(log1p(mul_2exp(a, 1) / (one - a)), -1), x);
}

LIMBOX_FUNCTION FloatFloat hypot(const FloatFloat& x, const FloatFloat& y) {
    if (isinf(x) || isinf(y)) return FloatFloat(::hypotf(x.hi, y.hi));
    const float m = ::fmaxf(::fabsf(x.hi), ::fabsf(y.hi));
    if (m == 0.0f || m != m || isnan(x) || isnan(y)) return FloatFloat(::hypotf(x.hi, y.hi));
    int k;
    ::frexpf(m, &k);
    return mul_2exp(sqrt(sqr(mul_2exp(x, -k)) + sqr(mul_2exp(y, -k))), k);
}

LIMBOX_INLINE FloatFloat cbrt(const FloatFloat& x) {
    if (x.hi == 0.0f || !isfinite(x)) return x;
    int k;
    ::frexpf(x.hi, &k);
    const int third = k / 3;
    const FloatFloat v = mul_2exp(x, -3 * third);
    // Newton step: the float root is good to 24 bits.
    const float y = ::cbrtf(v.hi);
    const FloatFloat y2 = FloatFloat(y) * FloatFloat(y);
    const FloatFloat residual = v - y2 * FloatFloat(y);
    return mul_2exp(detail::quick_two_sum(y, residual.hi / (3.0f * y2.hi)), third);
}

// Integer power by repeated squaring.
LIMBOX_INLINE FloatFloat pow_int(const FloatFloat& x, int n) {
    unsigned m = n < 0 ? 0u - static_cast<unsigned>(n) : static_cast<unsigned>(n);
    FloatFloat r(1.0f), b = x;
    while (m) {
        if (m & 1u) r = r * b;
        m >>= 1;
        if (m) b = sqr(b);
    }
    return n < 0 ? FloatFloat(1.0f) / r : r;
}

// exp(y log|x|): the error grows with |y log x|, up to a few hundred u^2.
LIMBOX_FUNCTION FloatFloat pow(const FloatFloat& x, const FloatFloat& y) {
    if (y.hi == 0.0f || x == FloatFloat(1.0f)) return FloatFloat(1.0f);
    if (x.hi == 0.0f || !isfinite(x) || !isfinite(y)) return FloatFloat(::powf(x.hi, y.hi));
    bool negate = false;
    if (x.hi < 0.0f) {
        if (floor(y) != y) return FloatFloat(::powf(-1.0f, 0.5f));
        const FloatFloat half = mul_2exp(y, -1);
        negate = floor(half) != half;
    }
    const FloatFloat r = exp(y * detail::ff_log_positive(abs(x)));
    return negate ? -r : r;
}

// Complex<FloatFloat> uses the generic templates of complex.hpp, except where
// the squared modulus would overflow.
LIMBOX_INLINE Complex<FloatFloat> operator/(const Complex<FloatFloat>& a, const Complex<FloatFloat>& b) {
    int k;
    ::frexpf(::fmaxf(::fabsf(b.re.hi), ::fabsf(b.im.hi)), &k);
    if (!isfinite(b.re) || !isfinite(b.im) || (b.re.hi == 0.0f && b.im.hi == 0.0f)) k = 0;
    const FloatFloat br = mul_2exp(b.re, -k), bi = mul_2exp(b.im, -k);
    const FloatFloat d = sqr(br) + sqr(bi);
    return {mul_2exp((a.re * br + a.im * bi) / d, -k), mul_2exp((a.im * br - a.re * bi) / d, -k)};
}
LIMBOX_INLINE Complex<FloatFloat> log(const Complex<FloatFloat>& z) {
    const FloatFloat m = hypot(z.re, z.im);
    // Near the unit circle the logarithm of the modulus cancels.
    if (m.hi > 0.7f && m.hi < 1.4f) {
        const bool swap = ::fabsf(z.im.hi) > ::fabsf(z.re.hi);
        const FloatFloat x = abs(swap ? z.im : z.re), y = swap ? z.re : z.im;
        const FloatFloat t = (x - FloatFloat(1.0f)) * (x + FloatFloat(1.0f)) + sqr(y);
        return {mul_2exp(log1p(t), -1), atan2(z.im, z.re)};
    }
    return {log(m), atan2(z.im, z.re)};
}

}  // namespace limbox
