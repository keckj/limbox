// Minimal complex arithmetic, usable with Float<N>, float and double.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "math.hpp"

namespace limbox {

// Native overloads so that generic code can be written once.
LIMBOX_INLINE double sqr(double x) { return x * x; }
LIMBOX_INLINE double abs(double x) { return ::fabs(x); }
LIMBOX_INLINE double copysign(double x, double y) { return ::copysign(x, y); }
LIMBOX_INLINE double neg(double x) { return -x; }
LIMBOX_INLINE double exp(double x) { return ::exp(x); }
LIMBOX_INLINE double log(double x) { return ::log(x); }
LIMBOX_INLINE double sqrt(double x) { return ::sqrt(x); }
LIMBOX_INLINE double atan2(double y, double x) { return ::atan2(y, x); }
LIMBOX_INLINE double hypot(double x, double y) { return ::hypot(x, y); }
LIMBOX_INLINE void sincos(double x, double& s, double& c) {
    s = ::sin(x);
    c = ::cos(x);
}
LIMBOX_INLINE void sinhcosh(double x, double& s, double& c) {
    s = ::sinh(x);
    c = ::cosh(x);
}
LIMBOX_INLINE double to_double(double x) { return x; }

template <class T>
struct Complex {
    T re, im;
};

template <class T>
LIMBOX_INLINE Complex<T> operator+(const Complex<T>& a, const Complex<T>& b) {
    return {a.re + b.re, a.im + b.im};
}
template <class T>
LIMBOX_INLINE Complex<T> operator-(const Complex<T>& a, const Complex<T>& b) {
    return {a.re - b.re, a.im - b.im};
}
template <class T>
LIMBOX_INLINE Complex<T> operator*(const Complex<T>& a, const Complex<T>& b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <class T>
LIMBOX_INLINE Complex<T> sqr(const Complex<T>& a) {
    const T xy = a.re * a.im;
    return {sqr(a.re) - sqr(a.im), xy + xy};
}
// Squared modulus.
template <class T>
LIMBOX_INLINE T norm(const Complex<T>& a) {
    return sqr(a.re) + sqr(a.im);
}
template <class T>
LIMBOX_INLINE Complex<T> operator/(const Complex<T>& a, const Complex<T>& b) {
    const T d = norm(b);
    return {(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d};
}

template <class T>
LIMBOX_INLINE Complex<T> exp(const Complex<T>& z) {
    const T m = exp(z.re);
    T s, c;
    sincos(z.im, s, c);
    return {m * c, m * s};
}
template <class T>
LIMBOX_INLINE Complex<T> sin(const Complex<T>& z) {
    T s, c, sh, ch;
    sincos(z.re, s, c);
    sinhcosh(z.im, sh, ch);
    return {s * ch, c * sh};
}
template <class T>
LIMBOX_INLINE Complex<T> cos(const Complex<T>& z) {
    T s, c, sh, ch;
    sincos(z.re, s, c);
    sinhcosh(z.im, sh, ch);
    const T im = s * sh;
    return {c * ch, T(0.0) - im};
}
template <class T>
LIMBOX_INLINE Complex<T> conj(const Complex<T>& a) {
    return {a.re, neg(a.im)};
}
template <class T>
LIMBOX_INLINE T abs(const Complex<T>& a) {
    return hypot(a.re, a.im);
}
template <class T>
LIMBOX_INLINE T arg(const Complex<T>& a) {
    return atan2(a.im, a.re);
}
// Principal square root, computed so that no cancellation occurs.
template <class T>
LIMBOX_INLINE Complex<T> sqrt(const Complex<T>& z) {
    const T zero(0.0);
    if (z.re == zero && z.im == zero) return {zero, z.im};
    const T t = sqrt((hypot(z.re, z.im) + (z.re < zero ? zero - z.re : z.re)) * T(0.5));
    const T other = z.im / (t + t);
    if (!(z.re < zero)) return {t, other};
    return {abs(other), copysign(t, z.im)};
}
// Principal branch.
template <class T>
LIMBOX_INLINE Complex<T> log(const Complex<T>& z) {
    return {log(norm(z)) * T(0.5), atan2(z.im, z.re)};
}

// Overloads for Float<N>: the squared modulus must not overflow, and a zero
// component must stay zero next to an infinite one.
namespace detail {

template <int N>
LIMBOX_INLINE int64_t scale_of(const Complex<Float<N>>& z) {
    if (z.re.is_regular() && z.im.is_regular()) return z.re.exp > z.im.exp ? z.re.exp : z.im.exp;
    if (z.re.is_regular()) return z.re.exp;
    return z.im.is_regular() ? z.im.exp : 0;
}

}  // namespace detail

template <int N>
LIMBOX_INLINE Complex<Float<N>> operator/(const Complex<Float<N>>& a, const Complex<Float<N>>& b) {
    // Real and imaginary divisors: exact scaling, nothing is lost.
    if (b.im.is_zero()) return {div(a.re, b.re), div(a.im, b.re)};
    if (b.re.is_zero()) return {div(a.im, b.im), neg(div(a.re, b.im))};
    const bool a_finite = !a.re.is_inf() && !a.im.is_inf() && !a.re.is_nan() && !a.im.is_nan();
    if (a_finite && (b.re.is_inf() || b.im.is_inf())) return {Float<N>::zero(false), Float<N>::zero(false)};
    const int64_t ka = detail::scale_of(a);
    const int64_t kb = detail::scale_of(b);
    const Float<N> ar = mul_2exp(a.re, -ka), ai = mul_2exp(a.im, -ka);
    const Float<N> br = mul_2exp(b.re, -kb), bi = mul_2exp(b.im, -kb);
    const Float<N> d = add(sqr(br), sqr(bi));
    return {mul_2exp(div(add(mul(ar, br), mul(ai, bi)), d), ka - kb),
            mul_2exp(div(sub(mul(ai, br), mul(ar, bi)), d), ka - kb)};
}

// Principal square root, with the special values of C99 csqrt.
template <int N>
LIMBOX_INLINE Complex<Float<N>> sqrt(const Complex<Float<N>>& z) {
    using F = Float<N>;
    const bool y_negative = z.im.neg != 0;
    if (z.im.is_inf()) return {F::inf(false), z.im};
    if (z.re.is_inf()) {
        const F other = z.im.is_nan() ? F::nan() : F::zero(y_negative);
        if (!z.re.neg) return {z.re, other};
        return {z.im.is_nan() ? F::nan() : F::zero(false), F::inf(y_negative)};
    }
    if (z.re.is_nan() || z.im.is_nan()) return {F::nan(), F::nan()};
    if (z.re.is_zero() && z.im.is_zero()) return {F::zero(false), z.im};
    // Scale by an even power of two so that the modulus cannot overflow.
    const int64_t k = detail::scale_of(z) & ~int64_t(1);
    const F x = mul_2exp(z.re, -k), y = mul_2exp(z.im, -k);
    const F t = mul_2exp(sqrt(mul_2exp(add(hypot(x, y), abs(x)), -1)), k / 2);
    // Divided without scaling: the small part does not underflow on the way.
    const F other = div(z.im, mul_2exp(t, 1));
    if (!z.re.neg || z.re.is_zero()) return {t, other};
    return {abs(other), copysign(t, z.im)};
}

template <int N>
LIMBOX_INLINE Complex<Float<N>> log(const Complex<Float<N>>& z) {
    const int64_t k = detail::scale_of(z);
    if (z.re.is_regular() && (k == 0 || k == 1) && !z.im.is_inf() && !z.im.is_nan()) {
        // Near the unit circle the logarithm of the modulus cancels: work with
        // |z|^2 - 1 = (x - 1)(x + 1) + y^2, where x is the largest component.
        using D = Float<2 * N + 2>;
        const bool swap = z.im.is_regular() && cmp(abs(z.im), abs(z.re)) > 0;
        const D x(abs(swap ? z.im : z.re)), y(swap ? z.re : z.im);
        const D t = add(mul(sub(x, D::one()), add(x, D::one())), sqr(y));
        if (t.is_zero()) return {Float<N>::zero(false), atan2(z.im, z.re)};
        if (t.exp <= -1) {
            const Float<N> re(mul_2exp(log1p(Float<N + 1>(t)), -1));
            return {re, atan2(z.im, z.re)};
        }
    }
    const Float<N> n = add(sqr(mul_2exp(z.re, -k)), sqr(mul_2exp(z.im, -k)));
    Float<N> re = mul_2exp(log(n), -1);
    if (k) re = add(re, mul(const_ln2<N>(), Float<N>(static_cast<long long>(k))));
    return {re, atan2(z.im, z.re)};
}

namespace detail {

// exp(x) 2^-shift at W limbs, for the products where exp(x) alone overflows.
template <int N>
LIMBOX_INLINE Float<N + 2> exp_scaled_down(const Float<N>& x, int shift) {
    using W = Float<N + 2>;
    return exp(sub(W(x), mul(const_ln2<N + 2>(), W(shift))));
}

}  // namespace detail

template <int N>
LIMBOX_INLINE Complex<Float<N>> exp(const Complex<Float<N>>& z) {
    const Float<N> m = exp(z.re);
    if (z.im.is_zero()) return {m, z.im};
    Float<N> s, c;
    sincos(z.im, s, c);
    if (m.is_inf() && z.re.is_regular() && s.is_regular()) {
        constexpr int shift = 32 * N + 64;
        const Float<N + 2> big = detail::exp_scaled_down(z.re, shift);
        return {mul_2exp(Float<N>(mul(big, Float<N + 2>(c))), shift),
                mul_2exp(Float<N>(mul(big, Float<N + 2>(s))), shift)};
    }
    return {mul(m, c), mul(m, s)};
}

namespace detail {

// {a cosh(y), b sinh(y)}, also when the hyperbolic functions overflow.
template <int N>
LIMBOX_INLINE void times_cosh_sinh(const Float<N>& y, const Float<N>& a, const Float<N>& b, Float<N>& ac,
                                   Float<N>& bs) {
    Float<N> sh, ch;
    sinhcosh(y, sh, ch);
    if (ch.is_inf() && y.is_regular() && a.is_regular() && b.is_regular()) {
        constexpr int shift = 32 * N + 64;
        const Float<N + 2> big = exp_scaled_down(abs(y), shift + 1);
        ac = mul_2exp(Float<N>(mul(big, Float<N + 2>(a))), shift);
        bs = mul_2exp(Float<N>(mul(big, Float<N + 2>(b))), shift);
        if (y.neg) bs = neg(bs);
        return;
    }
    ac = mul(a, ch);
    bs = mul(b, sh);
}

}  // namespace detail

template <int N>
LIMBOX_INLINE Complex<Float<N>> sin(const Complex<Float<N>>& z) {
    Float<N> s, c, re, im;
    sincos(z.re, s, c);
    detail::times_cosh_sinh(z.im, s, c, re, im);
    // sin(+-0) = +-0 and sinh(+-0) = +-0 win over an infinite or NaN factor.
    if (z.re.is_zero()) re = s;
    if (z.im.is_zero()) im = Float<N>::zero((c.neg ^ z.im.neg) != 0);
    return {re, im};
}

template <int N>
LIMBOX_INLINE Complex<Float<N>> cos(const Complex<Float<N>>& z) {
    Float<N> s, c, re, im;
    sincos(z.re, s, c);
    detail::times_cosh_sinh(z.im, c, s, re, im);
    im = neg(im);
    if (z.re.is_zero() || z.im.is_zero()) im = Float<N>::zero((s.neg ^ z.im.neg) == 0);
    return {re, im};
}

}  // namespace limbox
