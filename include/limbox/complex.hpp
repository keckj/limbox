// Minimal complex arithmetic, usable with Float<N>, float and double.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>

#include "math.hpp"

namespace limbox {

// Native overloads so that generic code can be written once.
LIMBOX_INLINE double sqr(double x) { return x * x; }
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
    return {a.re, T(0.0) - a.im};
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
    if (z.im < zero) return {zero - other, zero - t};
    return {other, t};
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
    const int64_t ka = detail::scale_of(a);
    const int64_t kb = detail::scale_of(b);
    const Float<N> ar = mul_2exp(a.re, -ka), ai = mul_2exp(a.im, -ka);
    const Float<N> br = mul_2exp(b.re, -kb), bi = mul_2exp(b.im, -kb);
    const Float<N> d = add(sqr(br), sqr(bi));
    return {mul_2exp(div(add(mul(ar, br), mul(ai, bi)), d), ka - kb),
            mul_2exp(div(sub(mul(ai, br), mul(ar, bi)), d), ka - kb)};
}

template <int N>
LIMBOX_INLINE Complex<Float<N>> log(const Complex<Float<N>>& z) {
    const int64_t k = detail::scale_of(z);
    const Float<N> n = add(sqr(mul_2exp(z.re, -k)), sqr(mul_2exp(z.im, -k)));
    Float<N> re = mul_2exp(log(n), -1);
    if (k) re = add(re, mul(const_ln2<N>(), Float<N>(static_cast<long long>(k))));
    return {re, atan2(z.im, z.re)};
}

template <int N>
LIMBOX_INLINE Complex<Float<N>> exp(const Complex<Float<N>>& z) {
    const Float<N> m = exp(z.re);
    if (z.im.is_zero()) return {m, z.im};
    Float<N> s, c;
    sincos(z.im, s, c);
    return {mul(m, c), mul(m, s)};
}

template <int N>
LIMBOX_INLINE Complex<Float<N>> sin(const Complex<Float<N>>& z) {
    Float<N> s, c, sh, ch;
    sincos(z.re, s, c);
    sinhcosh(z.im, sh, ch);
    // sin(+-0) = +-0 and sinh(+-0) = +-0 win over an infinite factor.
    return {z.re.is_zero() ? s : mul(s, ch), mul(c, sh)};
}

template <int N>
LIMBOX_INLINE Complex<Float<N>> cos(const Complex<Float<N>>& z) {
    Float<N> s, c, sh, ch;
    sincos(z.re, s, c);
    sinhcosh(z.im, sh, ch);
    Float<N> re = mul(c, ch);
    Float<N> im = neg(mul(s, sh));
    if (z.re.is_zero() || z.im.is_zero()) im = Float<N>::zero((s.neg ^ sh.neg) == 0);
    return {re, im};
}

}  // namespace limbox
