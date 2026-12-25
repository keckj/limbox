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
// Principal branch.
template <class T>
LIMBOX_INLINE Complex<T> log(const Complex<T>& z) {
    return {log(norm(z)) * T(0.5), atan2(z.im, z.re)};
}

}  // namespace limbox
