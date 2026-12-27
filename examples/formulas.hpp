// The fractals, written once for double and for limbox::Float<N>.
//
// All of them are computed by direct iteration at full precision: they involve
// divisions or transcendental functions, or have no convenient reference orbit,
// so the usual perturbation shortcut of Mandelbrot deep zoomers is not used.
// SPDX-License-Identifier: MIT
#pragma once

#include "types.hpp"

namespace fractal {

using limbox::Complex;
using limbox::to_double;

template <class R>
struct Real {
    static LIMBOX_HD R from(const Coord& x) { return R(x); }
    static LIMBOX_HD R pi() { return limbox::const_pi<R::limbs>(); }
    static LIMBOX_HD R third(const R& x) { return limbox::div_u32(x, 3u); }
    static LIMBOX_HD R twice(const R& x) { return limbox::mul_2exp(x, 1); }
    static LIMBOX_HD R quarter(const R& x) { return limbox::mul_2exp(x, -2); }
};
template <>
struct Real<double> {
    static LIMBOX_HD double from(const Coord& x) { return limbox::to_double(x); }
    static LIMBOX_HD double pi() { return 3.14159265358979323846; }
    static LIMBOX_HD double third(double x) { return x / 3.0; }
    static LIMBOX_HD double twice(double x) { return x + x; }
    static LIMBOX_HD double quarter(double x) { return 0.25 * x; }
};

template <>
struct Real<limbox::FloatFloat> {
    using F = limbox::FloatFloat;
    static LIMBOX_HD F from(const Coord& x) { return F(x); }
    static LIMBOX_HD F pi() { return F(0x1.921fb6p+1f, -0x1.777a5cp-24f); }
    static LIMBOX_HD F third(const F& x) { return x / F(3.0f); }
    static LIMBOX_HD F twice(const F& x) { return F(2.0f * x.hi, 2.0f * x.lo); }
    static LIMBOX_HD F quarter(const F& x) { return F(0.25f * x.hi, 0.25f * x.lo); }
};

LIMBOX_HD inline double abs2(double re, double im) { return re * re + im * im; }

// Each formula provides init (z from the point p of the plane) and step, which
// returns true once the orbit is decided.

struct MandelbrotFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>&) {
        z = {R(0.0), R(0.0)};
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        z = sqr(z) + p;
        const double r2 = abs2(to_double(z.re), to_double(z.im));
        if (r2 < 1e6) return false;
        out = {static_cast<float>(n + 1 - ::log2(::log(r2) / ::log(1e6))), 1};
        return true;
    }
};

// Newton's method on z^3 - 1, in the plane of the starting point.
struct NewtonFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>& p) {
        z = p;
    }
    // (2 z + 1 / z^2) / 3
    template <class R>
    static LIMBOX_HD Complex<R> newton(const Complex<R>& z) {
        const Complex<R> q = sqr(z);
        const R inv = R(1.0) / norm(q);
        return {Real<R>::third(Real<R>::twice(z.re) + q.re * inv),
                Real<R>::third(Real<R>::twice(z.im) - q.im * inv)};
    }
    static LIMBOX_HD int root(double re, double im) {
        if (re > 0.0) return 1;
        return im > 0.0 ? 2 : 3;
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>&, int n, Pixel& out) {
        const Complex<R> next = newton(z);
        const double d2 = abs2(to_double(next.re - z.re), to_double(next.im - z.im));
        z = next;
        if (!(d2 < 1e-12)) return false;
        // Quadratic convergence: log(d2) doubles at every step.
        const double s = d2 > 0.0 ? ::log2(::log(d2) / ::log(1e-12)) : 1.0;
        out = {static_cast<float>(n + 1 - ::fmin(s, 1.0)),
               root(to_double(z.re), to_double(z.im))};
        return true;
    }
};

// Nova: relaxed Newton plus the parameter p, starting from the root 1.
struct NovaFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>&) {
        z = {R(1.0), R(0.0)};
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        const Complex<R> next = NewtonFormula::newton(z) + p;
        const double d2 = abs2(to_double(next.re - z.re), to_double(next.im - z.im));
        z = next;
        const double re = to_double(z.re), im = to_double(z.im);
        if (d2 < 1e-12) {
            out = {static_cast<float>(n), NewtonFormula::root(re, im)};
            return true;
        }
        if (!(abs2(re, im) < 1e8)) {
            out = {static_cast<float>(n), 4};
            return true;
        }
        return false;
    }
};

// Magnet model, type I: ((z^2 + p - 1) / (2 z + p - 2))^2.
struct MagnetFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>&) {
        z = {R(0.0), R(0.0)};
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        Complex<R> num = sqr(z) + p;
        num.re = num.re - R(1.0);
        Complex<R> den = {Real<R>::twice(z.re) + p.re - R(2.0), Real<R>::twice(z.im) + p.im};
        const R inv = R(1.0) / norm(den);
        den.im = R(0.0) - den.im;
        const Complex<R> w = num * den;
        z = sqr(Complex<R>{w.re * inv, w.im * inv});
        const double re = to_double(z.re), im = to_double(z.im);
        const double d2 = abs2(to_double(z.re - R(1.0)), im);
        if (d2 < 1e-10) {
            out = {static_cast<float>(n), 2};
            return true;
        }
        if (!(abs2(re, im) < 1e6)) {
            out = {static_cast<float>(n), 1};
            return true;
        }
        return false;
    }
};

// Complex extension of the 3n + 1 map: (2 + 7 z - (2 + 5 z) cos(pi z)) / 4.
struct CollatzFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>& p) {
        z = p;
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>&, int n, Pixel& out) {
        const R pi = Real<R>::pi();
        const Complex<R> c = cos(Complex<R>{pi * z.re, pi * z.im});
        const Complex<R> a = {R(2.0) + R(7.0) * z.re, R(7.0) * z.im};
        const Complex<R> b = {R(2.0) + R(5.0) * z.re, R(5.0) * z.im};
        const Complex<R> d = a - b * c;
        z = {Real<R>::quarter(d.re), Real<R>::quarter(d.im)};
        const double re = to_double(z.re), im = to_double(z.im);
        if (::fabs(im) < 16.0 && abs2(re, im) < 1e12) return false;
        const double excess = ::fmax(::fabs(im) / 16.0, 1.0);
        out = {static_cast<float>(n + 1.0 / excess), 1};
        return true;
    }
};

// Parameter plane of exp(z) + p.
struct ExponentialFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>&) {
        z = {R(0.0), R(0.0)};
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        z = exp(z) + p;
        const double re = to_double(z.re);
        if (re < 40.0) return false;
        out = {static_cast<float>(n + 40.0 / ::fmin(re, 1e30)), 1};
        return true;
    }
};

// Julia set of (1 + 0.4 i) sin(z).
struct SineFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>& p) {
        z = p;
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>&, int n, Pixel& out) {
        const Complex<R> c = {R(1.0), R(0.4)};
        z = c * sin(z);
        const double im = ::fabs(to_double(z.im));
        if (im < 40.0) return false;
        out = {static_cast<float>(n + 40.0 / ::fmin(im, 1e30)), 1};
        return true;
    }
};

// Infinite power tower p^p^p^..., iterated as z <- exp(z log p).
struct TetrationFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>&) {
        z = {R(1.0), R(0.0)};
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        const Complex<R> w = z * log(p);
        const double re = to_double(w.re);
        if (re < 40.0) {
            z = exp(w);
            return false;
        }
        out = {static_cast<float>(n + 40.0 / ::fmin(re, 1e30)), 1};
        return true;
    }
};

// Julia set of z^2 - 1 / (16 z^2), a map of McMullen.
struct McMullenFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>& p) {
        z = p;
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>&, int n, Pixel& out) {
        const Complex<R> q = sqr(z);
        // 1 / (16 q) = conj(q) / (16 |q|^2)
        const R inv = R(0.0625) / norm(q);
        z = {q.re - q.re * inv, q.im + q.im * inv};
        const double r2 = abs2(to_double(z.re), to_double(z.im));
        if (r2 < 1e8) return false;
        out = {static_cast<float>(n + 1 - ::log2(::fmin(::log(r2), 1e30) / ::log(1e8))), 1};
        return true;
    }
};

// Newton's method on z^8 + 15 z^4 - 16, whose roots are the four fourth roots
// of 1 and of -16.
struct FlowerFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>& p) {
        z = p;
    }
    static LIMBOX_HD int root(double re, double im) {
        if (re * re + im * im < 2.0) {
            if (::fabs(re) > ::fabs(im)) return re > 0.0 ? 1 : 3;
            return im > 0.0 ? 2 : 4;
        }
        if (re > 0.0) return im > 0.0 ? 5 : 8;
        return im > 0.0 ? 6 : 7;
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>&, int n, Pixel& out) {
        const Complex<R> z2 = sqr(z);
        const Complex<R> z3 = z2 * z;
        const Complex<R> z4 = sqr(z2);
        // f = z^4 (z^4 + 15) - 16 and f' = 4 z^3 (2 z^4 + 15)
        Complex<R> a = z4;
        a.re = a.re + R(15.0);
        Complex<R> f = z4 * a;
        f.re = f.re - R(16.0);
        const Complex<R> b = {R(8.0) * z4.re + R(60.0), R(8.0) * z4.im};
        const Complex<R> d = z3 * b;
        const R inv = R(1.0) / norm(d);
        const Complex<R> t = f * Complex<R>{d.re, R(0.0) - d.im};
        const Complex<R> delta = {t.re * inv, t.im * inv};
        z = z - delta;
        const double d2 = abs2(to_double(delta.re), to_double(delta.im));
        if (!(d2 < 1e-12)) return false;
        const double s = d2 > 0.0 ? ::log2(::log(d2) / ::log(1e-12)) : 1.0;
        out = {static_cast<float>(n + 1 - ::fmin(s, 1.0)),
               root(to_double(z.re), to_double(z.im))};
        return true;
    }
};

// z <- (z - sign(Re z))^2 + p: discontinuous across the imaginary axis, so
// neighbouring orbits can be torn apart at any iteration.
struct JumpFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>&) {
        z = {R(0.0), R(0.0)};
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        const Complex<R> w = {to_double(z.re) < 0.0 ? z.re + R(1.0) : z.re - R(1.0), z.im};
        z = sqr(w) + p;
        const double r2 = abs2(to_double(z.re), to_double(z.im));
        if (r2 < 1e6) return false;
        out = {static_cast<float>(n + 1 - ::log2(::log(r2) / ::log(1e6))), 1};
        return true;
    }
};

// The plane z = 0 of the Mandelbox of scale -1.5: box fold, sphere fold, scale.
struct MandelboxFormula {
    template <class R>
    static LIMBOX_HD void init(Complex<R>& z, const Complex<R>& p) {
        z = p;
    }
    template <class R>
    static LIMBOX_HD bool step(Complex<R>& z, const Complex<R>& p, int n, Pixel& out) {
        const auto fold = [](R& v) {
            if (to_double(v) > 1.0) v = R(2.0) - v;
            else if (to_double(v) < -1.0) v = R(-2.0) - v;
        };
        fold(z.re);
        fold(z.im);
        const R q = norm(z);
        const double qd = to_double(q);
        if (qd < 1.0) {
            const R k = qd < 0.25 ? R(4.0) : R(1.0) / q;
            z = {z.re * k, z.im * k};
        }
        z = {R(-1.5) * z.re + p.re, R(-1.5) * z.im + p.im};
        const double r2 = abs2(to_double(z.re), to_double(z.im));
        if (r2 < 1e4) return false;
        out = {static_cast<float>(n + 1), 1};
        return true;
    }
};

}  // namespace fractal
