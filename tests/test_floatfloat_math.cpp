// FloatFloat elementary functions against MPFR. When built with CUDA the
// results under test are the ones computed on the device.
#include <mpfr.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <limbox/io.hpp>
#include <limbox/limbox.hpp>

using limbox::FloatFloat;

enum Function {
    EXP, EXPM1, EXP2, EXP10, LOG, LOG1P, LOG2, LOG10, SIN, COS, TAN, ASIN, ACOS, ATAN, ATAN2,
    SINH, COSH, TANH, ASINH, ACOSH, ATANH, HYPOT, CBRT, POW, COUNT
};

LIMBOX_HD FloatFloat apply(int f, const FloatFloat& x, const FloatFloat& y) {
    switch (f) {
        case EXP: return limbox::exp(x);
        case EXPM1: return limbox::expm1(x);
        case EXP2: return limbox::exp2(x);
        case EXP10: return limbox::exp10(x);
        case LOG: return limbox::log(x);
        case LOG1P: return limbox::log1p(x);
        case LOG2: return limbox::log2(x);
        case LOG10: return limbox::log10(x);
        case SIN: return limbox::sin(x);
        case COS: return limbox::cos(x);
        case TAN: return limbox::tan(x);
        case ASIN: return limbox::asin(x);
        case ACOS: return limbox::acos(x);
        case ATAN: return limbox::atan(x);
        case ATAN2: return limbox::atan2(x, y);
        case SINH: return limbox::sinh(x);
        case COSH: return limbox::cosh(x);
        case TANH: return limbox::tanh(x);
        case ASINH: return limbox::asinh(x);
        case ACOSH: return limbox::acosh(x);
        case ATANH: return limbox::atanh(x);
        case HYPOT: return limbox::hypot(x, y);
        case CBRT: return limbox::cbrt(x);
        default: return limbox::pow(x, y);
    }
}

typedef int (*Unary)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t);

static void reference(int f, mpfr_t r, mpfr_t x, mpfr_t y) {
    static const Unary unary[] = {mpfr_exp, mpfr_expm1, mpfr_exp2, mpfr_exp10, mpfr_log, mpfr_log1p,
                                  mpfr_log2, mpfr_log10, mpfr_sin, mpfr_cos, mpfr_tan, mpfr_asin,
                                  mpfr_acos, mpfr_atan, nullptr, mpfr_sinh, mpfr_cosh, mpfr_tanh,
                                  mpfr_asinh, mpfr_acosh, mpfr_atanh, nullptr, mpfr_cbrt, nullptr};
    if (f == ATAN2) mpfr_atan2(r, x, y, MPFR_RNDN);
    else if (f == HYPOT) mpfr_hypot(r, x, y, MPFR_RNDN);
    else if (f == POW) mpfr_pow(r, x, y, MPFR_RNDN);
    else unary[f](r, x, MPFR_RNDN);
}

struct Domain {
    const char* name;
    double lo, hi;    // x, uniform
    bool logarithmic; // x = +-10^uniform(lo, hi)
    double bound;     // in u^2
};

static const Domain domain[COUNT] = {
    {"exp", -60, 88, false, 8},     {"expm1", -20, 20, false, 8},   {"exp2", -80, 127, false, 8},
    {"exp10", -24, 38, false, 8},   {"log", -30, 37, true, 8},      {"log1p", -0.9, 4, false, 8},
    {"log2", -30, 37, true, 10},    {"log10", -30, 37, true, 10},   {"sin", -20, 20, false, 8},
    {"cos", -20, 20, false, 8},     {"tan", -20, 20, false, 16},    {"asin", -1, 1, false, 16},
    {"acos", -1, 1, false, 16},     {"atan", -30, 30, true, 16},    {"atan2", -10, 10, true, 16},
    {"sinh", -88, 88, false, 16},   {"cosh", -88, 88, false, 16},   {"tanh", -25, 25, false, 16},
    {"asinh", -20, 30, true, 16},   {"acosh", 1, 100, false, 16},   {"atanh", -0.99, 0.99, false, 16},
    {"hypot", -20, 20, true, 8},    {"cbrt", -20, 30, true, 8},     {"pow", 0.01, 10, false, 400},
};

#if defined(__CUDACC__)
__global__ void kernel(int f, int n, const FloatFloat* x, const FloatFloat* y, FloatFloat* r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = apply(f, x[i], y[i]);
}
#endif

static FloatFloat operand(std::mt19937_64& rng, const Domain& d) {
    std::uniform_real_distribution<double> uniform(d.lo, d.hi);
    double v = uniform(rng);
    // Hard cases: next to the zeros of the trigonometric functions and of the
    // logarithm, and arguments on the large reduction path.
    if (rng() % 8 == 0) {
        if (!std::strcmp(d.name, "sin") || !std::strcmp(d.name, "cos") || !std::strcmp(d.name, "tan"))
            v = (rng() & 1) ? static_cast<double>(static_cast<float>((static_cast<int>(rng() % 8000) - 4000) * 1.5707963267948966))
                            : std::ldexp(v, static_cast<int>(rng() % 100));
        if (d.name[0] == 'l' && !d.logarithmic) v = std::ldexp(v, -static_cast<int>(rng() % 40));
        if (d.name[0] == 'l' && d.logarithmic) return FloatFloat(1.0 + std::ldexp(v, -30 - static_cast<int>(rng() % 20)));
    }
    // Negative arguments only where the function accepts them.
    const bool positive = d.name[0] == 'l' || d.name[0] == 'c';
    return FloatFloat(d.logarithmic ? std::pow(10.0, v) * ((rng() & 1) && !positive ? -1 : 1) : v);
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 1 << 17;
    std::mt19937_64 rng(2);
    mpfr_t a, b, exact, got;
    mpfr_inits2(300, a, b, exact, got, static_cast<mpfr_ptr>(nullptr));
    int failures = 0;
#if defined(__CUDACC__)
    FloatFloat *dx, *dy, *dr;
    cudaMalloc(&dx, n * sizeof(FloatFloat));
    cudaMalloc(&dy, n * sizeof(FloatFloat));
    cudaMalloc(&dr, n * sizeof(FloatFloat));
#endif
    std::vector<FloatFloat> x(n), y(n), r(n);
    for (int f = 0; f < COUNT; ++f) {
        for (int i = 0; i < n; ++i) {
            x[i] = operand(rng, domain[f]);
            y[i] = operand(rng, domain[f]);
        }
#if defined(__CUDACC__)
        cudaMemcpy(dx, x.data(), n * sizeof(FloatFloat), cudaMemcpyHostToDevice);
        cudaMemcpy(dy, y.data(), n * sizeof(FloatFloat), cudaMemcpyHostToDevice);
        kernel<<<(n + 255) / 256, 256>>>(f, n, dx, dy, dr);
        if (cudaMemcpy(r.data(), dr, n * sizeof(FloatFloat), cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
#else
        for (int i = 0; i < n; ++i) r[i] = apply(f, x[i], y[i]);
#endif
        double worst = 0;
        int at = 0;
        for (int i = 0; i < n; ++i) {
            mpfr_set_flt(a, x[i].hi, MPFR_RNDN);
            mpfr_add_d(a, a, x[i].lo, MPFR_RNDN);
            mpfr_set_flt(b, y[i].hi, MPFR_RNDN);
            mpfr_add_d(b, b, y[i].lo, MPFR_RNDN);
            reference(f, exact, a, b);
            // Full precision needs a result between 2^-100 and the overflow threshold.
            if (!mpfr_number_p(exact) || mpfr_zero_p(exact) || mpfr_get_exp(exact) < -99 || mpfr_get_exp(exact) > 127)
                continue;
            mpfr_set_flt(got, r[i].hi, MPFR_RNDN);
            mpfr_add_d(got, got, r[i].lo, MPFR_RNDN);
            mpfr_sub(got, got, exact, MPFR_RNDN);
            mpfr_div(got, got, exact, MPFR_RNDN);
            double error = std::fabs(mpfr_get_d(got, MPFR_RNDN)) * 0x1p48;
            if (static_cast<float>(r[i].hi + r[i].lo) != r[i].hi || !std::isfinite(error)) error = 1e30;
            if (error > worst) {
                worst = error;
                at = i;
            }
        }
        const bool bad = worst > domain[f].bound;
        std::printf("%-6s worst %9.3g u^2 (bound %4g) %s", domain[f].name, worst, domain[f].bound,
                    bad ? "FAILED" : "ok");
        if (bad) std::printf("  x = %a %+a, y = %a", x[at].hi, x[at].lo, y[at].hi);
        std::printf("\n");
        failures += bad;
    }

    // Special values: the high word follows libm.
    const float inf = INFINITY;
    const float special[] = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f, -2.0f, inf, -inf, NAN, 200.0f, -200.0f};
    for (float p : special)
        for (float q : special) {
            const float want[COUNT] = {
                std::exp(p), std::expm1(p), std::exp2(p), std::pow(10.0f, p), std::log(p), std::log1p(p),
                std::log2(p), std::log10(p), std::sin(p), std::cos(p), std::tan(p), std::asin(p),
                std::acos(p), std::atan(p), std::atan2(p, q), std::sinh(p), std::cosh(p), std::tanh(p),
                std::asinh(p), std::acosh(p), std::atanh(p), std::hypot(p, q), std::cbrt(p), std::pow(p, q)};
            for (int f = 0; f < COUNT; ++f) {
                const FloatFloat v = apply(f, FloatFloat(p), FloatFloat(q));
                const float w = want[f], g = v.hi;
                const bool same = std::isnan(w) ? std::isnan(g)
                                  : std::isinf(w) || w == 0 ? g == w && std::signbit(g) == std::signbit(w)
                                                            : std::fabs(g - w) <= 1e-5f * std::fabs(w);
                if (!same) {
                    std::printf("special %s(%g, %g) = %g, libm gives %g FAILED\n", domain[f].name, p, q, g, w);
                    ++failures;
                }
            }
        }
    // Complex division and logarithm with components that overflow when squared.
    using C = limbox::Complex<FloatFloat>;
    const C big{FloatFloat(3e30f), FloatFloat(4e30f)};
    const C one = big / big;
    const C lg = limbox::log(big);
    if (std::fabs(one.re.hi - 1.0f) > 1e-6f || std::fabs(one.im.hi) > 1e-6f ||
        std::fabs(lg.re.hi - std::log(5e30f)) > 1e-4f) {
        std::printf("complex FAILED\n");
        ++failures;
    }
    if (limbox::to_string(FloatFloat(0.1), 10) != "1.000000000e-1" ||
        limbox::floatfloat_from_string("0.1") != FloatFloat(0.1)) {
        std::printf("decimal conversion FAILED %s\n", limbox::to_string(FloatFloat(0.1), 10).c_str());
        ++failures;
    }
    mpfr_clears(a, b, exact, got, static_cast<mpfr_ptr>(nullptr));
    std::printf(failures ? "FAILED\n" : "ALL PASSED\n");
    return failures ? 1 : 0;
}
