// Measures the error of the working values of the elementary functions, in units
// u = 2^-32W of the value. The bounds proven in docs/guide/proof.md are all at
// least 2^20 u, and the directed modes are right as long as the error stays
// below 2^31 u.
//
//   test_working_error [cases]
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdlib>

#include "reference.hpp"

using limbox::cmpabs;

static constexpr double bound = 0x1p20;
static bool failed = false;

static std::mt19937_64 rng(2024);

static int uniform(int low, int high) { return low + static_cast<int>(rng() % static_cast<uint64_t>(high - low + 1)); }

// A random number of N limbs in [2^(e - 1), 2^e), sometimes with few ones or
// with long runs of them.
template <int N>
static Float<N> random_float(int e, bool negative) {
    Float<N> x = Float<N>::special(Kind::Finite, negative);
    const int shape = uniform(0, 3);
    for (int i = 0; i < N; ++i) {
        x.d[i] = static_cast<uint32_t>(rng());
        if (shape == 1) x.d[i] = 0u;
        if (shape == 2) x.d[i] = 0xffffffffu;
    }
    if (shape == 1 || shape == 2) x.d[uniform(0, N - 1)] ^= 1u << uniform(0, 31);
    x.d[N - 1] |= 0x80000000u;
    x.exp = e;
    return x;
}

struct Worst {
    const char* name;
    double units = 0;
};

// Relative error of got in units of 2^-32W.
template <int W>
static void measure(Worst& worst, const Float<W>& got, mpfr_srcptr exact) {
    if (!got.is_regular() || !mpfr_regular_p(exact)) return;
    Mpfr g(32 * W), d(64);
    to_mpfr(g.v, got);
    Mpfr difference(32 * W + 256);
    mpfr_sub(difference.v, g.v, exact, MPFR_RNDN);
    mpfr_div(d.v, difference.v, exact, MPFR_RNDN);
    mpfr_mul_2si(d.v, d.v, 32 * W, MPFR_RNDN);
    const double units = std::fabs(mpfr_get_d(d.v, MPFR_RNDN));
    if (units > worst.units) worst.units = units;
}

static void report(int limbs, const Worst& worst) {
    const bool bad = !(worst.units <= bound);
    failed = failed || bad;
    std::printf("  N=%-3d %-8s worst %10.1f u%s\n", limbs, worst.name, worst.units, bad ? "  FAILED" : "");
}

template <int N>
static void run(int cases) {
    constexpr int W = N + LIMBOX_GUARD_LIMBS;
    using F = Float<W>;
    namespace d = limbox::detail;
    Worst exp{"exp"}, expm1{"expm1"}, log{"log"}, log1p{"log1p"}, sin{"sin"}, cos{"cos"}, atan2{"atan2"},
        pow{"pow"};
    Mpfr a(32 * W + 512), b(32 * W + 512), r(32 * W + 512), s(32 * W + 512);
    const F one = F::one();
    for (int i = 0; i < cases; ++i) {
        // exp, on arguments from tiny to large.
        const F x = F(random_float<N>(uniform(-40, 25), rng() & 1));
        to_mpfr(a.v, x);
        long long k = 0;
        int64_t shift = 0;
        const F y = d::exp_split(x, shift);
        k = shift;
        mpfr_exp(r.v, a.v, MPFR_RNDN);
        measure(exp, limbox::mul_2exp(limbox::add(one, y), k), r.v);

        const F small = F(random_float<N>(uniform(-40, 6), rng() & 1));
        to_mpfr(a.v, small);
        mpfr_expm1(r.v, a.v, MPFR_RNDN);
        measure(expm1, d::expm1_w(small), r.v);

        // log, everywhere and next to 1.
        F p = F(random_float<N>(uniform(-1000, 1000), false));
        if (i & 1) {
            const F eps = F(random_float<N>(uniform(-32 * N + 2, -5), rng() & 1));
            p = F(Float<N>(limbox::add(one, eps)));
        }
        to_mpfr(a.v, p);
        mpfr_log(r.v, a.v, MPFR_RNDN);
        measure(log, d::log_w(p), r.v);

        F t = F(random_float<N>(uniform(-60, 4), rng() & 1));
        if (t.neg && cmpabs(t, one) >= 0) t.neg = 0;
        to_mpfr(a.v, t);
        mpfr_log1p(r.v, a.v, MPFR_RNDN);
        measure(log1p, d::log1p_w(t), r.v);

        // sin and cos, also next to multiples of pi / 2.
        F angle = F(random_float<N>(uniform(-30, 63), rng() & 1));
        if (i & 1) {
            const long long n = static_cast<long long>(rng() >> uniform(1, 62)) + 1;
            angle = F(Float<N>(limbox::mul(limbox::mul_2exp(limbox::const_pi<N + 2>(), -1), Float<N + 2>(n))));
        }
        if (angle.exp <= 63) {
            F sn, cs;
            d::sincos_w(angle, sn, cs);
            to_mpfr(a.v, angle);
            mpfr_sin_cos(r.v, s.v, a.v, MPFR_RNDN);
            measure(sin, sn, r.v);
            measure(cos, cs, s.v);
        }

        const int e = uniform(-20, 20);
        const F ay = F(random_float<N>(e, rng() & 1));
        const F ax = F(random_float<N>(e + uniform(-40, 40), rng() & 1));
        to_mpfr(a.v, ay);
        to_mpfr(b.v, ax);
        mpfr_atan2(r.v, a.v, b.v, MPFR_RNDN);
        measure(atan2, d::atan2_w(ay, ax), r.v);

        // Angles whose double seed is subnormal or zero.
        if constexpr (N >= 64) {
            const F ty = F(random_float<N>(-uniform(1060, 1085), rng() & 1));
            const F tx = F(random_float<N>(0, false));
            to_mpfr(a.v, ty);
            to_mpfr(b.v, tx);
            mpfr_atan2(r.v, a.v, b.v, MPFR_RNDN);
            measure(atan2, d::atan2_w(ty, tx), r.v);
        }

        // The exp-log of pow, with |y log x| up to 2^29.
        using R = Float<W + 1>;
        const R base = R(random_float<N>(uniform(-3, 3), false));
        const R power = R(random_float<N>(uniform(-4, 27), rng() & 1));
        const R product = limbox::mul(power, d::log_w(base));
        if (product.is_regular() && product.exp <= 29) {
            int64_t n = 0;
            const R m = limbox::add(R::one(), d::exp_split(product, n));
            to_mpfr(a.v, base);
            to_mpfr(b.v, power);
            mpfr_pow(r.v, a.v, b.v, MPFR_RNDN);
            measure(pow, F(limbox::mul_2exp(m, n)), r.v);
        }
    }
    for (const Worst* w : {&exp, &expm1, &log, &log1p, &sin, &cos, &atan2, &pow}) report(N, *w);
}

int main(int argc, char** argv) {
    mpfr_set_emin(mpfr_get_emin_min());
    mpfr_set_emax(mpfr_get_emax_max());
    const int cases = argc > 1 ? std::atoi(argv[1]) : 300;
    run<1>(cases);
    run<2>(cases);
    run<4>(cases);
    run<8>(cases);
    run<32>(cases / 4);
    run<40>(cases / 4);
    run<70>(cases / 20);
    std::printf(failed ? "FAILED\n" : "ALL PASSED\n");
    return failed;
}
