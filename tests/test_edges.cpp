// Hand picked corner cases, all compared with MPFR.
#include <cfenv>
#include <cstdint>
#include <string>
#include <utility>

#include <limbox/io.hpp>

#include "reference.hpp"

static int failures = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAILED: %s\n", what);
        ++failures;
    }
}

// `got` against mpfr applied to the same operands, bit for bit.
template <int N, class F>
void same(const char* what, const Float<N>& got, Round rnd, F&& compute) {
    Mpfr r(32 * N);
    compute(r.v, to_mpfr_rnd(rnd));
    const Float<N> want = from_mpfr<N>(r.v);
    if (!identical(got, want)) {
        std::printf("FAILED: %s\n", what);
        dump("got", got);
        dump("want", want);
        ++failures;
    }
}

template <int N>
struct In {
    Mpfr v;
    explicit In(const Float<N>& x) : v(32 * N) { to_mpfr(v.v, x); }
};

static void exponent_shifts() {
    using F = Float<1>;
    expect(limbox::mul_2exp(F(1.0), INT64_MAX).is_inf(), "mul_2exp up by INT64_MAX");
    expect(limbox::mul_2exp(F(1.0), INT64_MIN).is_zero(), "mul_2exp down by INT64_MIN");
}

static void decimal() {
    expect(limbox::from_string<1>("1.0e-9223372036854775808").is_zero(), "tiny decimal exponent");
    expect(limbox::from_string<1>("1e-9223372036854775808").is_zero(), "LLONG_MIN exponent");
    expect(limbox::from_string<1>("1e4294967296").is_inf(), "exponent above int");
    expect(limbox::from_string<1>("1e99999999999999999999999").is_inf(), "exponent above long long");
    expect(limbox::from_string<5>("3e-323228497").is_finite(), "smallest decimal magnitudes");
    expect(limbox::from_string<5>("0e323228497").is_zero(), "zero with a huge exponent");
    for (int e : {limbox::exponent_min, limbox::exponent_min + 1, limbox::exponent_max}) {
        Float<5> x = Float<5>::one();
        x.exp = e;
        const std::string s = limbox::to_string(x);
        const Float<5> y = limbox::from_string<5>(s);
        expect(identical(x, y), ("round trip at the end of the range: " + s).c_str());
    }
}

static void trig_near_zeros() {
    constexpr int N = 5;
    const Float<N> pi = limbox::const_pi<N>();
    for (int k = 1; k <= 40; ++k) {
        const Float<N> x = limbox::mul_2exp(limbox::mul_u32(pi, k), -1);
        In<N> in(x);
        same<N>("sin near a zero", limbox::sin(x), Round::Nearest,
                [&](mpfr_ptr r, mpfr_rnd_t m) { mpfr_sin(r, in.v.v, m); });
        same<N>("cos near a zero", limbox::cos(x), Round::Nearest,
                [&](mpfr_ptr r, mpfr_rnd_t m) { mpfr_cos(r, in.v.v, m); });
        same<N>("tan near a zero", limbox::tan(x), Round::Nearest,
                [&](mpfr_ptr r, mpfr_rnd_t m) { mpfr_tan(r, in.v.v, m); });
    }
}

static void hyperbolic_at_overflow() {
    const Float<1> x(744261117.5);
    In<1> in(x);
    for (int r = 0; r < 5; ++r) {
        const Round rnd = static_cast<Round>(r);
        same<1>("sinh just below overflow", limbox::sinh(x, rnd), rnd,
                [&](mpfr_ptr o, mpfr_rnd_t m) { mpfr_sinh(o, in.v.v, m); });
        same<1>("cosh just below overflow", limbox::cosh(x, rnd), rnd,
                [&](mpfr_ptr o, mpfr_rnd_t m) { mpfr_cosh(o, in.v.v, m); });
        same<1>("sinh of the opposite", limbox::sinh(-x, rnd), rnd, [&](mpfr_ptr o, mpfr_rnd_t m) {
            In<1> n(-x);
            mpfr_sinh(o, n.v.v, m);
        });
    }
}

static void atan2_small_angle() {
    constexpr int N = 5;
    // y = (1 - u) 2^-98, x = 0.5 + u with u = 2^-160.
    Float<N> y = Float<N>::one();
    for (int i = 0; i < N; ++i) y.d[i] = 0xffffffffu;
    y.exp = -98;
    Float<N> x = Float<N>::one();
    x.d[0] = 1;
    x.exp = 0;
    In<N> iy(y), ix(x);
    for (int r = 0; r < 5; ++r) {
        const Round rnd = static_cast<Round>(r);
        same<N>("atan2 across a rounding boundary", limbox::atan2(y, x, rnd), rnd,
                [&](mpfr_ptr o, mpfr_rnd_t m) { mpfr_atan2(o, iy.v.v, ix.v.v, m); });
    }
}

template <int N>
void power_case(const char* what, const Float<N>& x, const Float<N>& y) {
    In<N> ix(x), iy(y);
    for (int r = 0; r < 5; ++r) {
        const Round rnd = static_cast<Round>(r);
        same<N>(what, limbox::pow(x, y, rnd), rnd,
                [&](mpfr_ptr o, mpfr_rnd_t m) { mpfr_pow(o, ix.v.v, iy.v.v, m); });
    }
}

template <int N>
void power_int_case(const char* what, const Float<N>& x, int n) {
    In<N> ix(x);
    for (int r = 0; r < 5; ++r) {
        const Round rnd = static_cast<Round>(r);
        same<N>(what, limbox::pow_int(x, n, rnd), rnd,
                [&](mpfr_ptr o, mpfr_rnd_t m) { mpfr_pow_si(o, ix.v.v, n, m); });
    }
}

static void powers_at_the_edges() {
    Float<1> a = Float<1>::one();
    a.d[0] = 0xb504f334u;  // 0x1.6a09e668p+0
    a.exp = -536870912;
    power_case<1>("square in the underflow range", a, Float<1>(2.0));
    Float<5> small = Float<5>::one();
    small.exp = limbox::exponent_min;
    power_case<5>("x^1 of the smallest number", small, Float<5>::one());
    power_int_case<5>("2^-emax", Float<5>(2.0), -1073741823);
    power_int_case<5>("2^-emax-1", Float<5>(2.0), -1073741824);
    power_int_case<5>("underflow of a half", Float<5>(0.5), 1073741825);
    power_int_case<5>("overflow", Float<5>(3.0), 2000000000);
    power_int_case<5>("underflow", Float<5>(-3.0), -2000000001);
    power_int_case<5>("inf^1", Float<5>::inf(), 1);
    power_int_case<5>("0^-1", Float<5>::zero(), -1);
    power_int_case<5>("(-0)^-3", Float<5>::zero(true), -3);
    power_int_case<5>("(-inf)^-3", Float<5>::inf(true), -3);
    power_int_case<5>("nan^0", Float<5>::nan(), 0);
    power_int_case<5>("small", Float<5>(1.5), 7);
    power_int_case<5>("small negative", Float<5>(-1.5), -7);
}

static void host_rounding_mode() {
    Float<2> x = Float<2>::one();
    x.d[0] = x.d[1] = 0xffffffffu;
    x.exp = 1024;
    std::fesetround(FE_DOWNWARD);
    const double got = limbox::to_double(x);
    std::fesetround(FE_TONEAREST);
    expect(std::isinf(got), "to_double overflow under FE_DOWNWARD");
}

static void complex_edges() {
    using F = Float<5>;
    using C = limbox::Complex<F>;
    F big = F::one();
    big.exp = 536870913;
    const C z{big, F::zero()};
    const C q = z / z;
    expect(q.re == F::one() && q.im.is_zero(), "z / z with a huge z");
    const C l = limbox::log(z);
    expect(l.re.is_finite() && l.im.is_zero(), "log of a huge z");
    const F huge = limbox::mul_2exp(F::one(), 30);
    const C e = limbox::exp(C{huge, F::zero()});
    expect(e.re.is_inf() && e.im.is_zero(), "exp of a huge real");
    const C s = limbox::sin(C{F::zero(), huge});
    expect(s.re.is_zero() && s.im.is_inf(), "sin of a huge imaginary");
    const C c = limbox::cos(C{F::zero(), huge});
    expect(c.re.is_inf() && c.im.is_zero(), "cos of a huge imaginary");
}

// The principal square root squares back to its argument in every quadrant.
static void complex_square_roots() {
    using F = limbox::Float<4>;
    using C = limbox::Complex<F>;
    for (double re : {-3.0, -1e-30, 0.0, 2.0, 1e30}) {
        for (double im : {-5.0, -1e-40, 0.0, 7e-3, 4e20}) {
            const C z{F(re), F(im)};
            const C r = limbox::sqrt(z);
            const C d = r * r - z;
            const F size = limbox::abs(z);
            const F bound = limbox::mul_2exp(size, -120);
            expect(limbox::abs(d.re) <= bound && limbox::abs(d.im) <= bound, "complex sqrt squares back");
            expect(!r.re.neg, "complex sqrt is in the right half plane");
            if (im != 0) expect(r.im.neg == z.im.neg, "complex sqrt keeps the side");
        }
    }
}

static void review_two() {
    {
        constexpr int N = 68;
        const Float<N> x = limbox::const_pi<N>();
        In<N> in(x);
        same<N>("sin(pi) with 68 limbs", limbox::sin(x), Round::Nearest,
                [&](mpfr_ptr r, mpfr_rnd_t m) { mpfr_sin(r, in.v.v, m); });
    }
    using F = Float<1>;
    using C = limbox::Complex<F>;
    const F zero = F::zero(), one = F::one(), inf = F::inf(false), nan = F::nan();
    F m = one;
    m.exp = limbox::exponent_min;
    expect(limbox::conj(C{neg(one), zero}).im.neg, "conj of +0i");
    F big = one;
    big.exp = 1073741823;
    C r = limbox::sqrt(C{big, zero});
    expect(r.re.is_regular() && r.re.exp == 536870912 && r.im.is_zero(), "sqrt of a huge real");
    r = limbox::sqrt(C{zero, m});
    expect(r.re.is_regular() && identical(r.re, r.im), "sqrt of a tiny imaginary");
    r = limbox::sqrt(C{one, inf});
    expect(r.re.is_inf() && r.im.is_inf(), "sqrt(1 + inf i)");
    r = limbox::sqrt(C{neg(one), neg(zero)});
    expect(r.re.is_zero() && !r.re.neg && r.im == neg(one), "sqrt(-1 - 0i)");
    r = C{one, m} / C{one, zero};
    expect(r.re == one && r.im == m, "tiny part divided by one");
    r = C{one, one} / C{inf, zero};
    expect(r.re.is_zero() && r.im.is_zero(), "division by infinity");
    r = limbox::sin(C{inf, zero});
    expect(r.re.is_nan() && r.im.is_zero(), "sin(inf + 0i)");
    r = limbox::sin(C{nan, zero});
    expect(r.im.is_zero(), "sin(nan + 0i)");

    const F near1(1.0009765625);
    In<1> in(near1);
    same<1>("complex log next to 1", limbox::log(C{near1, zero}).re, Round::Nearest,
            [&](mpfr_ptr out, mpfr_rnd_t mode) { mpfr_log(out, in.v.v, mode); });
    const F x(744261117.5), y(0.75), x2(744261118.0);
    r = limbox::exp(C{x, y});
    expect(r.re.is_finite() && r.im.is_finite(), "exp with an overflowing modulus");
    r = limbox::sin(C{y, x2});
    expect(r.re.is_finite() && r.im.is_finite(), "sin with an overflowing cosh");
    r = limbox::cos(C{y, neg(x2)});
    expect(r.re.is_finite() && r.im.is_finite() && !r.im.neg, "cos with an overflowing cosh");

    const std::string zeros(1000000, '0');
    expect(limbox::from_string<1>("1." + zeros) == one, "a million decimals");
    expect(limbox::from_string<1>("1" + zeros + "e-1000000") == one, "a million integer digits");
    expect(limbox::from_string<1>("0." + zeros + "1e1000001") == one, "a million leading zeros");
    expect(limbox::to_string(F(51752.0), 29) == "5.1752000000000000000000000000e4", "exact digits");

    Float<6> a = Float<6>::one(), b = Float<6>::one();
    const uint32_t ad[6] = {0x5e3c396d, 0xb4b8e169, 0x50, 0, 0, 0x80000000};
    const uint32_t bd[6] = {0xbc7c6317, 0x1d1, 0, 0, 0, 0x80000002};
    for (int i = 0; i < 6; ++i) a.d[i] = ad[i], b.d[i] = bd[i];
    a.exp = limbox::exponent_min;
    b.exp = 1;
    In<6> ain(a), bin(b);
    same<6>("pow just above the underflow tie", limbox::pow(a, b), Round::Nearest,
            [&](mpfr_ptr out, mpfr_rnd_t mode) { mpfr_pow(out, ain.v.v, bin.v.v, mode); });
}

// The GPU divides through the reciprocal: same quotient as the long division,
// and the shortcut of div rounds like it.
template <int N>
void quotients(int cases) {
    Generator gen(99 + N);
    long bad = 0;
    for (int i = 0; i < cases; ++i) {
        Float<N> a = gen.template finite<N>(0, 0);
        Float<N> b = gen.template finite<N>(0, 0);
        // Quotients next to 1, 2 and 1/2.
        if (i % 7 == 0) b = a;
        if (i % 7 == 1) b = gen.template next_to_one<N>(i % 2);
        if (i % 11 == 0) b.d[0] ^= 1u;
        b.d[N - 1] |= 0x80000000u;
        uint32_t u[2 * N + 2] = {}, want[N + 2], got[N + 2];
        for (int k = 0; k < N; ++k) u[N + 1 + k] = a.d[k];
        limbox::detail::divrem_normalized<2 * N + 1, N>(want, u, b.d);
        const bool remainder = !limbox::detail::is_zero_n<N>(u);
        const bool sticky = limbox::detail::quotient_by_reciprocal<N>(got, a.d, b.d);
        if (sticky != remainder || limbox::detail::cmp_n<N + 2>(got, want) != 0) ++bad;

        uint32_t fast[N + 2];
        const bool inexact = limbox::detail::quotient_by_reciprocal<N, true>(fast, a.d, b.d);
        auto rounded = [](const uint32_t* q, bool rest, bool negative, Round mode) {
            uint32_t t[N + 2];
            limbox::detail::copy_n<N + 2>(t, q);
            const int lz = limbox::detail::clz_n<N + 2>(t);
            limbox::detail::shl_n<N + 2>(t, lz);
            return limbox::detail::round_pack<N, N + 2>(negative, 32 - lz, t, rest, mode);
        };
        for (Round mode : {Round::Nearest, Round::TowardZero, Round::Up, Round::Down, Round::Away}) {
            const bool negative = (i & 1) != 0;
            if (!identical(rounded(fast, inexact, negative, mode), rounded(want, remainder, negative, mode))) ++bad;
        }
    }
    if (bad) {
        std::printf("FAILED: %ld quotients differ with %d limbs\n", bad, N);
        ++failures;
    }
}

// In the directed modes a function must land on the right side of the exact
// value, at most one ulp away, and on it when it is representable. These
// arguments give values a hair away from representable numbers.
template <int N, class F>
void directed(const char* what, int e, F&& limbox_value,
              int (*compute)(mpfr_ptr, mpfr_srcptr, mpfr_srcptr, mpfr_rnd_t), const Float<N>& x, const Float<N>& y,
              long& bad) {
    In<N> ix(x), iy(y);
    for (int r = 1; r < 5; ++r) {
        const Round rnd = static_cast<Round>(r);
        const Float<N> got = limbox_value(rnd);
        Mpfr want(32 * N);
        const bool exact = compute(want.v, ix.v.v, iy.v.v, to_mpfr_rnd(rnd)) == 0;
        const Float<N> w = from_mpfr<N>(want.v);
        if (identical(got, w)) continue;
        bool ok = !exact && !got.is_nan() && !w.is_nan();
        if (ok) {
            // One step from want, away from the exact value.
            const bool up = rnd == Round::Up || (rnd == Round::Away && mpfr_sgn(want.v) > 0) ||
                            (rnd == Round::TowardZero && mpfr_sgn(want.v) < 0);
            Mpfr next(32 * N);
            mpfr_set(next.v, want.v, MPFR_RNDN);
            if (up) mpfr_nextabove(next.v);
            else mpfr_nextbelow(next.v);
            ok = identical(got, from_mpfr<N>(next.v));
        }
        if (ok) continue;
        if (++bad <= 40) std::printf("FAILED: %s N=%d e=%d rnd=%d\n", what, N, e, r);
        ++failures;
    }
}

#define UNARY(name, x)                                                                                        \
    directed<N>(                                                                                              \
        #name, e, [&](Round r) { return limbox::name(x, r); },                                                \
        [](mpfr_ptr o, mpfr_srcptr a, mpfr_srcptr, mpfr_rnd_t m) { return mpfr_##name(o, a, m); }, x, x, bad)

template <int N>
void directed_cases(const Float<N>& x, int e, long& bad) {
    UNARY(exp, x);
    UNARY(expm1, x);
    UNARY(exp2, x);
    UNARY(exp10, x);
    UNARY(log, x);
    UNARY(log1p, x);
    UNARY(log2, x);
    UNARY(log10, x);
    UNARY(sin, x);
    UNARY(cos, x);
    UNARY(tan, x);
    UNARY(sinh, x);
    UNARY(cosh, x);
    UNARY(tanh, x);
    UNARY(asin, x);
    UNARY(acos, x);
    UNARY(atan, x);
    UNARY(asinh, x);
    UNARY(acosh, x);
    UNARY(atanh, x);
    const Float<N> one = Float<N>::one();
    for (const Float<N>& y : {one, Float<N>(2), Float<N>(3), Float<N>(-2), Float<N>(0.5), Float<N>(1.5), x}) {
        directed<N>(
            "pow", e, [&](Round r) { return limbox::pow(x, y, r); }, mpfr_pow, x, y, bad);
        directed<N>(
            "hypot", e, [&](Round r) { return limbox::hypot(x, y, r); }, mpfr_hypot, x, y, bad);
    }
    for (int n : {2, 3, -1, -3, 1000001}) {
        directed<N>(
            "pow_int", e, [&](Round r) { return limbox::pow_int(x, n, r); },
            [](mpfr_ptr o, mpfr_srcptr a, mpfr_srcptr b, mpfr_rnd_t m) {
                return mpfr_pow_si(o, a, mpfr_get_si(b, MPFR_RNDN), m);
            },
            x, Float<N>(n), bad);
    }
}

#undef UNARY

template <int N>
void directed_functions() {
    using F = Float<N>;
    long bad = 0;
    for (int e : {3, 8 * N, 16 * N - 1, 16 * N + 2, 24 * N, 32 * N - 4, 32 * N - 1, 32 * N + 3}) {
        const F tiny = limbox::mul_2exp(F::one(), -e);
        for (const F& x : {tiny, -tiny, limbox::add(F::one(), tiny, Round::Up), limbox::sub(F::one(), tiny, Round::Down),
                           limbox::add(F(3), tiny, Round::Up), limbox::add(F(10), tiny, Round::Up)}) {
            directed_cases<N>(x, e, bad);
        }
    }
    // Exact values, and their neighbours.
    for (double v : {1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 10.0, 81.0, 1000.0, 1024.0, 0.25, 0.125, -2.0, -7.0, 14.0, 40.0}) {
        directed_cases<N>(F(v), 0, bad);
        directed_cases<N>(limbox::add(F(v), limbox::mul_2exp(F::one(), 5 - 32 * N), Round::Up), -1, bad);
    }
    for (auto& [a, b] : {std::pair{3.0, 4.0}, std::pair{5.0, -12.0}, std::pair{81.0, 0.25}, std::pair{9.0, 1.5},
                         std::pair{-2.0, 3.0}, std::pair{2.0, -3.0}, std::pair{6.25, 0.5}}) {
        const F x(a), y(b);
        const int e = 0;
        directed<N>(
            "pow pair", e, [&](Round r) { return limbox::pow(x, y, r); }, mpfr_pow, x, y, bad);
        directed<N>(
            "hypot pair", e, [&](Round r) { return limbox::hypot(x, y, r); }, mpfr_hypot, x, y, bad);
    }
    directed_cases<N>(F::zero(), -2, bad);
    directed_cases<N>(F::zero(true), -2, bad);
    // y log(x) under the smallest magnitude.
    const F underflowing = limbox::mul_2exp(F::one(), limbox::exponent_min - 1);
    for (double a : {1.5, 0.75}) {
        for (const F& y : {underflowing, -underflowing}) {
            const F x(a);
            const int e = -3;
            directed<N>(
                "pow underflow", e, [&](Round r) { return limbox::pow(x, y, r); }, mpfr_pow, x, y, bad);
        }
    }
    if (bad) std::printf("FAILED: %ld directed cases with %d limbs\n", bad, N);
}

// q - q^3 / 3 next to a boundary: the q^5 / 5 term decides.
static void atan2_small_angle_directed() {
    using F = Float<2>;
    F x(0.5), y(0.75);
    x.d[0] = y.d[0] = 6;
    y.exp = -61;
    long bad = 0;
    const int e = 61;
    directed<2>(
        "atan2 fifth order", e, [&](Round r) { return limbox::atan2(y, x, r); }, mpfr_atan2, y, x, bad);
}

int main() {
    mpfr_set_emin(limbox::exponent_min);
    mpfr_set_emax(limbox::exponent_max);
    exponent_shifts();
    decimal();
    trig_near_zeros();
    hyperbolic_at_overflow();
    atan2_small_angle();
    powers_at_the_edges();
    host_rounding_mode();
    complex_edges();
    complex_square_roots();
    review_two();
    atan2_small_angle_directed();
    directed_functions<1>();
    directed_functions<2>();
    directed_functions<4>();
    directed_functions<9>();
    quotients<1>(200000);
    quotients<2>(200000);
    quotients<3>(200000);
    quotients<4>(100000);
    quotients<5>(100000);
    quotients<8>(50000);
    quotients<16>(20000);
    quotients<32>(5000);
    std::printf(failures ? "FAILED (%d checks)\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
