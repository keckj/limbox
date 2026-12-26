// MPFR side of the differential tests: operand generation and checking.
#pragma once

#include <gmp.h>
#include <mpfr.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "ops.hpp"

using limbox::Float;
using limbox::Kind;
using limbox::Round;

inline mpfr_rnd_t to_mpfr_rnd(Round r) {
    switch (r) {
        case Round::Nearest: return MPFR_RNDN;
        case Round::TowardZero: return MPFR_RNDZ;
        case Round::Up: return MPFR_RNDU;
        case Round::Down: return MPFR_RNDD;
        default: return MPFR_RNDA;
    }
}

struct Mpfr {
    mpfr_t v;
    explicit Mpfr(long prec) { mpfr_init2(v, prec); }
    ~Mpfr() { mpfr_clear(v); }
    Mpfr(const Mpfr&) = delete;
};

template <int N>
void to_mpfr(mpfr_t out, const Float<N>& x) {
    switch (x.kind) {
        case Kind::NaN: mpfr_set_nan(out); return;
        case Kind::Inf: mpfr_set_inf(out, x.neg ? -1 : 1); return;
        case Kind::Zero: mpfr_set_zero(out, x.neg ? -1 : 1); return;
        default: break;
    }
    mpz_t z;
    mpz_init(z);
    mpz_import(z, N, -1, sizeof(uint32_t), 0, 0, x.d);
    mpfr_set_z_2exp(out, z, static_cast<mpfr_exp_t>(x.exp) - 32 * N, MPFR_RNDN);
    mpfr_setsign(out, out, x.neg, MPFR_RNDN);
    mpz_clear(z);
}

// x must have a precision of at most 32 * N bits.
template <int N>
Float<N> from_mpfr(mpfr_srcptr x) {
    if (mpfr_nan_p(x)) return Float<N>::nan();
    const bool negative = mpfr_signbit(x) != 0;
    if (mpfr_inf_p(x)) return Float<N>::inf(negative);
    if (mpfr_zero_p(x)) return Float<N>::zero(negative);
    Float<N> r = Float<N>::special(Kind::Finite, negative);
    mpz_t z;
    mpz_init(z);
    const mpfr_exp_t e = mpfr_get_z_2exp(z, x);
    mpz_abs(z, z);
    const long bits = static_cast<long>(mpz_sizeinbase(z, 2));
    mpz_mul_2exp(z, z, 32 * N - bits);
    mpz_export(r.d, nullptr, -1, sizeof(uint32_t), 0, 0, z);
    r.exp = static_cast<int32_t>(e + bits);
    mpz_clear(z);
    return r;
}

template <int N>
bool identical(const Float<N>& a, const Float<N>& b) {
    if (a.kind != b.kind) return false;
    if (a.kind == Kind::NaN) return true;
    if (a.neg != b.neg) return false;
    if (a.kind != Kind::Finite) return true;
    if (a.exp != b.exp) return false;
    for (int i = 0; i < N; ++i)
        if (a.d[i] != b.d[i]) return false;
    return true;
}

template <int N>
void dump(const char* label, const Float<N>& x) {
    std::printf("  %-8s kind=%d neg=%d exp=%d limbs:", label, static_cast<int>(x.kind), x.neg, x.exp);
    for (int i = N - 1; i >= 0; --i) std::printf(" %08x", x.d[i]);
    std::printf("\n");
}

// MPFR 4.1.0 rounds some square roots wrongly when the precision is a multiple
// of 64 bits, so take a wider one, round it to odd, then round once.
inline void sqrt_by_odd_rounding(mpfr_ptr r, mpfr_srcptr x, mpfr_rnd_t m) {
    Mpfr wide(mpfr_get_prec(r) + 67);
    const int inexact = mpfr_sqrt(wide.v, x, MPFR_RNDZ);
    if (inexact && mpfr_regular_p(wide.v) && mpfr_min_prec(wide.v) < mpfr_get_prec(wide.v)) mpfr_nextabove(wide.v);
    mpfr_set(r, wide.v, m);
}

inline void transcendental(int op, mpfr_ptr r, mpfr_srcptr x, mpfr_srcptr y, mpfr_rnd_t m) {
    switch (op) {
        case EXP: mpfr_exp(r, x, m); break;
        case EXPM1: mpfr_expm1(r, x, m); break;
        case LOG: mpfr_log(r, x, m); break;
        case SIN: mpfr_sin(r, x, m); break;
        case COS: mpfr_cos(r, x, m); break;
        case TAN: mpfr_tan(r, x, m); break;
        case SINH: mpfr_sinh(r, x, m); break;
        case COSH: mpfr_cosh(r, x, m); break;
        case ATAN2: mpfr_atan2(r, x, y, m); break;
        case HYPOT: mpfr_hypot(r, x, y, m); break;
        case POW: mpfr_pow(r, x, y, m); break;
        case EXP2: mpfr_exp2(r, x, m); break;
        case EXP10: mpfr_exp10(r, x, m); break;
        case LOG2: mpfr_log2(r, x, m); break;
        case LOG10: mpfr_log10(r, x, m); break;
        case LOG1P: mpfr_log1p(r, x, m); break;
        case TANH: mpfr_tanh(r, x, m); break;
        case ASIN: mpfr_asin(r, x, m); break;
        case ACOS: mpfr_acos(r, x, m); break;
        case ASINH: mpfr_asinh(r, x, m); break;
        case ACOSH: mpfr_acosh(r, x, m); break;
        case ATANH: mpfr_atanh(r, x, m); break;
        default: std::abort();
    }
}

template <int N>
Float<N> reference(int op, const Float<N>& a, const Float<N>& b, Round rnd) {
    Mpfr x(32 * N), y(32 * N), r(32 * N);
    to_mpfr(x.v, a);
    to_mpfr(y.v, b);
    const mpfr_rnd_t m = to_mpfr_rnd(rnd);
    switch (op) {
        case ADD: mpfr_add(r.v, x.v, y.v, m); break;
        case SUB: mpfr_sub(r.v, x.v, y.v, m); break;
        case MUL: mpfr_mul(r.v, x.v, y.v, m); break;
        case SQR: mpfr_sqr(r.v, x.v, m); break;
        case DIV: mpfr_div(r.v, x.v, y.v, m); break;
        case SQRT: sqrt_by_odd_rounding(r.v, x.v, m); break;
        case MUL_U32: mpfr_mul_ui(r.v, x.v, b.d[0], m); break;
        case DIV_U32: mpfr_div_ui(r.v, x.v, b.d[0], m); break;
        case TRUNC: mpfr_trunc(r.v, x.v); break;
        case CONVERT_NARROW: {
            Mpfr narrow(32 * narrow_limbs<N>);
            mpfr_set(narrow.v, x.v, m);
            mpfr_set(r.v, narrow.v, m);
            break;
        }
        case FROM_DOUBLE: mpfr_set_d(r.v, mpfr_get_d(x.v, MPFR_RNDN), m); break;
        case FMA: mpfr_fma(r.v, x.v, y.v, x.v, m); break;
        case FMA_SQUARE: mpfr_fma(r.v, x.v, x.v, y.v, m); break;
        case FMA_CANCEL: {
            Mpfr product(32 * N);
            mpfr_mul(product.v, x.v, y.v, MPFR_RNDZ);
            // Same clamping as the library: an overflow toward zero stays finite.
            mpfr_fms(r.v, x.v, y.v, product.v, m);
            break;
        }
        case CBRT: mpfr_cbrt(r.v, x.v, m); break;
        case FLOOR: mpfr_floor(r.v, x.v); break;
        case CEIL: mpfr_ceil(r.v, x.v); break;
        case ROUND: mpfr_round(r.v, x.v); break;
        case ROUNDEVEN: mpfr_roundeven(r.v, x.v); break;
        case FRAC: mpfr_frac(r.v, x.v, m); break;
        case FMIN: mpfr_min(r.v, x.v, y.v, m); break;
        case FMAX: mpfr_max(r.v, x.v, y.v, m); break;
        default: transcendental(op, r.v, x.v, y.v, m); break;
    }
    return from_mpfr<N>(r.v);
}

// Error of `got` in ulps of the exact value, measured with 128 extra bits.
template <int N>
double ulp_error(int op, const Float<N>& a, const Float<N>& b, const Float<N>& got) {
    Mpfr x(32 * N), y(32 * N), exact(32 * N + 128), g(32 * N);
    to_mpfr(x.v, a);
    to_mpfr(y.v, b);
    to_mpfr(g.v, got);
    transcendental(op, exact.v, x.v, y.v, MPFR_RNDN);
    if (!mpfr_regular_p(exact.v) || !mpfr_regular_p(g.v)) return 1e30;
    Mpfr diff(64);
    mpfr_sub(diff.v, g.v, exact.v, MPFR_RNDN);
    mpfr_mul_2si(diff.v, diff.v, 32 * N - mpfr_get_exp(exact.v), MPFR_RNDN);
    return std::fabs(mpfr_get_d(diff.v, MPFR_RNDN));
}

// ---------------------------------------------------------------- operands

struct Generator {
    std::mt19937_64 rng;
    explicit Generator(uint64_t seed) : rng(seed) {}
    int range(int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint64_t>(hi - lo + 1)); }

    template <int N>
    void mantissa(Float<N>& x) {
        switch (range(0, 4)) {
            case 0:  // long runs of ones and zeros
            case 1: {
                int bit = 32 * N - 1;
                uint32_t value = 1;
                for (int i = 0; i < N; ++i) x.d[i] = 0;
                while (bit >= 0) {
                    const int len = range(1, 40);
                    for (int k = 0; k < len && bit >= 0; ++k, --bit)
                        if (value) x.d[bit / 32] |= 1u << (bit % 32);
                    value ^= 1u;
                }
                break;
            }
            case 2:  // very few bits, gives exact results and ties
                for (int i = 0; i < N; ++i) x.d[i] = 0;
                for (int k = range(0, 3); k > 0; --k) x.d[range(0, N - 1)] |= 1u << range(0, 31);
                break;
            default:
                for (int i = 0; i < N; ++i) x.d[i] = static_cast<uint32_t>(rng());
        }
        x.d[N - 1] |= 0x80000000u;
    }

    template <int N>
    Float<N> finite(int lo, int hi) {
        Float<N> x = Float<N>::special(Kind::Finite, rng() & 1);
        mantissa(x);
        x.exp = range(lo, hi);
        return x;
    }

    // Anything, including specials and the ends of the exponent range.
    template <int N>
    Float<N> any() {
        const int pick = range(0, 99);
        if (pick == 0) return Float<N>::nan();
        if (pick <= 2) return Float<N>::inf(rng() & 1);
        if (pick <= 5) return Float<N>::zero(rng() & 1);
        if (pick <= 9) return finite<N>(limbox::exponent_max - 3, limbox::exponent_max);
        if (pick <= 13) return finite<N>(limbox::exponent_min, limbox::exponent_min + 3);
        if (pick <= 60) return finite<N>(-3, 3);
        if (pick <= 85) return finite<N>(-40 * N, 40 * N);
        return finite<N>(-2000, 2000);
    }

    // 1 minus or plus a few ulps.
    template <int N>
    Float<N> next_to_one(bool below) {
        Float<N> x = Float<N>::one();
        const uint32_t k = static_cast<uint32_t>(range(0, 4));
        if (below) {
            if (k == 0) return x;
            for (int i = 0; i < N; ++i) x.d[i] = 0xffffffffu;
            x.d[0] -= k - 1;
            x.exp = 0;
        } else {
            x.d[0] += k;
        }
        return x;
    }

    // Operands of a test case. Related pairs exercise cancellation.
    template <int N>
    void pair(int op, Float<N>& a, Float<N>& b) {
        if (op < FIRST_FUNCTION) {
            a = any<N>();
            b = any<N>();
            const int pick = range(0, 9);
            if (pick <= 2 && a.is_regular()) {
                b = a;
                b.neg = rng() & 1;
                for (int k = range(0, 2); k > 0; --k) b.d[range(0, N - 1)] ^= 1u << range(0, 31);
                b.d[N - 1] |= 0x80000000u;
                if (pick == 0) b.exp += range(-1, 1);
                if (b.exp > limbox::exponent_max) b.exp = limbox::exponent_max;
                if (b.exp < limbox::exponent_min) b.exp = limbox::exponent_min;
            } else if (pick == 3 && a.is_regular() && b.is_regular()) {
                const int64_t e = static_cast<int64_t>(a.exp) - 32 * range(0, N + 1) + range(-2, 2);
                if (e > limbox::exponent_min && e < limbox::exponent_max) b.exp = static_cast<int32_t>(e);
            }
            if (op == SQRT && a.is_regular() && range(0, 9)) a.neg = 0;
            // Exact cubes.
            if (op == CBRT && range(0, 7) == 0) {
                Float<N> r = finite<N>(-30, 30);
                // Keep the top third of the bits.
                for (int i = 0; i < 32 * N - 32 * N / 3; ++i) r.d[i / 32] &= ~(1u << (i % 32));
                a = limbox::mul(limbox::sqr(r), r);
            }
            // Integers and halfway cases.
            if (op >= FLOOR && op <= FRAC && range(0, 1)) {
                a = finite<N>(-1, 32 * N + 2);
                if (range(0, 1) && a.exp > 0 && a.exp < 32 * N) {
                    const int bit = 32 * N - a.exp - 1;  // weight one half
                    for (int i = 0; i < bit; ++i) a.d[i / 32] &= ~(1u << (i % 32));
                    a.d[bit / 32] |= 1u << (bit % 32);
                }
            }
            if (op == MUL_U32 || op == DIV_U32) b.d[0] = range(0, 1) ? static_cast<uint32_t>(rng()) : range(0, 12);
            return;
        }
        a = finite<N>(-8, 6);
        b = finite<N>(-8, 6);
        // Special values and extreme exponents (sin, cos and tan stop at 2^63).
        if (op != SIN && op != COS && op != TAN && range(0, 11) == 0) {
            a = any<N>();
            if (range(0, 1)) b = any<N>();
            return;
        }
        switch (op) {
            case EXP:
            case EXPM1:
            case SINH:
            case COSH:
            case TANH:
            case EXP2:
            case EXP10:
                if (range(0, 9) == 0) a = finite<N>(-32 * N - 8, -8);
                if (range(0, 19) == 0) a = finite<N>(20, 40);
                // Exact powers: small integers.
                if ((op == EXP2 || op == EXP10) && range(0, 7) == 0) a = Float<N>(static_cast<long long>(range(-60, 60)));
                break;
            case ASINH:
                if (range(0, 9) == 0) a = finite<N>(-32 * N - 8, -8);
                if (range(0, 9) == 0) a = finite<N>(6, 40 * N);
                break;
            case ACOSH:
                a.neg = 0;
                a.exp = range(0, 9) == 0 ? range(6, 40 * N) : range(1, 3);
                if (range(0, 5) == 0) a = next_to_one<N>(false);
                break;
            case ASIN:
            case ACOS:
            case ATANH:
                a.exp = range(-4, 0);
                if (range(0, 9) == 0) a = finite<N>(-32 * N - 8, -8);
                if (range(0, 7) == 0) a = next_to_one<N>(true);
                break;
            case LOG1P:
                if (a.neg) a.exp = range(-6, 0);
                if (range(0, 9) == 0) a = finite<N>(-32 * N - 8, -8);
                if (range(0, 9) == 0) a = finite<N>(1, 3000);
                if (range(0, 9) == 0) {
                    a = next_to_one<N>(true);
                    a.neg = 1;
                }
                break;
            case LOG:
            case LOG2:
            case LOG10:
                a.neg = 0;
                a.exp = range(0, 3) == 0 ? range(-4000, 4000) : range(-1, 2);
                if (range(0, 9) == 0) a = next_to_one<N>(range(0, 1));
                // Exact results.
                if (op == LOG2 && range(0, 9) == 0) a = limbox::mul_2exp(Float<N>::one(), range(-300, 300));
                if (op == LOG10 && range(0, 9) == 0) a = limbox::pow_int(Float<N>(10.0), range(0, N == 1 ? 13 : 27));
                break;
            case SIN:
            case COS:
            case TAN:
                if (range(0, 9) == 0) a = finite<N>(6, 40);
                if (range(0, 9) == 0) a = finite<N>(-32 * N - 8, -8);
                break;
            case POW:
                a.neg = 0;
                a.exp = range(-2, 3);
                b = finite<N>(-4, 4);
                break;
            default: break;
        }
    }
};

struct Tally {
    long cases = 0;
    long mismatches = 0;
    double worst_ulp = 0;
    bool failed = false;
};

// Compares results with MPFR; arithmetic must be exact, functions are measured.
template <int N>
void check(int op, Round rnd, const std::vector<Float<N>>& a, const std::vector<Float<N>>& b,
           const std::vector<Float<N>>& got, Tally& tally) {
    for (size_t i = 0; i < got.size(); ++i) {
        const Float<N> want = reference<N>(op, a[i], b[i], rnd);
        ++tally.cases;
        const bool ok = identical(got[i], want);
        if (!ok && op >= FIRST_FUNCTION && got[i].is_regular() && want.is_regular()) {
            const double err = ulp_error<N>(op, a[i], b[i], got[i]);
            if (err > tally.worst_ulp) tally.worst_ulp = err;
            // Nearest may only miss hard cases.
            if (rnd == Round::Nearest && err > 0.501) tally.failed = true;
        }
        if (ok) continue;
        if (op < FIRST_FUNCTION || !got[i].is_regular() || !want.is_regular()) tally.failed = true;
        // In the directed modes: the value of MPFR, or the next one away from
        // the exact value.
        else if (rnd != Round::Nearest) {
            const bool up = rnd == Round::Up || (rnd == Round::Away && !want.neg) ||
                            (rnd == Round::TowardZero && want.neg);
            Mpfr next(32 * N);
            to_mpfr(next.v, want);
            if (up) mpfr_nextabove(next.v);
            else mpfr_nextbelow(next.v);
            if (!identical(got[i], from_mpfr<N>(next.v))) tally.failed = true;
        }
        // (functions that are merely off by less than the bound are reported, not failed)
        if (++tally.mismatches <= 3) {
            std::printf("MISMATCH %s N=%d rnd=%d case %zu\n", op_name(op), N, static_cast<int>(rnd), i);
            dump("a", a[i]);
            dump("b", b[i]);
            dump("got", got[i]);
            dump("want", want);
        }
    }
}
