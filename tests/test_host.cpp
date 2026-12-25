// Differential tests of the host build against MPFR.
//   test_host [cases per arithmetic op] [cases per function]
#include <cstring>
#include <string>
#include <utility>

#include <limbox/io.hpp>

#include "reference.hpp"

static int failures = 0;

template <int N, int OP>
void run_op(int cases) {
    const bool function = OP >= FIRST_FUNCTION;
    Tally tally;
    for (int r = 0; r < 5; ++r) {
        const Round rnd = static_cast<Round>(r);
        Generator gen(1000 * N + 10 * OP + r);
        std::vector<Float<N>> a(cases), b(cases), out(cases);
        for (int i = 0; i < cases; ++i) {
            gen.pair(OP, a[i], b[i]);
            out[i] = apply_op<N, OP>(a[i], b[i], rnd);
        }
        check<N>(OP, rnd, a, b, out, tally);
    }
    if (function) {
        std::printf("  N=%-3d %-12s %8ld cases, %ld differ from MPFR, worst %.4f ulp%s\n", N, op_name(OP), tally.cases,
                    tally.mismatches, tally.worst_ulp, tally.failed ? "  FAILED" : "");
    } else {
        std::printf("  N=%-3d %-12s %8ld cases, %ld mismatches\n", N, op_name(OP), tally.cases, tally.mismatches);
    }
    if (tally.failed) ++failures;
}

template <int N, int... OPS>
void run_all(int arithmetic, int functions, std::integer_sequence<int, OPS...>) {
    (run_op<N, OPS>(OPS < FIRST_FUNCTION ? arithmetic : functions), ...);
}

template <int N>
void run(int arithmetic, int functions) {
    run_all<N>(arithmetic, functions, std::make_integer_sequence<int, OP_COUNT>{});
}

template <int N>
void test_conversions(int cases) {
    Generator gen(7 + N);
    long bad = 0;
    for (int i = 0; i < cases; ++i) {
        const Float<N> x = i % 3 ? gen.template any<N>() : gen.template finite<N>(-1090, 1030);
        Mpfr m(32 * N);
        to_mpfr(m.v, x);
        const double got = limbox::to_double(x);
        const double want = mpfr_get_d(m.v, MPFR_RNDN);
        if (!(std::memcmp(&got, &want, sizeof got) == 0 || (std::isnan(got) && std::isnan(want)))) {
            if (++bad <= 3) std::printf("to_double %a instead of %a\n", got, want);
        }
        // Decimal round trip.
        if (i % 16 == 0 && x.is_finite() && std::abs(x.exp) < 4000) {
            const Float<N> y = limbox::from_string<N>(limbox::to_string(x));
            if (!identical(x, y)) {
                if (++bad <= 6) {
                    std::printf("string round trip failed: %s\n", limbox::to_string(x).c_str());
                    dump("x", x);
                    dump("y", y);
                }
            }
        }
    }
    std::printf("  N=%-3d conversions  %8d cases, %ld mismatches\n", N, cases, bad);
    if (bad) ++failures;
}

int main(int argc, char** argv) {
    const int arithmetic = argc > 1 ? std::stoi(argv[1]) : 4000;
    const int functions = argc > 2 ? std::stoi(argv[2]) : 300;
    mpfr_set_emin(limbox::exponent_min);
    mpfr_set_emax(limbox::exponent_max);

    run<1>(arithmetic, functions);
    run<2>(arithmetic, functions);
    run<3>(arithmetic, functions);
    run<4>(arithmetic, functions);
    run<8>(arithmetic / 2, functions / 2);
    run<5>(arithmetic / 2, functions / 2);
    run<7>(arithmetic / 4, functions / 4);
    run<16>(arithmetic / 4, functions / 4);
    run<32>(arithmetic / 16, functions / 16);
    test_conversions<1>(arithmetic);
    test_conversions<2>(arithmetic);
    test_conversions<5>(arithmetic);

    std::printf(failures ? "FAILED (%d groups)\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
