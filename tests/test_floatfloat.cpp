// FloatFloat against MPFR: the proven error bounds, the special values and,
// when built with CUDA, host and GPU agreeing bit for bit.
#include <mpfr.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <limbox/limbox.hpp>

using limbox::FloatFloat;

enum { F_ADD, F_SUB, F_MUL, F_DIV, F_SQRT, F_COUNT };
static const char* name[F_COUNT] = {"add", "sub", "mul", "div", "sqrt"};
static const double bound[F_COUNT] = {3.01, 3.01, 5.01, 16.0, 3.13};  // in u^2 = 2^-48

LIMBOX_HD FloatFloat apply(int op, const FloatFloat& x, const FloatFloat& y) {
    switch (op) {
        case F_ADD: return x + y;
        case F_SUB: return x - y;
        case F_MUL: return x * y;
        case F_DIV: return x / y;
        default: return limbox::sqrt(limbox::abs(x));
    }
}

#if defined(__CUDACC__)
__global__ void kernel(int op, int n, const FloatFloat* x, const FloatFloat* y, FloatFloat* r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = apply(op, x[i], y[i]);
}
#endif

// Normalized pairs, with cancellations and exact operands among them.
static FloatFloat random_operand(std::mt19937_64& rng, const FloatFloat* near) {
    auto unit = [&]() { return static_cast<float>((rng() >> 40) | (1u << 23)) * 0x1p-23f; };
    const int kind = static_cast<int>(rng() % 8);
    float hi = unit() * ((rng() & 1) ? 1.0f : -1.0f);
    hi = std::ldexp(hi, static_cast<int>(rng() % 41) - 20);
    float lo = std::ldexp(unit() - 1.5f, std::ilogb(hi) - 23);
    if (kind == 0) lo = 0.0f;
    if (kind == 1 && near) {
        hi = -near->hi;
        if (rng() & 1) hi = std::nextafter(hi, 0.0f);
        lo = std::ldexp(unit() - 1.5f, std::ilogb(hi) - 23);
    }
    return limbox::detail::two_sum(hi, lo);
}

static int check_accuracy(int op, const std::vector<FloatFloat>& x, const std::vector<FloatFloat>& y) {
    mpfr_t a, b, exact, got;
    mpfr_inits2(600, a, b, exact, got, static_cast<mpfr_ptr>(nullptr));
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const FloatFloat r = apply(op, x[i], y[i]);
        mpfr_set_flt(a, x[i].hi, MPFR_RNDN);
        mpfr_add_d(a, a, x[i].lo, MPFR_RNDN);
        mpfr_set_flt(b, y[i].hi, MPFR_RNDN);
        mpfr_add_d(b, b, y[i].lo, MPFR_RNDN);
        if (op == F_ADD) mpfr_add(exact, a, b, MPFR_RNDN);
        else if (op == F_SUB) mpfr_sub(exact, a, b, MPFR_RNDN);
        else if (op == F_MUL) mpfr_mul(exact, a, b, MPFR_RNDN);
        else if (op == F_DIV) mpfr_div(exact, a, b, MPFR_RNDN);
        else {
            mpfr_abs(a, a, MPFR_RNDN);
            mpfr_sqrt(exact, a, MPFR_RNDN);
        }
        mpfr_set_flt(got, r.hi, MPFR_RNDN);
        mpfr_add_d(got, got, r.lo, MPFR_RNDN);
        mpfr_sub(got, got, exact, MPFR_RNDN);
        double error = 0;
        if (!mpfr_zero_p(exact)) {
            mpfr_div(got, got, exact, MPFR_RNDN);
            error = std::fabs(mpfr_get_d(got, MPFR_RNDN)) * 0x1p48;
        } else if (!mpfr_zero_p(got)) {
            error = 1e30;
        }
        if (static_cast<float>(r.hi + r.lo) != r.hi) error = 1e30;  // not normalized
        if (!(error <= worst)) worst = error;
    }
    mpfr_clears(a, b, exact, got, static_cast<mpfr_ptr>(nullptr));
    const bool ok = worst <= bound[op];
    std::printf("%-4s worst %.3f u^2 (bound %.2f) %s\n", name[op], worst, bound[op], ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

static bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, 4) == 0; }

int main() {
    std::mt19937_64 rng(1);
    constexpr int n = 1 << 20;
    std::vector<FloatFloat> x(n), y(n);
    for (int i = 0; i < n; ++i) {
        x[i] = random_operand(rng, nullptr);
        y[i] = random_operand(rng, &x[i]);
    }
    int failures = 0;
    for (int op = 0; op < F_COUNT; ++op) failures += check_accuracy(op, x, y);

    // Special values: the high word follows float arithmetic.
    const float inf = INFINITY;
    const float special[] = {0.0f, -0.0f, 1.0f, -2.0f, inf, -inf, NAN};
    std::vector<FloatFloat> sx, sy;
    for (float a : special)
        for (float b : special) {
            sx.push_back(FloatFloat(a));
            sy.push_back(FloatFloat(b));
        }
    for (size_t i = 0; i < sx.size(); ++i) {
        const float a = sx[i].hi, b = sy[i].hi;
        const float want[F_COUNT] = {a + b, a - b, a * b, a / b, std::sqrt(std::fabs(a))};
        for (int op = 0; op < F_COUNT; ++op) {
            const float got = apply(op, sx[i], sy[i]).hi;
            if (!(got == want[op] || (std::isnan(got) && std::isnan(want[op])))) {
                std::printf("special %s(%g, %g) = %g, expected %g FAILED\n", name[op], a, b, got, want[op]);
                ++failures;
            }
        }
    }

#if defined(__CUDACC__)
    x.insert(x.end(), sx.begin(), sx.end());
    y.insert(y.end(), sy.begin(), sy.end());
    const int count = static_cast<int>(x.size());
    const size_t bytes = count * sizeof(FloatFloat);
    FloatFloat *dx, *dy, *dr;
    cudaMalloc(&dx, bytes);
    cudaMalloc(&dy, bytes);
    cudaMalloc(&dr, bytes);
    cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y.data(), bytes, cudaMemcpyHostToDevice);
    std::vector<FloatFloat> r(count);
    for (int op = 0; op < F_COUNT; ++op) {
        kernel<<<(count + 255) / 256, 256>>>(op, count, dx, dy, dr);
        if (cudaMemcpy(r.data(), dr, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
        int differ = 0;
        for (int i = 0; i < count; ++i) {
            const FloatFloat h = apply(op, x[i], y[i]);
            if (!same(h.hi, r[i].hi) || !same(h.lo, r[i].lo)) ++differ;
        }
        std::printf("%-4s host and GPU: %d differ %s\n", name[op], differ, differ ? "FAILED" : "ok");
        failures += differ != 0;
    }
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dr);
#endif
    std::printf(failures ? "FAILED\n" : "ALL PASSED\n");
    return failures ? 1 : 0;
}
