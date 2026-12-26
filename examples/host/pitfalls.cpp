// Three classic computations that double precision gets completely wrong,
// repeated at increasing precisions.
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>

#include <limbox/io.hpp>
#include <limbox/limbox.hpp>

namespace {

using limbox::to_double;

// Rump's example: a polynomial whose huge terms cancel almost exactly.
template <class R>
double rump() {
    const R a(77617.0), b(33096.0);
    const R a2 = a * a, b2 = b * b, b4 = b2 * b2, b6 = b4 * b2, b8 = b4 * b4;
    const R value = R(333.75) * b6 + a2 * (R(11.0) * a2 * b2 - b6 - R(121.0) * b4 - R(2.0)) +
                    R(5.5) * b8 + a / (R(2.0) * b);
    return to_double(value);
}

// Muller's recurrence tends to 5, but any rounding error sends it to 100.
template <class R>
double muller(int n) {
    R previous(4.0), current(4.25);
    for (int i = 1; i < n; ++i) {
        const R next = R(108.0) - (R(815.0) - R(1500.0) / previous) / current;
        previous = current;
        current = next;
    }
    return to_double(current);
}

// Gaussian elimination on the Hilbert matrix of order 20, whose solution is
// made of ones. Returns the largest error on the solution.
template <class R>
double hilbert() {
    constexpr int n = 20;
    R m[n][n + 1];
    for (int i = 0; i < n; ++i) {
        m[i][n] = R(0.0);
        for (int j = 0; j < n; ++j) {
            m[i][j] = R(1.0) / R(static_cast<double>(i + j + 1));
            m[i][n] = m[i][n] + m[i][j];
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int i = k + 1; i < n; ++i) {
            const R factor = m[i][k] / m[k][k];
            for (int j = k; j <= n; ++j) m[i][j] = m[i][j] - factor * m[k][j];
        }
    }
    R x[n];
    double worst = 0;
    for (int i = n - 1; i >= 0; --i) {
        R sum = m[i][n];
        for (int j = i + 1; j < n; ++j) sum = sum - m[i][j] * x[j];
        x[i] = sum / m[i][i];
        const double error = std::fabs(to_double(x[i] - R(1.0)));
        if (!(error <= worst)) worst = error;
    }
    return worst;
}

template <class R>
void row(const char* name) {
    std::printf("%-12s %14.6g %12.6f %12.3g\n", name, rump<R>(), muller<R>(80), hilbert<R>());
}

}  // namespace

int main() {
    std::printf("%-12s %14s %12s %12s\n", "precision", "Rump", "Muller u80", "Hilbert 20");
    std::printf("%-12s %14.6g %12.6f %12s\n", "exact", -0.827396059946821, 5.0, "0");
    row<limbox::FloatFloat>("FloatFloat");
    row<double>("double");
    row<limbox::Float<3>>("96 bits");
    row<limbox::Float<4>>("128 bits");
    row<limbox::Float<6>>("192 bits");
    row<limbox::Float<8>>("256 bits");
    row<limbox::Float<16>>("512 bits");
    return 0;
}
