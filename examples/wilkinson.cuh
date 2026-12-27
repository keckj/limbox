// Roots of (x - 1)(x - 2)...(x - 30) once its coefficients are slightly off, as
// the eigenvalues of the companion matrix. wilkinson.cpp puts Scalar in front.
// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>

constexpr int D = 30;
using Matrix = Eigen::Matrix<Scalar, D, D>;

struct Params {
    double epsilon;  // relative size of the perturbation
    unsigned seed;
};

__device__ unsigned mix(unsigned x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

extern "C" __global__ void roots(Params p, int first, int end, float* out) {
    const int sample = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= end) return;
    Scalar a[D + 1];  // integers up to 30!, exact in Float<4>, rounded in double
    a[0] = Scalar(1);
    for (int k = 1; k <= D; ++k) {
        a[k] = Scalar(0);
        for (int i = k; i > 0; --i) a[i] = a[i] - Scalar(k) * a[i - 1];
    }
    Matrix companion;
    companion.setZero();
    for (int k = 0; k < D; ++k) {
        const unsigned bits = mix(mix(p.seed + sample) + k);
        const double u = bits * (2.0 / 4294967296.0) - 1.0;
        companion(0, k) = -a[k + 1] * (Scalar(1) + Scalar(p.epsilon * u));
        if (k) companion(k, k - 1) = Scalar(1);
    }
    // Balancing (Parlett-Reinsch), as any root finder does: a diagonal
    // similarity by powers of two, exact, that evens out rows and columns.
    for (int pass = 0; pass < 32; ++pass) {
        bool changed = false;
        for (int i = 0; i < D; ++i) {
            const double diagonal = fabs(to_double(companion(i, i)));
            double column = -diagonal, row = -diagonal;
            for (int j = 0; j < D; ++j) {
                column += fabs(to_double(companion(j, i)));
                row += fabs(to_double(companion(i, j)));
            }
            if (column <= 0 || row <= 0) continue;
            const double f = ldexp(1.0, static_cast<int>(lrint(0.5 * log2(row / column))));
            if (f == 1.0) continue;
            companion.col(i) *= Scalar(f);
            companion.row(i) *= Scalar(1 / f);
            changed = true;
        }
        if (!changed) break;
    }
    // The companion matrix is already Hessenberg: straight to the real Schur
    // form, whose 1x1 and 2x2 diagonal blocks hold the roots. (EigenSolver
    // would form complex<Scalar>, which libcu++ does not take.)
    Eigen::RealSchur<Matrix> schur(D);
    schur.computeFromHessenberg(companion, Matrix::Identity(), false);
    const bool ok = schur.info() == Eigen::Success;
    const Matrix& t = schur.matrixT();
    float* mine = out + static_cast<size_t>(sample) * D * 2;
    for (int k = 0; k < D; ++k) {
        if (!ok) {
            mine[2 * k] = mine[2 * k + 1] = NAN;
        } else if (k + 1 < D && to_double(t(k + 1, k)) != 0) {
            const Scalar half = (t(k, k) - t(k + 1, k + 1)) * Scalar(0.5);
            const Scalar middle = t(k + 1, k + 1) + half;
            const Scalar disc = half * half + t(k, k + 1) * t(k + 1, k);
            const bool pair = to_double(disc) < 0;
            const Scalar root = sqrt(abs(disc));
            mine[2 * k] = static_cast<float>(to_double(pair ? middle : middle + root));
            mine[2 * k + 1] = static_cast<float>(to_double(pair ? root : Scalar(0)));
            mine[2 * k + 2] = static_cast<float>(to_double(pair ? middle : middle - root));
            mine[2 * k + 3] = static_cast<float>(to_double(pair ? -root : Scalar(0)));
            ++k;
        } else {
            mine[2 * k] = static_cast<float>(to_double(t(k, k)));
            mine[2 * k + 1] = 0.f;
        }
    }
}
