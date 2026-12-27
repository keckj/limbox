// Lyapunov exponents of three coupled logistic maps whose parameter alternates
// between a and b (Markus). lyapunov.cpp puts Scalar and RENORMALIZE in front.
// SPDX-License-Identifier: MIT
#include <Eigen/QR>

using Matrix = Eigen::Matrix<Scalar, 3, 3>;

struct Params {
    double a0, b0, step;
    int width, steps;
};

// Per pixel: the three exponents, from the largest.
extern "C" __global__ void exponents(Params p, int first, int end, float* out) {
    const int pixel = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= end) return;
    const Scalar a(p.a0 + p.step * (pixel % p.width + 0.5)), b(p.b0 - p.step * (pixel / p.width + 0.5));
    const Scalar coupling(0.45), keep = Scalar(1) - coupling, share = coupling * Scalar(0.5);
    const char* sequence = "AABAB";
    Eigen::Matrix<Scalar, 3, 1> x(Scalar(0.4), Scalar(0.5), Scalar(0.6));
    Matrix product = Matrix::Identity();
    double sum[3] = {0, 0, 0};
    for (int n = -100; n < p.steps; ++n) {
        const Scalar r = sequence[(n + 100) % 5] == 'A' ? a : b;
        Eigen::Matrix<Scalar, 3, 1> image, slope;
        for (int i = 0; i < 3; ++i) {
            image(i) = r * x(i) * (Scalar(1) - x(i));
            slope(i) = r * (Scalar(1) - Scalar(2) * x(i));
        }
        Matrix jacobian;
        const Scalar total = image(0) + image(1) + image(2);
        for (int i = 0; i < 3; ++i) {
            x(i) = keep * image(i) + share * (total - image(i));
            for (int j = 0; j < 3; ++j) jacobian(i, j) = (i == j ? keep : share) * slope(j);
        }
        if (n < 0) continue;
        product = jacobian.lazyProduct(product).eval();
        if (RENORMALIZE || n == p.steps - 1) {
            const Eigen::HouseholderQR<Matrix> qr(product);
            for (int i = 0; i < 3; ++i) sum[i] += log(fabs(to_double(qr.matrixQR()(i, i))));
            if (RENORMALIZE) product = qr.householderQ() * Matrix::Identity();
        }
    }
    for (int i = 0; i < 3; ++i) out[3 * static_cast<size_t>(pixel) + i] = static_cast<float>(sum[i] / p.steps);
}
