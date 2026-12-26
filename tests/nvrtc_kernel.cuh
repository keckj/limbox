// The same computations for the host and, compiled at run time, for the GPU.
#include <limbox/eigen.hpp>
#include <limbox/limbox.hpp>

#include <Eigen/LU>

using Scalar = limbox::Float<4>;
constexpr int results = 12;

LIMBOX_HD inline void compute(int i, double* out) {
    Eigen::Matrix<Scalar, 6, 6> a;
    Eigen::Matrix<Scalar, 6, 1> b;
    // A Hilbert matrix, shifted: its condition number is out of reach of doubles.
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) a(r, c) = Scalar(1) / Scalar(r + c + 1 + i);
        b(r) = Scalar(r + 1);
    }
    const Eigen::Matrix<Scalar, 6, 1> x = a.partialPivLu().solve(b);
    for (int r = 0; r < 6; ++r) out[r] = to_double(x(r));
    out[6] = to_double(limbox::exp(Scalar(i + 1)));
    out[7] = to_double(limbox::sin(Scalar(i + 1)));
    out[8] = to_double(limbox::log(Scalar(i + 2)));
    out[9] = to_double(limbox::atan(Scalar(i + 1)));
    out[10] = to_double((a * x - b).cwiseAbs().maxCoeff());
    out[11] = to_double(limbox::sqrt(x.squaredNorm()));
}
