// Newton's method on two equations typed by the user. newton_system.cpp puts in
// front of this file Scalar and the body of equations(x, y, f, g).
// SPDX-License-Identifier: MIT
#include <Eigen/LU>

// A value and its two partial derivatives.
struct Dual {
    Scalar v, x, y;
    __device__ Dual() : v(0), x(0), y(0) {}
    __device__ Dual(int c) : v(c), x(0), y(0) {}
    __device__ Dual(double c) : v(c), x(0), y(0) {}
    __device__ Dual(const Scalar& v_, const Scalar& x_, const Scalar& y_) : v(v_), x(x_), y(y_) {}
};
__device__ Dual operator+(const Dual& a, const Dual& b) { return Dual(a.v + b.v, a.x + b.x, a.y + b.y); }
__device__ Dual operator-(const Dual& a, const Dual& b) { return Dual(a.v - b.v, a.x - b.x, a.y - b.y); }
__device__ Dual operator-(const Dual& a) { return Dual(-a.v, -a.x, -a.y); }
__device__ Dual operator*(const Dual& a, const Dual& b) {
    return Dual(a.v * b.v, a.x * b.v + a.v * b.x, a.y * b.v + a.v * b.y);
}
__device__ Dual operator/(const Dual& a, const Dual& b) {
    const Scalar q = a.v / b.v;
    return Dual(q, (a.x - q * b.x) / b.v, (a.y - q * b.y) / b.v);
}
__device__ Dual chain(const Dual& a, const Scalar& value, const Scalar& slope) {
    return Dual(value, slope * a.x, slope * a.y);
}
__device__ Dual sin(const Dual& a) {
    using ::sin; using ::cos;
    return chain(a, sin(a.v), cos(a.v));
}
__device__ Dual cos(const Dual& a) {
    using ::sin; using ::cos;
    return chain(a, cos(a.v), -sin(a.v));
}
__device__ Dual exp(const Dual& a) {
    using ::exp;
    const Scalar e = exp(a.v);
    return chain(a, e, e);
}
__device__ Dual log(const Dual& a) {
    using ::log;
    return chain(a, log(a.v), Scalar(1) / a.v);
}
__device__ Dual sqrt(const Dual& a) {
    using ::sqrt;
    const Scalar s = sqrt(a.v);
    return chain(a, s, Scalar(0.5) / s);
}

__device__ void equations(const Dual& x, const Dual& y, Dual& f, Dual& g) { EQUATIONS }

struct Params {
    Scalar x0, y0, step;
    int width;
};

// Per pixel: the root reached and the number of iterations, -1 if none.
extern "C" __global__ void newton(Params p, int first, int end, float* out) {
    const int pixel = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= end) return;
    Eigen::Matrix<Scalar, 2, 1> z(p.x0 + p.step * Scalar(pixel % p.width + 0.5),
                                  p.y0 - p.step * Scalar(pixel / p.width + 0.5));
    int iteration = 0;
    bool done = false;
    for (; iteration < 96 && !done; ++iteration) {
        Dual f, g;
        equations(Dual(z(0), Scalar(1), Scalar(0)), Dual(z(1), Scalar(0), Scalar(1)), f, g);
        Eigen::Matrix<Scalar, 2, 2> jacobian;
        jacobian << f.x, f.y, g.x, g.y;
        const Eigen::Matrix<Scalar, 2, 1> delta = jacobian.partialPivLu().solve(Eigen::Matrix<Scalar, 2, 1>(f.v, g.v));
        z -= delta;
        done = to_double(delta.squaredNorm()) < 1e-20;
    }
    out[3 * static_cast<size_t>(pixel)] = static_cast<float>(to_double(z(0)));
    out[3 * static_cast<size_t>(pixel) + 1] = static_cast<float>(to_double(z(1)));
    out[3 * static_cast<size_t>(pixel) + 2] = done ? static_cast<float>(iteration) : -1.f;
}
