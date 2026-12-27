// Time of the first flip of a triple pendulum, by initial angles. pendulum.cpp
// puts Scalar in front.
// SPDX-License-Identifier: MIT
#include <Eigen/Cholesky>

using Vector = Eigen::Matrix<Scalar, 3, 1>;

// Unit masses and lengths, angles from the downward vertical.
__device__ Vector acceleration(const Vector& angle, const Vector& speed) {
    Eigen::Matrix<Scalar, 3, 3> mass;
    Vector force;
    for (int i = 0; i < 3; ++i) {
        Scalar s, c;
        sincos_of(angle(i), s, c);
        force(i) = Scalar(-9.81) * Scalar(3 - i) * s;
        for (int j = 0; j < 3; ++j) {
            Scalar sd, cd;
            sincos_of(angle(i) - angle(j), sd, cd);
            const Scalar weight(3 - (i > j ? i : j));
            mass(i, j) = weight * cd;
            force(i) -= weight * sd * speed(j) * speed(j);
        }
    }
    return mass.ldlt().solve(force);
}

struct Params {
    int width, steps;
};

extern "C" __global__ void flip(Params p, int first, int end, float* out) {
    const int pixel = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= end) return;
    const double pi = 3.14159265358979323846;
    const double step = 2 * pi / p.width;
    Vector angle, speed;
    angle(0) = Scalar(-pi + step * (pixel % p.width + 0.5));
    angle(1) = Scalar(pi - step * (pixel / p.width + 0.5));
    angle(2) = angle(1);
    speed.setZero();
    const Scalar h(1.0 / 128), half(1.0 / 256), sixth = h / Scalar(6), two(2);
    int n = 0;
    for (; n < p.steps; ++n) {  // Runge and Kutta, order 4
        const Vector a1 = acceleration(angle, speed);
        const Vector v2 = speed + half * a1;
        const Vector a2 = acceleration(angle + half * speed, v2);
        const Vector v3 = speed + half * a2;
        const Vector a3 = acceleration(angle + half * v2, v3);
        const Vector v4 = speed + h * a3;
        const Vector a4 = acceleration(angle + h * v3, v4);
        angle += sixth * (speed + two * v2 + two * v3 + v4);
        speed += sixth * (a1 + two * a2 + two * a3 + a4);
        if (fabs(to_double(angle(0))) > pi || fabs(to_double(angle(1))) > pi || fabs(to_double(angle(2))) > pi) break;
    }
    out[pixel] = n < p.steps ? (n + 1) / 128.f : -1.f;
}
