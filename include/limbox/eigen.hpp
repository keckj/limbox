// limbox::Float<N> as an Eigen scalar. Works with nvcc, a host compiler and, with
// https://github.com/keckj/eigen-nvrtc, NVRTC. Include it instead of, or after,
// <Eigen/Core>.
// SPDX-License-Identifier: MIT
#pragma once

#include <Eigen/Core>

#include "arith.hpp"

namespace Eigen {

template <int N>
struct NumTraits<limbox::Float<N>> : GenericNumTraits<limbox::Float<N>> {
    using Scalar = limbox::Float<N>;
    using Real = Scalar;
    using NonInteger = Scalar;
    using Nested = Scalar;
    using Literal = Scalar;

    enum {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 1,
        ReadCost = N,
        AddCost = 4 * N,
        MulCost = 4 * N * N
    };

    static EIGEN_DEVICE_FUNC inline Real epsilon() {
        return limbox::mul_2exp(Scalar::one(), 1 - 32 * N);
    }
    static EIGEN_DEVICE_FUNC inline Real dummy_precision() {
        return limbox::mul_2exp(Scalar::one(), 5 - 32 * N);
    }
    static EIGEN_DEVICE_FUNC inline Real highest() {
        Scalar r = Scalar::one();
        for (int i = 0; i < N; ++i) r.d[i] = 0xffffffffu;
        r.exp = limbox::exponent_max;
        return r;
    }
    static EIGEN_DEVICE_FUNC inline Real lowest() { return limbox::neg(highest()); }
    static EIGEN_DEVICE_FUNC inline int digits() { return 32 * N; }
    static EIGEN_DEVICE_FUNC inline int digits10() { return (32 * N - 1) * 30103 / 100000; }
};

}  // namespace Eigen
