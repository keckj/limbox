// Pseudospectra: for every pixel z, the smallest singular value of z I - A.
// Compiled at run time by pseudospectrum.cpp, which puts in front of this file
// the definitions of Scalar, N and symbol_terms().
// SPDX-License-Identifier: MIT

// A complex matrix of order N as a real one of order 2 N: the singular values
// are the same, each of them twice.
constexpr int M = 2 * N;
using Matrix = Eigen::Matrix<Scalar, M, M>;
using Vector = Eigen::Matrix<Scalar, M, 1>;

// The banded Toeplitz matrix T = sum_k c_k J^k, J the shift, seen through a
// Householder reflector Q = I - 2 v v^T / v^T v: Q T Q has the same
// pseudospectra as T, but it is dense, like the matrices met in practice.
extern "C" __global__ void build_matrix(Scalar* a) {
    double c[N] = {};
    symbol_terms(c);
    Eigen::Map<Eigen::Matrix<Scalar, N, N>> out(a);
    Eigen::Matrix<Scalar, N, 1> v, left, right;
    Scalar norm(0);
    for (int i = 0; i < N; ++i) {
        v(i) = Scalar(i % 7 + 1);
        norm += v(i) * v(i);
    }
    const Scalar beta = Scalar(2) / norm;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) out(i, j) = j >= i ? Scalar(c[j - i]) : Scalar(0);
    // T <- Q T, then T <- T Q.
    for (int j = 0; j < N; ++j) {
        Scalar s(0);
        for (int i = 0; i < N; ++i) s += v(i) * out(i, j);
        for (int i = 0; i < N; ++i) out(i, j) -= beta * s * v(i);
    }
    for (int i = 0; i < N; ++i) {
        Scalar s(0);
        for (int j = 0; j < N; ++j) s += out(i, j) * v(j);
        for (int j = 0; j < N; ++j) out(i, j) -= beta * s * v(j);
    }
}

struct View {
    double x0, y0, step;
    int width, height;
};

// LU with partial pivoting, in place. Eigen::PartialPivLU crashes on the GPU at
// this size (its blocked kernels are written for a CPU), so the elimination is
// spelled out, with lazy products that allocate nothing.
template <class Map>
__device__ void factorize(Map& lu, int* pivot) {
    for (int k = 0; k < M; ++k) {
        int p = k;
        for (int i = k + 1; i < M; ++i)
            if (abs(lu(i, k)) > abs(lu(p, k))) p = i;
        pivot[k] = p;
        if (p != k) lu.row(k).swap(lu.row(p));
        const int r = M - k - 1;
        const Scalar inverse = Scalar(1) / lu(k, k);
        for (int i = k + 1; i < M; ++i) lu(i, k) = lu(i, k) * inverse;
        lu.bottomRightCorner(r, r).noalias() -= lu.col(k).tail(r).lazyProduct(lu.row(k).tail(r));
    }
}

// x <- B^-1 x
template <class Map>
__device__ void solve(const Map& lu, const int* pivot, Vector& x) {
    for (int k = 0; k < M; ++k) {
        const Scalar t = x(k);
        x(k) = x(pivot[k]);
        x(pivot[k]) = t;
    }
    for (int k = 0; k < M; ++k) x.tail(M - k - 1) -= lu.col(k).tail(M - k - 1) * x(k);
    for (int k = M - 1; k >= 0; --k) {
        x(k) = x(k) / lu(k, k);
        x.head(k) -= lu.col(k).head(k) * x(k);
    }
}

// x <- B^-T x
template <class Map>
__device__ void solve_transposed(const Map& lu, const int* pivot, Vector& x) {
    for (int k = 0; k < M; ++k) {
        for (int i = 0; i < k; ++i) x(k) = x(k) - lu(i, k) * x(i);
        x(k) = x(k) / lu(k, k);
    }
    for (int k = M - 1; k >= 0; --k)
        for (int i = k + 1; i < M; ++i) x(k) = x(k) - lu(i, k) * x(i);
    for (int k = M - 1; k >= 0; --k) {
        const Scalar t = x(k);
        x(k) = x(pivot[k]);
        x(pivot[k]) = t;
    }
}

// log10 of the smallest singular value, by inverse iteration on B B^T.
extern "C" __global__ void sigma_min(const Scalar* a, View view, int first, Scalar* work, float* out) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = first + slot;
    if (pixel >= view.width * view.height) return;
    const Scalar re(view.x0 + view.step * (pixel % view.width + 0.5));
    const Scalar im(view.y0 - view.step * (pixel / view.width + 0.5));

    Eigen::Map<const Eigen::Matrix<Scalar, N, N>> t(a);
    Eigen::Map<Matrix> b(work + static_cast<size_t>(slot) * M * M);
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            const Scalar d = (i == j ? re : Scalar(0)) - t(i, j);
            const Scalar e = i == j ? im : Scalar(0);
            b(i, j) = d;
            b(i + N, j + N) = d;
            b(i, j + N) = -e;
            b(i + N, j) = e;
        }
    }

    // In the workspace of this thread.
    int pivot[M];
    factorize(b, pivot);
    Vector x;
    for (int i = 0; i < M; ++i) x(i) = Scalar(1 + (i * 37 + 11) % 17);
    Scalar growth(1);
    for (int iteration = 0; iteration < ITERATIONS; ++iteration) {
        const Scalar scale = Scalar(1) / sqrt(x.squaredNorm());
        x *= scale;
        solve(b, pivot, x);
        solve_transposed(b, pivot, x);
        growth = sqrt(x.squaredNorm());
    }
    out[pixel] = static_cast<float>(-0.5 * log10(to_double(growth)));
}
