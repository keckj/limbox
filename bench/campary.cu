// Throughput of limbox against CAMPARY (floating point expansions) at matching
// precisions. CAMPARY is not part of this repository (GPL, from
// https://homepages.laas.fr/mmjoldes/campary/): configure with
//   -DCAMPARY_DIR=/path/to/CAMPARY
// Both libraries run the same dependent chain; values are kept in [1, 2).
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <mpfr.h>

#include <limbox/limbox.hpp>

#include <multi_prec.h>

using limbox::Float;

#ifndef CAMPARY_TERM
#error "CAMPARY_TERM is the type of the expansion terms, float or double"
#endif

#define CUDA_CHECK(call)                                            \
    do {                                                            \
        const cudaError_t err_ = (call);                            \
        if (err_ != cudaSuccess) {                                  \
            std::fprintf(stderr, "%s\n", cudaGetErrorString(err_)); \
            std::exit(2);                                           \
        }                                                           \
    } while (0)

enum { B_ADD, B_MUL, B_DIV, B_SQRT, B_COUNT };
static const char* bench_name[B_COUNT] = {"add", "mul", "div", "sqrt"};

__device__ __forceinline__ uint32_t mix(uint32_t s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// Power of two bringing h into [1, 2).
__device__ __forceinline__ double unit_scale(double h) {
    const long long e = (__double_as_longlong(h) >> 52) & 0x7ff;
    return __longlong_as_double((2046 - e) << 52);
}
__device__ __forceinline__ float unit_scale(float h) {
    const int e = (__float_as_int(h) >> 23) & 0xff;
    return __int_as_float((254 - e) << 23);
}

template <int T>
__device__ __forceinline__ multi_prec<T> seed_expansion(uint32_t i, uint32_t salt) {
    CAMPARY_TERM data[T];
    constexpr int digits = sizeof(CAMPARY_TERM) == 8 ? 53 : 24;
    uint32_t s = i * 2654435761u + salt;
    CAMPARY_TERM weight = 1;
    for (int k = 0; k < T; ++k) {
        s = mix(s);
        data[k] = (static_cast<CAMPARY_TERM>(1) + static_cast<CAMPARY_TERM>(s >> 9) / (1 << 23)) * weight;
        for (int j = 0; j < digits; ++j) weight *= static_cast<CAMPARY_TERM>(0.5);
    }
    multi_prec<T> x;
    x.setData(data, T);
    return x;
}

template <int T, int OP>
__global__ void campary_kernel(int iterations, uint32_t* sink) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    multi_prec<T> x = seed_expansion<T>(i, 1u);
    const multi_prec<T> y = seed_expansion<T>(i, 12345u);
    for (int k = 0; k < iterations; ++k) {
        if constexpr (OP == B_ADD) x = x + y;
        else if constexpr (OP == B_MUL) x = x * y;
        else if constexpr (OP == B_DIV) x = y / x;
        else x = sqrt(x);
        // Repeated square roots would settle on 1: keep the operands varied.
        if constexpr (OP == B_SQRT) x.setElement(x.getData()[0] * y.getData()[0], 0);
        const CAMPARY_TERM scale = unit_scale(x.getData()[0]);
        for (int t = 0; t < T; ++t) x.setElement(x.getData()[t] * scale, t);
    }
    sink[i] = static_cast<uint32_t>(x.getData()[0] * 1000000);
}

template <int N, int OP>
__global__ void limbox_kernel(int iterations, uint32_t* sink) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    Float<N> x = Float<N>::one(), y = Float<N>::one();
    uint32_t s = i * 2654435761u + 1u;
    for (int k = 0; k < N; ++k) x.d[k] = s = mix(s);
    for (int k = 0; k < N; ++k) y.d[k] = s = mix(s);
    x.d[N - 1] |= 0x80000000u;
    y.d[N - 1] |= 0x80000000u;
    for (int k = 0; k < iterations; ++k) {
        if constexpr (OP == B_ADD) x = x + y;
        else if constexpr (OP == B_MUL) x = x * y;
        else if constexpr (OP == B_DIV) x = y / x;
        else x = limbox::sqrt(x);
        x.exp = 1;
        x.neg = 0;
        x.d[0] ^= y.d[0];
        x.d[N - 1] ^= y.d[N - 1] & 0x7fffffffu;
    }
    sink[i] = x.d[N - 1];
}

// One operation per thread, to measure the accuracy CAMPARY actually reaches.
template <int T, int OP>
__global__ void accuracy_kernel(CAMPARY_TERM* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const multi_prec<T> x = seed_expansion<T>(i, 1u);
    const multi_prec<T> y = seed_expansion<T>(i, 12345u);
    multi_prec<T> r;
    if constexpr (OP == B_ADD) r = x + y;
    else if constexpr (OP == B_MUL) r = x * y;
    else if constexpr (OP == B_DIV) r = x / y;
    else r = sqrt(x);
    for (int t = 0; t < T; ++t) {
        out[3 * T * i + t] = x.getData()[t];
        out[3 * T * i + T + t] = y.getData()[t];
        out[3 * T * i + 2 * T + t] = r.getData()[t];
    }
}

// -log2 of the worst relative error over 16384 random operands.
template <int T, int OP>
double accuracy_bits() {
    constexpr int count = 16384;
    std::vector<CAMPARY_TERM> host(3 * T * count);
    CAMPARY_TERM* device;
    CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(CAMPARY_TERM)));
    accuracy_kernel<T, OP><<<count / 128, 128>>>(device);
    CUDA_CHECK(cudaMemcpy(host.data(), device, host.size() * sizeof(CAMPARY_TERM), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device));
    mpfr_t v[3], exact, error;
    mpfr_inits2(2400, v[0], v[1], v[2], exact, error, static_cast<mpfr_ptr>(nullptr));
    double worst = 1e9;
    for (int i = 0; i < count; ++i) {
        for (int k = 0; k < 3; ++k) {
            mpfr_set_zero(v[k], 1);
            for (int t = 0; t < T; ++t) mpfr_add_d(v[k], v[k], host[3 * T * i + k * T + t], MPFR_RNDN);
        }
        if (OP == B_ADD) mpfr_add(exact, v[0], v[1], MPFR_RNDN);
        else if (OP == B_MUL) mpfr_mul(exact, v[0], v[1], MPFR_RNDN);
        else if (OP == B_DIV) mpfr_div(exact, v[0], v[1], MPFR_RNDN);
        else mpfr_sqrt(exact, v[0], MPFR_RNDN);
        mpfr_sub(error, v[2], exact, MPFR_RNDN);
        if (mpfr_zero_p(error)) continue;
        mpfr_div(error, error, exact, MPFR_RNDN);
        mpfr_abs(error, error, MPFR_RNDN);
        mpfr_log2(error, error, MPFR_RNDN);
        const double bits = -mpfr_get_d(error, MPFR_RNDN);
        if (bits < worst) worst = bits;
    }
    mpfr_clears(v[0], v[1], v[2], exact, error, static_cast<mpfr_ptr>(nullptr));
    return worst;
}

// Operations per second.
template <class Launch>
double measure(Launch launch, int threads) {
    int iterations = 4;
    for (;;) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        launch(iterations);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        if (ms > 40.0f || iterations >= (1 << 20)) return 1e3 * static_cast<double>(threads) * iterations / ms;
        iterations *= 2;
    }
}

template <int T, int N, int OP>
void row(uint32_t* sink, int threads) {
    const double ours =
        measure([&](int n) { limbox_kernel<N, OP><<<threads / 128, 128>>>(n, sink); }, threads);
    const double theirs =
        measure([&](int n) { campary_kernel<T, OP><<<threads / 128, 128>>>(n, sink); }, threads);
    constexpr int digits = sizeof(CAMPARY_TERM) == 8 ? 53 : 24;
    std::printf("| %-4s | %3d bits %10.0f | %d terms, ~%3d bits %10.0f | %6.1f | %7.1f |\n", bench_name[OP],
                32 * N, ours * 1e-6, T, T * digits, theirs * 1e-6, ours / theirs, accuracy_bits<T, OP>());
    std::fflush(stdout);
}

template <int T, int N>
void compare(uint32_t* sink, int threads) {
    row<T, N, B_ADD>(sink, threads);
    row<T, N, B_MUL>(sink, threads);
    row<T, N, B_DIV>(sink, threads);
    row<T, N, B_SQRT>(sink, threads);
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int threads = prop.multiProcessorCount * 2048;
    uint32_t* sink;
    CUDA_CHECK(cudaMalloc(&sink, threads * sizeof(uint32_t)));
    std::printf("%s, millions of operations per second\n\n", prop.name);
    std::printf("| op   | limbox              | CAMPARY                        | ratio | CAMPARY worst bits |\n");
    std::printf("|:-----|--------------------:|-------------------------------:|------:|-------------------:|\n");
    if constexpr (sizeof(CAMPARY_TERM) == 8) {
        compare<2, 3>(sink, threads);
        compare<3, 5>(sink, threads);
        compare<4, 7>(sink, threads);
        compare<8, 13>(sink, threads);
    } else {
        compare<4, 3>(sink, threads);
        compare<5, 4>(sink, threads);
    }
    CUDA_CHECK(cudaFree(sink));
    return 0;
}
