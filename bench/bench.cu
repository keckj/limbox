// GPU and single core CPU throughput of the basic operations.
// Kernels are kept short so that a GPU driving a display stays responsive.
#include <mpfr.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <limbox/limbox.hpp>

using limbox::Float;

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        const cudaError_t err_ = (call);                              \
        if (err_ != cudaSuccess) {                                    \
            std::fprintf(stderr, "%s\n", cudaGetErrorString(err_));   \
            std::exit(2);                                             \
        }                                                             \
    } while (0)

enum { B_ADD, B_MUL, B_SQR, B_DIV, B_SQRT, B_EXP, B_LOG, B_SIN, B_COUNT };
static const char* bench_name[B_COUNT] = {"add", "mul", "sqr", "div", "sqrt", "exp", "log", "sincos"};

// One step of a chain whose value stays in [1, 2), so every op does real work.
template <int N, int OP>
LIMBOX_HD void step(Float<N>& x, const Float<N>& y) {
    if constexpr (OP == B_ADD) x = x + y;
    else if constexpr (OP == B_MUL) x = x * y;
    else if constexpr (OP == B_SQR) x = limbox::sqr(x);
    else if constexpr (OP == B_DIV) x = y / x;
    else if constexpr (OP == B_SQRT) x = limbox::sqrt(x);
    else if constexpr (OP == B_EXP) x = limbox::exp(x);
    else if constexpr (OP == B_LOG) x = limbox::log(x);
    else {
        Float<N> s, c;
        limbox::sincos(x, s, c);
        x = s;
    }
    // Bring the value back without another operation.
    x.exp = 1;
    x.neg = 0;
    x.d[0] ^= y.d[0];
    x.d[N - 1] ^= y.d[N - 1] & 0x7fffffffu;
}

template <int N>
LIMBOX_HD Float<N> seed_value(uint32_t i, uint32_t salt) {
    Float<N> x = Float<N>::one();
    uint32_t s = i * 2654435761u + salt;
    for (int k = 0; k < N; ++k) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        x.d[k] = s;
    }
    x.d[N - 1] |= 0x80000000u;
    return x;
}

template <int N, int OP>
__global__ void bench_kernel(int iterations, uint32_t* sink) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    Float<N> x = seed_value<N>(i, 1u);
    const Float<N> y = seed_value<N>(i, 12345u);
    for (int k = 0; k < iterations; ++k) step<N, OP>(x, y);
    sink[i] = x.d[N - 1];
}

// Back to [1, 2) and away from any fixed point, in the precision of the type.
__device__ void renormalize(double& x, int k) {
    const long long bits = __double_as_longlong(x) & 0x000fffffffffffffLL;
    x = __longlong_as_double(bits ^ (static_cast<long long>(k & 1023) << 30) | 0x3ff0000000000000LL);
}
__device__ void renormalize(limbox::FloatFloat& x, int k) {
    const int bits = __float_as_int(x.hi);
    const float scale = __int_as_float((254 - ((bits >> 23) & 0xff)) << 23);
    x.lo *= scale;
    x.hi = __int_as_float(((bits & 0x007fffff) ^ ((k & 1023) << 8)) | 0x3f800000);
}

// The same chain for the two native alternatives, double and FloatFloat.
template <class T, int OP>
__global__ void native_kernel(int iterations, uint32_t* sink) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    T x(1.0 + (i * 2654435761u + 1u) * 0x1p-32);
    const T y(1.0 + (i * 2654435761u + 12345u) * 0x1p-32);
    for (int k = 0; k < iterations; ++k) {
        if constexpr (OP == B_ADD) x = x + y;
        else if constexpr (OP == B_MUL) x = x * y;
        else if constexpr (OP == B_SQR) x = limbox::sqr(x);
        else if constexpr (OP == B_DIV) x = y / x;
        else if constexpr (OP == B_SQRT) x = sqrt(x);
        else if constexpr (OP == B_EXP) x = exp(x);
        else if constexpr (OP == B_LOG) x = log(x);
        else {
            T s, c;
            limbox::sincos(x, s, c);
            x = s;
        }
        renormalize(x, k);
    }
    sink[i] = static_cast<uint32_t>(__double_as_longlong(static_cast<double>(x)));
}

// With --csv DIR, the same figures as CSV files, for the charts of the doc.
static std::FILE* throughput_csv = nullptr;
static std::FILE* native_csv = nullptr;

// Returns operations per second.
template <class Launch>
double measure(Launch launch, int threads) {
    int iterations = 8;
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
        if (ms > 40.0f || iterations >= (1 << 20)) {
            return 1e3 * static_cast<double>(threads) * iterations / ms;
        }
        iterations *= 2;
    }
}

template <int N, int OP>
double bench_gpu(uint32_t* sink, int threads) {
    return measure([&](int n) { bench_kernel<N, OP><<<threads / 128, 128>>>(n, sink); }, threads);
}

template <int... OPS>
void bench_native(uint32_t* sink, int threads, std::integer_sequence<int, OPS...>) {
    const double ff[] = {measure(
        [&](int n) { native_kernel<limbox::FloatFloat, OPS><<<threads / 128, 128>>>(n, sink); }, threads)...};
    const double fp64[] = {measure(
        [&](int n) { native_kernel<double, OPS><<<threads / 128, 128>>>(n, sink); }, threads)...};
    for (int op = 0; native_csv && op < B_COUNT; ++op)
        std::fprintf(native_csv, "%s,%.1f,%.1f\n", bench_name[op], ff[op] * 1e-6, fp64[op] * 1e-6);
    std::printf("\n| op     | FloatFloat (Mop/s) | double (Mop/s) | ratio |\n");
    std::printf("|:-------|-------------------:|---------------:|------:|\n");
    for (int op = 0; op < B_COUNT; ++op) {
        std::printf("| %-6s | %18.1f | %14.1f | %5.2f |\n", bench_name[op], ff[op] * 1e-6, fp64[op] * 1e-6,
                    ff[op] / fp64[op]);
    }
}

template <int N>
double bench_mpfr(int op) {
    mpfr_t x, y, r;
    mpfr_inits2(32 * N, x, y, r, static_cast<mpfr_ptr>(nullptr));
    mpfr_set_d(x, 1.2345678901, MPFR_RNDN);
    mpfr_sqrt(x, x, MPFR_RNDN);
    mpfr_set_d(y, 1.7, MPFR_RNDN);
    mpfr_sqrt(y, y, MPFR_RNDN);
    long count = 0;
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0;
    while (elapsed < 0.05) {
        for (int k = 0; k < 64; ++k) {
            switch (op) {
                case B_ADD: mpfr_add(r, x, y, MPFR_RNDN); break;
                case B_MUL: mpfr_mul(r, x, y, MPFR_RNDN); break;
                case B_SQR: mpfr_sqr(r, x, MPFR_RNDN); break;
                case B_DIV: mpfr_div(r, x, y, MPFR_RNDN); break;
                case B_SQRT: mpfr_sqrt(r, x, MPFR_RNDN); break;
                case B_EXP: mpfr_exp(r, x, MPFR_RNDN); break;
                case B_LOG: mpfr_log(r, x, MPFR_RNDN); break;
                default: mpfr_sin_cos(r, y, x, MPFR_RNDN); break;
            }
        }
        count += 64;
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    mpfr_clears(x, y, r, static_cast<mpfr_ptr>(nullptr));
    return count / elapsed;
}

template <int N, int... OPS>
void bench_precision(uint32_t* sink, int threads, bool cpu, std::integer_sequence<int, OPS...>) {
    const double gpu[] = {bench_gpu<N, OPS>(sink, threads)...};
    for (int op = 0; op < B_COUNT; ++op) {
        const double ref = cpu ? bench_mpfr<N>(op) : 0.0;
        std::printf("| %4d | %-6s | %12.1f |", 32 * N, bench_name[op], gpu[op] * 1e-6);
        if (cpu) std::printf(" %10.2f | %7.0fx |", ref * 1e-6, gpu[op] / ref);
        std::printf("\n");
        if (throughput_csv)
            std::fprintf(throughput_csv, "%d,%s,%.1f,%.3f\n", 32 * N, bench_name[op], gpu[op] * 1e-6, ref * 1e-6);
    }
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    const bool cpu = !(argc > 1 && std::strcmp(argv[1], "--no-cpu") == 0);
    if (argc > 2 && std::strcmp(argv[1], "--csv") == 0) {
        const std::string dir = argv[2];
        throughput_csv = std::fopen((dir + "/throughput.csv").c_str(), "w");
        native_csv = std::fopen((dir + "/floatfloat.csv").c_str(), "w");
        if (!throughput_csv || !native_csv) {
            std::fprintf(stderr, "cannot write in %s\n", dir.c_str());
            return 1;
        }
        std::fprintf(throughput_csv, "bits,op,gpu_mops,mpfr_mops\n");
        std::fprintf(native_csv, "op,floatfloat_mops,double_mops\n");
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int threads = prop.multiProcessorCount * 2048;
    uint32_t* sink;
    CUDA_CHECK(cudaMalloc(&sink, threads * sizeof(uint32_t)));
    std::printf("%s, %d threads\n\n", prop.name, threads);
    std::printf("| bits | op     | GPU (Mop/s)  |%s\n", cpu ? " MPFR 1 core | ratio |" : "");
    std::printf("|-----:|:-------|-------------:|%s\n", cpu ? "-----------:|--------:|" : "");
    constexpr auto ops = std::make_integer_sequence<int, B_COUNT>{};
    bench_precision<2>(sink, threads, cpu, ops);
    bench_precision<3>(sink, threads, cpu, ops);
    bench_precision<4>(sink, threads, cpu, ops);
    bench_precision<5>(sink, threads, cpu, ops);
    bench_precision<6>(sink, threads, cpu, ops);
    bench_precision<8>(sink, threads, cpu, ops);
    bench_precision<10>(sink, threads, cpu, ops);
    bench_precision<12>(sink, threads, cpu, ops);
    bench_precision<16>(sink, threads, cpu, ops);
    bench_native(sink, threads, ops);
    CUDA_CHECK(cudaFree(sink));
    return 0;
}
