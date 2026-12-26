// Differential tests of the CUDA build against MPFR.
//   test_gpu [cases per arithmetic op] [cases per function]
#include <string>
#include <vector>

#include "gpu_kernels.cuh"
#include "reference.hpp"

#define DECLARE(N)                                                                            \
    template <>                                                                               \
    void run_on_gpu<N>(int, const limbox::Float<N>*, const limbox::Float<N>*, limbox::Float<N>*, \
                       int, limbox::Round);
DECLARE(1)
DECLARE(2)
DECLARE(4)
DECLARE(8)
DECLARE(16)

static int failures = 0;

template <int N>
void run(int arithmetic, int functions) {
    const size_t capacity = static_cast<size_t>(arithmetic > functions ? arithmetic : functions) * sizeof(Float<N>);
    Float<N>*da, *db, *dout;
    CUDA_CHECK(cudaMalloc(&da, capacity));
    CUDA_CHECK(cudaMalloc(&db, capacity));
    CUDA_CHECK(cudaMalloc(&dout, capacity));

    for (int op = 0; op < OP_COUNT; ++op) {
        const bool function = op >= FIRST_FUNCTION;
        const int cases = function ? functions : arithmetic;
        Tally tally;
        for (int r = 0; r < 5; ++r) {
            const Round rnd = static_cast<Round>(r);
            Generator gen(500000 + 1000 * N + 10 * op + r);
            std::vector<Float<N>> a(cases), b(cases), out(cases);
            for (int i = 0; i < cases; ++i) gen.pair(op, a[i], b[i]);
            CUDA_CHECK(cudaMemcpy(da, a.data(), cases * sizeof(Float<N>), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db, b.data(), cases * sizeof(Float<N>), cudaMemcpyHostToDevice));
            run_on_gpu<N>(op, da, db, dout, cases, rnd);
            CUDA_CHECK(cudaMemcpy(out.data(), dout, cases * sizeof(Float<N>), cudaMemcpyDeviceToHost));
            check<N>(op, rnd, a, b, out, tally);
        }
        if (function) {
            std::printf("  N=%-3d %-12s %8ld cases, %ld differ from MPFR, worst %.4f ulp%s\n", N, op_name(op), tally.cases,
                        tally.mismatches, tally.worst_ulp, tally.failed ? "  FAILED" : "");
        } else {
            std::printf("  N=%-3d %-12s %8ld cases, %ld mismatches\n", N, op_name(op), tally.cases, tally.mismatches);
        }
        if (tally.failed) ++failures;
        std::fflush(stdout);
    }
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dout));
}

int main(int argc, char** argv) {
    const int arithmetic = argc > 1 ? std::stoi(argv[1]) : 8192;
    const int functions = argc > 2 ? std::stoi(argv[2]) : 512;
    mpfr_set_emin(limbox::exponent_min);
    mpfr_set_emax(limbox::exponent_max);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);

    run<1>(arithmetic, functions);
    run<2>(arithmetic, functions);
    run<3>(arithmetic, functions);
    run<4>(arithmetic, functions);
    run<5>(arithmetic, functions);
    run<6>(arithmetic / 2, functions / 2);
    run<7>(arithmetic / 2, functions / 2);
    run<8>(arithmetic / 2, functions / 2);
    run<16>(arithmetic / 4, functions / 4);

    std::printf(failures ? "FAILED (%d groups)\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
