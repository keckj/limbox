# Performance

On an RTX 5090, limbox runs 905 billion additions, 455 billion multiplications
and 65 billion divisions per second at 128 bits.

The curves show aggregate throughput from 64 to 512 bits: many independent
threads, each running a chain of dependent operations. It is not the latency of
one operation. The CPU reference is MPFR on one core of an Intel i7-9700K. Note
the logarithmic scale.

![Throughput of add, mul, div, sqrt, exp and sincos from 64 to 512 bits](media/perf_throughput_light.svg#only-light)
![Throughput of add, mul, div, sqrt, exp and sincos from 64 to 512 bits](media/perf_throughput_dark.svg#only-dark)

[The numbers](data/throughput.csv). From 128 to 512 bits, multiplication slows
down ten times and addition 3.4 times.

## FloatFloat against double

On the same card, a pair of floats is 1.9 times as fast as `double` to add, 2.3
times to multiply, 9.3 times to divide, 10.8 times for square roots and 1.6
times for sine and cosine.

![Throughput of FloatFloat, double and Float<2>](media/perf_floatfloat_light.svg#only-light)
![Throughput of FloatFloat, double and Float<2>](media/perf_floatfloat_dark.svg#only-dark)

[The numbers](data/floatfloat.csv).

## Against CAMPARY

[CAMPARY](https://homepages.laas.fr/mmjoldes/campary/) represents a number as a
sum of floating point terms. Same GPU, same chains, its default operators (fast,
not certified). Each point is the throughput of limbox divided by the
throughput of CAMPARY: above 1, limbox is faster. The labels give the limbox
precision and the number and type of CAMPARY terms.

![Speed of limbox relative to CAMPARY for add, mul, div and sqrt](media/perf_campary_light.svg#only-light)
![Speed of limbox relative to CAMPARY for add, mul, div and sqrt](media/perf_campary_dark.svg#only-dark)

[The numbers](data/campary.csv). The two differ in what they promise: CAMPARY
does not round correctly and has the exponent range of its base type. Its double
terms pay the FP64 rate of a consumer GPU.

## Run the benchmarks

```sh
cmake -B build
cmake --build build --target limbox_bench
./build/bench/limbox_bench --csv docs/data
python3 tools/plot_docs.py
```

They need CUDA, MPFR and GMP. For CAMPARY, whose sources are GPL and not part of
this repository:

```sh
cmake -B build -DCAMPARY_DIR=/path/to/CAMPARY
cmake --build build --target limbox_vs_campary_float limbox_vs_campary_double
./build/bench/limbox_vs_campary_float
./build/bench/limbox_vs_campary_double
```
