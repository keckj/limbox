# Performance

RTX 5090 against MPFR on one core of an i7-9700K. The GPU figures are the
aggregate throughput of many independent threads, not the latency of one
operation. Note the logarithmic scale.

![Throughput of add, mul, div, sqrt, exp and sincos from 64 to 512 bits](media/perf_throughput_light.svg#only-light)
![Throughput of add, mul, div, sqrt, exp and sincos from 64 to 512 bits](media/perf_throughput_dark.svg#only-dark)

[The numbers](data/throughput.csv), written by `build/bench/limbox_bench --csv docs/data`
and drawn by `tools/plot_docs.py`.

With \(N\) limbs of 32 bits, the schoolbook product costs \(\mathcal{O}(N^2)\)
limb operations and addition \(\mathcal{O}(N)\), which is what the slopes show.

## Against CAMPARY

[CAMPARY](https://homepages.laas.fr/mmjoldes/campary/) represents a number as
an unevaluated sum of floating point terms. Same GPU, same dependent chains,
with its fast (not certified) operators, its default. Speed of limbox divided by speed of CAMPARY,

\[ \text{ratio} = \frac{\text{operations per second of limbox}}{\text{operations per second of CAMPARY}}, \]

above 1 when limbox is faster:

![Speed of limbox relative to CAMPARY for add, mul, div and sqrt](media/perf_campary_light.svg#only-light)
![Speed of limbox relative to CAMPARY for add, mul, div and sqrt](media/perf_campary_dark.svg#only-dark)

[The numbers](data/campary.csv).

The double expansions pay the FP64 rate of a consumer GPU (1/64 of FP32): on a
GPU with fast FP64 these ratios would be far smaller. CAMPARY reaches its
nominal precision within a few bits on random operands, but it does not round
correctly and has the exponent range of its base type. At 48 bits a pair of
floats is far faster than limbox (see [FloatFloat](guide/floatfloat.md)).

To reproduce, get the CAMPARY sources (GPL, not part of this repository), then:

```sh
cmake -B build -DCAMPARY_DIR=/path/to/CAMPARY
cmake --build build --target limbox_vs_campary_float limbox_vs_campary_double
```
