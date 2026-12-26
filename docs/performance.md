# Performance

RTX 5090 against MPFR on one core of an i7-9700K, in millions of operations per
second (`build/bench/limbox_bench`). The GPU figures are the aggregate
throughput of many independent threads, not the latency of one operation.

| bits | add GPU / CPU | mul GPU / CPU | div GPU / CPU | sqrt GPU / CPU | exp GPU / CPU | sincos GPU / CPU |
|-----:|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|
|   64 | 1229778 / 114 | 957217 / 74 | 99482 / 77 | 41825 / 69 | 11806 / 1.16 | 9679 / 0.93 |
|  128 | 897633 / 81 | 431773 / 37 | 54399 / 24 | 20540 / 9.5 | 7037 / 0.82 | 5304 / 0.65 |
|  256 | 525589 / 51 | 150430 / 24 | 10180 / 12 | 9900 / 6.5 | 3039 / 0.50 | 2096 / 0.42 |
|  512 | 265646 / 52 | 40686 / 15 | 3270 / 8.1 | 3200 / 4.0 | 778 / 0.28 | 513 / 0.26 |

## Against CAMPARY

[CAMPARY](https://homepages.laas.fr/mmjoldes/campary/) represents a number as
an unevaluated sum of floating point terms. Same GPU, same dependent chains,
with its fast (not certified) operators, its default. Speed of limbox divided by
speed of CAMPARY, above 1 when limbox is faster:

| limbox   | CAMPARY            |  add |  mul |  div | sqrt |
|---------:|:-------------------|-----:|-----:|-----:|-----:|
|  96 bits | 4 floats, 96 bits  |  2.9 |  2.9 |  1.4 |  1.1 |
| 128 bits | 5 floats, 120 bits |  3.3 |  3.3 |   13 |  5.3 |
|  96 bits | 2 doubles, 106 bits|   17 |  7.9 |  2.8 |  3.0 |
| 160 bits | 3 doubles, 159 bits|   55 |   39 |   19 |  6.3 |
| 224 bits | 4 doubles, 212 bits|   72 |   42 |  6.7 |  8.3 |
| 416 bits | 8 doubles, 424 bits|  109 |   97 |   23 |   20 |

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
