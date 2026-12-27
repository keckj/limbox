# Multiprecision arithmetic for CUDA

limbox provides floating point types whose precision is chosen at compile time,
for CUDA kernels and ordinary C++17 programs. Header only, no allocation.

[Run your first program](getting-started.md){ .md-button .md-button--primary }
[Choose a precision](guide/numbers.md){ .md-button }

![Double precision and 192 bits on the same region](double_vs_limbox.jpg)

The same region of \(z_{n+1} = e^{z_n} + c\), \(3.5 \times 10^{-31}\) wide. In
double precision (left) neighbouring pixels have identical coordinates. The
right image uses 192 bit arithmetic.

## Choose a type

`limbox::Float<N>` stores \(32N\) significant bits, with a 32 bit exponent and
MPFR's rounding modes.

`limbox::FloatFloat` stores about 48 bits in two floats, for GPUs whose FP64
units are slow.

`limbox::Complex<T>` provides complex arithmetic for both, and for `double`.

## Explore

<div class="grid cards" markdown>

-   [![The Mandelbulb, ray marched](media/thumb/raymarch.jpg){ .no-zoom }](examples/raymarch.md)

    **[Ray marching in 3D](examples/raymarch.md)**

-   [![Pseudospectrum of a matrix](media/thumb/pseudospectrum.jpg){ .no-zoom }](examples/pseudospectra.md)

    **[Pseudospectra with Eigen](examples/pseudospectra.md)**

-   [![A tetration fractal at 1e-31](media/thumb/deep_tetration.jpg){ .no-zoom }](examples/fractals.md)

    **[Fractals at 1e-31](examples/fractals.md)**

</div>

- [Write a CUDA kernel](guide/gpu.md)
- [Accuracy guarantees](guide/accuracy.md)
- [API reference](api.md)
- [Performance at each precision](performance.md)

!!! note "Development version"
    These pages describe the `main` branch. Eigen integration, NVRTC support and
    the latest GPU examples are not in the current release, v1.1.0.
