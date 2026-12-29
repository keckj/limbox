# Changelog

Versions follow [semantic versioning](https://semver.org/). Each section is also
the text of the corresponding
[GitHub release](https://github.com/keckj/limbox/releases).

## 1.2.0 (2026-12-29)

### Added

- `limbox/eigen.hpp`: `limbox::Float<N>` as an Eigen scalar.
- limbox compiles under NVRTC, on its own or with Eigen.
- 3D example: the Mandelbox and the Mandelbulb ray marched in multiprecision.
- Two more fractals: a discontinuous map and the Mandelbox slice.
- Pseudospectra example, with Eigen compiled at run time.
- More Eigen examples: perturbed roots of Wilkinson's polynomial, Newton basins
  of your own equations, the flip map of a triple pendulum, Lyapunov exponents.
- Documentation: formulas in LaTeX, performance charts drawn by
  `tools/plot_docs.py`; `limbox_bench --csv`.
- A certificate of the trigonometric argument reduction and a test that
  measures the working error of the elementary functions.

### Fixed

- Corrected 41 entries of the exponential table that were one unit of their last
  limb (at least 2^-1088) below the intended truncated value.

## 1.1.0 (2026-12-26)

### Fixed

- Directed rounding of the elementary functions is now on the requested side of
  the exact value, so they can be used for interval arithmetic. The results
  are within one unit in the last place of the correctly rounded ones.
- `atan2` of a small angle, and `pow` when `y log(x)` underflows, could be on
  the wrong side in directed modes.
- `cos` of zero is exactly one in every mode.
- `sin`, `cos`, `tan` and `atan` above 133 limbs returned wrong results; they
  no longer compile.

### Changed

- Exact results of `hypot`, `pow`, `pow_int`, `exp10` and `log10` are proven
  exact instead of being detected by closeness.

## 1.0.0 (2026-12-26)

### Added

- Documentation site: <https://keckj.github.io/limbox/>.
- `limbox/version.hpp`.
- Fractals `tetration`, `mcmullen` and `flower`, with deep views.
- `limbox_render --zoom` to render the frames of a zoom video.
- CPU examples: `limbox_lorenz` (how long a chaotic trajectory can be trusted)
  and `limbox_pitfalls` (Rump, Muller, Hilbert).

### Changed

- Full `FloatFloat` support: elementary functions, complex numbers, decimal
  conversions.
- Faster `exp` and `log` (table reductions), division, square root, squaring and
  division by small integers on the GPU.

## 0.2.0 (2026-12-26)

### Added

- `limbox::FloatFloat`, a 48 bit pair of floats.
- `fma`, `cbrt`, integer rounding and the rest of the elementary functions.
- A comparison with CAMPARY.

### Changed

- Much faster elementary functions (fixed point series, carry chains).

## 0.1.0 (2026-12-26)

### Added

- `limbox::Float<N>` for CUDA and C++17, tested against MPFR.
- Fractal examples: CUDA renderer, OpenGL interoperability viewer, PNG output.
