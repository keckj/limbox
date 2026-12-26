# Changelog

Versions follow [semantic versioning](https://semver.org/). Each section is also
the text of the corresponding
[GitHub release](https://github.com/keckj/limbox/releases).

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
