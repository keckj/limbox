// What a kernel that includes only limbox computes, on the device and on the host.
// SPDX-License-Identifier: MIT
#pragma once

constexpr int standalone_results = 6;

LIMBOX_INLINE void standalone_compute(int i, double* out) {
    using R = limbox::Float<4>;
    using F = limbox::FloatFloat;
    const R x = R(i + 1) / R(7);
    out[0] = limbox::to_double(limbox::sqrt(x));
    out[1] = limbox::to_double(limbox::exp(x) + limbox::log(x) + limbox::atan(x));
    limbox::Complex<R> z = {x, R(1)};
    z = limbox::sqr(z) + z / limbox::Complex<R>{R(3), x};
    out[2] = limbox::to_double(z.re);
    out[3] = limbox::to_double(z.im);
    const F y = F(static_cast<float>(i + 1)) / F(7.0f);
    out[4] = limbox::to_double(limbox::sqrt(y) * y + y);
    out[5] = limbox::to_double(limbox::to_float<4>(y));
}
