// Deep views found with limbox_render --explore. They are all far beyond the
// reach of double precision.
// SPDX-License-Identifier: MIT
#pragma once

#include <limbox/io.hpp>

#include "renderer.hpp"

namespace fractal {

struct Preset {
    int kind;
    const char* re;
    const char* im;
    double span;
    int max_iter;
};

inline const Preset presets[] = {
    {Mandelbrot,
     "-1.158357763557386477716354556182772071334e0",
     "-2.679181593393167784778290872726476008774e-1",
     6.33319e-31, 2803},
    {Newton,
     "4.136132241930930416130504430040175749600e-1",
     "-4.638621647533782640086396180325188347600e-1",
     7.03687e-31, 2003},
    {Nova,
     "-2.679596319976531263653110472378186201225e-1",
     "2.778432029896250634953276800519584804251e-1",
     6.04463e-31, 2089},
    {Magnet,
     "1.872628656023261798437561919417898890831e0",
     "-1.047121410340832225143729972437073647441e0",
     2.11106e-31, 2345},
    {Collatz,
     "-1.553909727575683038943901130875482005696e0",
     "3.877301884789186920500823497307790219449e-2",
     2.81475e-31, 2145},
    {Exponential,
     "2.212378612522137014755414872508159368151e0",
     "1.617110085424411341294444486572234048921e0",
     3.51844e-31, 2145},
    {Sine,
     "-2.504832000333184460324357030093454969586e0",
     "7.137697981828490182428231202025252171008e-1",
     3.51844e-31, 2045},
    {Nova,
     "-2.4100642183939415436093595059127572276284149773792848576031657815824506801900475103553127504226285762840345287e-1",
     "3.0951107110085953854366788466849773426166422017797190172289883588558577489569001954419277790528220553560122110e-1",
     8.42498e-101, 6280},
};
inline constexpr int preset_count = sizeof(presets) / sizeof(presets[0]);

inline View preset_view(int index) {
    const Preset& p = presets[index];
    View view;
    view.kind = p.kind;
    view.re = limbox::from_string<16>(p.re);
    view.im = limbox::from_string<16>(p.im);
    view.span = p.span;
    view.max_iter = p.max_iter;
    return view;
}

}  // namespace fractal
