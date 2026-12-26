// Host only decimal conversions.
//
// Both directions go through a wider intermediate precision, so they are
// faithful (error below one ulp) rather than guaranteed correctly rounded.
// SPDX-License-Identifier: MIT
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>

#include "floatfloat.hpp"
#include "math.hpp"

namespace limbox {
namespace detail {

// v * 10^k in four steps, so that the powers of ten stay in range whenever the
// result does.
template <int W>
Float<W> scale_by_ten(Float<W> v, long long k) {
    // A single power when it cannot overflow: fewer rounding errors.
    const int steps = k > -100000000 && k < 100000000 ? 1 : 4;
    const long long step = k / steps;
    for (int i = 0; i < steps; ++i) {
        const long long part = i < steps - 1 ? step : k - (steps - 1) * step;
        if (part > 0) v = mul(v, pow_int(Float<W>(10), static_cast<int>(part)));
        if (part < 0) v = div(v, pow_int(Float<W>(10), static_cast<int>(-part)));
    }
    return v;
}

}  // namespace detail

// Accepts [+-]digits[.digits][(e|E)[+-]digits], "inf" and "nan".
template <int N>
Float<N> from_string(const std::string& text) {
    using W = Float<N + 2>;
    size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    bool negative = false;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) negative = text[i++] == '-';
    if (text.compare(i, 3, "inf") == 0) return Float<N>::inf(negative);
    if (text.compare(i, 3, "nan") == 0) return Float<N>::nan();

    W v = W::zero();
    long long scale = 0;
    bool point = false;
    int digits = 0;
    // Digits beyond the working precision only move the decimal point.
    constexpr int useful = (N + 2) * 10 + 2;
    int significant = 0;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '.' && !point) {
            point = true;
        } else if (c >= '0' && c <= '9') {
            if (significant < useful) {
                v = add(mul_u32(v, 10u), W(c - '0'));
                if (point) --scale;
                if (!v.is_zero()) ++significant;
            } else if (!point) {
                ++scale;
            }
            digits = 1;
        } else {
            break;
        }
    }
    if (digits == 0) return Float<N>::nan();
    if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        // Far out of range either way, and the sum below cannot overflow.
        constexpr long long far = 1000000000000LL;
        const long long e = std::strtoll(text.c_str() + i + 1, nullptr, 10);
        scale += e > far ? far : e < -far ? -far : e;
    }
    if (v.is_zero()) return Float<N>::zero(negative);
    constexpr long long limit = 700000000;
    v = detail::scale_by_ten(v, scale > limit ? limit : scale < -limit ? -limit : scale);
    if (negative) v = neg(v);
    return Float<N>(v);
}

// Scientific notation with `digits` significant digits (0: enough to round trip).
template <int N>
std::string to_string(const Float<N>& x, int digits = 0) {
    if (x.is_nan()) return "nan";
    if (x.is_inf()) return x.neg ? "-inf" : "inf";
    if (digits <= 0) digits = static_cast<int>(32 * N * 0.30102999566398) + 2;
    if (x.is_zero()) return x.neg ? "-0" : "0";

    using W = Float<N + 4>;
    W v = abs(W(x));
    long long e10 = static_cast<long long>(std::floor((x.exp - 1) * 0.30102999566398));
    v = detail::scale_by_ten(v, -e10);
    while (cmp(v, W(10)) >= 0) {
        v = div_u32(v, 10u);
        ++e10;
    }
    while (cmp(v, W(1)) < 0) {
        v = mul_u32(v, 10u);
        --e10;
    }
    std::string out;
    for (int i = 0; i <= digits; ++i) {
        const int d = static_cast<int>(to_int64(v));
        out += static_cast<char>('0' + d);
        v = mul_u32(sub(v, W(d)), 10u);
    }
    // Round on the extra digit.
    const bool up = out.back() >= '5';
    out.pop_back();
    if (up) {
        int i = digits - 1;
        while (i >= 0 && out[i] == '9') out[i--] = '0';
        if (i >= 0) {
            ++out[i];
        } else {
            out.insert(out.begin(), '1');
            out.pop_back();
            ++e10;
        }
    }
    std::string s = x.neg ? "-" : "";
    s += out[0];
    if (digits > 1) s += "." + out.substr(1);
    s += "e" + std::to_string(e10);
    return s;
}

// Decimal conversions of FloatFloat, through a precision that holds any pair.
inline std::string to_string(const FloatFloat& x, int digits = 15) {
    return to_string(to_float<10>(x), digits);
}
inline FloatFloat floatfloat_from_string(const std::string& text) { return FloatFloat(from_string<4>(text)); }

}  // namespace limbox
