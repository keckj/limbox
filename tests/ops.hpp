// Operations under test, evaluated identically on the host and on the GPU.
#pragma once

#include <limbox/limbox.hpp>

enum Op {
    // Arithmetic: must match MPFR bit for bit in every rounding mode.
    ADD, SUB, MUL, SQR, DIV, SQRT, MUL_U32, DIV_U32, TRUNC, CONVERT_NARROW, FROM_DOUBLE,
    FMA, FMA_SQUARE, FMA_CANCEL, CBRT, FLOOR, CEIL, ROUND, ROUNDEVEN, FRAC, FMIN, FMAX,
    // Elementary functions: compared with MPFR in round to nearest.
    EXP, EXPM1, LOG, SIN, COS, TAN, SINH, COSH, ATAN2, HYPOT, POW,
    EXP2, EXP10, LOG2, LOG10, LOG1P, TANH, ASIN, ACOS, ASINH, ACOSH, ATANH,
    OP_COUNT
};
inline constexpr int FIRST_FUNCTION = EXP;

inline const char* op_name(int op) {
    static const char* names[OP_COUNT] = {
        "add", "sub", "mul", "sqr", "div", "sqrt", "mul_u32", "div_u32", "trunc", "narrow", "from_double",
        "fma", "fma_square", "fma_cancel", "cbrt", "floor", "ceil", "round", "roundeven", "frac", "fmin", "fmax",
        "exp", "expm1", "log", "sin", "cos", "tan", "sinh", "cosh", "atan2", "hypot", "pow",
        "exp2", "exp10", "log2", "log10", "log1p", "tanh", "asin", "acos", "asinh", "acosh", "atanh"};
    return names[op];
}

// Precision of the CONVERT_NARROW round trip.
template <int N>
inline constexpr int narrow_limbs = N > 1 ? N / 2 : 1;

template <int N, int OP>
LIMBOX_HD limbox::Float<N> apply_op(const limbox::Float<N>& a, const limbox::Float<N>& b, limbox::Round rnd) {
    using F = limbox::Float<N>;
    if constexpr (OP == ADD) return limbox::add(a, b, rnd);
    else if constexpr (OP == SUB) return limbox::sub(a, b, rnd);
    else if constexpr (OP == MUL) return limbox::mul(a, b, rnd);
    else if constexpr (OP == SQR) return limbox::sqr(a, rnd);
    else if constexpr (OP == DIV) return limbox::div(a, b, rnd);
    else if constexpr (OP == SQRT) return limbox::sqrt(a, rnd);
    else if constexpr (OP == MUL_U32) return limbox::mul_u32(a, b.d[0], rnd);
    else if constexpr (OP == DIV_U32) return limbox::div_u32(a, b.d[0], rnd);
    else if constexpr (OP == TRUNC) return limbox::trunc(a);
    else if constexpr (OP == CONVERT_NARROW)
        return F(limbox::Float<narrow_limbs<N>>(a, rnd));
    else if constexpr (OP == FROM_DOUBLE) return F(limbox::to_double(a), rnd);
    else if constexpr (OP == EXP) return limbox::exp(a, rnd);
    else if constexpr (OP == EXPM1) return limbox::expm1(a, rnd);
    else if constexpr (OP == LOG) return limbox::log(a, rnd);
    else if constexpr (OP == SIN) return limbox::sin(a, rnd);
    else if constexpr (OP == COS) return limbox::cos(a, rnd);
    else if constexpr (OP == TAN) return limbox::tan(a, rnd);
    else if constexpr (OP == SINH) return limbox::sinh(a, rnd);
    else if constexpr (OP == COSH) return limbox::cosh(a, rnd);
    else if constexpr (OP == ATAN2) return limbox::atan2(a, b, rnd);
    else if constexpr (OP == HYPOT) return limbox::hypot(a, b, rnd);
    else if constexpr (OP == POW) return limbox::pow(a, b, rnd);
    else if constexpr (OP == FMA) return limbox::fma(a, b, a, rnd);
    else if constexpr (OP == FMA_SQUARE) return limbox::fma(a, a, b, rnd);
    // c = -(a b) truncated: only the low half of the product survives.
    else if constexpr (OP == FMA_CANCEL) return limbox::fms(a, b, limbox::mul(a, b, limbox::Round::TowardZero), rnd);
    else if constexpr (OP == CBRT) return limbox::cbrt(a, rnd);
    else if constexpr (OP == FLOOR) return limbox::floor(a);
    else if constexpr (OP == CEIL) return limbox::ceil(a);
    else if constexpr (OP == ROUND) return limbox::round(a);
    else if constexpr (OP == ROUNDEVEN) return limbox::roundeven(a);
    else if constexpr (OP == FRAC) return limbox::frac(a);
    else if constexpr (OP == FMIN) return limbox::fmin(a, b);
    else if constexpr (OP == FMAX) return limbox::fmax(a, b);
    else if constexpr (OP == EXP2) return limbox::exp2(a, rnd);
    else if constexpr (OP == EXP10) return limbox::exp10(a, rnd);
    else if constexpr (OP == LOG2) return limbox::log2(a, rnd);
    else if constexpr (OP == LOG10) return limbox::log10(a, rnd);
    else if constexpr (OP == LOG1P) return limbox::log1p(a, rnd);
    else if constexpr (OP == TANH) return limbox::tanh(a, rnd);
    else if constexpr (OP == ASIN) return limbox::asin(a, rnd);
    else if constexpr (OP == ACOS) return limbox::acos(a, rnd);
    else if constexpr (OP == ASINH) return limbox::asinh(a, rnd);
    else if constexpr (OP == ACOSH) return limbox::acosh(a, rnd);
    else return limbox::atanh(a, rnd);
}
