// Operations under test, evaluated identically on the host and on the GPU.
#pragma once

#include <limbox/limbox.hpp>

enum Op {
    // Arithmetic: must match MPFR bit for bit in every rounding mode.
    ADD, SUB, MUL, SQR, DIV, SQRT, MUL_U32, DIV_U32, TRUNC, CONVERT_NARROW, FROM_DOUBLE,
    // Elementary functions: compared with MPFR in round to nearest.
    EXP, EXPM1, LOG, SIN, COS, TAN, SINH, COSH, ATAN2, HYPOT, POW,
    OP_COUNT
};
inline constexpr int FIRST_FUNCTION = EXP;

inline const char* op_name(int op) {
    static const char* names[OP_COUNT] = {
        "add", "sub", "mul", "sqr", "div", "sqrt", "mul_u32", "div_u32", "trunc", "narrow", "from_double",
        "exp", "expm1", "log", "sin", "cos", "tan", "sinh", "cosh", "atan2", "hypot", "pow"};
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
    else return limbox::pow(a, b, rnd);
}
