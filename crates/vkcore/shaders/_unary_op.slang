// The unary ops of shaders/unary.slang: unary_op(code, x) for a UNARY_* code
// (opcodes.txt). Shared with shaders/fused.slang, so a fused op gives the
// bits its own kernel gives. The including file defines T (and IS_FLOAT for
// float32 and float64, with _fmath.slang included), UBITS, and the op
// parameters alpha(), beta(), gamma() (alpha_int(), beta_int() for integer
// kernels).

#pragma once

[ForceInline]
T unary_op(int op, T x)
{
#if defined(IS_FLOAT)
    // sinh, cosh and tanh (correctly rounded, #54), and the tanh in mish and
    // gelu's tanh form, through one call: each call of these is inlined whole,
    // and a pipeline's compile time grows with the whole switch, whichever op
    // it runs (float64's took twice as long with a call per case, M148)
    if (op == UNARY_SINH || op == UNARY_COSH || op == UNARY_TANH || op == UNARY_MISH || op == UNARY_GELU_TANH)
    {
        T arg = x;
        if (op == UNARY_MISH)  // (log1p(e^x) overflows to x * tanh(inf) = x, as the CPU's)
            arg = m_log1p_cr(m_exp_cr(x));
        else if (op == UNARY_GELU_TANH)
            arg = LIT(0.7978845608028654) * (x + LIT(0.044715) * (x * x * x));  // (the CPU's order)
        T h = m_hyp_cr(arg, op == UNARY_SINH ? 0 : op == UNARY_COSH ? 1 : 2);
        if (op == UNARY_MISH) return x * h;
        if (op == UNARY_GELU_TANH) return T(0.5) * x * (T(1) + h);
        return h;
    }
#endif
    switch (op)
    {
    case UNARY_NEG: return -x;
    case UNARY_ABS: return abs(x);
#ifdef IS_FLOAT
    case UNARY_RELU: {
        // On the bits: drivers turn any `x < 0 ? 0 : x` (even with NaN checks
        // around it) into a max(), which drops NaN. Negative non-NaN values
        // become 0; NaN, -0.0 and the rest are kept, as on the CPU.
        UBITS bits = bit_cast<UBITS>(x);
        UBITS sign = UBITS(1) << (sizeof(UBITS) * 8 - 1);
        UBITS magnitude = bits & ~sign;
        UBITS inf_bits = bit_cast<UBITS>(m_inf());
        bool negative = (bits & sign) != UBITS(0) && magnitude != UBITS(0) && magnitude <= inf_bits;
        return negative ? T(0) : x;
    }
#else
    case UNARY_RELU: return x < T(0) ? T(0) : x;
#endif
    case UNARY_SQUARE: return x * x;
    case UNARY_SIGN: return T(sign(x));
#ifdef IS_FLOAT
    case UNARY_RECIPROCAL: return m_div(T(1), x);  // (correctly rounded, as the CPU's)
    case UNARY_SQRT: return m_sqrt(x);  // (correctly rounded, as the CPU's)
    case UNARY_RSQRT: return m_div(T(1), m_sqrt(x));  // (as the CPU's 1 / sqrt(x))
    case UNARY_FLOOR: return floor(x);
    case UNARY_CEIL: return ceil(x);
    case UNARY_TRUNC: return trunc(x);
    case UNARY_ROUND: return m_round_even(x);
    case UNARY_FRAC: return x - trunc(x);
    case UNARY_EXP: return m_exp_cr(x);  // (correctly rounded, #54)
    case UNARY_LOG: return m_log_cr(x);
    case UNARY_SIN: return m_trig_cr(x, 0);  // (float32 correctly rounded, M213)
    case UNARY_COS: return m_trig_cr(x, 1);
    case UNARY_SIGMOID: return m_sigmoid(x);
    case UNARY_EXP2: return m_exp2_cr(x);
    case UNARY_LOG2: return m_log2_cr(x);
    case UNARY_TAN: return m_tan_cr(x);  // (float32 correctly rounded, M215)
    case UNARY_ASIN: return m_acs_cr(x, 0);  // (float32 correctly rounded, M217)
    case UNARY_ACOS: return m_acs_cr(x, 1);
    case UNARY_ATAN: return m_atan_cr(x);  // (float32 correctly rounded, M216)
    case UNARY_ASINH: return m_ahyp_cr(x, 0);  // (float32 correctly rounded, M212)
    case UNARY_ACOSH: return m_ahyp_cr(x, 1);
    case UNARY_ATANH: return m_ahyp_cr(x, 2);
    case UNARY_LOG10: return m_log10_cr(x);
    case UNARY_LOG1P: return m_log1p_cr(x);
    case UNARY_EXPM1: return m_expm1_cr(x);
    case UNARY_ERF: return m_erf_cr(x);
    case UNARY_ERFC: return m_erfc_cr(x);  // (correctly rounded, M209)
    case UNARY_ERFINV: return m_erfinv(x);
    case UNARY_LGAMMA: return m_lgamma(x);
    case UNARY_DIGAMMA: return m_digamma(x);
    case UNARY_SINC: return m_sinc(x);
    // (activations as the CPU's formulas, #54: x / (1 + e^-x) and the rest.
    // silu and gelu use the ~1-ulp exp and erf, since the CPU's SLEEF exp and
    // polynomial erf aren't correctly rounded either (M286); softplus keeps
    // the exp and log1p ops' correctly rounded functions; mish and gelu's
    // tanh form are above)
    case UNARY_SILU: return m_div(x, T(1) + m_exp(-x));
    case UNARY_GELU: return T(0.5) * x * (T(1) + m_erf(x * LIT(0.7071067811865476)));
    case UNARY_LOG_SIGMOID: return -m_softplus(-x);
    case UNARY_SOFTPLUS: {  // beta = alpha, threshold = beta
        T b = T(alpha()), bx = b * x;
        return bx > T(beta()) ? x : m_div(m_log1p_cr(m_exp_cr(bx)), b);  // (the CPU's formula)
    }
    case UNARY_ELU:  // alpha, scale = beta, input_scale = gamma
        return x > T(0) ? T(beta()) * x : T(beta()) * T(alpha()) * m_expm1_cr(x * T(gamma()));
    case UNARY_LOGIT: {  // eps = alpha, applied when gamma != 0
        if (isnan(x)) return x;  // explicit: float64 comparisons with NaN are not trusted to be false
        T z = x;
        if (T(gamma()) != T(0)) z = z < T(alpha()) ? T(alpha()) : (z > T(1) - T(alpha()) ? T(1) - T(alpha()) : z);  // NaN stays
        return m_log_cr(m_div(z, T(1) - z));
    }
    case UNARY_HARDTANH:
        // (NaN tested first: NVIDIA's compiler turns these selects into
        // min/max, which return the bound for NaN)
        return isnan(x) ? x : (x < T(alpha()) ? T(alpha()) : (x > T(beta()) ? T(beta()) : x));
    case UNARY_HARDSWISH: return isnan(x) ? x : x * min(max(x + T(3), T(0)), T(6)) / T(6);
    case UNARY_HARDSIGMOID: return isnan(x) ? x : min(max(x + T(3), T(0)), T(6)) / T(6);
    case UNARY_LEAKY_RELU: return x > T(0) ? x : x * T(alpha());
    case UNARY_SOFTSHRINK: {
        T l = T(alpha());
        // x * 0 keeps NaN and the sign of zero; the 0 is gamma() (unset, 0), as a literal 0 gets folded
        return x > l ? x - l : (x < -l ? x + l : x * T(gamma()));
    }
    case UNARY_HARDSHRINK: return (x >= -T(alpha()) && x <= T(alpha())) ? T(0) : x;  // NaN stays
    case UNARY_THRESHOLD: return x <= T(alpha()) ? T(beta()) : x;  // NaN stays
    case UNARY_NAN_TO_NUM: {  // nan, posinf, neginf
        if (isnan(x)) return T(alpha());
        if (isinf(x)) return x > T(0) ? T(beta()) : T(gamma());
        return x;
    }
    // NaN propagates; x itself where it equals a bound, so -0 stays -0, as the
    // CPU's std::max/min. (Masks on the bits: selects of this shape, even on
    // bit patterns, get compiled into min/max, which return the bound on ties.)
    case UNARY_CLAMP: {
        if (isnan(x)) return x;
        T lo = T(alpha()), hi = T(beta());
        // min(max(x, lo), hi): the upper bound applies to max(x, lo) (lo > hi gives hi)
        // (x's bits plus a zero the compiler cannot see, gamma = 0, hide the
        // select of x: see ternary.slang's clamp)
        UBITS zero = bit_cast<UBITS>(T(gamma()));
        UBITS below = UBITS(0) - UBITS(x < lo ? 1 : 0);
        UBITS r = (bit_cast<UBITS>(lo) & below) | ((bit_cast<UBITS>(x) + zero) & ~below);
        UBITS above = UBITS(0) - UBITS(bit_cast<T>(r) > hi ? 1 : 0);
        return bit_cast<T>((bit_cast<UBITS>(hi) & above) | (r & ~above));
    }
#else
    case UNARY_CLAMP: return min(max(x, T(alpha_int())), T(beta_int()));
    case UNARY_BITWISE_NOT: return ~x;
#endif
    default: return x;
    }
}
