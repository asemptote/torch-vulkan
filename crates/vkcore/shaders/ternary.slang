// axis T: f32=float f64=double i32=int i64=I64 f16=float bf16=float f16w=float bf16w=float
//
// Three-input element-wise ops, strided with broadcasting:
//   TERNARY_LERP:     a + w (b - a), w = c (or alpha with C_SCALAR);
//                     PyTorch's formula (b - (b - a)(1 - w) for |w| >= 0.5)
//   TERNARY_ADDCMUL:  a + alpha * b * c
//   TERNARY_ADDCDIV:  a + alpha * b / c
//   TERNARY_CLAMP:    min(max(a, b), c) with b / c absent per HAS_LO /
//                     HAS_HI; NaN in a propagates (floats)

// f16 and bf16 read and write 16-bit tensors and compute as f32 does
// (_store16.slang). f16w and bf16w are f16 and bf16 on contiguous operands,
// eight values per 16-byte access (uint4, two to a word; launch.cpp picks
// them, p.n counting the groups of eight): the same conversions and bits,
// an eighth of the accesses (M274).
#if defined(T_f16w)
#define T_f16 1
#define VEC8 1
#elif defined(T_bf16w)
#define T_bf16 1
#define VEC8 1
#endif
#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
#if defined(VEC8)
#define OUT_T uint4
#define A_T uint4
#define B_T uint4
#define C_T uint4
#else
#define OUT_T S16
#define A_T S16
#define B_T S16
#define C_T S16
#endif
#define LOAD(x) load16(x)
#define STORE(x) store16(x)
#else
#define OUT_T T
#define A_T T
#define B_T T
#define C_T T
#define LOAD(x) (x)
#define STORE(x) (x)
#endif
#include "_strided4.slang"

[vk::constant_id(0)] const int OP = TERNARY_LERP;
[vk::constant_id(1)] const int C_SCALAR = 0;
[vk::constant_id(2)] const int HAS_LO = 1;
[vk::constant_id(3)] const int HAS_HI = 1;

#if defined(T_f32) || defined(T_f64)
#define IS_FLOAT 1
T scalar() { return T(alpha()); }
#if defined(T_f32)
typedef uint TBITS;
#else
typedef uint64_t TBITS;
#endif
#else
T scalar() { return T(alpha_int()); }
#endif

T apply(T a, T b, T c)
{
    switch (OP)
    {
#ifdef IS_FLOAT
    case TERNARY_LERP: {
        T diff = b - a;
        return abs(c) < T(0.5) ? a + c * diff : b - diff * (T(1) - c);
    }
#endif
    case TERNARY_ADDCMUL: return a + scalar() * b * c;
    case TERNARY_ADDCDIV: return a + scalar() * b / c;
    case TERNARY_CLAMP: {
#ifdef IS_FLOAT
        if (isnan(a)) return a;
        if (HAS_LO != 0 && isnan(b)) return b;
        if (HAS_HI != 0 && isnan(c)) return c;
#endif
        T r = a;  // (comparisons, not max/min: x where it equals a bound, so -0 stays -0)
#ifdef IS_FLOAT
        // A select of a or a bound gets compiled into min/max (which return the
        // bound on ties, +0 for -0): a's bits plus a zero the compiler cannot
        // see (the scalar parameter, 0 for clamp) hide that it is a select of a.
        TBITS zero = bit_cast<TBITS>(scalar());
        // min(max(a, b), c): the upper bound applies to max(a, b) (b > c gives c)
        TBITS below = TBITS(0) - TBITS(HAS_LO != 0 && a < b ? 1 : 0);
        TBITS bits = (bit_cast<TBITS>(b) & below) | ((bit_cast<TBITS>(a) + zero) & ~below);
        TBITS above = TBITS(0) - TBITS(HAS_HI != 0 && bit_cast<T>(bits) > c ? 1 : 0);
        bits = (bit_cast<TBITS>(c) & above) | (bits & ~above);
        return bit_cast<T>(bits);
#else
        if (HAS_LO != 0 && r < b) r = b;
        if (HAS_HI != 0 && r > c) r = c;
#endif
        return r;
    }
    default: return a;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
#if defined(VEC8)
    const bool no_b = OP == TERNARY_CLAMP && HAS_LO == 0;
    const bool no_c = C_SCALAR != 0 || (OP == TERNARY_CLAMP && HAS_HI == 0);
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        uint4 aw = p.a[i], bw = uint4(0), cw = uint4(0), r = uint4(0);
        if (!no_b)
            bw = p.b[i];
        if (!no_c)
            cw = p.c[i];
        // One apply() in a loop over the eight halves (see unary.slang).
        for (int j = 0; j < 8; j++)
        {
            T a = LOAD(part16(aw[j >> 1], j));
            T b = no_b ? a : LOAD(part16(bw[j >> 1], j));
            T c = C_SCALAR != 0 ? scalar() : (no_c ? a : LOAD(part16(cw[j >> 1], j)));
            r[j >> 1] |= half16(STORE(apply(a, b, c)), j);
        }
        p.out[i] = r;
    }
#else
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        Offsets4 o = offsets4(i);
        T a = LOAD(p.a[o.a]);
        T b = (OP == TERNARY_CLAMP && HAS_LO == 0) ? a : LOAD(p.b[o.b]);
        T c = C_SCALAR != 0 ? scalar() : ((OP == TERNARY_CLAMP && HAS_HI == 0) ? a : LOAD(p.c[o.c]));
        p.out[o.o] = STORE(apply(a, b, c));
    }
#endif
}
