// axis T: f32=float f64=double i32=int i64=I64 f16=float bf16=float f16v=float bf16v=float f32v=float f16w=float bf16w=float
//
// out = op(a), strided. OP (specialization constant 0) is a UNARY_* code
// from opcodes.txt; parameters alpha, beta, gamma. Float math
// comes from _fmath.slang (GPU built-ins for float32, software for float64).
// f16 and bf16 read and write 16-bit tensors and compute as f32 does
// (_store16.slang). f16v and bf16v are f16 and bf16 on contiguous operands,
// four values per access (launch.cpp picks them; p.n counts the groups of
// four): the same conversions and bits, a quarter of the accesses (M243).
// f16w and bf16w take eight 16-bit values per 16-byte access (uint4, two to
// a word), f32v four float32 values (float4): the same bits again (M264).

#if defined(T_f16v)
#define T_f16 1
#define VEC4 1
#elif defined(T_bf16v)
#define T_bf16 1
#define VEC4 1
#elif defined(T_f32v)
#define T_f32 1
#define VEC4 1
#define F32V 1
#elif defined(T_f16w)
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
#define IN_T uint4
#elif defined(VEC4)
#define OUT_T vector<S16, 4>
#define IN_T vector<S16, 4>
#else
#define OUT_T S16
#define IN_T S16
#endif
#define LOAD(x) load16(x)
#define STORE(x) store16(x)
#elif defined(F32V)
#define OUT_T float4
#define IN_T float4
#define LOAD(x) (x)
#define STORE(x) (x)
#else
#define OUT_T T
#define IN_T T
#define LOAD(x) (x)
#define STORE(x) (x)
#endif
#include "_strided.slang"

[vk::constant_id(0)]
const int OP = UNARY_NEG;

#if defined(T_f32) || defined(T_f64)
#define IS_FLOAT 1
#include "_fmath.slang"
#endif

#include "_unary_op.slang"

T apply(T x) { return unary_op(OP, x); }

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
#if defined(VEC8)
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        // One apply() in a loop over the eight halves: unrolled copies of
        // apply's whole op switch make slangc take minutes and gigabytes.
        uint4 x = p.a[i], r = uint4(0);
        for (int j = 0; j < 8; j++)
            r[j >> 1] |= half16(STORE(apply(LOAD(part16(x[j >> 1], j)))), j);
        p.out[i] = r;
    }
#elif defined(F32V)
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        float4 x = p.a[i], r;
        for (int k = 0; k < 4; k++)  // one apply(), as for VEC8
            r[k] = apply(x[k]);
        p.out[i] = r;
    }
#elif defined(VEC4)
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        IN_T x = p.a[i];
        p.out[i] = OUT_T(STORE(apply(LOAD(x.x))), STORE(apply(LOAD(x.y))), STORE(apply(LOAD(x.z))),
                         STORE(apply(LOAD(x.w))));
    }
#else
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        Offsets o = offsets(i);
        p.out[o.o] = STORE(apply(LOAD(p.a[o.a])));
    }
#endif
}
