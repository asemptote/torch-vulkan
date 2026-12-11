// axis T: f32=float f64=double i32=int i64=I64 f16=float bf16=float f16v=float bf16v=float
//
// out = op(a), strided. OP (specialization constant 0) is a UNARY_* code
// from opcodes.txt; parameters alpha, beta, gamma. Float math
// comes from _fmath.slang (GPU built-ins for float32, software for float64).
// f16 and bf16 read and write 16-bit tensors and compute as f32 does
// (_store16.slang). f16v and bf16v are f16 and bf16 on contiguous operands
// as four values per uint2 (launch.cpp picks them; p.n counts the
// vectors): one memory access per four values (M122).

#if defined(T_f16v)
#define T_f16 1
#define VEC4 1
#elif defined(T_bf16v)
#define T_bf16 1
#define VEC4 1
#endif
#if defined(VEC4)
#define T_f32 1
#include "_store16.slang"
#define OUT_T uint2
#define IN_T uint2
#elif defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
#define OUT_T S16
#define IN_T S16
#define LOAD(x) load16(x)
#define STORE(x) store16(x)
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
#ifdef VEC4
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        float4 x = load16x4(p.a[i]);
        p.out[i] = store16x4(float4(apply(x.x), apply(x.y), apply(x.z), apply(x.w)));
    }
#else
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        Offsets o = offsets(i);
        p.out[o.o] = STORE(apply(LOAD(p.a[o.a])));
    }
#endif
}
