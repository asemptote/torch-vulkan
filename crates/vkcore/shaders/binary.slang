// axis T: f32=float f64=double i32=int i64=I64 f16=float bf16=float f16a=float bf16a=float f16b=float bf16b=float f16v=float bf16v=float f32v=float f16w=float bf16w=float
//
// out = op(a, b), strided with broadcasting. OP is a BINARY_* code; float
// math comes from _fmath.slang (GPU built-ins for float32, software for
// float64), and float fmod/remainder are exact. B_SCALAR replaces b with the
// scalar parameter alpha. With a tensor b, add/sub multiply b by alpha
// (torch.add(a, b, alpha=...)); with a scalar b the host folds alpha into it.
// f16 and bf16 read and write 16-bit tensors and compute as f32 does
// (_store16.slang). f16a and bf16a read a 16-bit a with b and out float32,
// f16b and bf16b a 16-bit b (mixed-dtype ops, as autocast makes): float32
// ops on the 16-bit operand widened, in one launch. f16v and bf16v are f16
// and bf16 on contiguous operands, four values per access (launch.cpp picks
// them; p.n counts the groups of four; b contiguous or a scalar): the same
// conversions and bits, a quarter of the accesses (M243).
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
#define LOAD_A(x) load16(x)
#define LOAD_B(x) load16(x)
#define STORE(x) store16(x)
#elif defined(T_f16a) || defined(T_bf16a) || defined(T_f16b) || defined(T_bf16b)
#define T_f32 1
#include "_store16.slang"
#define OUT_T float
#if defined(T_f16a) || defined(T_bf16a)
#define IN_T S16
#define B_T float
#define LOAD_A(x) load16(x)
#define LOAD_B(x) (x)
#else
#define IN_T float
#define B_T S16
#define LOAD_A(x) (x)
#define LOAD_B(x) load16(x)
#endif
#define STORE(x) (x)
#elif defined(F32V)
#define OUT_T float4
#define IN_T float4
#define LOAD_A(x) (x)
#define LOAD_B(x) (x)
#define STORE(x) (x)
#else
#define OUT_T T
#define IN_T T
#define LOAD_A(x) (x)
#define LOAD_B(x) (x)
#define STORE(x) (x)
#endif
#include "_strided.slang"

[vk::constant_id(0)]
const int OP = BINARY_ADD;
[vk::constant_id(1)]
const int B_SCALAR = 0;

#if defined(T_f32) || defined(T_f64)
#define IS_FLOAT 1
#include "_fmath.slang"
T scalar() { return T(alpha()); }

#else
T scalar() { return T(alpha_int()); }
#endif

#include "_binary_op.slang"

T apply(T a, T b) { return binary_op(OP, a, b); }

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
#if defined(VEC8)
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        uint4 a = p.a[i], bw = uint4(0), r;
        if (B_SCALAR == 0)
            bw = p.b[i];
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            float b0 = B_SCALAR != 0 ? scalar() : LOAD_B(lo16(bw[k]));
            float b1 = B_SCALAR != 0 ? scalar() : LOAD_B(hi16(bw[k]));
            r[k] = pack2(STORE(apply(LOAD_A(lo16(a[k])), b0)), STORE(apply(LOAD_A(hi16(a[k])), b1)));
        }
        p.out[i] = r;
    }
#elif defined(VEC4)
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        IN_T a = p.a[i];
        float4 b = float4(scalar());
        if (B_SCALAR == 0)
        {
            B_T v = p.b[i];
            b = float4(LOAD_B(v.x), LOAD_B(v.y), LOAD_B(v.z), LOAD_B(v.w));
        }
        p.out[i] = OUT_T(STORE(apply(LOAD_A(a.x), b.x)), STORE(apply(LOAD_A(a.y), b.y)),
                         STORE(apply(LOAD_A(a.z), b.z)), STORE(apply(LOAD_A(a.w), b.w)));
    }
#else
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        Offsets o = offsets(i);
        T b = B_SCALAR != 0 ? scalar() : LOAD_B(p.b[o.b]);
        p.out[o.o] = STORE(apply(LOAD_A(p.a[o.a]), b));
    }
#endif
}
