// axis P: h2f=float b2f=float f2h=float f2b=float
//
// cast.slang's float16/bfloat16 <-> float32 conversions (h2f: float16 to
// float32, b2f: bfloat16 to float32, f2h and f2b back) on one contiguous run,
// several values per access: to float32, four (the 16-bit side as a uint2,
// two to a word, 8-byte aligned; the float32 side as one float4, 16-byte
// aligned: one 16-byte store a thread, as a copy makes, where two float4s a
// thread measured slower); from float32, eight (two float4s in, one uint4
// out, both 16-byte aligned). launch.cpp picks them; p.n counts the groups.
// The same conversions (_cast.slang) and bits (M274).

#if defined(P_h2f)
#define SRC half
#define SRC_f16 1
#define DST float
#define DST_f32 1
#elif defined(P_b2f)
#define SRC uint16_t
#define SRC_bf16 1
#define DST float
#define DST_f32 1
#elif defined(P_f2h)
#define SRC float
#define SRC_f32 1
#define DST half
#define DST_f16 1
#else
#define SRC float
#define SRC_f32 1
#define DST uint16_t
#define DST_bf16 1
#endif
#include "_int64.slang"
#if defined(SRC_f32)
#define OUT_T uint4
#define IN_T float4
#else
#define OUT_T float4
#define IN_T uint2
#endif
#include "_strided.slang"
#include "_cast.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    for (uint i = id.x; i < p.n; i += p.stride)
    {
#if defined(SRC_f32)
        float4 x0 = p.a[2 * i], x1 = p.a[2 * i + 1];
        uint4 r = uint4(0);
        for (int j = 0; j < 8; j++)
        {
            DST v = store(convert(load(j < 4 ? x0[j] : x1[j - 4])));
            r[j >> 1] |= uint(bit_cast<uint16_t>(v)) << ((j & 1) * 16);
        }
        p.out[i] = r;
#else
        uint2 x = p.a[i];
        float4 r;
        for (int j = 0; j < 4; j++)
        {
            SRC s = bit_cast<SRC>(uint16_t((x[j >> 1] >> ((j & 1) * 16)) & 0xffffu));
            r[j] = store(convert(load(s)));
        }
        p.out[i] = r;
#endif
    }
}
