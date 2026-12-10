// 16-bit storage for element-wise kernels that compute in float32: the f16
// and bf16 values of unary.slang's and binary.slang's T axis (and binary's
// f16a, bf16a, f16b, bf16b: one 16-bit operand). Those kernels
// define T_f32 too, so their maths is exactly the float32 kernel's; only the
// loads and stores differ. The conversions are cast.slang's: float16 on its
// bits (denormals included, as _half.slang), bfloat16 as its top 16 bits,
// rounded to nearest even, NaN as 0x7fc0. So a 16-bit op gives the bits the
// float32 kernel between a widening and a narrowing cast gave (#134), in one
// launch rather than three or four.

#pragma once

#if defined(VEC4) && defined(T_f16)
#include "_half.slang"
#elif defined(VEC4)
#elif defined(T_f16) || defined(T_f16a) || defined(T_f16b)
#include "_half.slang"
typedef half S16;
float load16(S16 x) { return f32_from_f16_bits(uint(bit_cast<uint16_t>(x))); }
S16 store16(float f) { return to_half(f); }
#elif defined(T_bf16) || defined(T_bf16a) || defined(T_bf16b)
typedef uint16_t S16;
float load16(S16 x) { return bit_cast<float>(uint(x) << 16); }
S16 store16(float f)
{
    uint u = bit_cast<uint>(f);
    if (isnan(f)) return uint16_t(0x7fc0);
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return uint16_t(u >> 16);
}
#endif

#if defined(VEC4)
// The vector kernels (unary's and binary's f16v, bf16v: four 16-bit values
// per uint2, M122) convert on 32-bit words, with no 16-bit types: the same
// bits as load16 and store16.
#if defined(T_f16)
float load16_bits(uint h) { return f32_from_f16_bits(h & 0xffffu); }
uint store16_bits(float f) { return f16_bits_rne32(f); }
#else
float load16_bits(uint h) { return bit_cast<float>(h << 16); }
uint store16_bits(float f)
{
    uint u = bit_cast<uint>(f);
    return select(isnan(f), 0x7fc0u, (u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#endif

// Four 16-bit values (lowest address first) widened, and narrowed back.
float4 load16x4(uint2 v)
{
    return float4(load16_bits(v.x), load16_bits(v.x >> 16), load16_bits(v.y), load16_bits(v.y >> 16));
}
uint2 store16x4(float4 f)
{
    return uint2(store16_bits(f.x) | (store16_bits(f.y) << 16), store16_bits(f.z) | (store16_bits(f.w) << 16));
}
#endif
