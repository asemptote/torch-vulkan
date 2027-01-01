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

#if defined(T_f16) || defined(T_f16a) || defined(T_f16b)
#include "_half.slang"
typedef half S16;
float load16(S16 x) { return widen_f16(x); }  // (the GPU's conversion where it keeps denormals, M173)
S16 store16(float f) { return narrow_f16(f); }  // (the GPU's conversion where it rounds to nearest even, M174)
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

#if defined(T_f16) || defined(T_bf16) || defined(T_f16a) || defined(T_bf16a) || defined(T_f16b) || defined(T_bf16b)
// The two 16-bit values of a 32-bit word (the lower address's in the low
// half), and two values into one word: eight values per 16-byte access
// (unary.slang's and binary.slang's f16w and bf16w, M264)
S16 lo16(uint w) { return bit_cast<S16>(uint16_t(w & 0xffffu)); }
S16 hi16(uint w) { return bit_cast<S16>(uint16_t(w >> 16)); }
uint pack2(S16 lo, S16 hi) { return uint(bit_cast<uint16_t>(lo)) | (uint(bit_cast<uint16_t>(hi)) << 16); }
#endif
