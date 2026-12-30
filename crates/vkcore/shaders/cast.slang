// axis SRC: f32=float f64=double i32=int i64=I64 b8=uint8_t c64=float2 c128=double2 u8=uint8_t i8=int8_t i16=int16_t f16=half bf16=uint16_t
// axis DST: f32=float f64=double i32=int i64=I64 b8=uint8_t c64=float2 c128=double2 u8=uint8_t i8=int8_t i16=int16_t f16=half bf16=uint16_t
// skip: SRC=f32 DST=f32
// skip: SRC=f64 DST=f64
// skip: SRC=i32 DST=i32
// skip: SRC=i64 DST=i64
// skip: SRC=b8 DST=b8
// skip: SRC=c64 DST=c64
// skip: SRC=c128 DST=c128
// skip: SRC=u8 DST=u8
// skip: SRC=i8 DST=i8
// skip: SRC=i16 DST=i16
// skip: SRC=f16 DST=f16
// skip: SRC=bf16 DST=bf16
//
// out = DST(a), strided, between dtypes (same-dtype copies use move.slang).
// Conversion to bool maps nonzero to 1; complex to real keeps the real part
// (as PyTorch does, with a warning on its side); real to complex sets the
// imaginary part to 0. bfloat16 is stored as its 16 bits; both 16-bit float
// types are converted through float with round-to-nearest-even.
//
// Conversions between float types never depend on the device's handling of
// denormals: values that are (or come from, or round to) float32 or float16
// denormals are converted on their bits. Without shaderDenormPreserveFloat32
// (NVIDIA's drivers) vkcore strips the kernels' DenormPreserve modes and the
// GPU's own conversions flush them to zero (issue #126: float8_e8m0fnu's
// 2^-127 cast to float64 as 0).

#if defined(SRC_f64) || defined(SRC_c128) || defined(DST_f64) || defined(DST_c128)
#define I64_DOUBLE 1  // (int64 <-> double conversions: float64 kernels only)
#endif
#include "_int64.slang"  // (the i64 variants' type: _int64.slang)
#define OUT_T DST
#define IN_T SRC
#include "_strided.slang"

// The value types: bfloat16 and float16 are handled as float.
#if defined(SRC_bf16)
typedef float SV;
SV load(SRC x) { return bit_cast<float>(uint(x) << 16); }
#elif defined(SRC_f16)
#include "_half.slang"
typedef float SV;
SV load(SRC x) { return f32_from_f16_bits(uint(bit_cast<uint16_t>(x))); }
#else
typedef SRC SV;
SV load(SRC x) { return x; }
#endif

#if defined(DST_f16)
#include "_half.slang"  // (pragma once)
typedef float DV;
DST store(float f) { return narrow_f16(f); }
#elif defined(DST_bf16)
typedef float DV;
DST store(float f)
{
    uint u = bit_cast<uint>(f);
    if (isnan(f)) return uint16_t(0x7fc0);
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return uint16_t(u >> 16);
}
#else
typedef DST DV;
DST store(DV x) { return x; }
#endif

#if defined(SRC_c64) || defined(SRC_c128)
#define SRC_COMPLEX 1
#endif
#if defined(DST_c64)
#define DST_PART float
#elif defined(DST_c128)
#define DST_PART double
#endif

#if (defined(DST_f64) || defined(DST_c128)) && (defined(SRC_f32) || defined(SRC_bf16) || defined(SRC_f16) || defined(SRC_c64))
// float to double keeping a NaN's sign and payload (shifted up, quiet bit
// set), as x86 does: NVIDIA's conversion returns a canonical NaN. Zero and
// denormals on the bits: x = m 2^-149 with m < 2^23, exact as a float64
// product.
double widen(float x)
{
    uint u = bit_cast<uint>(x);
    if ((u & 0x7f800000u) == 0u)
    {
        double v = double(u & 0x7fffffu) * bit_cast<double>(uint64_t(1023 - 149) << 52);
        return (u >> 31) != 0u ? -v : v;
    }
    if (!isnan(x)) return double(x);
    return bit_cast<double>((uint64_t(u >> 31) << 63) | 0x7FF8000000000000ull | (uint64_t(u & 0x7fffffu) << 29));
}
#define TO_WIDE(v) widen(float(v))
#endif

#if (defined(SRC_f64) || defined(SRC_c128)) && (defined(DST_f32) || defined(DST_c64) || defined(DST_f16) || defined(DST_bf16))
// double to float. Below float32's smallest normal 2^-126 (results zero or
// denormal) on the bits: |x| 2^149, exact, rounded to the nearest integer,
// ties to even, by adding and subtracting 2^52 (whose ulp is 1); the result
// 2^23 is the smallest normal's bits, also right. (16-bit results then
// round this float again, as the CPU's double -> float -> half does.)
float narrow(double x)
{
    uint64_t u = bit_cast<uint64_t>(x);
    uint sign = uint(u >> 32) & 0x80000000u;
    if (isnan(x))  // (as x86: the sign and the payload's top bits kept, quiet bit set)
        return bit_cast<float>(sign | 0x7fc00000u | uint((u >> 29) & 0x7fffffull));
    double a = abs(x);
    if (!(a < 1.1754943508222875e-38l))
        return float(x);
    double s = a * bit_cast<double>(uint64_t(1023 + 149) << 52);
    uint m = uint((s + 4503599627370496.0l) - 4503599627370496.0l);
    return bit_cast<float>(sign | m);
}
#define TO_NARROW(v) narrow(v)
#endif

// The low 32 bits of float x truncated to int64, as the CPU converts: |x| <
// 2^31 directly; up to 2^63 from the mantissa shifted into place (the
// magnitude's low word, negated for x < 0); beyond, and NaN, int64's
// "indefinite" value 0x8000000000000000, whose low word is 0.
int wrap32(float x)
{
    float a = abs(x);
    if (a < 2147483648.0f)
        return int(x);
    if (!(a < 9.223372036854775808e18f))
        return 0;
    uint bits = asuint(a);
    uint sh = ((bits >> 23) & 0xffu) - 150u;  // a = m 2^sh, 24-bit m, sh >= 8 here
    uint low = sh >= 32u ? 0u : ((bits & 0x7fffffu) | 0x800000u) << sh;
    return x < 0.0f ? -int(low) : int(low);
}

// float x truncated to int32 as the CPU converts to int16 (through int32,
// not int64): out of range, and NaN, int32's "indefinite" 0x80000000, whose
// low 16 bits are 0.
int trunc32(float x)
{
    return abs(x) < 2147483648.0f ? int(x) : 0;
}

// float x truncated to int32 as the CPU converts (x86's cvttss2si): out of
// range, and NaN, int32's "indefinite" value, int32 min.
int indef32(float x)
{
    return abs(x) < 2147483648.0f ? int(x) : int(0x80000000u);
}

#if defined(SRC_i64) || defined(DST_i64)
// Conversions to and from int64 (I64, two words), as the CPU's static_casts:
// narrower integers keep the low bits, floats round to nearest (int64 ->
// float) or truncate (float -> int64; out of range and NaN give int64 min).
DV convert_i64(SV x)
{
#if defined(SRC_i64) && defined(DST_i64)
    return x;
#elif defined(SRC_i64) && defined(DST_b8)
    return i64_nonzero(x) ? uint8_t(1) : uint8_t(0);
#elif defined(SRC_i64) && (defined(DST_u8) || defined(DST_i8) || defined(DST_i16) || defined(DST_i32))
    return DV(i64_low(x));
#elif defined(SRC_i64) && (defined(DST_f32) || defined(DST_f16) || defined(DST_bf16))
    return i64_to_float(x);
#elif defined(SRC_i64) && defined(DST_f64)
    return i64_to_double(x);
#elif defined(SRC_i64) && defined(DST_c64)
    return DV(i64_to_float(x), 0.0f);
#elif defined(SRC_i64) && defined(DST_c128)
    return DV(i64_to_double(x), 0.0l);
#elif defined(SRC_b8)
    return I64(x != SV(0) ? 1 : 0);  // (any nonzero byte is true)
#elif defined(SRC_u8)
    return I64(uint(x), 0u);
#elif defined(SRC_i8) || defined(SRC_i16) || defined(SRC_i32)
    return I64(int(x));
#elif defined(SRC_f32) || defined(SRC_f16) || defined(SRC_bf16)
    return i64_from_float(float(x));
#elif defined(SRC_f64)
    return i64_from_double(x);
#elif defined(SRC_c64)
    return i64_from_float(x.x);
#else  // SRC_c128
    return i64_from_double(x.x);
#endif
}
#endif

DV convert(SV x)
{
#if defined(SRC_i64) || defined(DST_i64)
    return convert_i64(x);
#else
#if defined(SRC_b8)
    x = x != SV(0) ? SV(1) : SV(0);  // any nonzero byte is true (as on the CPU)
#endif
#if defined(DST_b8)
#ifdef SRC_COMPLEX
    return (x.x != 0 || x.y != 0) ? uint8_t(1) : uint8_t(0);
#else
    return x != SV(0) ? uint8_t(1) : uint8_t(0);
#endif
#elif defined(DST_u8) || defined(DST_i8) || defined(DST_i16)
    // As the CPU, through int64, so out-of-range values wrap (e.g. -3.0 ->
    // 253): only the int64's low word matters, which wrap32 forms without
    // 64-bit integers (Mali GPUs lack them; float64 sources keep them).
    // (Half through float: Intel's UHD 620 driver saturated half -> int64 at
    // 127, e.g. 178.6 -> 127 as uint8; lavapipe and NVIDIA wrap as the CPU.)
#if defined(SRC_f64) && defined(DST_i16)
    return DV(abs(x) < 2147483648.0l ? int(x) : 0);  // (through int32, as float sources)
#elif defined(SRC_f64)
    return DV(abs(x) < 9.223372036854775808e18l ? int64_t(x) : int64_t(0));  // (int64's indefinite: low bits 0)
#elif defined(SRC_c128) && defined(DST_i16)
    return DV(abs(x.x) < 2147483648.0l ? int(x.x) : 0);
#elif defined(SRC_c128)
    return DV(abs(x.x) < 9.223372036854775808e18l ? int64_t(x.x) : int64_t(0));
#elif defined(SRC_COMPLEX) && defined(DST_i16)
    return DV(trunc32(x.x));
#elif defined(SRC_COMPLEX)
    return DV(wrap32(x.x));
#elif (defined(SRC_f32) || defined(SRC_f16) || defined(SRC_bf16)) && defined(DST_i16)
    return DV(trunc32(float(x)));
#elif defined(SRC_f32) || defined(SRC_f16) || defined(SRC_bf16)
    return DV(wrap32(float(x)));
#else
    return DV(int(x));  // (integer sources fit)
#endif
#elif defined(DST_i32) && defined(SRC_f64)
    // (as the CPU: out of range, and NaN, int32 min; GPUs saturate)
    return abs(x) < 2147483648.0l ? DV(int(x)) : DV(int(0x80000000u));
#elif defined(DST_i32) && defined(SRC_c128)
    return abs(x.x) < 2147483648.0l ? DV(int(x.x)) : DV(int(0x80000000u));
#elif defined(DST_i32) && defined(SRC_COMPLEX)
    return DV(indef32(x.x));
#elif defined(DST_i32) && (defined(SRC_f32) || defined(SRC_f16) || defined(SRC_bf16))
    return DV(indef32(float(x)));
#elif defined(DST_PART) && defined(TO_WIDE)
#ifdef SRC_COMPLEX
    return DV(TO_WIDE(x.x), TO_WIDE(x.y));
#else
    return DV(TO_WIDE(x), DST_PART(0));
#endif
#elif defined(DST_PART) && defined(TO_NARROW)
#ifdef SRC_COMPLEX
    return DV(TO_NARROW(x.x), TO_NARROW(x.y));
#else
    return DV(TO_NARROW(x), DST_PART(0));
#endif
#elif defined(DST_PART)
#ifdef SRC_COMPLEX
    return DV(DST_PART(x.x), DST_PART(x.y));
#else
    return DV(DST_PART(x), DST_PART(0));
#endif
#elif defined(TO_NARROW)
#ifdef SRC_COMPLEX
    return DV(TO_NARROW(x.x));
#else
    return DV(TO_NARROW(x));
#endif
#elif defined(TO_WIDE)
#ifdef SRC_COMPLEX
    return DV(TO_WIDE(x.x));
#else
    return DV(TO_WIDE(x));
#endif
#else
#ifdef SRC_COMPLEX
    return DV(x.x);
#else
    return DV(x);
#endif
#endif
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    for (uint i = id.x; i < p.n; i += p.stride)
    {
        Offsets o = offsets(i);
        p.out[o.o] = store(convert(load(p.a[o.a])));
    }
}
