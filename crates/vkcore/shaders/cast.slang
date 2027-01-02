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
#include "_cast.slang"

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
