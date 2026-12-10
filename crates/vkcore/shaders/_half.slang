// float -> float16 with round-to-nearest-even, done on the bits: Vulkan
// leaves the rounding of OpFConvert to half up to the driver, and PyTorch
// rounds to nearest even.

#pragma once

uint f16_bits_rne32(float f)
{
    // Without branches (as f32_from_f16_bits below): both roundings are
    // computed on the bits and one selected (M122; the normal case as
    // F. Giesen's float_to_half_fast3_rtne).
    // - Normal halves: the exponent rebiased, then the 13 dropped bits
    //   rounded to nearest even on the integer (0xfff plus the kept part's
    //   lowest bit), a carry running into the exponent: 65520 and up become
    //   inf (0x7c00), as they should.
    // - Subnormal halves and zero (|f| < 2^-14): the float32 mantissa with
    //   its leading 1, shifted right by s = 126 - e (at most 31: below
    //   2^-25 everything rounds to 0), rounded to nearest even the same way.
    // - 65536 and up: inf; NaN: the quiet NaN 0x7e00.
    uint x = bit_cast<uint>(f);
    uint sign = (x >> 16) & 0x8000u;
    uint ax = x & 0x7fffffffu;
    uint normal = (ax + 0xc8000fffu + ((ax >> 13) & 1u)) >> 13;  // (0xc8000000: (15 - 127) << 23)
    uint s = min(126u - min(ax >> 23, 126u), 31u);
    uint mant = (ax & 0x7fffffu) | 0x800000u;
    uint subnormal = (mant + ((1u << s) >> 1) - 1u + ((mant >> s) & 1u)) >> s;
    uint q = select(ax < 0x38800000u, subnormal, normal);
    q = select(ax >= 0x47800000u, select(ax > 0x7f800000u, 0x7e00u, 0x7c00u), q);
    return sign | q;
}

// (the same as a 16-bit value)
uint16_t f16_bits_rne(float f)
{
    return uint16_t(f16_bits_rne32(f));
}

half to_half(float f)
{
    return bit_cast<half>(f16_bits_rne(f));
}

// float16 bits -> float, on the bits: exact without the GPU's conversion,
// whose handling of float16 denormals (shaderDenormPreserveFloat16, not
// requested by vkcore) is the driver's choice. A denormal h = m 2^-24 is a
// normal float32, and so is m * 2^-24.
float f32_from_f16_bits(uint h)
{
    // (without branches, M81: both results computed, one selected; a
    // select in place of the branches halved float16 batch norm on the L40S)
    uint sign = (h & 0x8000u) << 16;
    uint e = (h >> 10) & 0x1fu;
    uint m = h & 0x3ffu;
    uint normal = sign | ((e + select(e == 31u, 224u, 112u)) << 23) | (m << 13);  // inf, NaN: payload kept
    uint subnormal = bit_cast<uint>(float(m) * 5.9604644775390625e-8f) | sign;  // (2^-24)
    return bit_cast<float>(select(e == 0u, subnormal, normal));
}
