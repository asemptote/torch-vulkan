// float -> float16 with round-to-nearest-even, done on the bits: Vulkan
// leaves the rounding of OpFConvert to half up to the driver, and PyTorch
// rounds to nearest even.

#pragma once

uint16_t f16_bits_rne(float f)
{
    // Without branches (M81): both the normal and the subnormal result are
    // computed and one is selected, so a kernel's loops stay free of
    // divergent control flow. The bits are the branching version's.
    uint x = bit_cast<uint>(f);
    uint sign = (x >> 16) & 0x8000u;
    uint ax = x & 0x7fffffffu;
    uint e = ax >> 23;
    bool normal = ax >= 0x38800000u;
    // normal half: q = (e - 112) 2^10 + mant 2^-13, remainder in 13 bits;
    // subnormal (or zero): units of 2^-24, shift 126 - e (14 to 24; 25 and
    // above round to zero, and 25 gives that without an oversized shift)
    uint mant = ax & 0x7fffffu;
    uint sh = select(normal, 13u, min(126u - min(e, 126u), 25u));
    uint mm = select(normal, mant, mant | 0x800000u);
    uint q = (mm >> sh) + select(normal, (e - 112u) << 10, 0u);
    uint rem = mm & ((1u << sh) - 1u);
    uint halfway = 1u << (sh - 1u);
    // round to nearest even (as uint arithmetic: || and && would branch); a
    // carry into the exponent is still correct
    q += select(rem > halfway, 1u, 0u) | (select(rem == halfway, 1u, 0u) & q & 1u);
    q = select(ax >= 0x477ff000u, 0x7c00u, q);  // >= 65520 rounds to inf
    q = select(ax > 0x7f800000u, 0x7e00u, q);   // NaN (inf: 0x7c00 above)
    return uint16_t(sign | q);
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
    // (without branches, M81: both results computed, one selected)
    uint sign = (h & 0x8000u) << 16;
    uint e = (h >> 10) & 0x1fu;
    uint m = h & 0x3ffu;
    uint normal = sign | ((e + select(e == 31u, 224u, 112u)) << 23) | (m << 13);  // inf, NaN: payload kept
    uint subnormal = bit_cast<uint>(float(m) * 5.9604644775390625e-8f) | sign;  // (2^-24)
    return bit_cast<float>(select(e == 0u, subnormal, normal));
}
