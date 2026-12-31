// float -> float16 with round-to-nearest-even, done on the bits: Vulkan
// leaves the rounding of OpFConvert to half up to the driver, and PyTorch
// rounds to nearest even.

#pragma once

// (as calls, not inlined: gemmsg's unrolled 16-bit loads and stores each
// inlined a copy, and slangc took 4.6 GB compiling gemmsg_f16 against 2.5 GB
// as calls, M175)
[noinline]
uint16_t f16_bits_rne(float f)
{
    uint x = bit_cast<uint>(f);
    uint sign = (x >> 16) & 0x8000u;
    uint ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u)
        return uint16_t(sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u));  // NaN, inf
    if (ax >= 0x477ff000u)
        return uint16_t(sign | 0x7c00u);  // >= 65520 rounds to inf
    uint e = ax >> 23;
    uint q, rem, halfway;
    if (ax >= 0x38800000u)
    {  // normal half
        uint mant = ax & 0x7fffffu;
        q = ((e - 112u) << 10) | (mant >> 13);
        rem = mant & 0x1fffu;
        halfway = 0x1000u;
    }
    else
    {  // subnormal half (or zero): units of 2^-24
        if (e < 102u)
            return uint16_t(sign);
        uint mant = (ax & 0x7fffffu) | 0x800000u;
        uint s = 126u - e;
        q = mant >> s;
        rem = mant & ((1u << s) - 1u);
        halfway = 1u << (s - 1u);
    }
    if (rem > halfway || (rem == halfway && (q & 1u) != 0u))
        q += 1u;  // a carry into the exponent is still correct
    return uint16_t(sign | q);
}

half to_half(float f)
{
    return bit_cast<half>(f16_bits_rne(f));
}

// float16 bits -> float, on the bits: exact without the GPU's conversion,
// whose handling of float16 denormals is the driver's choice unless the
// kernel asks for DenormPreserve 16. A denormal h = m 2^-24 is a normal
// float32, and so is m * 2^-24. widen_f16 below uses the GPU's conversion
// where vkcore adds that mode.
[noinline]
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

// Set to 1 by vkcore (kernels.rs, F16_HW_CONSTANT) where the device keeps
// float16 denormals beside the kernels' float32 and float64 modes: it then
// adds DenormPreserve 16 to the kernel, and float16 -> float32 (exact in
// IEEE arithmetic) is the GPU's conversion, M173. A NaN keeps its payload
// bits as on the bits path (the conversion may quiet a signalling NaN).
[vk::constant_id(100)] const int F16_HW = 0;

float widen_f16(half x)
{
    uint h = uint(bit_cast<uint16_t>(x));
    if (F16_HW != 0)
    {
        float r = float(x);
        uint nan = ((h & 0x8000u) << 16) | 0x7f800000u | ((h & 0x3ffu) << 13);
        return select(isnan(r), bit_cast<float>(nan), r);
    }
    return f32_from_f16_bits(h);
}

// Set to 1 by vkcore (kernels.rs, F16_NARROW_CONSTANT) where the device
// keeps float16 denormals and rounds float16 to nearest even beside its
// float32 and float64 rounding: it then adds RoundingModeRTE 16 (and the
// widths the device ties to it) to the kernel, and float -> float16 is the
// GPU's conversion, M174. A NaN becomes PyTorch's sign | 0x7e00, as on the
// bits path (the conversion may keep part of the payload).
[vk::constant_id(101)] const int F16_NARROW_HW = 0;

half narrow_f16(float f)
{
    if (F16_NARROW_HW != 0)
    {
        uint x = bit_cast<uint>(f);
        if ((x & 0x7fffffffu) > 0x7f800000u)
            return bit_cast<half>(uint16_t(((x >> 16) & 0x8000u) | 0x7e00u));
        return half(f);
    }
    return to_half(f);
}
