// Test kernel (docs/log/M58): 8- and 16-bit data through device addresses,
// as the tensor kernels reach it, in the two forms AMD's Windows driver got
// wrong: typed pointers in the push constants (read as garbage), and a
// pointer cast to an 8- or 16-bit pointer (crashed its compiler).
//   p8[i] = 0x10 + i, p16[i] = 0x100 + i            (typed members)
//   p8[16 + i] = 0x20 + p8[i]                         (a load too)
//   ((uint8_t*)w8)[32 + i] = 0x30 + i, the same for w16 with 0x300
// for i < n.

struct Params
{
    uint8_t* p8;
    uint16_t* p16;
    uint* w8;   // (the same addresses as p8 and p16, cast in the kernel)
    uint* w16;
    uint n;
    uint pad;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= p.n)
        return;
    p.p8[i] = uint8_t(0x10 + i);
    p.p16[i] = uint16_t(0x100 + i);
    p.p8[16 + i] = uint8_t(0x20) + p.p8[i];
    uint8_t* c8 = (uint8_t*)p.w8;
    uint16_t* c16 = (uint16_t*)p.w16;
    c8[32 + i] = uint8_t(0x30 + i);
    c16[32 + i] = uint16_t(0x300 + i);
}
