// axis T: f32=float f16=float bf16=float
// axis PROG: interp=0 spec=1 slots=2
//
// Element-wise ops fused with a reduction of their last value over the
// innermost elements, as `(x * x).mean(-1, keepdim=True)` (torch.compile's
// backend "vk": python/torch_vulkan/_fusion.py; docs/log/M152). Each
// workgroup takes a row of `len` elements at a time: its threads run the
// program (_fused.slang) on the row's elements, storing any element-wise
// outputs, and add up (or take the maximum of) register `red_spec & 255`,
// in float32; the row's result goes to red[row], rounded once.
//
// Kinds (red_spec >> 8): 0 sum, 1 mean (the sum / len), 2 maximum (NaN
// propagates, as amax).

#include "_fused.slang"

groupshared float partial[64];

float combine(uint kind, float a, float b)
{
    if (kind == 2)
        return (isnan(a) || a > b) ? a : (isnan(b) ? b : max(a, b));
    return a + b;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    float r[REGS];
    fused_setup(lid.x, r);
#if defined(PROG_spec) || defined(PROG_slots)
    uint reg = S_RED, kind = p.red_spec >> 8;
#else
    uint reg = p.red_spec & 255u, kind = p.red_spec >> 8;
#endif
    uint rows = p.n / p.len;
    for (uint row = gid.x; row < rows; row += p.stride)
    {
        float acc = kind == 2 ? -1.0 / 0.0 : 0.0;
        for (uint j = lid.x; j < p.len; j += 64)
        {
            fused_element(row * p.len + j, r);
            acc = combine(kind, acc, r[reg]);
        }
        partial[lid.x] = acc;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 32; s > 0; s >>= 1)
        {
            if (lid.x < s)
                partial[lid.x] = combine(kind, partial[lid.x], partial[lid.x + s]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (lid.x == 0)
        {
            float v = partial[0];
            p.red[row] = STORE(kind == 1 ? v / float(p.len) : v);
        }
        GroupMemoryBarrierWithGroupSync();  // (partial is reused by the next row)
    }
}
