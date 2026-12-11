// axis T: f32=float f16=float bf16=float
//
// A normalisation in one kernel (torch.compile's backend "vk":
// python/torch_vulkan/_fusion.py; docs/log/M153): element-wise ops, a
// reduction of their last value over the innermost elements, then more
// element-wise ops that use the reduced value, such as RMSNorm's
// `x * rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w`. Each workgroup
// takes a row of `len` elements at a time and passes over it twice, both
// passes running parts of one program (_fused.slang):
//
//   phase 0: ops NCONST..P-1 on each element, storing the phase's outputs,
//            and register REG combined in float32 (KIND: sum, mean or
//            maximum, as fused_reduce.slang);
//   then the row's result goes to register RESULT, which no later op
//   overwrites, and ops P..Q-1 (those on the result alone, as RMSNorm's
//   `+ eps` and rsqrt) run once, in each thread;
//   phase 1: ops Q..NOPS-1 on each element, storing the phase's outputs,
//            and the row's values (RESULT, ops P..Q-1) at the row's first
//            element.
//
// red_spec: REG | KIND << 5 | RESULT << 7 | P << 12 | Q << 18.
//
// The second pass reads the row again, from the cache when it fits.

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
    uint reg = p.red_spec & 31u, kind = (p.red_spec >> 5) & 3u, result = (p.red_spec >> 7) & 31u;
    uint second = (p.red_spec >> 12) & 63u, third = (p.red_spec >> 18) & 63u;
    uint rows = p.n / p.len;
    for (uint row = gid.x; row < rows; row += p.stride)
    {
        // (the three steps through one call of the interpreter, in a loop
        // the compiler keeps, rather than three inlined copies of it)
        [loop]
        for (uint step = 0; step < 3; ++step)
        {
            uint from = step == 0 ? prog[31] : (step == 1 ? second : third);
            uint to = step == 0 ? second : (step == 1 ? third : prog[1]);
            uint phase = step == 0 ? 0 : (step == 1 ? 3 : 1);
            uint j0 = step == 1 ? 0 : lid.x, count = step == 1 ? 1 : p.len, stride = step == 1 ? 1 : 64;
            float acc = kind == 2 ? -1.0 / 0.0 : 0.0;
            for (uint j = j0; j < count; j += stride)
            {
                fused_element(row * p.len + j, phase, from, to, r);
                acc = combine(kind, acc, r[reg]);
            }
            if (step != 0)
                continue;
            partial[lid.x] = acc;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 32; s > 0; s >>= 1)
            {
                if (lid.x < s)
                    partial[lid.x] = combine(kind, partial[lid.x], partial[lid.x + s]);
                GroupMemoryBarrierWithGroupSync();
            }
            float v = partial[0];
            r[result] = kind == 1 ? v / float(p.len) : v;
            GroupMemoryBarrierWithGroupSync();  // (partial is reused by the next row)
        }
    }
}
