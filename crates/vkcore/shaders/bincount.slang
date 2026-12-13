// axis T: i32=int i64=I64
//
// Counts of the values of x in [0, bins), bins <= 4096 (bincount without
// weights, and histc's buckets: M132), without a sort:
//   OP 0  each workgroup counts its elements (a grid stride) in shared
//         memory, then writes its counts to partial[group][bins]
//   OP 1  counts[b] = the sum of partial[.][b], one thread per bin
// The shared-memory adds are integer atomics: the same sums in any order.
// Values outside [0, bins) are not counted.

#include "_int64.slang"  // (the i64 variant's T: _int64.slang)

struct Params
{
    T* x;
    uint* partial;  // [groups][bins]
    uint* counts;   // [bins]
    uint n;
    uint bins;
    uint groups;    // workgroups of OP 0
    uint _pad;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = 0;

#define THREADS 256u
#define MAX_BINS 4096u

groupshared uint hist[MAX_BINS];

// x[i] as an unsigned bin (out of range: bins or more)
uint bin_of(uint i)
{
#if defined(T_i64)
    I64 v = p.x[i];
    return v.hi == 0u ? v.lo : 0xffffffffu;
#else
    return uint(p.x[i]);  // (negative: 2^31 and up)
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID, uint3 id: SV_DispatchThreadID)
{
    uint t = lid.x;
    if (OP == 1)
    {
        // (a grid of ceil(bins / 256) workgroups)
        uint b = id.x;
        if (b < p.bins)
        {
            uint s = 0u;
            for (uint g = 0u; g < p.groups; ++g)
                s += p.partial[g * p.bins + b];
            p.counts[b] = s;
        }
        return;
    }
    for (uint b = t; b < p.bins; b += THREADS)
        hist[b] = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint i = gid.x * THREADS + t; i < p.n; i += p.groups * THREADS)
    {
        uint b = bin_of(i);
        if (b < p.bins)
            InterlockedAdd(hist[b], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint b = t; b < p.bins; b += THREADS)
        p.partial[gid.x * p.bins + b] = hist[b];
}
