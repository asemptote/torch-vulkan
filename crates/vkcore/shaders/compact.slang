// Stream compaction for nonzero (#53, docs/log/M136): the coordinates of the
// set elements of a contiguous bool tensor (shape `size`, up to 8 dims,
// row-major), in order, without an int64 running count. Tiles of TILE
// elements, each thread 16 consecutive ones:
//   OP 0 (count) each tile's count of set elements: counts[tile]
//   OP 1 (scan)  one workgroup: the counts' exclusive prefix in place, and
//                the total in counts[tiles] (which the host reads to size
//                the output)
//   OP 2 (write) each tile ranks its set elements (a workgroup scan of the
//                threads' counts) and writes element i's coordinates to row
//                counts[tile] + its rank of out (count x ndim, int64)
// Counts are 32-bit (fewer than 2^31 elements). No global atomics.

#include "_wide.slang"

struct Params
{
    uint8_t* mask;  // 0
    uint* counts;   // 8   [tiles + 1]
    i64w* out;      // 16  (int64 as words: _wide.slang)
    uint n;         // 24
    uint ndim;      // 28
    uint tiles;     // 32
    uint groups;    // 36  workgroups dispatched (the tile stride)
    uint4 size_lo;  // 40  dims 0-3
    uint4 size_hi;  // 56  dims 4-7
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = 0;

#define PER 16u
#define TILE (256u * PER)

groupshared uint sh[256];

uint dim_size(uint d)
{
    return d < 4 ? p.size_lo[d] : p.size_hi[d - 4];
}

// The set elements among thread t's PER of tile `tile` (bit j: element
// first + j), first = its first element.
uint bits_of(uint tile, uint t, out uint first)
{
    first = tile * TILE + t * PER;
    uint b = 0u;
    for (uint j = 0u; j < PER; ++j)
    {
        uint i = first + j;
        if (i < p.n && p.mask[i] != uint8_t(0))
            b |= 1u << j;
    }
    return b;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x;
    if (OP == 0)
    {
        for (uint tile = gid.x; tile < p.tiles; tile += p.groups)
        {
            uint first;
            sh[t] = countbits(bits_of(tile, t, first));
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 128u; s > 0u; s >>= 1u)
            {
                if (t < s)
                    sh[t] += sh[t + s];
                GroupMemoryBarrierWithGroupSync();
            }
            if (t == 0u)
                p.counts[tile] = sh[0];
            GroupMemoryBarrierWithGroupSync();
        }
    }
    else if (OP == 1)
    {
        uint per = (p.tiles + 255u) / 256u;
        uint lo = min(t * per, p.tiles), hi = min(lo + per, p.tiles);
        uint sum = 0u;
        for (uint tile = lo; tile < hi; ++tile)
            sum += p.counts[tile];
        sh[t] = sum;
        GroupMemoryBarrierWithGroupSync();
        if (t == 0u)
        {
            uint run = 0u;
            for (uint s = 0u; s < 256u; ++s)
            {
                uint v = sh[s];
                sh[s] = run;
                run += v;
            }
            p.counts[p.tiles] = run;
        }
        GroupMemoryBarrierWithGroupSync();
        uint run = sh[t];
        for (uint tile = lo; tile < hi; ++tile)
        {
            uint v = p.counts[tile];
            p.counts[tile] = run;
            run += v;
        }
    }
    else
    {
        for (uint tile = gid.x; tile < p.tiles; tile += p.groups)
        {
            uint first;
            uint b = bits_of(tile, t, first);
            uint c = countbits(b);
            sh[t] = c;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 1u; s < 256u; s <<= 1u)
            {
                uint v = t >= s ? sh[t - s] : 0u;
                GroupMemoryBarrierWithGroupSync();
                sh[t] += v;
                GroupMemoryBarrierWithGroupSync();
            }
            uint row = p.counts[tile] + sh[t] - c;
            while (b != 0u)
            {
                uint j = firstbitlow(b);
                b &= b - 1u;
                uint rem = first + j;
                for (int d = int(p.ndim) - 1; d >= 0; d--)
                {
                    uint s = dim_size(uint(d));
                    p.out[int(row * p.ndim) + d] = i64w_from(int(rem % s));
                    rem /= s;
                }
                row += 1u;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
