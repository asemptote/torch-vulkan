// axis K: k32=uint k64=uint2
//
// Radix select (#53, docs/log/M135): the first k entries of each row's
// stable sort by shaders/sort_keys.slang's keys, without sorting the row.
// An entry is (key, i), i its index in the row; the stable sort orders
// entries by key, then by i, so the first k are those at most the k-th
// smallest (key, i), T. T is found a digit at a time, most significant
// first: the key's 8-bit digits, then the index's. Each digit is two
// dispatches:
//   OP 0 (hist)  per tile of TILE entries of a row, the histogram of the
//                digit over the entries that match T's digits found so
//                far: hist[row][tile][digit]
//   OP 1 (find)  per row, the digit whose cumulative count reaches the
//                rank still sought (kk; k to start), which becomes T's
//                digit; kk loses the counts of the smaller digits
// When the chosen digit's count is exactly kk, every matching entry with
// that digit is among the first k: the row is done, T's remaining digits
// become all ones, and later passes skip the row (not with KTH, for
// kthvalue and median, which want T itself: state[row][2] at the end). Then three dispatches
// write the chosen entries' indices in index order:
//   OP 2 (count) per tile, the entries at most T
//   OP 3 (scan)  per row, the tiles' exclusive prefix (in place)
//   OP 4 (write) per tile, each chosen entry's index at its tile's offset
//                plus its rank in the tile (a workgroup scan per 256)
// No global atomics and no subgroup operations, as shaders/radix.slang.
//
// Keys of 64 bits are two words, low first. Digits are compared under
// masks of the digits found so far (kmask, imask), since some digits of a
// key are not compared at all (sorting.cpp's radix_key_digits skips
// constant digits and the sign copies of 8- and 16-bit integers).
// state[row] = (T's key low, high word, T's index, kk, done, 3 unused).

struct Params
{
    K* keys;        // 0   [rows * n]
    uint* hist;     // 8   [rows][tiles][256]; OP 2-4: [rows][tiles] counts
    uint* state;    // 16  [rows][8]
    uint* out;      // 24  [rows][k]
    uint2 kmask;    // 32  key digits found before this pass (OPs 2-4: every key digit)
    uint imask;     // 40  index digits found before this pass
    uint shift;     // 44  the digit's lowest bit; >= 64: an index digit
    uint2 krest;    // 48  key bits of the digits after this pass (find)
    uint irest;     // 56  index bits of the digits after this pass (find)
    uint n;         // 60  row length
    uint tiles;     // 64  ceil(n / TILE)
    uint groups;    // 68  workgroups along x (the tile stride)
    uint k;         // 72
    uint flags;     // 76  KTH: rows never stop early
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = 0;

#define KTH 1u
#define ITEMS 16u
#define TILE (256u * ITEMS)

#if defined(K_k64)
uint2 kbits(K key) { return key; }
#else
uint2 kbits(K key) { return uint2(key, 0u); }
#endif

bool masked_equal(uint2 a, uint2 b, uint2 m) { return all((a & m) == (b & m)); }

// (a & m) < (b & m), as 64-bit integers
bool masked_less(uint2 a, uint2 b, uint2 m)
{
    a &= m;
    b &= m;
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

uint digit_of(uint2 key, uint i, uint shift)
{
    if (shift >= 64u)
        return (i >> (shift - 64u)) & 255u;
    return ((shift >= 32u ? key.y >> (shift - 32u) : key.x >> shift)) & 255u;
}

groupshared uint sh[256];

// Whether entry (key, i) matches T's digits found so far.
bool matches(uint2 key, uint i, uint2 tk, uint ti)
{
    return masked_equal(key, tk, p.kmask) && ((i & p.imask) == (ti & p.imask));
}

// Whether entry (key, i) is among the first k: (key, i) <= T, keys compared
// under every key digit (kmask: all of them in OPs 2-4).
bool chosen(uint2 key, uint i, uint2 tk, uint ti)
{
    return masked_less(key, tk, p.kmask) || (masked_equal(key, tk, p.kmask) && i <= ti);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x, row = gid.y;
    uint base = row * 8u;
    uint2 tk = uint2(p.state[base], p.state[base + 1u]);
    uint ti = p.state[base + 2u];
    bool done = p.state[base + 4u] != 0u;
    uint rowkeys = row * p.n;

    if (OP == 0)  // hist
    {
        if (done)
            return;
        for (uint tile = gid.x; tile < p.tiles; tile += p.groups)
        {
            sh[t] = 0u;
            GroupMemoryBarrierWithGroupSync();
            for (uint j = 0u; j < ITEMS; ++j)
            {
                uint i = tile * TILE + j * 256u + t;
                if (i < p.n)
                {
                    uint2 key = kbits(p.keys[rowkeys + i]);
                    if (matches(key, i, tk, ti))
                    {
                        uint old;
                        InterlockedAdd(sh[digit_of(key, i, p.shift)], 1u, old);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            p.hist[(row * p.tiles + tile) * 256u + t] = sh[t];
            GroupMemoryBarrierWithGroupSync();
        }
    }
    else if (OP == 1)  // find (one workgroup per row)
    {
        if (done)
            return;
        uint total = 0u;
        for (uint tile = 0u; tile < p.tiles; ++tile)
            total += p.hist[(row * p.tiles + tile) * 256u + t];
        sh[t] = total;
        GroupMemoryBarrierWithGroupSync();
        if (t == 0u)
        {
            uint kk = p.state[base + 3u], below = 0u, d = 0u;
            for (; d < 255u; ++d)
            {
                if (below + sh[d] >= kk)
                    break;
                below += sh[d];
            }
            kk -= below;
            bool exact = (p.flags & KTH) == 0u && sh[d] == kk;
            if (p.shift >= 64u)
                ti |= d << (p.shift - 64u);
            else if (p.shift >= 32u)
                tk.y |= d << (p.shift - 32u);
            else
                tk.x |= d << p.shift;
            if (exact)
            {
                tk |= p.krest;
                ti |= p.irest;
            }
            p.state[base] = tk.x;
            p.state[base + 1u] = tk.y;
            p.state[base + 2u] = ti;
            p.state[base + 3u] = kk;
            p.state[base + 4u] = exact ? 1u : 0u;
        }
    }
    else if (OP == 2)  // count
    {
        for (uint tile = gid.x; tile < p.tiles; tile += p.groups)
        {
            uint c = 0u;
            for (uint j = 0u; j < ITEMS; ++j)
            {
                uint i = tile * TILE + j * 256u + t;
                if (i < p.n && chosen(kbits(p.keys[rowkeys + i]), i, tk, ti))
                    c += 1u;
            }
            sh[t] = c;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 128u; s > 0u; s >>= 1u)
            {
                if (t < s)
                    sh[t] += sh[t + s];
                GroupMemoryBarrierWithGroupSync();
            }
            if (t == 0u)
                p.hist[row * p.tiles + tile] = sh[0];
            GroupMemoryBarrierWithGroupSync();
        }
    }
    else if (OP == 3)  // scan (one workgroup per row)
    {
        uint per = (p.tiles + 255u) / 256u;
        uint first = t * per, last = min(first + per, p.tiles);
        uint sum = 0u;
        for (uint tile = first; tile < last; ++tile)
            sum += p.hist[row * p.tiles + tile];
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
        }
        GroupMemoryBarrierWithGroupSync();
        uint run = sh[t];
        for (uint tile = first; tile < last; ++tile)
        {
            uint v = p.hist[row * p.tiles + tile];
            p.hist[row * p.tiles + tile] = run;
            run += v;
        }
    }
    else  // write
    {
        for (uint tile = gid.x; tile < p.tiles; tile += p.groups)
        {
            uint at = p.hist[row * p.tiles + tile];
            for (uint j = 0u; j < ITEMS; ++j)
            {
                uint i = tile * TILE + j * 256u + t;
                uint f = i < p.n && chosen(kbits(p.keys[rowkeys + i]), i, tk, ti) ? 1u : 0u;
                sh[t] = f;
                GroupMemoryBarrierWithGroupSync();
                for (uint s = 1u; s < 256u; s <<= 1u)
                {
                    uint v = t >= s ? sh[t - s] : 0u;
                    GroupMemoryBarrierWithGroupSync();
                    sh[t] += v;
                    GroupMemoryBarrierWithGroupSync();
                }
                if (f != 0u)
                    p.out[row * p.k + at + sh[t] - 1u] = i;
                at += sh[255];
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }
}
