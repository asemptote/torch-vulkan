// axis K: k32=uint k64=uint2
// axis S: s8=uint s16=uint
//
// LSD radix sort of (key, index) pairs, one 8-bit digit per pass (#53,
// docs/log/M130): the stable sort of shaders/sort_keys.slang's keys, which
// equals PyTorch's stable sort. Each pass is four dispatches over tiles of
// TILE consecutive entries (256 threads x ITEMS: S s8 2048, s16 4096, which
// needs 24 KiB of shared memory):
//   OP 0 (count)   each tile's histogram of the digit: counts[digit][tile]
//   OP 1 (scan)    per digit, the exclusive prefix over tiles (offsets) and
//                  the digit's total (totals)
//   OP 3 (prefix)  totals become their exclusive prefix (one workgroup)
//   OP 2 (scatter) each tile ranks its entries stably by digit in shared
//                  memory (two 4-bit counting passes) and writes every entry
//                  to totals[digit] + offsets[digit][tile] + its rank among
//                  the tile's entries of that digit.
// No subgroup operations and no global atomics, so it runs on every GPU; the
// count pass adds into shared memory only (the same sums in any order).
//
// Entries (key, index) are in buffers a and b; state[PARITY] says which
// holds the pass's input (0: a, 1: b). The index is the entry's position in
// the input (sort_keys writes positions to idx_a). A pass whose digit is the
// same for every entry would leave the order as it is: the prefix dispatch
// sees that (one digit's total is n) and sets state[1 - PARITY], the next
// pass's input, to this pass's input, and the scatter then writes nothing;
// otherwise to the other buffer. So passes are skipped without the host
// reading anything (int64 keys of a small range need few of their 8 passes).
//
// Rows sort as one sequence with the row number as the most significant
// digits: SHIFT >= 64 takes digit (idx / row_len) >> (SHIFT - 64). The LAST
// pass writes idx mod row_len (the index within the row) to `out`, and with
// KEYS the sorted keys to `keys_out`. 64-bit keys are two words, low word
// first.

struct Params
{
    K* keys_a;      // 0
    K* keys_b;      // 8
    uint* idx_a;    // 16
    uint* idx_b;    // 24
    uint* out;      // 32   the LAST pass's indices
    uint* counts;   // 40   [256][tiles]
    uint* offsets;  // 48   [256][tiles]
    uint* totals;   // 56   [256]
    uint* state;    // 64   [2]
    uint n;         // 72   entries
    uint tiles;     // 76   ceil(n / TILE)
    uint shift;     // 80   the digit's lowest bit; >= 64: a row digit
    uint flags;     // 84   LAST | PARITY | KEYS
    uint row_len;   // 88
    uint groups;    // 92   workgroups dispatched (the tile stride)
    K* keys_out;    // 96   (KEYS)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = 0;

#define OP_COUNT 0
#define OP_SCAN 1
#define OP_SCATTER 2
#define OP_PREFIX 3
#define LAST 2u
#define PARITY 1u
#define KEYS 4u
#define THREADS 256u
#if defined(S_s16)
#define ITEMS 16u
#else
#define ITEMS 8u
#endif
#define TILE (THREADS * ITEMS)
#define WORDS 8u  // counter words per thread: 16 bins, two to a word

groupshared uint pairs[TILE];         // (digit << 16) | position in the tile
groupshared uint cnt[THREADS * WORDS]; // counters, then scratch
#define part(k) cnt[THREADS * WORDS - 17u + (k)]  // (free whenever block_scan runs)

uint input_buffer()
{
    return p.state[p.flags & PARITY];
}

K key_at(uint b, uint i)
{
    return b == 0u ? p.keys_a[i] : p.keys_b[i];
}

uint index_at(uint b, uint i)
{
    return b == 0u ? p.idx_a[i] : p.idx_b[i];
}

uint digit_of(uint b, uint i)
{
    if (p.shift >= 64u)
        return ((index_at(b, i) / p.row_len) >> (p.shift - 64u)) & 255u;
    K k = key_at(b, i);
#if defined(K_k64)
    uint w = p.shift >= 32u ? k.y : k.x;
    return (w >> (p.shift & 31u)) & 255u;
#else
    return (k >> p.shift) & 255u;
#endif
}

// Exclusive prefix sum of v over the workgroup's threads (cnt[0..255] and
// part() as scratch). `total`: the sum of all. A raking scan, 4 barriers: 16
// threads each scan 16 values, one thread the 16 partial sums.
uint block_scan(uint v, uint t, out uint total)
{
    cnt[t] = v;
    GroupMemoryBarrierWithGroupSync();
    if (t < 16u)
    {
        uint s = 0u;
        for (uint k = 0u; k < 16u; ++k)
        {
            uint x = cnt[t * 16u + k];
            cnt[t * 16u + k] = s;
            s += x;
        }
        part(t) = s;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u)
    {
        uint s = 0u;
        for (uint k = 0u; k < 16u; ++k)
        {
            uint x = part(k);
            part(k) = s;
            s += x;
        }
        part(16u) = s;
    }
    GroupMemoryBarrierWithGroupSync();
    uint before = cnt[t] + part(t / 16u);
    total = part(16u);
    GroupMemoryBarrierWithGroupSync();
    return before;
}

// Stable reorder of pairs[] by bits [bit, bit + 4) of the digit. Thread t
// holds slots t * ITEMS .. + ITEMS - 1, so slot order is thread-major.
// Counters: bins b and b + 8 share a word (low and high 16 bits), word
// (b & 7) * THREADS + t; a scan over the words in that order gives each
// thread's first slot per bin, with bins 8..15 offset by the low halves'
// total.
void rank_nibble(uint t, uint bit)
{
    uint v[ITEMS], r[ITEMS];
    for (uint k = 0u; k < WORDS; ++k)
        cnt[k * THREADS + t] = 0u;
    for (uint j = 0u; j < ITEMS; ++j)
    {
        v[j] = pairs[t * ITEMS + j];
        uint b = (v[j] >> (16u + bit)) & 15u;
        uint w = (b & 7u) * THREADS + t, sh = (b >> 3) * 16u;
        r[j] = (cnt[w] >> sh) & 0xffffu;
        cnt[w] += 1u << sh;
    }
    GroupMemoryBarrierWithGroupSync();
    uint c[WORDS], sum = 0u;
    for (uint k = 0u; k < WORDS; ++k)
    {
        c[k] = sum;
        sum += cnt[t * WORDS + k];
    }
    GroupMemoryBarrierWithGroupSync();
    uint total;
    uint before = block_scan(sum, t, total);
    for (uint k = 0u; k < WORDS; ++k)
        cnt[t * WORDS + k] = before + c[k];
    GroupMemoryBarrierWithGroupSync();
    uint low = total & 0xffffu;  // entries in bins 0..7
    for (uint j = 0u; j < ITEMS; ++j)
    {
        uint b = (v[j] >> (16u + bit)) & 15u;
        uint w = (b & 7u) * THREADS + t, sh = (b >> 3) * 16u;
        uint at = ((cnt[w] >> sh) & 0xffffu) + (b >= 8u ? low : 0u) + r[j];
        pairs[at] = v[j];
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    uint t = lid.x;
    if (OP == OP_PREFIX)
    {
        uint total, mine = p.totals[t];
        uint before = block_scan(mine, t, total);
        p.totals[t] = before;
        cnt[0] = 0u;
        GroupMemoryBarrierWithGroupSync();
        if (mine == p.n)
            cnt[0] = 1u;  // every entry has digit t
        GroupMemoryBarrierWithGroupSync();
        if (t == 0u)
        {
            uint b = input_buffer();
            p.state[1u - (p.flags & PARITY)] = cnt[0] != 0u ? b : 1u - b;
        }
        return;
    }
    if (OP == OP_SCAN)
    {
        // One digit per workgroup: chunks of 2048 counts, 8 per thread.
        for (uint d = gid.x; d < 256u; d += p.groups)
        {
            uint carry = 0u;
            for (uint base = 0u; base < p.tiles; base += THREADS * 8u)
            {
                uint c[8], sum = 0u;
                for (uint j = 0u; j < 8u; ++j)
                {
                    uint tile = base + t * 8u + j;
                    uint v = tile < p.tiles ? p.counts[d * p.tiles + tile] : 0u;
                    c[j] = sum;
                    sum += v;
                }
                uint total;
                uint before = block_scan(sum, t, total);
                for (uint j = 0u; j < 8u; ++j)
                {
                    uint tile = base + t * 8u + j;
                    if (tile < p.tiles)
                        p.offsets[d * p.tiles + tile] = carry + before + c[j];
                }
                carry += total;
            }
            if (t == 0u)
                p.totals[d] = carry;
        }
        return;
    }
    uint b = input_buffer();
    bool skip = OP == OP_SCATTER && p.state[1u - (p.flags & PARITY)] == b;
    if (skip && (p.flags & LAST) == 0u)
        return;
    for (uint tile = gid.x; tile < p.tiles; tile += p.groups)
    {
        uint start = tile * TILE;
        uint real = min(TILE, p.n - start);
        if (OP == OP_COUNT)
        {
            cnt[t] = 0u;
            GroupMemoryBarrierWithGroupSync();
            for (uint j = 0u; j < ITEMS; ++j)
            {
                uint q = j * THREADS + t;
                if (q < real)
                    InterlockedAdd(cnt[digit_of(b, start + q)], 1u);
            }
            GroupMemoryBarrierWithGroupSync();
            p.counts[t * p.tiles + tile] = cnt[t];
            GroupMemoryBarrierWithGroupSync();
            continue;
        }
        if (skip)
        {
            // (the LAST pass, its order unchanged: the indices as they are)
            for (uint j = 0u; j < ITEMS; ++j)
            {
                uint q = j * THREADS + t;
                if (q < real)
                {
                    p.out[start + q] = index_at(b, start + q) % p.row_len;
                    if ((p.flags & KEYS) != 0u)
                        p.keys_out[start + q] = key_at(b, start + q);
                }
            }
            continue;
        }
        // OP_SCATTER. Padding (q >= real) takes digit 255 and the last
        // positions, so it ranks after every entry of the tile.
        for (uint j = 0u; j < ITEMS; ++j)
        {
            uint q = j * THREADS + t;
            uint d = q < real ? digit_of(b, start + q) : 255u;
            pairs[q] = (d << 16) | q;
        }
        GroupMemoryBarrierWithGroupSync();
        rank_nibble(t, 0u);
        rank_nibble(t, 4u);
        // An entry of digit d at slot s of the ranked tile goes to base[d] +
        // s, base[d] = totals[d] (entries of smaller digits overall) +
        // offsets[d][tile] (of digit d in earlier tiles) - the slot where the
        // tile's run of digit d starts (set only for digits present).
        for (uint j = 0u; j < ITEMS; ++j)
        {
            uint s = j * THREADS + t;
            if (s < real)
            {
                uint d = pairs[s] >> 16;
                if (s == 0u || (pairs[s - 1u] >> 16) != d)
                    cnt[d] = p.totals[d] + p.offsets[d * p.tiles + tile] - s;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint j = 0u; j < ITEMS; ++j)
        {
            uint s = j * THREADS + t;
            if (s < real)
            {
                uint v = pairs[s];
                uint i = start + (v & 0xffffu);
                uint dest = cnt[v >> 16] + s;
                uint gi = index_at(b, i);
                if ((p.flags & LAST) != 0u)
                {
                    p.out[dest] = gi % p.row_len;
                    if ((p.flags & KEYS) != 0u)
                        p.keys_out[dest] = key_at(b, i);
                }
                else if (b == 0u)
                {
                    p.keys_b[dest] = p.keys_a[i];
                    p.idx_b[dest] = gi;
                }
                else
                {
                    p.keys_a[dest] = p.keys_b[i];
                    p.idx_a[dest] = gi;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
