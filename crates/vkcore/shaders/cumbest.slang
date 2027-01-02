// axis T: f32=float f64=double i32=int i64=I64 b8=uint8_t f16=float bf16=float
//
// cummax and cummin (with their indices) as a segmented scan over a
// contiguous [rows, n] input taken as one sequence of rows * n elements,
// each row a segment (docs/log/M186): rowscan.slang's one thread per row
// was sequential over a row (122 ms for one row of 2^20 on an AMD iGPU).
//
// The state of a running max is (value, index): an element is taken when
// it is NaN, or when neither is and it is >= the state's value (<= for
// cummin), so a NaN stays until the next NaN and ties go to the latest
// element, as the CPU. For blocks A then B, with B's state scanned from its
// own first element: B if B holds a segment start, else B if B's value is
// NaN, or neither is and B's is >= A's, else A. That is associative,
// so the scan runs in tiles of TILE elements and levels:
//   TILE   each workgroup scans its tile (4 elements a thread, then the
//          threads' states over the workgroup) into out and idx, and writes
//          the tile's state and whether the tile holds a segment start to
//          tv, ti and tf (when there is more than one tile).
//   (host) the tile states [tiles] are scanned the same way, in place,
//          their flags marking segment starts (LEVEL 1).
//   CARRY  tile g > 0 combines its elements before its first segment start
//          with the scanned state of tile g - 1.
// LEVEL 0 reads x (segment starts every n elements, indices within the
// row); LEVEL 1 reads tile states: values at x, indices at xi, flags at xf.
// Grid (tiles folded into two dimensions: workgroup gid.y * 65535 + gid.x).
//
// f16 and bf16 (M268): values read and written as 16 bits (TS), compared in
// float32. The values chosen are inputs, so they come out as they went in
// (NaNs as cast.slang rounds them): the bits of the float32 variant between
// a widening and a narrowing cast, without the casts.

#include "_int64.slang"  // (the i64 variant's T: _int64.slang)
#include "opcodes.slang"
#include "_wide.slang"

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
typedef S16 TS;  // (storage)
#else
typedef T TS;
#endif

struct Params
{
    TS* x;         // 0   input values
    TS* out;       // 8   scanned values (may be x)
    i64w* idx;     // 16  their indices
    TS* tv;        // 24  TILE: tile states (values)
    i64w* ti;      // 32       (indices)
    uint* tf;      // 40       (1: the tile holds a segment start)
    i64w* xi;      // 48  LEVEL 1: input indices
    uint* xf;      // 56  LEVEL 1: input segment starts
    uint total;    // 64  elements
    uint n;        // 68  LEVEL 0: row length
    uint tiles;    // 72
    uint _pad;     // 76
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = CUMBEST_TILE;
[vk::constant_id(1)]
const int MIN = 0;    // 1: cummin
[vk::constant_id(2)]
const int LEVEL = 0;  // 1: the tile states of a level below

#define WG 256
#define PER 4
#define TILE (WG * PER)

#if defined(T_b8)
typedef uint W;  // (workgroup memory in 32 bits)
W widen(T v) { return v != T(0) ? 1u : 0u; }  // any nonzero byte is true
T narrow(W v) { return T(v); }
#elif defined(T_f16) || defined(T_bf16)
typedef float W;
W widen(TS v) { return load16(v); }
TS narrow(W v) { return store16(v); }
#else
typedef T W;
W widen(T v) { return v; }
T narrow(W v) { return v; }
#endif

bool is_nan(W v)
{
#if defined(T_f32) || defined(T_f64) || defined(T_f16) || defined(T_bf16)
    return isnan(v);
#else
    return false;
#endif
}

struct State
{
    W v;
    i64w i;
    bool start;  // a segment start in the block
    bool some;   // not the empty block
};

// whether a block of value b follows one of value a and takes over
bool takes(W a, W b)
{
    return is_nan(b) || (!is_nan(a) && (MIN != 0 ? b <= a : b >= a));
}

// block a, then block b
State combine(State a, State b)
{
    if (!b.some)
        return a;
    if (!a.some || b.start || takes(a.v, b.v))
    {
        State r = b;
        r.start = a.start || b.start;
        return r;
    }
    State r = a;
    r.start = a.start || b.start;
    return r;
}

State element(uint e)
{
    State s;
    s.some = e < p.total;
    uint ee = min(e, p.total - 1u);  // (lavapipe loads before testing)
    if (LEVEL == 0)
    {
        s.v = widen(p.x[ee]);
        s.i = i64w_from(int(ee % p.n));
        s.start = ee % p.n == 0u;
    }
    else
    {
        s.v = widen(p.x[ee]);
        s.i = p.xi[ee];
        s.start = p.xf[ee] != 0u;
    }
    return s;
}

groupshared W sv[WG];
groupshared i64w si[WG];
groupshared uint sf[WG];  // bit 0: start, bit 1: some

void put(uint t, State s)
{
    sv[t] = s.v;
    si[t] = s.i;
    sf[t] = (s.start ? 1u : 0u) | (s.some ? 2u : 0u);
}

State get(uint t)
{
    State s;
    s.v = sv[t];
    s.i = si[t];
    s.start = (sf[t] & 1u) != 0u;
    s.some = (sf[t] & 2u) != 0u;
    return s;
}

void tile(uint t, uint g)
{
    uint base = g * TILE + t * PER;
    State e[PER];
    for (uint k = 0; k < PER; k++)
        e[k] = element(base + k);
    // this thread's elements' state
    State acc = e[0];
    for (uint k = 1; k < PER; k++)
        acc = combine(acc, e[k]);
    // inclusive scan of the threads' states (Hillis-Steele)
    put(t, acc);
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 1; w < WG; w <<= 1)
    {
        State s = get(t);
        if (t >= w)
            s = combine(get(t - w), s);
        GroupMemoryBarrierWithGroupSync();
        put(t, s);
        GroupMemoryBarrierWithGroupSync();
    }
    // this thread's elements, after the threads before it
    State run;
    run.some = false;
    run.start = false;
    run.v = sv[0];
    run.i = si[0];
    if (t > 0)
        run = get(t - 1);
    for (uint k = 0; k < PER; k++)
    {
        run = combine(run, e[k]);
        if (e[k].some)
        {
            p.out[base + k] = narrow(run.v);
            p.idx[base + k] = run.i;
        }
    }
    if (t == WG - 1 && p.tiles > 1)
    {
        p.tv[g] = narrow(run.v);
        p.ti[g] = run.i;
        p.tf[g] = run.start ? 1u : 0u;
    }
}

groupshared uint sfirst;

void carry(uint t, uint g)
{
    if (g == 0u)
        return;
    uint lo = g * TILE, hi = min(lo + TILE, p.total);
    // the tile's first segment start (hi if none)
    uint first;
    if (LEVEL == 0)
    {
        first = min((lo + p.n - 1u) / p.n * p.n, hi);
    }
    else
    {
        if (t == 0u)
            sfirst = hi;
        GroupMemoryBarrierWithGroupSync();
        for (uint k = 0; k < PER; k++)
        {
            uint e = lo + t * PER + k;
            if (e < hi && p.xf[e] != 0u)
                InterlockedMin(sfirst, e);
        }
        GroupMemoryBarrierWithGroupSync();
        first = sfirst;
    }
    W cv = widen(p.tv[g - 1u]);
    i64w ci = p.ti[g - 1u];
    for (uint k = 0; k < PER; k++)
    {
        uint e = lo + t * PER + k;
        if (e < first && !takes(cv, widen(p.out[e])))
        {
            p.out[e] = narrow(cv);
            p.idx[e] = ci;
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    uint g = gid.y * 65535u + gid.x;
    if (g >= p.tiles)
        return;
    if (OP == CUMBEST_TILE)
        tile(lid.x, g);
    else
        carry(lid.x, g);
}
