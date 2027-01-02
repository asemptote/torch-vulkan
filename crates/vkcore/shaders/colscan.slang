// axis T: f32=float f64=double i32=int i64=I64 b8=uint8_t f16=float bf16=float
//
// Inclusive scan (cumsum / cumprod) along a dim that is not the innermost of a
// contiguous tensor [outer, n, inner] (M268): scan.slang's results, bit for
// bit, with adjacent threads on adjacent columns (inner positions), so that
// reads and writes are contiguous. scan.slang gives each column to a
// workgroup and reads it with stride `inner`, and its results needed a
// transposing copy back into place.
//
// Same arithmetic, in the same order, as scan.slang for each column: chunks
// of 1024 elements; in a chunk, segment t (elements 4t .. 4t + 3) scanned
// serially from the identity, then the Hillis-Steele scan of the 256 segment
// totals (at step s, value t becomes combine(value t - s, value t)), then each
// element combined with the prefix of the segments before its own; chunks
// after the first combined with the scanned chunk totals (the host scans
// those with scan.slang, as for scan.slang's own chunks).
//
//   PHASE 0: (more than one chunk) each chunk's total, into totals
//            [columns, nchunks]: a workgroup takes COLS adjacent columns of
//            one chunk, each of its threads the segments t = q, q + QN, ...
//            of one column, the segment totals in shared memory.
//   PHASE 1: the same, then each element's result, combined with the
//            scanned total of the chunks before (scan.slang's PHASE 1 order)
//            and written to `fin` in the output dtype Y.
// Segments past the end of the chunk's data are left out: no earlier value
// depends on them (the Hillis-Steele value t reads only values t' <= t).
//
// A and Y as scan.slang: float32 for f16 and bf16, rounded once into 16-bit
// Y; int64 for integers and bool. OP: 0 sum, 1 prod.

#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
typedef S16 X;
typedef S16 Y;
#define LOAD(v) load16(v)
#define STOREY(v) store16(v)
#else
typedef T X;
#define LOAD(v) (v)
#define STOREY(v) (v)
#endif

#include "_int64.slang"  // (the i64 variant's T: _int64.slang)
#include "opcodes.slang"

#if defined(T_f32)
typedef float A;
#elif defined(T_f64)
typedef double A;
#else
typedef I64 A;  // (int64 in words: _int64.slang)
#endif
#if !defined(T_f16) && !defined(T_bf16)
typedef A Y;
#endif

struct Params
{
    X* in;          // 0   [outer, n, inner] contiguous
    A* out;         // 8   (not used)
    A* totals;      // 16  [outer * inner, nchunks]: written by PHASE 0; PHASE 1 reads them scanned
    Y* fin;         // 24  the results, [outer, n, inner]
    uint outer;     // 32
    uint n;         // 36
    uint inner;     // 40
    uint nchunks;   // 44
    uint tiles;     // 48  column tiles per outer index: ceil(inner / COLS)
    uint ngroups;   // 52
    uint total;     // 56  PHASE 1: outer * n * inner
    uint _pad;      // 60
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int OP = 0;
[vk::constant_id(1)] const int PHASE = 0;

static const uint WG = 256;
static const uint ITEMS = 4;
static const uint CHUNK = WG * ITEMS;  // scan.slang's
static const uint SEGS = WG;          // segments per chunk
#if defined(T_f32)
static const uint COLS = 16;  // (16 KB of shared memory: Vulkan's least)
#else
static const uint COLS = 8;  // (8-byte A)
#endif
static const uint QN = WG / COLS;    // threads per column
static const uint PER = SEGS / QN;   // segments per thread
groupshared A s[SEGS * COLS];        // [segment, column]

A identity() { return OP == SCAN_PROD ? A(1) : A(0); }
A combine(A a, A b) { return OP == SCAN_PROD ? a * b : a + b; }

A value(uint at)
{
#if defined(T_b8)
    return A(p.in[at] != T(0) ? 1 : 0);  // any nonzero byte is true
#else
    return A(LOAD(p.in[at]));
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint cl = tid.x % COLS;
    uint q = tid.x / COLS;
    uint work = p.outer * p.tiles * p.nchunks;
    for (uint w = gid.x; w < work; w += p.ngroups)
    {
        uint c = w % p.nchunks;
        uint tile = (w / p.nchunks) % p.tiles;
        uint o = w / (p.nchunks * p.tiles);
        uint j = tile * COLS + cl;
        bool col = j < p.inner;
        uint jj = col ? j : 0;  // (columns past the end: column 0's values, not written)
        uint start = c * CHUNK;
        uint used = min((p.n - start + ITEMS - 1) / ITEMS, SEGS);  // segments with data
        uint base = o * p.n * p.inner + jj;
        if (PHASE == 0 && used < SEGS)
            continue;  // (the last chunk's total is never a carry; a full chunk has all segments)

        // Serial scan of each segment from the identity (scan.slang's per-thread items).
        for (uint k = 0; k < PER; k++)
        {
            uint t = q + k * QN;
            if (t < used)
            {
                A running = identity();
                for (uint m = 0; m < ITEMS; m++)
                {
                    uint i = start + t * ITEMS + m;
                    running = combine(running, i < p.n ? value(base + i * p.inner) : identity());
                }
                s[t * COLS + cl] = running;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Hillis-Steele scan of the segment totals, as scan.slang's.
        for (uint step = 1; step < SEGS; step <<= 1)
        {
            A next[PER];
            for (uint k = 0; k < PER; k++)
            {
                uint t = q + k * QN;
                if (t < used)
                {
                    A v = s[t * COLS + cl];
                    if (t >= step)
                        v = combine(s[(t - step) * COLS + cl], v);
                    next[k] = v;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint k = 0; k < PER; k++)
            {
                uint t = q + k * QN;
                if (t < used)
                    s[t * COLS + cl] = next[k];
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (PHASE == 0)
        {
            if (q == 0 && col)
                p.totals[(o * p.inner + j) * p.nchunks + c] = s[(SEGS - 1) * COLS + cl];
        }
        else
        {
            // Each element: the prefix of the segments before its own,
            // combined with its segment's serial scan (read again: keeping
            // the 64 values a thread scans in registers was 1.5x slower on
            // the HD 530), then (chunk c > 0) the scanned total of the
            // chunks before.
            A carry = p.nchunks > 1 ? p.totals[(o * p.inner + jj) * p.nchunks + max(c, 1u) - 1] : identity();
            for (uint k = 0; k < PER; k++)
            {
                uint t = q + k * QN;
                if (t < used && col)
                {
                    A prefix = t > 0 ? s[(t - 1) * COLS + cl] : identity();
                    A running = identity();
                    for (uint m = 0; m < ITEMS; m++)
                    {
                        uint i = start + t * ITEMS + m;
                        running = combine(running, i < p.n ? value(base + i * p.inner) : identity());
                        if (i < p.n)
                        {
                            A r = combine(prefix, running);
                            p.fin[base + i * p.inner] = STOREY(c > 0 ? combine(carry, r) : r);
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
