// axis T: f32=float f64=double c64=float2 c128=double2
//
// Triangular solves T X = Y with few right-hand sides (#52, docs/log/M131),
// for csrc/dense.cpp: blocked substitution over the BS x BS diagonal blocks
// of T, with one dispatch per block instead of the general route's four
// operations (a block inverse, a product, a copy and an update product).
//   OP 0 (inverses)  the inverse of every diagonal block of every matrix
//                    into inv [B][nblocks][ib][ib] (ib = min(BS, n)), four
//                    blocks per workgroup (grid: B nblocks / 4)
//   OP 1 (step)      block j (rows s .. s + b): every workgroup forms
//                    x_j = inv_j y_j from the block's residual y_j (final
//                    after the previous step), workgroup 0 writes it to x,
//                    and each workgroup subtracts T[i, s .. s + b] x_j from
//                    the residual rows y_i in its share of the rows still to
//                    solve (row0 .. row0 + rows: below the block for lower
//                    T, above it for upper). x_j is formed again by every
//                    workgroup (BS^2 COLS products) rather than waited for,
//                    so a step is a single dispatch; it is written to x, not
//                    over y_j, because other workgroups are still reading y_j.
// Matrices are row-major, matrix z at a + z * sa (row i, column j at
// i * ld + j), or column-major with TRANS (at j * ld + i); y and x are
// [B][n][k], contiguous. A workgroup handles COLS (1, 2, 4 or 8) columns of
// y (grid y) and 64 rows (grid x), with four threads per row: each a column
// (two for COLS 8), or for fewer columns a share of the row's sum. Both
// products (inv_j by y_j, and the rows by x_j) stage their matrix in shared
// memory a tile at a time, read along its unit stride. The inverses are
// those factor.slang's TRI_INV forms, so the results equal the general
// route's up to the order of the sums.

#if defined(T_c64) || defined(T_c128)
#if defined(T_c64)
typedef float S;
#else
typedef double S;
#endif
#include "_complex.slang"
T mul(T a, T b) { return cmul(a, b); }
T dv(T a, T b) { return cdiv(a, b); }
#define ONE T(S(1), S(0))
#define ZERO T(S(0), S(0))
#else
T mul(T a, T b) { return a * b; }
T dv(T a, T b) { return a / b; }
#define ONE T(1)
#define ZERO T(0)
#endif

struct Params
{
    T* a;          // 0
    T* y;          // 8   residuals, updated in place
    T* x;          // 16  solutions
    T* inv;        // 24  [B][nblocks][ib][ib]
    uint n;        // 32
    uint k;        // 36  columns of y
    uint ld;       // 40
    uint sa;       // 44  elements between matrices of a
    uint s;        // 48  the block's first row (OP 1)
    uint b;        // 52  its size
    uint nblocks;  // 56
    uint row0;     // 60  rows to update: row0 .. row0 + rows
    uint rows;     // 64
    uint ib;       // 68  min(BS, n)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = 0;
[vk::constant_id(1)]
const int UPPER = 0;
[vk::constant_id(2)]
const int UNIT = 0;
[vk::constant_id(3)]
const int COLS = 1;
[vk::constant_id(4)]
const int TRANS = 0;  // T column-major: (i, j) at j * ld + i

#define BS 64u
#define WG 256u
#define RW 64u                     // rows per workgroup (thread t: row t % RW)
#define LANES 4u                   // threads per row (t / RW)
#define PER (COLS > 4 ? uint(COLS) / LANES : 1u)    // columns per thread
#define PHASES (COLS < 4 ? LANES / uint(COLS) : 1u) // threads splitting a row's sum
#if defined(T_c128)
#define CH 8u                      // columns of the staged tile
#else
#define CH 32u
#endif

groupshared T r[BS * 8];             // the block's residual, [m][c]
groupshared T xj[BS * 8];            // its solution, [m][c]
groupshared T tile[RW * (CH + 1)];   // RW rows x CH entries of T (or inv), padded

T* matrix(uint z) { return p.a + uint64_t(z) * p.sa; }
uint64_t rs() { return TRANS != 0 ? 1u : p.ld; }  // T's row stride
uint64_t cs() { return TRANS != 0 ? p.ld : 1u; }  // ... column stride
T at(T* a, uint i, uint j) { return a[uint64_t(i) * rs() + uint64_t(j) * cs()]; }

// Column c of the inverse of block j of matrix z by forward substitution
// (as factor.slang's tri_inv: an upper block U as the lower J U J), and
// zeros in the rest of the ib x ib block.
void inverses(uint t, uint g)
{
    uint pair = g * 4 + t / BS, z = pair / p.nblocks, j = pair % p.nblocks;
    if (z >= p.rows)  // (rows: here the number of matrices)
        return;
    t %= BS;
    T* a = matrix(z);
    uint k0 = j * BS, b = min(BS, p.n - k0);
    uint ib = p.ib;
    T* x = p.inv + (uint64_t(z) * p.nblocks + j) * (ib * ib);
    for (uint e = t; e < ib * ib; e += BS)
    {
        uint i = e / ib, c = e % ib;
        if (!(i < b && c < b && (UPPER != 0 ? c >= i : c <= i)))
            x[e] = ZERO;
    }
    for (uint c = t; c < b; c += BS)
    {
        uint cc = UPPER != 0 ? b - 1 - c : c;
        for (uint i = 0; i < b; i++)
        {
            uint ii = UPPER != 0 ? b - 1 - i : i;
            T v = i == c ? ONE : ZERO;
            for (uint m = c; m < i; m++)
            {
                uint mm = UPPER != 0 ? b - 1 - m : m;
                v -= mul(at(a, k0 + ii, k0 + mm), x[mm * ib + cc]);
            }
            x[ii * ib + cc] = (UNIT != 0 || i < c) ? v : dv(v, at(a, k0 + ii, k0 + ii));
        }
    }
}

// Thread t's share of sum_m src(row, m) v[m][c] for the RW rows at src
// (entry (i, m) at i * rs + m * cs, `rows` of them valid) and m < b: its
// row t % RW, its columns c = col(t, u), its m = phase(t) mod PHASES. The
// rows are staged in shared memory CH entries at a time, read along the
// stride that is 1 (coalesced).
uint col(uint t, uint u) { return COLS < 4 ? (t / RW) % uint(COLS) : t / RW + u * LANES; }
uint phase(uint t) { return COLS < 4 ? (t / RW) / uint(COLS) : 0u; }

void product(uint t, T* src, uint64_t rs, uint64_t cs, uint rows, uint b, bool use_xj, inout T acc[2])
{
    uint i = t % RW, ph = phase(t);
    for (uint u = 0; u < PER; u++)
        acc[u] = ZERO;
    for (uint m0 = 0; m0 < b; m0 += CH)
    {
        GroupMemoryBarrierWithGroupSync();
        for (uint e = t; e < RW * CH; e += WG)
        {
            uint ri = cs != 1 ? e % RW : e / CH, mm = cs != 1 ? e / RW : e % CH;
            tile[ri * (CH + 1) + mm] = ri < rows && m0 + mm < b ? src[uint64_t(ri) * rs + uint64_t(m0 + mm) * cs] : ZERO;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint mm = ph; mm < CH; mm += PHASES)
        {
            T a = tile[i * (CH + 1) + mm];
            for (uint u = 0; u < PER; u++)
            {
                uint at = (m0 + mm) * uint(COLS) + col(t, u);
                acc[u] += mul(a, use_xj ? xj[at] : r[at]);
            }
        }
    }
}

// The sums of the PHASES threads of each (row, column) (COLS < 4), into
// thread phase 0's acc[0] (tile is free again: every thread is past
// product's last read of it).
void reduce_phases(uint t, inout T acc[2])
{
    if (PHASES == 1)
        return;
    GroupMemoryBarrierWithGroupSync();
    tile[t] = acc[0];
    GroupMemoryBarrierWithGroupSync();
    if (phase(t) == 0)
        for (uint q = 1; q < PHASES; q++)
            acc[0] += tile[t + q * uint(COLS) * RW];
}

void step(uint t, uint gx, uint gy, uint z)
{
    uint s = p.s, b = p.b, k = p.k, c0 = gy * uint(COLS);
    uint64_t base = uint64_t(z) * p.n * k;
    T* y = p.y + base;
    T* x = p.x + base;
    for (uint e = t; e < BS * uint(COLS); e += WG)
    {
        uint m = e / uint(COLS), c = e % uint(COLS);
        r[e] = m < b && c0 + c < k ? y[uint64_t(s + m) * k + c0 + c] : ZERO;
    }
    // x_j = inv_j r
    T acc[2];
    T* inv = p.inv + (uint64_t(z) * p.nblocks + s / BS) * (p.ib * p.ib);
    product(t, inv, p.ib, 1, b, b, false, acc);
    reduce_phases(t, acc);
    uint i = t % RW;
    if (phase(t) == 0)
        for (uint u = 0; u < PER; u++)
        {
            uint c = col(t, u);
            xj[i * uint(COLS) + c] = acc[u];
            if (gx == 0 && i < b && c0 + c < k)
                x[uint64_t(s + i) * k + c0 + c] = acc[u];
        }
    // y_i -= T[i, s .. s + b] x_j for this workgroup's rows
    uint q0 = gx * RW;
    uint rows = q0 < p.rows ? min(RW, p.rows - q0) : 0u;
    product(t, matrix(z) + uint64_t(p.row0 + q0) * rs() + uint64_t(s) * cs(), rs(), cs(), rows, b, true, acc);
    reduce_phases(t, acc);
    if (phase(t) != 0 || i >= rows)
        return;
    uint64_t row = uint64_t(p.row0 + q0 + i) * k;
    for (uint u = 0; u < PER; u++)
    {
        uint c = col(t, u);
        if (c0 + c < k)
            y[row + c0 + c] -= acc[u];
    }
}

[numthreads(256, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    if (OP == 0)
        inverses(lid.x, gid.x);
    else
        step(lid.x, gid.x, gid.y, gid.z);
}
