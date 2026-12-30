// axis T: f32=float f64=double c64=float2 c128=double2
//
// Inverses of triangular blocks for csrc/dense.cpp's block_inverse (#52,
// docs/log/M195): the b x b block at (k, k) of each matrix (lower or upper
// per UPPER, unit diagonal per UNIT), into inv [batch][b][b]. The same
// arithmetic as factor.slang's TRI_INV, in the same order: thread c forms
// column c by forward substitution (an upper block U as the lower J U J),
// x[i][c] = (delta_ic - sum_{m = c}^{i - 1} a[i][m] x[m][c]) / a[i][i]. What
// differs is where the columns live: in shared memory rather than in inv,
// written out once at the end, and several blocks share a workgroup when
// they are small, so that its threads all have a column (TRI_INV gives each
// block a workgroup of 256 threads, at most b of them busy).
//
// A workgroup takes BPW = WG / bp blocks (bp: b's next power of two), bp
// threads each; grid (ceil(batch / BPW)). Matrices are row-major, matrix z
// at a + z * sa (row i, column j at [i * ld + j]). Each column keeps only its
// entries on and below the diagonal (in the order of the substitution), so a
// block takes b (b + 1) / 2 entries of shared memory: XS, a specialisation
// constant, holds the workgroup's BPW blocks (csrc/dense.cpp sizes it,
// rounded up to 128 entries so that few variants are built).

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
    T* a;
    T* inv;
    uint ld;
    uint sa;     // elements between matrices of a
    uint k;      // the block's first row and column
    uint b;      // its size
    uint batch;
    uint bp;     // b's next power of two (threads per block)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int UPPER = 0;
[vk::constant_id(1)]
const int UNIT = 0;

[vk::constant_id(2)]
const int XS = 1024;  // shared entries, set by csrc/dense.cpp (this default fits 16 KiB in every dtype)

#define WG 64u
#define U 4u  // terms loaded ahead
groupshared T xs[XS];

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    uint t = lid.x, b = p.b, bp = p.bp, bpw = WG / bp;
    uint blk = t / bp, c = t % bp, z = gid.x * bpw + blk;
    uint tri = b * (b + 1) / 2;
    // Column c's entries i = c .. b - 1 (in the substitution's order, so
    // reflected for UPPER) at xs[xo + off(c) + i - c].
    uint xo = blk * tri;
    if (z < p.batch && c < b)
    {
        T* a = p.a + uint64_t(z) * p.sa + uint64_t(p.k) * (p.ld + 1);
        uint cc = UPPER != 0 ? b - 1 - c : c;
        uint col = xo + c * b - c * (c - 1) / 2 - c;  // (+ i: entry i of column c)
        for (uint i = c; i < b; i++)
        {
            uint ii = UPPER != 0 ? b - 1 - i : i;
            T v = i == c ? ONE : ZERO;
            T* row = a + uint64_t(ii) * p.ld;
            uint m = c;
            // U terms' loads ahead of their (ordered) subtractions.
            for (; m + U <= i; m += U)
            {
                T av[U], xv[U];
                [ForceUnroll]
                for (uint u = 0; u < U; u++)
                {
                    av[u] = row[UPPER != 0 ? b - 1 - m - u : m + u];
                    xv[u] = xs[col + m + u];
                }
                [ForceUnroll]
                for (uint u = 0; u < U; u++)
                    v -= mul(av[u], xv[u]);
            }
            for (; m < i; m++)
                v -= mul(row[UPPER != 0 ? b - 1 - m : m], xs[col + m]);
            xs[col + i] = UNIT != 0 ? v : dv(v, a[uint64_t(ii) * p.ld + ii]);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // Out along rows: the workgroup's blocks are consecutive in inv, zeros
    // on the other side of the diagonal.
    uint z0 = gid.x * bpw, nb = min(bpw, p.batch - z0), bb = b * b;
    T* out = p.inv + uint64_t(z0) * bb;
    for (uint e = t; e < nb * bb; e += WG)
    {
        uint q = e / bb, r = e % bb, ii = r / b, cc = r % b;
        uint i = UPPER != 0 ? b - 1 - ii : ii, c2 = UPPER != 0 ? b - 1 - cc : cc;
        out[e] = i >= c2 ? xs[q * tri + c2 * b - c2 * (c2 - 1) / 2 - c2 + i] : ZERO;
    }
}
