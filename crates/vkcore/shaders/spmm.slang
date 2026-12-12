// axis T: f32=float f64=double
//
// Sparse [n, m] @ dense [m, k] for a sparse matrix whose entries are grouped
// by row (M134): the entries of row i are positions rowptr[i] ..
// rowptr[i + 1] - 1, in the order they are summed; with ORDERED, position e
// is entry order[e] (a stable sort of the entries by row), else entry e.
//   out[i, c] = sum over row i's entries e of vals[e] * dense[col[e], c]
// folded from zero in position order (each product rounded to T, as the
// gather-and-sum route's products), so the CPU's entry order for coalesced
// matrices.
// A workgroup takes 256 / CW rows and CW consecutive columns (CW a power of
// two up to 256, at least k's next power of two up to 64): a thread per
// (row, column), the entries' dense rows read along the columns.

#include "_wide.slang"

struct Params
{
    T* vals;          // 0   [nnz]
    i64w* col;        // 8   [nnz] (int64 as words: _wide.slang)
    int* rowptr;      // 16  [n + 1]
    int* order;       // 24  [nnz] (ORDERED)
    T* dense;         // 32
    T* out;           // 40  [n, k] contiguous
    uint n;           // 48
    uint k;           // 52
    int drs;          // 56  dense's row stride
    int dcs;          // 60  dense's column stride
    uint cw;          // 64  columns per workgroup (a power of two, <= 256)
    uint ctiles;      // 68  ceil(k / cw)
    uint tiles;       // 72  ceil(n / (256 / cw)) * ctiles
    uint ngroups;     // 76
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int ORDERED = 0;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint rows = 256u / p.cw;
    for (uint tile = gid.x; tile < p.tiles; tile += p.ngroups)
    {
        uint i = (tile / p.ctiles) * rows + tid.x / p.cw;
        uint c = (tile % p.ctiles) * p.cw + tid.x % p.cw;
        if (i >= p.n || c >= p.k)
            continue;
        int e0 = p.rowptr[i], e1 = p.rowptr[i + 1];
        T acc = T(0);
        for (int e = e0; e < e1; ++e)
        {
            int q = ORDERED != 0 ? p.order[e] : e;
            T prod = p.vals[q] * p.dense[i64w_int(p.col[q]) * p.drs + int(c) * p.dcs];
            acc = acc + prod;
        }
        p.out[int(i) * int(p.k) + int(c)] = acc;
    }
}
