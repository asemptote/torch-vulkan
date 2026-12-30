// axis T: f32=float f64=double c64=float2 c128=double2
//
// The panel of csrc/dense.cpp's blocked LU (LAPACK's getrf, partial
// pivoting) over many workgroups: a column per dispatch. factor.slang's
// LU_PANEL factors a panel on one workgroup per matrix, a column after
// another, and at n = 4096 that was nearly all of linalg.solve's time.
//
// Within a panel (columns [k, k + b), rows [k, rows)) the rows stay where
// they are: a row's position (where LAPACK's interchanges would have put it)
// is kept in pos, double-buffered by the step's parity (as are the
// workgroups' pivot candidates: a step reads one set and writes the next). At step j the pivot
// is the row of largest |a[., j]| (|re| + |im| for complex, izamax's) among
// the rows at positions >= j, the lowest position on ties, as LAPACK picks
// it; it moves to position j and the row there to the pivot's old position.
// The other rows at positions > j are eliminated against it, within the
// panel's columns. SWAP then applies the panel's interchanges to whole rows,
// which leaves the matrix as LAPACK's getf2 leaves it.
//
// Matrices are row-major and batched (matrix z at a + z * sa, entry (i, j)
// at [i * ld + j]); pivots (1-based, absolute) at piv + z * spiv, the first
// zero pivot (1-based) into info[z]. With UNIT, no pivoting (pivots j + 1).
//
// OP (GETRF_*), grid (groups, batch) with `chunks` chunks of RW rows per
// workgroup (M137: few workgroups for tall panels, as each STEP's every
// workgroup reduces every workgroup's candidate):
//   START  positions = rows, and per workgroup the best candidate of column k
//          over its rows (pval, pidx: value, then position and row)
//   STEP   step j: every workgroup reduces the candidates (the same order in
//          each) to the pivot; workgroup 0 records it. Rows at positions
//          > j: l = a[r, j] / pivot, a[r, j + 1:k + b] -= l pivot_row (none
//          for a zero pivot, as LAPACK leaves that column unscaled); new
//          positions; candidates for column j + 1.
//   SWAP   the interchanges of piv[k:k + b] in order on every column, a
//          thread per column; grid (columns / WG, batch).
//   PANEL  the whole panel on one workgroup per matrix (grid (1, batch)),
//          for panels of at most PANEL_ROWS rows (#52, docs/log/M133): the
//          STEPs in a loop, with workgroup barriers in place of dispatches,
//          RW rows at a time; positions in shared memory. Same pivots and
//          arithmetic as START and the STEPs.
//   SMALL  the whole factorisation of matrices of at most 64 rows and
//          columns (docs/log/M185): a few threads per row, holding the
//          row's entries in registers (COLS each), and as many matrices
//          per workgroup as fit; grid (ceil(batch / that), 1), the batch
//          in `chunks`. Rows stay put
//          with their positions in registers, as in PANEL, and go to their
//          final rows when written back, so no SWAP; the pivot row goes
//          through shared memory. Every step eliminates the whole width,
//          as getf2: same pivots as PANEL.

#include "opcodes.slang"

#if defined(T_c64) || defined(T_c128)
#if defined(T_c64)
typedef float S;
#else
typedef double S;
#endif
#include "_complex.slang"
typedef S R;
T mul(T a, T b) { return cmul(a, b); }
T dv(T a, T b) { return cdiv(a, b); }
R mag1(T a) { return abs(a.x) + abs(a.y); }  // izamax's |re| + |im|
T fromr(R r) { return T(r, R(0)); }
#else
typedef T R;
T mul(T a, T b) { return a * b; }
T dv(T a, T b) { return a / b; }
R mag1(T a) { return abs(a); }
T fromr(R r) { return r; }
#endif
#define ZERO fromr(R(0))

struct Params
{
    T* a;
    int* piv;
    int* info;
    R* pval;   // candidates: [batch, 2, groups] (by the step's parity, as pos)
    int* pidx; // their position and row: [batch, 2, groups, 2]
    int* pos;  // [batch, 2, rows]
    uint rows;
    uint cols;
    uint ld;
    uint sa;
    uint k;
    uint b;
    uint j;
    uint spiv;
    uint groups;
    uint chunks;  // START and STEP: RW-row chunks per workgroup
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = GETRF_STEP;
[vk::constant_id(1)]
const int UNIT = 0;
[vk::constant_id(2)]
const int COLS = 16;  // SMALL: columns per thread (1, 2, 4, 8 or 16)

#define WG 256
#define LANES 8           // threads per row in STEP
#define RW (WG / LANES)   // rows per workgroup (kGetrfRows in csrc/dense.cpp)
#define NONE 0x7fffffff

#define MAXC 8          // columns per lane in STEP: panels of at most LANES * MAXC = 64 (kBlock)

groupshared R sv[WG];
groupshared int sp[WG];
groupshared int sr[WG];

#define PANEL_ROWS 256u   // (kGetrfPanelRows in csrc/dense.cpp)
#define CHUNKS (PANEL_ROWS / RW)
groupshared int spos[PANEL_ROWS];  // PANEL: positions of rows k ..

groupshared T scol[WG];   // SMALL: column j of each row
groupshared T sprow[WG];  // SMALL: the pivot rows (per x cols <= 256 / L x L C)

// (shared memory only: no thread reads another's global writes within a dispatch)
void barrier()
{
    GroupMemoryBarrierWithGroupSync();
}

// Whether candidate (v, pos) beats (bv, bpos): larger, then lower position;
// NaN beats any number.
bool better(R v, int pos, R bv, int bpos)
{
    if (isnan(v))
        return !isnan(bv) || pos < bpos;
    if (isnan(bv))
        return false;
    return v > bv || (v == bv && pos < bpos);
}

// The best of the candidates in sv, sp, sr [0, width) (width a power of
// two, the same in every thread) into entry 0.
void reduce_best(uint t, uint width)
{
    barrier();
    for (uint s = width / 2; s > 0; s >>= 1)
    {
        if (t < s && better(sv[t + s], sp[t + s], sv[t], sp[t]))
        {
            sv[t] = sv[t + s];
            sp[t] = sp[t + s];
            sr[t] = sr[t + s];
        }
        barrier();
    }
}

void put_candidate(uint t, uint gx, uint z, uint par)
{
    if (t == 0)
    {
        uint g = (z * 2 + par) * p.groups + gx;
        p.pval[g] = sv[0];
        p.pidx[2 * g] = sp[0];
        p.pidx[2 * g + 1] = sr[0];
    }
}

uint pow2_at_least(uint x)
{
    uint w = 1;
    while (w < x)
        w <<= 1;
    return w;
}

void start(uint t, uint gx, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, k = p.k, n = RW * p.chunks;
    uint base = k + gx * n;
    R bv = R(-1);
    int bpos = NONE, brow = 0;
    for (uint i = t; i < n && base + i < m; i += WG)
    {
        uint r = base + i;
        p.pos[(z * 2) * m + r] = int(r);
        R v = mag1(a[r * p.ld + k]);
        if (better(v, int(r), bv, bpos))
        {
            bv = v;
            bpos = int(r);
            brow = int(r);
        }
    }
    sv[t] = bv;
    sp[t] = bpos;
    sr[t] = brow;
    reduce_best(t, WG);
    put_candidate(t, gx, z, 0);
}

void step(uint t, uint gx, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, ld = p.ld, k = p.k, j = p.j, cend = k + p.b;
    uint par = (j - k) & 1u;
    int* cur = p.pos + (z * 2 + par) * m;
    int* nxt = p.pos + (z * 2 + 1 - par) * m;
    // lane `lane` of rows base + rl + RW q, q < chunks: columns j + 1 + lane + LANES i
    uint rl = t / LANES, lane = t % LANES;
    uint n = RW * p.chunks, base = k + gx * n;
    // the pivot: the best of the workgroups' candidates
    uint groups = (m - k + n - 1) / n;
    {
        R bv = R(-1);
        int bpos = NONE, brow = 0;
        for (uint g = t; g < groups; g += WG)
        {
            uint at = (z * 2 + par) * p.groups + g;
            R v = p.pval[at];
            int pos = p.pidx[2 * at];
            if (better(v, pos, bv, bpos))
            {
                bv = v;
                bpos = pos;
                brow = p.pidx[2 * at + 1];
            }
        }
        sv[t] = bv;
        sp[t] = bpos;
        sr[t] = brow;
    }
    reduce_best(t, min(pow2_at_least(groups), WG));
    uint prow = uint(sr[0]), q = uint(sp[0]);
    if (UNIT != 0)
    {
        prow = j;
        q = j;
    }
    T pivot = a[prow * ld + j];
    bool zero = mag1(pivot) == R(0);
    if (gx == 0 && t == 0)
    {
        p.piv[z * p.spiv + j] = int(q) + 1;
        if (zero && p.info[z] == 0)
            p.info[z] = int(j) + 1;
    }
    // rows at positions >= j other than the pivot's (the row at j moves to
    // q): l = a[r, j] / pivot (every lane of the row alike), then the update;
    // lane 0 keeps the best candidate for column j + 1 (rows at positions > j)
    R bv = R(-1);
    int bpos = NONE, brow = 0;
    for (uint c0 = 0; c0 < p.chunks; c0++)
    {
        uint r = base + rl + RW * c0;
        if (r >= m)
            break;
        int pc = cur[r];
        int np = r == prow ? int(j) : (pc == int(j) ? int(q) : pc);
        if (lane == 0)
            nxt[r] = np;
        if (pc < int(j))
            continue;
        bool active = r != prow && !zero;
        T l = active ? dv(a[r * ld + j], pivot) : ZERO;
        if (lane == 0 && active)
            a[r * ld + j] = l;
        T x0 = ZERO;
        [ForceUnroll]
        for (uint i = 0; i < MAXC; i++)
        {
            uint c = j + 1 + lane + LANES * i;
            if (c < cend)
            {
                T x = a[r * ld + c];
                if (active)
                {
                    x = x - mul(l, a[prow * ld + c]);
                    a[r * ld + c] = x;
                }
                if (i == 0)
                    x0 = x;
            }
        }
        if (lane == 0 && np > int(j) && j + 1 < cend)
        {
            R v = mag1(x0);
            if (better(v, np, bv, bpos))
            {
                bv = v;
                bpos = np;
                brow = int(r);
            }
        }
    }
    // candidates for column j + 1
    if (j + 1 < cend)
    {
        barrier();  // (sv: everyone has read the pivot)
        if (lane == 0)
        {
            sv[rl] = bv;
            sp[rl] = bpos;
            sr[rl] = brow;
        }
        reduce_best(t, RW);
        put_candidate(t, gx, z, 1 - par);
    }
}

// The panel's STEPs in one workgroup (PANEL): thread t has lane t % LANES
// of rows k + t / LANES + RW q, q < CHUNKS.
void panel(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, ld = p.ld, k = p.k, cend = k + p.b;
    uint rl = t / LANES, lane = t % LANES;
    uint nq = (m - k + RW - 1) / RW;  // chunks of RW rows in use
    for (uint q = 0; q < nq; q++)
        if (lane == 0)
            spos[rl + RW * q] = int(k + rl + RW * q);
    for (uint j = k; j < cend; j++)
    {
        // (a's and spos's writes of the previous step visible to all)
        AllMemoryBarrierWithGroupSync();
        // this thread's best candidate for column j over its rows; every
        // lane reads its rows' a[r, j] now, before lane 0 overwrites it
        R bv = R(-1);
        int bpos = NONE, brow = 0;
        T aj[CHUNKS];
        for (uint q = 0; q < nq; q++)
        {
            uint r = k + rl + RW * q;
            aj[q] = a[min(r, m - 1) * ld + j];
            if (lane == 0 && r < m && spos[r - k] >= int(j))
            {
                R v = mag1(a[r * ld + j]);
                if (better(v, spos[r - k], bv, bpos))
                {
                    bv = v;
                    bpos = spos[r - k];
                    brow = int(r);
                }
            }
        }
        if (lane == 0)
        {
            sv[rl] = bv;
            sp[rl] = bpos;
            sr[rl] = brow;
        }
        reduce_best(t, RW);
        uint prow = uint(sr[0]), qpos = uint(sp[0]);
        if (UNIT != 0)
        {
            prow = j;
            qpos = j;
        }
        T pivot = a[prow * ld + j];
        bool zero = mag1(pivot) == R(0);
        if (t == 0)
        {
            p.piv[z * p.spiv + j] = int(qpos) + 1;
            if (zero && p.info[z] == 0)
                p.info[z] = int(j) + 1;
        }
        int npos[CHUNKS];
        for (uint q = 0; q < nq; q++)
        {
            uint r = k + rl + RW * q;
            npos[q] = 0;
            if (r >= m)
                continue;
            int pc = spos[r - k];
            bool active = pc >= int(j) && r != prow && !zero;
            npos[q] = r == prow ? int(j) : (pc == int(j) ? int(qpos) : pc);
            if (!active)
                continue;
            T l = dv(aj[q], pivot);
            for (uint c = j + 1 + lane; c < cend; c += LANES)
                a[r * ld + c] = a[r * ld + c] - mul(l, a[prow * ld + c]);
            if (lane == 0)
                a[r * ld + j] = l;
        }
        barrier();  // (every thread has read spos for this step)
        for (uint q = 0; q < nq; q++)
            if (lane == 0 && k + rl + RW * q < m)
                spos[rl + RW * q] = npos[q];
    }
}

// SMALL: C columns per thread (a specialisation constant: the registers
// for exactly that many), L = cols' next power of two / C threads per row,
// np L threads per matrix and 256 / (np L) matrices per workgroup. Thread t
// has lane t % L of row (t / L) % np of matrix slot t / (np L); its columns
// lane + L i, i < C.
void small<let C : int>(uint t, uint gx)
{
    uint m = p.rows, n = p.cols, kmax = min(m, n);
    uint np = pow2_at_least(m), L = max(pow2_at_least(n) / uint(C), 1u), per = WG / (np * L);
    uint s = t / (np * L), r = (t / L) % np, lane = t % L;
    uint z = gx * per + s, row = s * np + r;  // row: this row's slot in sv, sp, sr, scol
    bool live = s < per && z < p.chunks && r < m;
    T* a = p.a + min(z, p.chunks - 1) * p.sa;
    T v[C];
    [ForceUnroll]
    for (uint i = 0; i < C; i++)
    {
        uint c = lane + L * i;
        v[i] = live && c < n ? a[r * p.ld + c] : ZERO;
    }
    int pos = live ? int(r) : NONE;
    for (uint j = 0; j < kmax; j++)
    {
        // this row's a[r, j] and its candidate, from the lane holding column j
        if (s < per && lane == j % L)
        {
            T x = ZERO;
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
                if (i == j / L)
                    x = v[i];
            scol[row] = x;
            bool cand = live && pos >= int(j);
            sv[row] = cand ? mag1(x) : R(-1);
            sp[row] = cand ? pos : NONE;
            sr[row] = int(r);
        }
        // the best of each matrix's np rows into its slot s * np
        barrier();
        for (uint w = np / 2; w > 0; w >>= 1)
        {
            if (s < per && lane == 0 && r < w && better(sv[row + w], sp[row + w], sv[row], sp[row]))
            {
                sv[row] = sv[row + w];
                sp[row] = sp[row + w];
                sr[row] = sr[row + w];
            }
            barrier();
        }
        uint s0 = min(s, per - 1) * np;
        uint prow = uint(sr[s0]), qpos = uint(sp[s0]);
        if (UNIT != 0)
        {
            // no pivoting: the row at position j (rows keep their positions)
            prow = j;
            qpos = j;
        }
        T pivot = scol[s0 + prow];
        bool zero = mag1(pivot) == R(0);
        if (live && r == prow)
        {
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
            {
                uint c = lane + L * i;
                if (c < n)
                    sprow[s * n + c] = v[i];
            }
        }
        if (live && r == 0 && lane == 0)
        {
            p.piv[z * p.spiv + j] = int(qpos) + 1;
            if (zero && p.info[z] == 0)
                p.info[z] = int(j) + 1;
        }
        barrier();
        if (live && pos >= int(j) && r != prow && !zero)
        {
            T l = dv(scol[row], pivot);
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
            {
                uint c = lane + L * i;
                if (c == j)
                    v[i] = l;
                else if (c > j && c < n)
                    v[i] = v[i] - mul(l, sprow[s * n + c]);
            }
        }
        if (live)
            pos = r == prow ? int(j) : (pos == int(j) ? int(qpos) : pos);
        barrier();  // (scol and sprow read before the next step writes them)
    }
    // each row to the row of its final position: where getf2's interchanges put it
    // (all of a's reads were before the barriers above)
    if (live)
    {
        [ForceUnroll]
        for (uint i = 0; i < C; i++)
        {
            uint c = lane + L * i;
            if (c < n)
                a[uint(pos) * p.ld + c] = v[i];
        }
    }
}

void swap_rows(uint t, uint gx, uint z)
{
    T* a = p.a + z * p.sa;
    uint c = gx * WG + t;
    if (c >= p.cols)
        return;
    for (uint i = p.k; i < p.k + p.b; i++)
    {
        uint r = min(uint(p.piv[z * p.spiv + i] - 1), p.rows - 1);
        if (r != i)
        {
            T x = a[i * p.ld + c];
            a[i * p.ld + c] = a[r * p.ld + c];
            a[r * p.ld + c] = x;
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    uint t = lid.x;
    switch (OP)
    {
    case GETRF_START: start(t, gid.x, gid.y); break;
    case GETRF_STEP: step(t, gid.x, gid.y); break;
    case GETRF_SWAP: swap_rows(t, gid.x, gid.y); break;
    case GETRF_PANEL: panel(t, gid.y); break;
    case GETRF_SMALL:
        if (COLS == 1) small<1>(t, gid.x);
        else if (COLS == 2) small<2>(t, gid.x);
        else if (COLS == 4) small<4>(t, gid.x);
        else if (COLS == 8) small<8>(t, gid.x);
        else small<16>(t, gid.x);
        break;
    }
}
