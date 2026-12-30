// axis T: f32=float f64=double c64=float2 c128=double2
//
// A whole LU panel (columns [k, k + b), b <= 64, rows [k, rows)) on one
// workgroup per matrix, for csrc/dense.cpp's blocked LU (#52, docs/log/M187):
// in place of getrf.slang's START and a STEP per column, one dispatch, for
// panels of up to WG ROWQ rows. Grid (1, batch).
//
// A thread holds ROWQ rows (rows k + t + WG q), and of them a strip of C
// columns at a time in registers. A strip's steps run in registers: at step
// j each thread's best candidate over its rows (largest |a[., j]| as izamax
// measures it, then the lowest position, NaN first: getrf.slang's rule),
// the best of each subgroup by shuffles, and the lane holding that row puts
// it (its strip) in its subgroup's slot; after the step's one barrier every
// thread reduces the slots alike to the pivot, and eliminates its rows'
// strip against the pivot row. Then the strip goes back to a, and the
// panel's columns right of it are updated in one pass: U12 (the strip's
// pivot rows there, less their L11 times the U12 rows above) through shared
// memory, then A22 -= L21 U12 on every row not yet a pivot. Rows stay where
// they are, their positions (where LAPACK's interchanges would put them) in
// registers, as in getrf.slang's PANEL; getrf.slang's SWAP follows.
//
// The pivots are getrf.slang's: the same candidates in the same order of
// preference. The columns right of a strip are updated a strip at a time
// (as LAPACK's blocked getrf2) rather than a column at a time, so they can
// differ in the last bits from the STEP route's.
//
// Subgroups: shuffles and broadcasts, every subgroup full (vkcore creates
// the pipeline with a required subgroup size, kernels.rs, as gemmsg's), of
// 8 to 64 lanes. Which threads form a subgroup is not assumed: a subgroup's
// slot is taken from a counter.
//
// Compile cost: only the loops over a thread's ROWQ rows and C columns are
// unrolled (the step's column picked by comparison). Fully unrolled, the
// strip's steps took slangc 1.5 GB and a minute for a strip of 16 x 4 rows.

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
    uint rows;
    uint ld;
    uint sa;
    uint k;
    uint b;
    uint spiv;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int UNIT = 0;   // no pivoting (pivots j + 1)
[vk::constant_id(1)]
const int ROWQ = 1;   // rows per thread: 1, 2 or 4

#define WG 256
#define NONE 0x7fffffff
#define SLOTS 32      // subgroups per workgroup, at most (S >= 8)

// strip width (kTallCols in csrc/dense.cpp): ROWQ x C entries per thread
#if defined(T_f32)
#define C 16
#else
#define C 8
#endif

#define TALL_E 8                // trailing columns updated at a time
#define TALL_U (C * (64 - C))   // U12: C x (panel width - C)

groupshared uint scount[3];      // slots taken, by step % 3
groupshared R sv[3][SLOTS];      // each subgroup's best candidate
groupshared int sp[3][SLOTS];
groupshared int sr[3][SLOTS];
groupshared T srow[3][SLOTS][C]; // and its row's strip
groupshared T spiv[C][C];        // the strip's pivot rows' strips
groupshared int sprows[C];       // the strip's pivot rows
groupshared int szero[C];        // whether each of the strip's pivots was zero
groupshared T su[TALL_U + TALL_E];  // (+ TALL_E: reads past the last row's tw, unused)

void barrier()
{
    GroupMemoryBarrierWithGroupSync();
}

// Whether candidate (v, pos) beats (bv, bpos): larger, then lower position;
// NaN beats any number (getrf.slang's).
bool better(R v, int pos, R bv, int bpos)
{
    if (isnan(v))
        return !isnan(bv) || pos < bpos;
    if (isnan(bv))
        return false;
    return v > bv || (v == bv && pos < bpos);
}

void tall<let Q : int>(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, ld = p.ld, k = p.k, cend = k + p.b;
    uint lanes = WaveGetLaneCount(), lane = WaveGetLaneIndex();
    if (t < 3)
        scount[t] = 0;
    int pos[Q];
    [ForceUnroll]
    for (uint q = 0; q < Q; q++)
        pos[q] = int(k + t + WG * q);
    uint step = 0;  // (step % 3: the slots' buffer)
    for (uint c0 = k; c0 < cend; c0 += uint(C))
    {
        uint w = min(uint(C), cend - c0);
        // (the previous strip's writes to a visible to the workgroup)
        AllMemoryBarrierWithGroupSync();
        T x[Q][C];
        [ForceUnroll]
        for (uint q = 0; q < Q; q++)
        {
            uint r = k + t + WG * q;
            [ForceUnroll]
            for (uint c = 0; c < C; c++)
                x[q][c] = r < m && c < w ? a[r * ld + c0 + c] : ZERO;
        }
        for (uint i = 0; i < w; i++, step++)
        {
            uint j = c0 + i, buf = step % 3;
            // this thread's rows' entries in column j, and its best candidate
            T xi[Q];
            R bv = R(-1);
            int bpos = NONE, brow = 0;
            [ForceUnroll]
            for (uint q = 0; q < Q; q++)
            {
                uint r = k + t + WG * q;
                T v = ZERO;
                [ForceUnroll]
                for (uint c = 0; c < C; c++)
                    if (c == i)
                        v = x[q][c];
                xi[q] = v;
                bool cand = UNIT != 0 ? r == j : r < m && pos[q] >= int(j);
                if (cand && better(mag1(v), pos[q], bv, bpos))
                {
                    bv = mag1(v);
                    bpos = pos[q];
                    brow = int(r);
                }
            }
            // the subgroup's best (every lane alike)
            for (uint off = 1; off < lanes; off <<= 1)
            {
                R ov = WaveReadLaneAt(bv, lane ^ off);
                int op = WaveReadLaneAt(bpos, lane ^ off);
                int orow = WaveReadLaneAt(brow, lane ^ off);
                if (better(ov, op, bv, bpos))
                {
                    bv = ov;
                    bpos = op;
                    brow = orow;
                }
            }
            uint g = 0;
            if (lane == 0)
            {
                InterlockedAdd(scount[buf], 1u, g);
                sv[buf][g] = bv;
                sp[buf][g] = bpos;
                sr[buf][g] = brow;
            }
            g = WaveReadLaneAt(g, 0);
            [ForceUnroll]
            for (uint q = 0; q < Q; q++)
            {
                if (bpos != NONE && k + t + WG * q == uint(brow))
                {
                    [ForceUnroll]
                    for (uint c = 0; c < C; c++)
                        srow[buf][g][c] = x[q][c];
                }
            }
            // the next step's counter, last used three steps ago (read
            // before the barrier two steps ago; taken from after this one's)
            if (t == 0)
                scount[(step + 1) % 3] = 0;
            // (one barrier a step: this buffer was last read three steps ago)
            barrier();
            uint win = 0, ng = scount[buf];
            for (uint s = 1; s < ng; s++)
                if (better(sv[buf][s], sp[buf][s], sv[buf][win], sp[buf][win]))
                    win = s;
            uint prow = uint(sr[buf][win]), qpos = uint(sp[buf][win]);
            T pivot = srow[buf][win][i];
            bool zero = mag1(pivot) == R(0);
            if (t == 0)
            {
                p.piv[z * p.spiv + j] = int(qpos) + 1;
                if (zero && p.info[z] == 0)
                    p.info[z] = int(j) + 1;
                sprows[i] = int(prow);
                szero[i] = zero ? 1 : 0;
            }
            if (t < C)
                spiv[i][t] = srow[buf][win][t];
            [ForceUnroll]
            for (uint q = 0; q < Q; q++)
            {
                uint r = k + t + WG * q;
                if (r < m && pos[q] >= int(j) && r != prow && !zero)
                {
                    T l = dv(xi[q], pivot);
                    [ForceUnroll]
                    for (uint c = 0; c < C; c++)
                    {
                        if (c == i)
                            x[q][c] = l;
                        else if (c > i)
                            x[q][c] = x[q][c] - mul(l, srow[buf][win][c]);
                    }
                }
                if (r < m)
                    pos[q] = r == prow ? int(j) : (pos[q] == int(j) ? int(qpos) : pos[q]);
            }
        }
        [ForceUnroll]
        for (uint q = 0; q < Q; q++)
        {
            uint r = k + t + WG * q;
            [ForceUnroll]
            for (uint c = 0; c < C; c++)
                if (r < m && c < w)
                    a[r * ld + c0 + c] = x[q][c];
        }
        uint c1 = c0 + w, tw = cend - c1;
        if (tw == 0)
            break;
        barrier();  // (sprows, szero, spiv)
        // U12: column c1 + t of the strip's pivot rows, less their
        // multipliers (left of the diagonal) times the U12 rows above. (The
        // loads first, together: a load after a store to a waited for it.)
        if (t < tw)
        {
            uint c = c1 + t;
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
                if (i < w)
                    su[i * tw + t] = a[uint(sprows[i]) * ld + c];
            for (uint i = 1; i < w; i++)
            {
                T s = su[i * tw + t];
                for (uint i2 = 0; i2 < i; i2++)
                    if (szero[i2] == 0)
                        s = s - mul(spiv[i][i2], su[i2 * tw + t]);
                su[i * tw + t] = s;
            }
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
                if (i < w)
                    a[uint(sprows[i]) * ld + c] = su[i * tw + t];
        }
        barrier();
        // A22 -= L21 U12 on the rows not yet pivots, TALL_E columns at a
        // time with their loads together
        [ForceUnroll]
        for (uint q = 0; q < Q; q++)
        {
            uint r = k + t + WG * q;
            if (r < m && pos[q] >= int(c1))
            {
                for (uint c = 0; c < tw; c += TALL_E)
                {
                    T v[TALL_E];
                    [ForceUnroll]
                    for (uint e = 0; e < TALL_E; e++)
                        v[e] = c + e < tw ? a[r * ld + c1 + c + e] : ZERO;
                    [ForceUnroll]
                    for (uint i = 0; i < C; i++)
                    {
                        if (i < w && szero[i] == 0)
                        {
                            T l = x[q][i];
                            [ForceUnroll]
                            for (uint e = 0; e < TALL_E; e++)
                                v[e] = v[e] - mul(l, su[i * tw + c + e]);
                        }
                    }
                    [ForceUnroll]
                    for (uint e = 0; e < TALL_E; e++)
                        if (c + e < tw)
                            a[r * ld + c1 + c + e] = v[e];
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    if (ROWQ == 1)
        tall<1>(lid.x, gid.y);
    else if (ROWQ == 2)
        tall<2>(lid.x, gid.y);
    else
        tall<4>(lid.x, gid.y);
}
