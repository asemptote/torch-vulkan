// axis T: f32=float f64=double c64=float2 c128=double2
//
// getrf.slang's SMALL (the whole LU factorisation of matrices of at most 64
// rows and columns, several to a workgroup, their rows in registers;
// docs/log/M185) with each step's pivot found by subgroup reductions rather
// than a tree in shared memory (#52, docs/log/M197): two barriers a column
// in place of SMALL's 3 + log2(rows). On the HD 530 the tree was half of
// SMALL's time, and SMALL's barriers and its shared memory are the cost
// there, not the arithmetic.
//
// Layout, arithmetic and pivots are SMALL's: thread t has lane t % L of row
// (t / L) % np of matrix slot t / (np L), its columns lane + L i, i < C; at
// step j the pivot is the row of largest |a[., j]| (izamax's |re| + |im| for
// complex) among the rows at positions >= j, NaN first, then the lowest
// position; l = a[r, j] / pivot and a[r, c] -= l pivot[c] as SMALL does
// them. That preference is a strict total order (positions are unique), so
// the order the candidates are compared in cannot change the pivot, and the
// results are SMALL's (and PANEL's) bit for bit.
//
// A step: the lane holding column j of each row puts the row's candidate and
// a[r, j] in shared memory; barrier; every subgroup reduces its matrix's np
// candidates alike (each lane np / lanes of them, then the subgroup's
// largest value and least position by WaveActiveMax and WaveActiveMin; a
// butterfly of shuffles took up to 1.4x as long), so every thread knows the
// pivot without a further barrier; the pivot row's lanes put the row in
// shared memory; barrier; the elimination. The shared arrays are
// double-buffered by the step's parity, so no barrier ends a step: a step's
// arrays are next written two steps on, after two barriers that every
// thread reaches only once done reading them.
//
// Subgroups: votes and arithmetic, every subgroup full (vkcore creates the
// pipeline with a required subgroup size, kernels.rs). Which threads form a
// subgroup is not assumed: unless every subgroup's threads are of one matrix
// (checked once, workgroup-wide), or with TREE, each step's pivot comes from
// SMALL's tree instead (the same pivot).
//
// Grid (ceil(batch / matrices per workgroup), 1).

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
    uint cols;
    uint ld;
    uint sa;
    uint spiv;
    uint batch;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int UNIT = 0;   // no pivoting (pivots j + 1)
[vk::constant_id(1)]
const int COLS = 8;   // columns per thread (1, 2, 4, 8 or 16)
[vk::constant_id(2)]
const int TREE = 0;   // the pivot from SMALL's tree always (tests: TORCH_VK_LU_SMALL_SG=tree)

#define WG 256
#define NONE 0x7fffffff

// by the step's parity: each row's candidate (value; position 256 + row,
// positions being unique) and a[r, j]; the pivot rows (per x cols <= 256).
// (14 KiB in float64: the HD 530 rounds a workgroup's shared memory up to
// a power of two, and at 32 KiB two workgroups fit a subslice, not three)
groupshared R sv[2][WG];
groupshared int sp[2][WG];
groupshared T scol[2][WG];
groupshared T sprow[2][WG];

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

uint pow2_at_least(uint x)
{
    uint w = 1;
    while (w < x)
        w <<= 1;
    return w;
}

void small<let C : int>(uint t, uint gx)
{
    uint m = p.rows, n = p.cols, kmax = min(m, n);
    uint np = pow2_at_least(m), L = max(pow2_at_least(n) / uint(C), 1u), per = WG / (np * L);
    uint s = t / (np * L), r = (t / L) % np, lane = t % L;
    uint z = gx * per + s, row = s * np + r;  // row: this row's slot in sv, sp, sr, scol
    bool live = s < per && z < p.batch && r < m;
    T* a = p.a + min(z, p.batch - 1) * p.sa;
    T v[C];
    [ForceUnroll]
    for (uint i = 0; i < C; i++)
    {
        uint c = lane + L * i;
        v[i] = live && c < n ? a[r * p.ld + c] : ZERO;
    }
    int pos = live ? int(r) : NONE;
    uint lanes = WaveGetLaneCount(), sl = WaveGetLaneIndex();
    // the shuffles only where every subgroup's threads are of one matrix
    // (the flag in sp[1][0], next written at step 1)
    if (t == 0)
        sp[1][0] = TREE != 0 ? 1 : 0;
    barrier();
    if (!WaveActiveAllEqual(s))
        sp[1][0] = 1;
    barrier();
    bool tree = sp[1][0] != 0;
    for (uint j = 0; j < kmax; j++)
    {
        uint par = j & 1u;
        // this row's a[r, j] and its candidate, from the lane holding column j
        if (s < per && lane == j % L)
        {
            T x = ZERO;
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
                if (i == j / L)
                    x = v[i];
            scol[par][row] = x;
            bool cand = live && pos >= int(j);
            sv[par][row] = cand ? mag1(x) : R(-1);
            sp[par][row] = cand ? pos * 256 + int(r) : NONE;
        }
        barrier();
        uint s0 = min(s, per - 1) * np;
        uint prow, qpos;
        if (!tree)
        {
            // this matrix's np candidates: np / lanes per lane, then the lanes'
            // (values >= 0 order as their bits; -1: not a candidate)
            R bv = R(-1);
            int bpos = NONE;
            for (uint i = sl; i < np; i += lanes)
            {
                if (better(sv[par][s0 + i], sp[par][s0 + i], bv, bpos))
                {
                    bv = sv[par][s0 + i];
                    bpos = sp[par][s0 + i];
                }
            }
            // the subgroup's best (every lane alike): the largest value (NaN
            // first) as unsigned bits, then the least key among those
            uint hi, lo;
#if defined(T_f64) || defined(T_c128)
            asuint(bv, lo, hi);
#else
            hi = asuint(bv);
            lo = 0u;
#endif
            bool nan = isnan(bv), none = bv < R(0);
            hi = nan ? 0xffffffffu : none ? 0u : hi + 1u;
            lo = nan || none ? 0u : lo;
            uint mhi = WaveActiveMax(hi);
#if defined(T_f64) || defined(T_c128)
            uint mlo = WaveActiveMax(hi == mhi ? lo : 0u);
#else
            uint mlo = 0u;
#endif
            bpos = int(WaveActiveMin(hi == mhi && lo == mlo ? uint(bpos) : uint(NONE)));
            prow = uint(bpos) & 255u;
            qpos = uint(bpos) >> 8;
        }
        else
        {
            // SMALL's: the best of each matrix's np rows into its slot s * np
            for (uint w = np / 2; w > 0; w >>= 1)
            {
                if (s < per && lane == 0 && r < w && better(sv[par][row + w], sp[par][row + w], sv[par][row], sp[par][row]))
                {
                    sv[par][row] = sv[par][row + w];
                    sp[par][row] = sp[par][row + w];
                }
                barrier();
            }
            prow = uint(sp[par][s0]) & 255u;
            qpos = uint(sp[par][s0]) >> 8;
        }
        if (UNIT != 0)
        {
            // no pivoting: the row at position j (rows keep their positions)
            prow = j;
            qpos = j;
        }
        T pivot = scol[par][s0 + prow];
        bool zero = mag1(pivot) == R(0);
        if (live && r == prow)
        {
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
            {
                uint c = lane + L * i;
                if (c < n)
                    sprow[par][s * n + c] = v[i];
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
            T l = dv(scol[par][row], pivot);
            [ForceUnroll]
            for (uint i = 0; i < C; i++)
            {
                uint c = lane + L * i;
                if (c == j)
                    v[i] = l;
                else if (c > j && c < n)
                    v[i] = v[i] - mul(l, sprow[par][s * n + c]);
            }
        }
        if (live)
            pos = r == prow ? int(j) : (pos == int(j) ? int(qpos) : pos);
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

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    uint t = lid.x;
    if (COLS == 1) small<1>(t, gid.x);
    else if (COLS == 2) small<2>(t, gid.x);
    else if (COLS == 4) small<4>(t, gid.x);
    else if (COLS == 8) small<8>(t, gid.x);
    else small<16>(t, gid.x);
}
