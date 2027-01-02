// axis T: f32=float f64=double c64=float2 c128=double2
//
// The panel of csrc/dense.cpp's blocked Householder QR (LAPACK's geqrf) over
// many workgroups, two dispatches per column. factor.slang's QR_PANEL
// factored a panel on one workgroup per matrix, a column after another: for a
// tall-skinny matrix (1000 x 64) the panel is the whole matrix, and that was
// 20-40 times CUDA's time (#62).
//
// Matrices are row-major and batched (matrix z at a + z * sa, entry (i, j) at
// [i * ld + j]); the panel is columns [k, k + b), b <= 64, rows [k, rows);
// tau[z * ntau + j]. Rows are split in blocks of `chunks` chunks of RW, one
// block per workgroup, from row j (M180: few workgroups, as each forms the
// reflector from every row and adds up every workgroup's partial sums). Per matrix, refl[z * 4 ...] holds column j's beta, the scale of x
// and tau, for UPD.
//
// OP (GEQRF_*), step j, grid (groups, batch):
//   DOT  every workgroup forms column j's reflector (zlarfg as QR_PANEL: H =
//        I - tau v v^H, v_0 = 1, norms scaled by the largest |part|, a column
//        whose largest part is subnormal counts as zero, H = I; the same
//        arithmetic in each) and leaves the partial sums of v^H a[:, c] over
//        its rows for the panel's later columns c; workgroup 0 records beta,
//        the scale and tau.
//   START, STEP (M181: a dispatch per column): START leaves, per workgroup,
//        column k's sums over its rows below k (the largest |part|, the sum
//        of squares scaled by it, and s_c = sum conj(a[i, k]) a[i, c] for
//        the panel's later columns c), and row k. STEP j adds those up (the
//        same order in each workgroup), forms column j's reflector (beta and
//        tau as DOT, the scaled norm combined from the parts), w_c =
//        conj(tau) (a[j, c] + conj(scale) s_c), updates its rows, stores v,
//        and leaves the same sums for column j + 1 and row j + 1, by the
//        step's parity.
//   UPD  every workgroup adds up the partial sums (the same order in each),
//        a[i, c] -= v_i conj(tau) (v^H a[:, c]) for its rows i and the
//        panel's later columns c, then stores v (x scaled; beta at the
//        diagonal) in column j.
//   SMALL the whole factorisation of matrices of at most 64 rows and 64
//        columns in one dispatch, unblocked as LAPACK's geqr2: for each
//        column j, the reflector (zlarfg, DOT's arithmetic) from a lane a
//        row, then w_c = conj(tau) v^H a[:, c] and a[:, c] -= v w_c, a lane a
//        column. SL = 64 lanes a matrix, SM = WG / SL matrices a workgroup;
//        b = the columns, groups = the matrices of this dispatch. Grid
//        (groups / SM) (M228)

#include "opcodes.slang"

#if defined(T_c64) || defined(T_c128)
#define IS_COMPLEX 1
#if defined(T_c64)
typedef float S;
#else
typedef double S;
#endif
#include "_complex.slang"
typedef S R;
T mul(T a, T b) { return cmul(a, b); }
T dv(T a, T b) { return cdiv(a, b); }
T cj(T a) { return cconj(a); }
R re(T a) { return a.x; }
R mag1(T a) { return abs(a.x) + abs(a.y); }
R norm2(T a) { return a.x * a.x + a.y * a.y; }
T fromr(R r) { return T(r, R(0)); }
T scale(T a, R s) { return T(a.x * s, a.y * s); }
bool is_zero(T a) { return a.x == R(0) && a.y == R(0); }
#else
typedef T R;
T mul(T a, T b) { return a * b; }
T dv(T a, T b) { return a / b; }
T cj(T a) { return a; }
R re(T a) { return a; }
R mag1(T a) { return abs(a); }
R norm2(T a) { return a * a; }
T fromr(R r) { return r; }
T scale(T a, R s) { return a * s; }
bool is_zero(T a) { return a == T(0); }
#endif
#define ONE fromr(R(1))
#define ZERO fromr(R(0))

struct Params
{
    T* a;
    T* tau;
    T* part;  // [batch, groups, PB] partial sums
    T* refl;  // [batch, 4]: beta, scale, tau
    uint rows;
    uint ld;
    uint sa;
    uint k;
    uint b;
    uint j;
    uint groups;
    uint ntau;
    uint chunks;  // chunks of RW rows per workgroup (M180)
    uint pgroups; // STEP: the workgroups of the dispatch before, whose sums it reads
    R* pnorm;     // START, STEP: per workgroup the largest |part| and the sum of squares scaled by it, [batch, 2, groups, 2]
    T* prow;      // and the panel's next row, [batch, 2, PB] (column c at c - k)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = GEQRF_DOT;

#define WG 256
#define PB 64              // panel columns (kBlock in csrc/dense.cpp)
#define LANES (WG / PB)    // row lanes per column
#define RW 256             // rows per workgroup (kGeqrfRows)

groupshared R rval[WG];
groupshared T sval[WG];
groupshared T sv[RW];
groupshared T sref[3];

void barrier()
{
    GroupMemoryBarrierWithGroupSync();
}

R reduce_sum_real(uint t, R v)
{
    rval[t] = v;
    barrier();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (t < s)
            rval[t] += rval[t + s];
        barrier();
    }
    R r = rval[0];
    barrier();
    return r;
}

R reduce_max_real(uint t, R v)
{
    rval[t] = v;
    barrier();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (t < s)
            rval[t] = max(rval[t], rval[t + s]);
        barrier();
    }
    R r = rval[0];
    barrier();
    return r;
}

R min_normal()
{
#if defined(T_f64) || defined(T_c128)
    return asdouble(0u, 0x00100000u);  // 2^-1022
#else
    return asfloat(0x00800000u);  // 2^-126
#endif
}

R sign_of(R x)
{
    return x < R(0) ? R(-1) : R(1);
}

void dot(uint t, uint gx, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, ld = p.ld, j = p.j, cend = p.k + p.b;
    // column j's reflector, from all of its rows
    T alpha = a[j * ld + j];
    R amax = R(0);
    for (uint i = j + 1 + t; i < m; i += WG)
        amax = max(amax, mag1(a[min(i, m - 1) * ld + j]));
    amax = max(reduce_max_real(t, amax), mag1(alpha));
    R part = R(0);
    if (amax >= min_normal())
    {
        for (uint i = j + 1 + t; i < m; i += WG)
            part += norm2(scale(a[min(i, m - 1) * ld + j], R(1) / amax));
    }
    R xnorm2 = reduce_sum_real(t, part);  // (|x|^2 / amax^2)
    // (beta, tau and the scale by thread 0 alone, shared: per-lane float64
    // divisions came out infinite in partly active SIMD threads on the UHD 620)
    if (t == 0)
    {
        R alphr = re(alpha);
        T tj = ZERO, sc = ZERO;
        R beta = alphr;
        if (amax >= min_normal() && (xnorm2 != R(0) || !is_zero(alpha - fromr(alphr))))
        {
            beta = -sign_of(alphr) * amax * sqrt(norm2(scale(alpha, R(1) / amax)) + xnorm2);
#ifdef IS_COMPLEX
            tj = T((beta - alphr) / beta, -alpha.y / beta);
#else
            tj = (beta - alpha) / beta;
#endif
            sc = dv(ONE, alpha - fromr(beta));
        }
        sref[0] = fromr(beta);
        sref[1] = sc;
        sref[2] = tj;
        if (gx == 0)
        {
            p.refl[z * 4] = sref[0];
            p.refl[z * 4 + 1] = sc;
            p.refl[z * 4 + 2] = tj;
            p.tau[z * p.ntau + j] = tj;
        }
    }
    barrier();
    T sc = sref[1], tj = sref[2];
    if (is_zero(tj) || j + 1 >= cend)
        return;  // (uniform: H = I, or no later column in the panel)
    // v for this workgroup's rows, a chunk at a time, and partial sums of
    // v^H a[:, c]
    uint co = t % PB, lane = t / PB, c = j + 1 + co;
    T acc = ZERO;
    for (uint q = 0; q < p.chunks; q++)
    {
        uint r0 = j + (gx * p.chunks + q) * RW, r1 = min(r0 + RW, m);
        if (r0 >= m)
            break;  // (uniform)
        for (uint i = r0 + t; i < r1; i += WG)
            sv[i - r0] = i == j ? ONE : mul(a[i * ld + j], sc);
        barrier();
        if (c < cend)
        {
            for (uint i = r0 + lane; i < r1; i += LANES)
                acc += mul(cj(sv[i - r0]), a[i * ld + c]);
        }
        barrier();  // (sv read before the next chunk's)
    }
    sval[t] = acc;
    barrier();
    if (t < PB)
    {
        T s = sval[t];
        for (uint l = 1; l < LANES; l++)
            s += sval[l * PB + t];
        p.part[(z * p.groups + gx) * PB + t] = s;
    }
}

void upd(uint t, uint gx, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, ld = p.ld, j = p.j, cend = p.k + p.b;
    T beta = p.refl[z * 4], sc = p.refl[z * 4 + 1], tj = p.refl[z * 4 + 2];
    if (is_zero(tj))
        return;  // (uniform: H = I leaves the column as it is)
    uint n = RW * p.chunks, groups = (m - j + n - 1) / n;
    uint b0 = j + gx * n, b1 = min(b0 + n, m);  // this workgroup's rows
    if (j + 1 < cend)
    {
        // w_c = conj(tau) v^H a[:, c], the partial sums in a fixed order
        if (t < PB)
        {
            T s = ZERO;
            for (uint g = 0; g < groups; g++)
                s += p.part[(z * p.groups + g) * PB + t];
            sval[t] = mul(cj(tj), s);
        }
        uint co = t % PB, lane = t / PB, c = j + 1 + co;
        for (uint r0 = b0; r0 < b1; r0 += RW)
        {
            uint r1 = min(r0 + RW, b1);
            for (uint i = r0 + t; i < r1; i += WG)
                sv[i - r0] = i == j ? ONE : mul(a[i * ld + j], sc);
            barrier();
            if (c < cend)
            {
                T w = sval[co];
                for (uint i = r0 + lane; i < r1; i += LANES)
                    a[i * ld + c] = a[i * ld + c] - mul(sv[i - r0], w);
            }
            barrier();
        }
    }
    // column j: v's tail (x scaled) below the diagonal, beta on it
    for (uint i = b0 + t; i < b1; i += WG)
        a[i * ld + j] = i == j ? beta : mul(a[i * ld + j], sc);
}

// x / s, by division: 1 / s overflows for a subnormal s

// (largest |part|, sum of |x / largest|^2) pairs: x into (m, q)
void norm_merge(inout R m, inout R q, R m2, R q2)
{
    if (m2 == R(0))
        return;
    if (m2 > m)
    {
        q = (m > R(0) ? q * ((m / m2) * (m / m2)) : R(0)) + q2;
        m = m2;
    }
    else
        q += q2 * ((m2 / m) * (m2 / m));
}

// The sums of column jn over this workgroup's rows i > jn in [b0, b1) (whose
// entries this dispatch has already written, if any), and row jn if it is
// among them, into parity par.
void leave_sums(uint t, uint gx, uint z, uint jn, uint b0, uint b1, uint par)
{
    T* a = p.a + z * p.sa;
    uint ld = p.ld, k = p.k, cend = k + p.b;
    if (jn >= b0 && jn < b1 && t < cend - jn)
        p.prow[(z * 2 + par) * PB + jn + t - k] = a[jn * ld + jn + t];
    // the part's largest entry, then its sum of squares scaled by that (one
    // division per workgroup: per-lane float64 divisions came out infinite
    // in partly active SIMD threads on the UHD 620, see dot). A part whose
    // largest entry is subnormal counts as zero, as dot counts such a
    // column: where subnormals are flushed it would divide as a zero.
    R mx = R(0);
    for (uint i = max(b0, jn + 1) + t; i < b1; i += WG)
        mx = max(mx, mag1(a[i * ld + jn]));
    mx = reduce_max_real(t, mx);
    if (t == 0)
        rval[0] = mx >= min_normal() ? R(1) / mx : R(0);
    barrier();
    R inv = rval[0];
    barrier();
    uint co = t % PB, lane = t / PB, c = jn + 1 + co;
    T acc = ZERO;
    R q = R(0);
    for (uint r0 = b0; r0 < b1; r0 += RW)
    {
        uint r1 = min(r0 + RW, b1);
        for (uint i = r0 + t; i < r1; i += WG)
        {
            T x = i > jn ? a[i * ld + jn] : ZERO;
            sv[i - r0] = x;
            q += norm2(scale(x, inv));
        }
        barrier();
        if (c < cend)
            for (uint i = r0 + lane; i < r1; i += LANES)
                acc += mul(cj(sv[i - r0]), a[i * ld + c]);
        barrier();
    }
    sval[t] = acc;
    q = reduce_sum_real(t, q);
    uint g = (z * 2 + par) * p.groups + gx;
    if (t < PB)
    {
        T sum = sval[t];
        for (uint l = 1; l < LANES; l++)
            sum += sval[l * PB + t];
        p.part[g * PB + t] = sum;
    }
    if (t == 0)
    {
        p.pnorm[2 * g] = inv > R(0) ? mx : R(0);
        p.pnorm[2 * g + 1] = q;
    }
}

void fstart(uint t, uint gx, uint z)
{
    uint n = RW * p.chunks, b0 = p.k + gx * n, b1 = min(b0 + n, p.rows);
    leave_sums(t, gx, z, p.k, b0, b1, 0);
}

void fstep(uint t, uint gx, uint z)
{
    T* a = p.a + z * p.sa;
    uint m = p.rows, ld = p.ld, j = p.j, k = p.k, cend = k + p.b;
    uint par = (j - k) & 1u;
    uint pg = (z * 2 + par) * p.groups;
    T alpha = p.prow[(z * 2 + par) * PB + j - k];
    // the reflector, from the parts' norms (the same order in every workgroup)
    if (t == 0)
    {
        R amax = R(0), q = R(0);
        for (uint g = 0; g < p.pgroups; g++)
            norm_merge(amax, q, p.pnorm[2 * (pg + g)], p.pnorm[2 * (pg + g) + 1]);
        R xnorm2 = q;  // (|x|^2 / amax^2 over the rows below j)
        if (mag1(alpha) > amax)
        {
            xnorm2 = amax > R(0) ? q * ((amax / mag1(alpha)) * (amax / mag1(alpha))) : R(0);
            amax = mag1(alpha);
        }
        R alphr = re(alpha);
        T tj = ZERO, sc = ZERO;
        R beta = alphr;
        if (amax >= min_normal() && (xnorm2 != R(0) || !is_zero(alpha - fromr(alphr))))
        {
            beta = -sign_of(alphr) * amax * sqrt(norm2(scale(alpha, R(1) / amax)) + xnorm2);
#ifdef IS_COMPLEX
            tj = T((beta - alphr) / beta, -alpha.y / beta);
#else
            tj = (beta - alpha) / beta;
#endif
            sc = dv(ONE, alpha - fromr(beta));
        }
        sref[0] = fromr(beta);
        sref[1] = sc;
        sref[2] = tj;
        if (gx == 0)
            p.tau[z * p.ntau + j] = tj;
    }
    barrier();
    T beta = sref[0], sc = sref[1], tj = sref[2];
    uint n = RW * p.chunks, b0 = j + gx * n, b1 = min(b0 + n, m);
    if (!is_zero(tj))
    {
        // w_c = conj(tau) v^H a[:, c] = conj(tau) (a[j, c] + conj(sc) s_c)
        if (t < PB)
        {
            uint c = j + 1 + t;
            T w = ZERO;
            if (c < cend)
            {
                T s = ZERO;
                for (uint g = 0; g < p.pgroups; g++)
                    s += p.part[(pg + g) * PB + t];
                w = mul(cj(tj), p.prow[(z * 2 + par) * PB + c - k] + mul(cj(sc), s));
            }
            sval[t] = w;
        }
        uint co = t % PB, lane = t / PB, c = j + 1 + co;
        for (uint r0 = b0; r0 < b1; r0 += RW)
        {
            uint r1 = min(r0 + RW, b1);
            for (uint i = r0 + t; i < r1; i += WG)
                sv[i - r0] = i == j ? ONE : mul(a[i * ld + j], sc);
            barrier();
            if (c < cend)
            {
                T w = sval[co];
                for (uint i = r0 + lane; i < r1; i += LANES)
                    a[i * ld + c] = a[i * ld + c] - mul(sv[i - r0], w);
            }
            for (uint i = r0 + t; i < r1; i += WG)
                a[i * ld + j] = i == j ? beta : sv[i - r0];
            AllMemoryBarrierWithGroupSync();  // (this chunk written before sv's next)
        }
    }
    if (j + 1 < cend)
        leave_sums(t, gx, z, j + 1, b0, b1, 1 - par);
}

// ---------------------------------------------------------------- SMALL

#define SL 64          // SMALL: lanes a matrix
#define SM (WG / SL)   // SMALL: matrices a workgroup
groupshared T s_v[WG]; // SMALL: each matrix's v

// The sum (max) of the SL lanes' values of each matrix, in a fixed order
// (rval: SM segments of SL)
R seg_sum_real(uint t, uint l, R x)
{
    rval[t] = x;
    barrier();
    for (uint s = SL / 2; s > 0; s >>= 1)
    {
        if (l < s)
            rval[t] += rval[t + s];
        barrier();
    }
    R r = rval[t - l];
    barrier();
    return r;
}

R seg_max_real(uint t, uint l, R x)
{
    rval[t] = x;
    barrier();
    for (uint s = SL / 2; s > 0; s >>= 1)
    {
        if (l < s)
            rval[t] = max(rval[t], rval[t + s]);
        barrier();
    }
    R r = rval[t - l];
    barrier();
    return r;
}

void small(uint t, uint g)
{
    uint l = t % SL, z = g * SM + t / SL, base = t - l;
    bool live = z < p.groups;
    uint m = p.rows, n = p.b, ld = p.ld, kmax = min(m, n);
    T* a = p.a + (live ? z : 0) * p.sa;
    for (uint j = 0; j < kmax; j++)
    {
        // zlarfg on alpha = a[j, j], x = a[j+1:m, j], lane l holding row j + l
        // (DOT's arithmetic; the same in every lane of a matrix)
        bool mine = live && j + l < m;
        // (the row kept in range: a load under a select may run in every lane,
        // and past the last matrix of a batch it can fault, as latrd's SMALL did
        // on the AMD iGPU)
        T xl = mine ? a[min(j + l, m - 1) * ld + j] : ZERO;
        T alpha = live ? a[j * ld + j] : ZERO;
        R amax = max(seg_max_real(t, l, l >= 1 ? mag1(xl) : R(0)), mag1(alpha));
        R xnorm2 = seg_sum_real(t, l, (l >= 1 && amax >= min_normal()) ? norm2(scale(xl, R(1) / amax)) : R(0));
        R alphr = re(alpha);
        T tj = ZERO, sc = ZERO;
        R beta = alphr;
        if (amax >= min_normal() && (xnorm2 != R(0) || !is_zero(alpha - fromr(alphr))))
        {
            beta = -sign_of(alphr) * amax * sqrt(norm2(scale(alpha, R(1) / amax)) + xnorm2);
#ifdef IS_COMPLEX
            tj = T((beta - alphr) / beta, -alpha.y / beta);
#else
            tj = (beta - alpha) / beta;
#endif
            sc = dv(ONE, alpha - fromr(beta));
        }
        bool h = !is_zero(tj);  // (else H = I: the column stays as it is)
        T vl = mine ? (l == 0 ? ONE : mul(xl, sc)) : ZERO;
        s_v[t] = vl;
        if (live && l == 0)
            p.tau[z * p.ntau + j] = tj;
        barrier();
        // a lane a later column c: w_c = conj(tau) v^H a[j:, c], a[j:, c] -= v w_c
        uint c = j + 1 + l;
        if (live && h && c < n)
        {
            T s = a[j * ld + c];
            for (uint i = 1; j + i < m; i++)
                s += mul(cj(s_v[base + i]), a[(j + i) * ld + c]);
            T w = mul(cj(tj), s);
            a[j * ld + c] = a[j * ld + c] - w;
            for (uint i = 1; j + i < m; i++)
                a[(j + i) * ld + c] = a[(j + i) * ld + c] - mul(s_v[base + i], w);
        }
        // column j: beta on the diagonal, v's tail below
        if (h && mine)
            a[(j + l) * ld + j] = l == 0 ? fromr(beta) : vl;
        AllMemoryBarrierWithGroupSync();  // (column j + 1 written before the next step reads it)
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    switch (OP)
    {
    case GEQRF_DOT: dot(lid.x, gid.x, gid.y); break;
    case GEQRF_UPD: upd(lid.x, gid.x, gid.y); break;
    case GEQRF_START: fstart(lid.x, gid.x, gid.y); break;
    case GEQRF_STEP: fstep(lid.x, gid.x, gid.y); break;
    case GEQRF_SMALL: small(lid.x, gid.x); break;
    }
}
