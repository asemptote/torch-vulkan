// axis T: f32=float f64=double c64=float2 c128=double2
//
// Small dense factorization steps for csrc/dense.cpp (M13), the parts of
// blocked LU and QR (their panels are getrf.slang and geqrf.slang), Cholesky
// and Jacobi eigen/SVD that LAPACK would do on the CPU. Matrices are
// row-major and batched: matrix z starts at a + z * sa
// (row i, column j at [i * ld + j]). One workgroup works on one matrix (or
// one Jacobi pair of one matrix), so steps that depend on each other are
// separated by workgroup barriers; global memory is used throughout.
//
// OP (FACTOR_*):
//   LASWP       apply the first b row interchanges in piv to the rows x cols
//               matrix (in order, or in reverse with UPPER)
//   TRI_INV     inverse of the b x b triangular block at (k, k) (lower or
//               upper per UPPER, unit diagonal per UNIT) into aux (b x b)
//   CHOL_BLOCK  in-place lower Cholesky of the b x b block at (k, k); a
//               non-positive pivot sets info (once) to its 1-based index
//   LARFT       the b x b upper-triangular T of the panel's block reflector
//               H = I - V T V^H (forward, columnwise) into aux2
//   SVD_ROUND   one-sided Jacobi: for column pair `pairs[gid.x]` of the
//               rows x cols matrix W and the cols x cols matrix V (at aux), both
//               column-major (column j at j * ld, V's at j * cols),
//               rotate the two columns to make them orthogonal; the
//               pair's |w_p^H w_q| / (|w_p| |w_q|) into aux2
//   SVD_SMALLS  smalls[z] = min(tol |W_z|_F^2, 1e38) for SVD_ROUND and
//               SVD_SMALL (W column-major as theirs): a workgroup per
//               matrix, so that each matrix's comes out the same in any
//               batch (M203)
//   SVD_NORMS   aux2[z * saux2 + j] = |w_j| for each column j of W_z (as
//               SVD_SMALLS): the singular values, in the same order of
//               additions in any batch (M203)
//   SVD_SMALL   one-sided Jacobi for small matrices, a workgroup per
//               matrix: up to b sweeps of k rounds of SVD_ROUND's rotations
//               (npairs pairs a round, from pairs), stopping once a sweep
//               rotates no pair; then 1 (converged) into aux2 at z * saux2,
//               which a later dispatch skips
//   EIG_COLS    Jacobi eigenvalues, first half of a round: the rotation
//               zeroing A[p, q] for each pair, applied to columns p, q of A
//               and of V (at aux); the rotation into aux2
//   EIG_ROWS    second half: the same rotations applied to rows p, q of A
//   EIG_SMALL   Jacobi eigenvalues for small matrices, a workgroup per
//               matrix: up to b sweeps of k rounds of EIG_COLS' and
//               EIG_ROWS' rotations (npairs pairs a round, from pairs); once
//               a sweep leaves the off-diagonal part negligible, one more,
//               then 2 (done) into aux2 at z * saux2 (1 between dispatches
//               for the last sweep still to come), which a later dispatch
//               skips
//   LU_SOLVE    X = U^{-1} L^{-1} P^T B in place, for LU factors at a of
//               rows <= 64 rows (row stride ld; L unit lower) with pivots
//               piv, and B at aux (rows x cols, row stride cols): a
//               workgroup per matrix (gid.y) and 256 / b of B's columns
//               (gid.x; b = rows' next power of two), a thread per (row,
//               column), the columns in shared memory; with UPPER the
//               adjoint, X = P L^{-H} U^{-H} B
//   LDL         Bunch-Kaufman LDL^T (LDL^H with UPPER = hermitian) of the
//               rows x rows matrix's lower triangle in place, as LAPACK's
//               sytf2 / hetf2 (lower): 1-based pivots into piv, negative
//               for 2 x 2 blocks; the first zero pivot into info; aux is
//               scratch (2 rows per matrix)
//   LDL_SOLVE   solve A X = B from LDL's factors (sytrs / hetrs, lower) for
//               the rows x cols right-hand sides at aux (row stride cols),
//               one thread per column, b workgroups (grid x) sharing the
//               columns of a matrix (grid y)
//   LDL_CONV    L (unit lower) from LDL's factors, the rows' order and the
//               blocks' kinds, for the blocked solve (sytrs2): see ldl_conv
//   LDL_DIAG    B times D^-1 from LDL's factors: see ldl_diag
//   LDL_PANEL   one panel (columns k .. k + b - 1) of the blocked LDL
//               (sytrf / lasyf, lower): see ldl_panel
//
// Complex matrices (c64, c128) follow LAPACK's z* routines: LU pivots on
// |re| + |im| (izamax), Cholesky reads the real part of the diagonal and
// gives A = L L^H, Householder reflectors are H = I - tau v v^H with a real
// beta (zlarfg) and H^H is applied to the panel. The Jacobi steps first
// rotate column q by the phase of the (p, q) entry, which turns each 2 x 2
// problem into the real one.

#include "opcodes.slang"

#if defined(T_c64) || defined(T_c128)
#define IS_COMPLEX 1
#if defined(T_c64)
typedef float S;
#else
typedef double S;
#endif
#include "_complex.slang"
typedef S R;  // the real type
T mul(T a, T b) { return cmul(a, b); }
T dv(T a, T b) { return cdiv(a, b); }
T cj(T a) { return cconj(a); }
R re(T a) { return a.x; }
R mag(T a) { return cabs(a); }
R mag1(T a) { return abs(a.x) + abs(a.y); }  // izamax's |re| + |im|
R norm2(T a) { return a.x * a.x + a.y * a.y; }
T fromr(R r) { return T(r, R(0)); }
bool is_zero(T a) { return a.x == R(0) && a.y == R(0); }
#else
typedef T R;
T mul(T a, T b) { return a * b; }
T dv(T a, T b) { return a / b; }
T cj(T a) { return a; }
R re(T a) { return a; }
R mag(T a) { return abs(a); }
R mag1(T a) { return abs(a); }
R norm2(T a) { return a * a; }
T fromr(R r) { return r; }
bool is_zero(T a) { return a == T(0); }
#endif
#define ONE fromr(R(1))
#define ZERO fromr(R(0))

struct Params
{
    T* a;
    int* piv;
    T* aux;
    T* aux2;
    int* info;
    uint2* pairs;
    uint rows;
    uint cols;
    uint ld;
    uint k;
    uint b;
    uint sa;     // elements between matrices of a
    uint saux;   // ... of aux
    uint saux2;  // ... of aux2
    uint npairs;
    uint spiv;   // elements between pivot vectors
    float tol;   // SVD_ROUND: columns this close to orthogonal are not rotated,
    float pad;
    float* smalls; // nor columns of at most smalls[z] squared norm (negligible beside matrix z's |A|)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = FACTOR_TRI_INV;
[vk::constant_id(1)]
const int UPPER = 0;
[vk::constant_id(2)]
const int UNIT = 0;

#define WG 256
groupshared T sval[WG];
groupshared R rval[WG];
groupshared R rval2[WG];

void barrier()
{
    AllMemoryBarrierWithGroupSync();
}

// Sum of v over the workgroup (all threads get it).
T reduce_sum(uint t, T v)
{
    sval[t] = v;
    barrier();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (t < s)
            sval[t] += sval[t + s];
        barrier();
    }
    T r = sval[0];
    barrier();
    return r;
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

// Two real sums and one T sum at once.
void reduce_sum3(uint t, inout R x, inout R y, inout T z)
{
    rval[t] = x;
    rval2[t] = y;
    sval[t] = z;
    barrier();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (t < s)
        {
            rval[t] += rval[t + s];
            rval2[t] += rval2[t + s];
            sval[t] += sval[t + s];
        }
        barrier();
    }
    x = rval[0];
    y = rval2[0];
    z = sval[0];
    barrier();
}

// The smallest normal R: below it GPUs may flush values to zero.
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

// ---------------------------------------------------------------- row interchanges

void laswp(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    uint ld = p.ld;
    for (uint step = 0; step < p.b; step++)
    {
        // (step clamped: lavapipe also performs the load for step = b, past the
        // loop's end, and with UPPER that is piv[-1], before the allocation)
        uint i = UPPER != 0 ? p.b - 1 - min(step, p.b - 1) : min(step, p.b - 1);
        uint r = min(uint(p.piv[z * p.spiv + i] - 1), p.rows - 1);
        if (r != i)
        {
            for (uint c = t; c < p.cols; c += WG)
            {
                uint cl = min(c, p.cols - 1);  // (lavapipe loads before testing a loop's condition)
                T tmp = a[i * ld + cl];
                a[i * ld + c] = a[r * ld + cl];
                a[r * ld + c] = tmp;
            }
        }
        barrier();
    }
}

// ---------------------------------------------------------------- triangular inverse, Cholesky

void tri_inv(uint t, uint z)
{
    // Thread t computes column t of the inverse by forward substitution. An
    // upper block U is inverted as the lower J U J (J reverses the order of
    // rows and columns): inv(U) = J inv(J U J) J. (One loop shape for both:
    // lavapipe's code for a bottom-up loop here read row -1 of the matrix.)
    T* a = p.a + z * p.sa;
    T* x = p.aux + z * p.saux;
    uint b = p.b, ld = p.ld, k = p.k;
    for (uint c = t; c < b; c += WG)
    {
        uint cc = UPPER != 0 ? b - 1 - c : c;
        for (uint i = 0; i < b; i++)
        {
            uint ii = UPPER != 0 ? b - 1 - i : i;
            T v = i == c ? ONE : ZERO;
            for (uint m = c; m < i; m++)
            {
                uint mm = UPPER != 0 ? b - 1 - m : m;
                v -= mul(a[(k + ii) * ld + k + mm], x[mm * b + cc]);
            }
            x[ii * b + cc] = (UNIT != 0 || i < c) ? v : dv(v, a[(k + ii) * ld + k + ii]);
        }
    }
}

void chol_block(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    uint b = p.b, ld = p.ld, k = p.k;
    for (uint j = 0; j < b; j++)
    {
        R d = re(a[(k + j) * ld + k + j]);
        bool bad = !(d > R(0));  // also NaN
        if (bad)
        {
            if (t == 0 && p.info[z] == 0)
                p.info[z] = int(k + j) + 1;
            return;  // uniform across the workgroup
        }
        R l = sqrt(d);
        barrier();
        if (t == 0)
            a[(k + j) * ld + k + j] = fromr(l);
        for (uint i = j + 1 + t; i < b; i += WG)
            a[(k + i) * ld + k + j] = a[(k + i) * ld + k + j] / l;
        barrier();
        // Trailing lower triangle of the block: a[i, c] -= l_ij conj(l_cj), j < c <= i.
        uint m = b - j - 1;
        for (uint e = t; e < m * m; e += WG)
        {
            uint i = j + 1 + e / m, c = j + 1 + e % m;
            if (c <= i)
                a[(k + i) * ld + k + c] =
                    a[(k + i) * ld + k + c] - mul(a[(k + i) * ld + k + j], cj(a[(k + c) * ld + k + j]));
        }
        barrier();
    }
}

// ---------------------------------------------------------------- QR

// T (b x b, upper) with H_k ... H_{k+b-1} = I - V T V^H: T[j, j] = tau_j,
// T[0:j, j] = -tau_j T[0:j, 0:j] (V[:, 0:j]^H v_j).
void larft(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    T* tau = p.aux + z * p.saux;
    T* tm = p.aux2 + z * p.saux2;
    uint m = p.rows, ld = p.ld, k = p.k, b = p.b;
    for (uint j = 0; j < b; j++)
    {
        T tj = tau[k + j];
        // y[i] = V[:, i]^H v_j for i < j, over rows k + j .. m (v_j is zero above).
        for (uint i = 0; i < j; i++)
        {
            T part = ZERO;
            for (uint r = k + j + t; r < m; r += WG)
            {
                T vi = a[r * ld + k + i];  // r > k + i: below V[:, i]'s unit diagonal
                T vj = r == k + j ? ONE : a[r * ld + k + j];
                part += mul(cj(vi), vj);
            }
            T y = reduce_sum(t, part);
            if (t == 0)
                tm[i * b + j] = y;  // temporarily
        }
        barrier();
        if (t == 0)
        {
            // T[0:j, j] = -tau_j T[0:j, 0:j] y  (T upper triangular; y in column j)
            for (uint i = 0; i < j; i++)
            {
                T s = ZERO;
                for (uint l = i; l < j; l++)
                    s += mul(tm[i * b + l], tm[l * b + j]);
                sval[i] = -mul(tj, s);
            }
            for (uint i = 0; i < j; i++)
                tm[i * b + j] = sval[i];
            tm[j * b + j] = tj;
            for (uint i = j + 1; i < b; i++)
                tm[i * b + j] = ZERO;
        }
        barrier();
    }
}

// ---------------------------------------------------------------- Jacobi


// sqrt(alpha * beta) for the Jacobi orthogonality test. In float32 the
// product overflows from squared norms of about 1e19 (such columns were
// never rotated): two square roots there (M203). float64's product reaches
// that only past 1e154, so it keeps the one root (two cost 5% of a float64
// svd on the HD 530; a select would compute both).
R pair_norm(R alpha, R beta)
{
#if defined(T_f64) || defined(T_c128)
    return sqrt(alpha * beta);
#else
    return sqrt(alpha) * sqrt(beta);
#endif
}

void svd_round(uint t, uint pair, uint z)
{
    T* w = p.a + z * p.sa;
    T* v = p.aux + z * p.saux;
    uint m = p.rows, n = p.cols, ld = p.ld;
    uint2 pq = p.pairs[pair];
    uint col_p = pq.x, col_q = pq.y;
    if (col_p >= n || col_q >= n)
    {
        if (t == 0)
            p.aux2[z * p.saux2 + pair] = ZERO;
        return;  // the dummy partner of an odd column count
    }
    R alpha = R(0), beta = R(0);
    T gamma = ZERO;
    // (column-major: column j's entry i at j * ld + i, and V's at j * n + i)
    for (uint i = t; i < m; i += WG)
    {
        T x = w[col_p * ld + i], y = w[col_q * ld + i];
        alpha += norm2(x);
        beta += norm2(y);
        gamma += mul(cj(x), y);
    }
    reduce_sum3(t, alpha, beta, gamma);
    R g = mag(gamma);
    R small = R(p.smalls[z]);
    bool negligible = alpha <= small || beta <= small;
    R off = (alpha > R(0) && beta > R(0) && !negligible) ? g / pair_norm(alpha, beta) : R(0);
    if (t == 0)
        p.aux2[z * p.saux2 + pair] = fromr(off);
    if (g == R(0) || off <= R(p.tol))  // (as LAPACK's gesvj)
        return;
#ifdef IS_COMPLEX
    // Column q times conj(phase of gamma): then w_p^H w_q' = |gamma|.
    T ph = cj(gamma / g);
    R gr = g;
#else
    T ph = T(1);
    R gr = gamma;
#endif
    R zeta = (beta - alpha) / (R(2) * gr);
    R tt = sign_of(zeta) / (abs(zeta) + sqrt(R(1) + zeta * zeta));
    R c = R(1) / sqrt(R(1) + tt * tt), s = c * tt;
    for (uint i = t; i < m; i += WG)
    {
        T x = w[col_p * ld + i], y = mul(ph, w[col_q * ld + i]);
        w[col_p * ld + i] = c * x - s * y;
        w[col_q * ld + i] = s * x + c * y;
    }
    for (uint i = t; i < n; i += WG)
    {
        T x = v[col_p * n + i], y = mul(ph, v[col_q * n + i]);
        v[col_p * n + i] = c * x - s * y;
        v[col_q * n + i] = s * x + c * y;
    }
}

void svd_smalls(uint t, uint z)
{
    T* w = p.a + z * p.sa;
    R s = R(0);
    for (uint j = 0; j < p.cols; j++)
        for (uint i = t; i < p.rows; i += WG)
            s += norm2(w[j * p.ld + i]);
    s = reduce_sum_real(t, s);
    if (t == 0)
        p.smalls[z] = float(min(R(p.tol) * s, R(1e38)));
}

void svd_norms(uint t, uint z)
{
    // L lanes a column, as SVD_SMALL's pairs (WG / L columns at a time)
    T* w = p.a + z * p.sa;
    uint n = p.cols, L = WG;
    while (L > 1 && L * n > WG)
        L >>= 1;
    uint lane = t % L;
    for (uint j0 = 0; j0 < n; j0 += WG / L)
    {
        uint j = j0 + t / L;
        R s = R(0);
        if (j < n)
            for (uint i = lane; i < p.rows; i += L)
                s += norm2(w[j * p.ld + i]);
        rval[t] = s;
        barrier();
        for (uint st = L / 2; st > 0; st >>= 1)
        {
            if (lane < st)
                rval[t] += rval[t + st];
            barrier();
        }
        if (lane == 0 && j < n)
            p.aux2[z * p.saux2 + j] = fromr(sqrt(rval[t]));
        barrier();
    }
}

// SVD_SMALL: every round's pairs at once, L threads per pair, and the
// sweeps in the kernel (#52 item 3): SVD_ROUND takes a dispatch per round
// and a host read per sweep, most of the time for small matrices.
void svd_small(uint t, uint z)
{
    T* w = p.a + z * p.sa;
    T* v = p.aux + z * p.saux;
    uint m = p.rows, n = p.cols, ld = p.ld, np = p.npairs;
    if (re(p.aux2[z * p.saux2]) != R(0))
        return;  // (uniform: converged in an earlier dispatch)
    R small = R(p.smalls[z]);
    uint L = WG;
    while (L > 1 && L * np > WG)
        L >>= 1;
    uint pi = t / L, lane = t % L;
    for (uint sweep = 0; sweep < p.b; sweep++)
    {
        R worst = R(0);
        for (uint r = 0; r < p.k; r++)
        {
            uint2 pq = pi < np ? p.pairs[r * np + pi] : uint2(n, n);
            bool live = pq.x < n && pq.y < n;
            uint col_p = live ? pq.x : 0, col_q = live ? pq.y : 0;
            R alpha = R(0), beta = R(0);
            T gamma = ZERO;
            if (live)
                for (uint i = lane; i < m; i += L)
                {
                    T x = w[col_p * ld + i], y = w[col_q * ld + i];
                    alpha += norm2(x);
                    beta += norm2(y);
                    gamma += mul(cj(x), y);
                }
            rval[t] = alpha;
            rval2[t] = beta;
            sval[t] = gamma;
            barrier();
            for (uint st = L / 2; st > 0; st >>= 1)
            {
                if (lane < st)
                {
                    rval[t] += rval[t + st];
                    rval2[t] += rval2[t + st];
                    sval[t] += sval[t + st];
                }
                barrier();
            }
            alpha = rval[t - lane];
            beta = rval2[t - lane];
            gamma = sval[t - lane];
            barrier();
            // (every thread forms its pair's rotation, the idle ones from
            // alpha = beta = 0: per-lane float64 divisions came out
            // infinite in partly active SIMD threads on the UHD 620)
            R g = mag(gamma);
            bool negligible = alpha <= small || beta <= small;
            R off = (alpha > R(0) && beta > R(0) && !negligible) ? g / pair_norm(alpha, beta) : R(0);
            worst = max(worst, off);
            bool rotate = live && g != R(0) && off > R(p.tol);
            R gs = g != R(0) ? g : R(1);
#ifdef IS_COMPLEX
            T ph = cj(gamma / gs);
            R gr = gs;
#else
            T ph = T(1);
            R gr = gamma != R(0) ? gamma : R(1);
#endif
            R zeta = (beta - alpha) / (R(2) * gr);
            R tt = sign_of(zeta) / (abs(zeta) + sqrt(R(1) + zeta * zeta));
            R c = R(1) / sqrt(R(1) + tt * tt), s = c * tt;
            if (rotate)
            {
                for (uint i = lane; i < m; i += L)
                {
                    T x = w[col_p * ld + i], y = mul(ph, w[col_q * ld + i]);
                    w[col_p * ld + i] = c * x - s * y;
                    w[col_q * ld + i] = s * x + c * y;
                }
                for (uint i = lane; i < n; i += L)
                {
                    T x = v[col_p * n + i], y = mul(ph, v[col_q * n + i]);
                    v[col_p * n + i] = c * x - s * y;
                    v[col_q * n + i] = s * x + c * y;
                }
            }
            AllMemoryBarrierWithGroupSync();  // (this round's columns before the next's)
        }
        if (reduce_max_real(t, worst) <= R(p.tol))
        {
            if (t == 0)
                p.aux2[z * p.saux2] = ONE;
            return;  // (uniform)
        }
    }
}

void eig_cols(uint t, uint pair, uint z)
{
    T* a = p.a + z * p.sa;
    T* v = p.aux + z * p.saux;
    T* rot = p.aux2 + z * p.saux2;
    uint n = p.cols, ld = p.ld;
    uint2 pq = p.pairs[pair];
    uint i_p = pq.x, i_q = pq.y;
    R c = R(1), s = R(0);
    T ph = ONE;  // A[p, q] / |A[p, q]|
    if (i_p < n && i_q < n)
    {
        T apq = a[i_p * ld + i_q];
        if (!is_zero(apq))
        {
#ifdef IS_COMPLEX
            R g = mag(apq);
            ph = apq / g;
#else
            R g = apq;
#endif
            R theta = (re(a[i_q * ld + i_q]) - re(a[i_p * ld + i_p])) / (R(2) * g);
            R tt = sign_of(theta) / (abs(theta) + sqrt(theta * theta + R(1)));
            c = R(1) / sqrt(tt * tt + R(1));
            s = tt * c;
        }
    }
    // Every thread has read A[p, p], A[q, q] and A[p, q] before any thread
    // rotates them below (threads of a workgroup need not run in lockstep:
    // lavapipe runs it in chunks of SIMD width).
    barrier();
    if (t == 0)
    {
#ifdef IS_COMPLEX
        rot[2 * pair] = T(c, s);
        rot[2 * pair + 1] = ph;
#else
        rot[2 * pair] = c;
        rot[2 * pair + 1] = s;
#endif
    }
    if (s == R(0))
        return;
    // A <- A J, V <- V J for J = diag(1, conj(ph)) [[c, s], [-s, c]] in the
    // (p, q) plane.
    T cph = cj(ph);
    for (uint i = t; i < n; i += WG)
    {
        T x = a[i * ld + i_p], y = mul(cph, a[i * ld + i_q]);
        a[i * ld + i_p] = c * x - s * y;
        a[i * ld + i_q] = s * x + c * y;
        T vx = v[i * n + i_p], vy = mul(cph, v[i * n + i_q]);
        v[i * n + i_p] = c * vx - s * vy;
        v[i * n + i_q] = s * vx + c * vy;
    }
}

// EIG_SMALL: every round's pairs at once, L threads per pair, and the
// sweeps in the kernel (#52 item 3), as SVD_SMALL; the same rotations and
// test for convergence as EIG_COLS, EIG_ROWS and jacobi_eigh's host loop.
void eig_small(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    T* v = p.aux + z * p.saux;
    uint n = p.cols, ld = p.ld, np = p.npairs;
    R state = re(p.aux2[z * p.saux2]);
    if (state >= R(2))
        return;  // (uniform: done in an earlier dispatch)
    bool last = state >= R(1);
    uint L = WG;
    while (L > 1 && L * np > WG)
        L >>= 1;
    uint pi = t / L, lane = t % L;
    // |A|_F^2, which the rotations keep
    R fro2 = R(0);
    for (uint e = t; e < n * n; e += WG)
        fro2 += norm2(a[(e / n) * ld + e % n]);
    fro2 = reduce_sum_real(t, fro2);
    R tol = R(p.tol);
    for (uint sweep = 0; sweep < p.b; sweep++)
    {
        for (uint r = 0; r < p.k; r++)
        {
            uint2 pq = pi < np ? p.pairs[r * np + pi] : uint2(n, n);
            bool live = pq.x < n && pq.y < n;
            uint i_p = live ? pq.x : 0, i_q = live ? pq.y : 0;
            T apq = live ? a[i_p * ld + i_q] : ZERO;
            R app = re(a[i_p * ld + i_p]), aqq = re(a[i_q * ld + i_q]);
            // (every thread forms its pair's rotation, the idle ones and
            // those of a zero A[p, q] from stand-ins: per-lane float64
            // divisions came out infinite in partly active SIMD threads on
            // the UHD 620)
            bool zero = is_zero(apq);
#ifdef IS_COMPLEX
            R g = zero ? R(1) : mag(apq);
            T ph = zero ? ONE : apq / g;
#else
            R g = zero ? R(1) : apq;
            T ph = ONE;
#endif
            R theta = (aqq - app) / (R(2) * g);
            R tt = sign_of(theta) / (abs(theta) + sqrt(theta * theta + R(1)));
            R c = R(1) / sqrt(tt * tt + R(1));
            R s = tt * c;
            if (zero)
            {
                c = R(1);
                s = R(0);
            }
            // (every thread has read A[p, p], A[q, q] and A[p, q] before any
            // rotates them)
            barrier();
            bool rotate = live && s != R(0);
            T cph = cj(ph);
            if (rotate)
                for (uint i = lane; i < n; i += L)
                {
                    // A <- A J, V <- V J for J = diag(1, conj(ph)) [[c, s], [-s, c]]
                    T x = a[i * ld + i_p], y = mul(cph, a[i * ld + i_q]);
                    a[i * ld + i_p] = c * x - s * y;
                    a[i * ld + i_q] = s * x + c * y;
                    T vx = v[i * n + i_p], vy = mul(cph, v[i * n + i_q]);
                    v[i * n + i_p] = c * vx - s * vy;
                    v[i * n + i_q] = s * vx + c * vy;
                }
            AllMemoryBarrierWithGroupSync();  // (every column pair before the rows)
            if (rotate)
                for (uint j = lane; j < n; j += L)
                {
                    // A <- J^H A
                    T x = a[i_p * ld + j], y = mul(ph, a[i_q * ld + j]);
                    a[i_p * ld + j] = c * x - s * y;
                    a[i_q * ld + j] = s * x + c * y;
                }
            AllMemoryBarrierWithGroupSync();  // (this round's rows before the next's)
        }
        if (last)
        {
            if (t == 0)
                p.aux2[z * p.saux2] = fromr(R(2));
            return;  // (uniform)
        }
        // Converged when the off-diagonal part is negligible; then one more
        // sweep (convergence is quadratic): the small eigenvalues of a
        // nearly singular matrix need it well below eps |A|.
        R off2 = R(0);
        for (uint e = t; e < n * n; e += WG)
            if (e / n != e % n)
                off2 += norm2(a[(e / n) * ld + e % n]);
        last = reduce_sum_real(t, off2) <= fro2 * (tol * tol);
    }
    if (t == 0 && last)
        p.aux2[z * p.saux2] = ONE;
}

void eig_rows(uint t, uint pair, uint z)
{
    T* a = p.a + z * p.sa;
    T* rot = p.aux2 + z * p.saux2;
    uint n = p.cols, ld = p.ld;
    uint2 pq = p.pairs[pair];
    uint i_p = pq.x, i_q = pq.y;
#ifdef IS_COMPLEX
    R c = rot[2 * pair].x, s = rot[2 * pair].y;
    T ph = rot[2 * pair + 1];
#else
    R c = rot[2 * pair], s = rot[2 * pair + 1];
    T ph = ONE;
#endif
    if (s == R(0) || i_p >= n || i_q >= n)
        return;
    // A <- J^H A
    for (uint j = t; j < n; j += WG)
    {
        T x = a[i_p * ld + j], y = mul(ph, a[i_q * ld + j]);
        a[i_p * ld + j] = c * x - s * y;
        a[i_q * ld + j] = s * x + c * y;
    }
}

// ---------------------------------------------------------------- small LU solves

// LU_SOLVE's adjoint (M231): A^H = U^H L^H P^T, so U^H Z = B forward,
// L^H W = Z backward, X = P W (the interchanges in reverse), on B's columns
// in shared memory as lu_solve_small. U^H's and L^H's entries are U's and
// L's transposed and conjugated: rows of the factors, read along r.
void lu_solve_small_adjoint(T* a, uint z, uint n, uint k, uint r, uint c, uint rr, uint base, bool live, uint t)
{
    // U^H Z = B (U^H lower, not unit): z_j by every thread of its column
    // (as lu_solve_small's backward substitution), then the rows below it updated
    for (uint j = 0; j < n; j++)
    {
        T zj = dv(sval[base + j], cj(a[j * p.ld + j]));
        barrier();
        if (live && r == j)
            sval[t] = zj;
        else if (live && r > j)
            sval[t] = sval[t] - mul(cj(a[j * p.ld + rr]), zj);
        barrier();
    }
    // L^H W = Z (L^H upper, unit): row j final, the rows above it updated
    for (uint jj = 0; jj + 1 < n; jj++)
    {
        uint j = n - 1 - jj;
        T wj = sval[base + j];
        if (live && r < j)
            sval[t] = sval[t] - mul(cj(a[j * p.ld + rr]), wj);
        barrier();
    }
    // X = P W: the interchanges in reverse, a thread per column
    if (r == 0 && c < k)
        for (uint ii = 0; ii < n; ii++)
        {
            uint i = n - 1 - ii;
            uint q = min(uint(p.piv[z * p.spiv + i] - 1), n - 1);
            T tmp = sval[base + i];
            sval[base + i] = sval[base + q];
            sval[base + q] = tmp;
        }
    barrier();
}

// LU_SOLVE (#52 item 3): the interchanges, the forward and the backward
// substitution in one dispatch, where lu_solve took a dispatch for the
// interchanges and, for each triangle, a block inverse and a product.
void lu_solve_small(uint t, uint tile, uint z)
{
    uint n = p.rows, k = p.cols, np = p.b, cw = WG / np;
    uint r = t % np, cl = t / np, c = tile * cw + cl, base = cl * np;
    T* a = p.a + z * p.sa;
    T* x = p.aux + z * p.saux;
    bool live = r < n && c < k;
    uint rr = min(r, n - 1), cc = min(c, k - 1);  // (lavapipe loads before testing)
    sval[t] = live ? x[rr * k + cc] : ZERO;
    barrier();
    if (UPPER != 0)
    {
        lu_solve_small_adjoint(a, z, n, k, r, c, rr, base, live, t);
        if (live)
            x[rr * k + cc] = sval[t];
        return;
    }
    // P^T B: the interchanges in order, a thread per column
    if (r == 0 && c < k)
        for (uint i = 0; i < n; i++)
        {
            uint q = min(uint(p.piv[z * p.spiv + i] - 1), n - 1);
            T tmp = sval[base + i];
            sval[base + i] = sval[base + q];
            sval[base + q] = tmp;
        }
    barrier();
    // L Y = P^T B (L unit lower): row j final, the rows below it updated
    for (uint j = 0; j + 1 < n; j++)
    {
        T yj = sval[base + j];
        if (live && r > j)
            sval[t] = sval[t] - mul(a[rr * p.ld + j], yj);
        barrier();
    }
    // U X = Y: x_j by every thread of its column (per-lane float64 divisions
    // came out infinite in partly active SIMD threads on the UHD 620), then
    // the rows above it updated
    for (uint jj = 0; jj < n; jj++)
    {
        uint j = n - 1 - jj;
        T xj = dv(sval[base + j], a[j * p.ld + j]);
        barrier();
        if (live && r == j)
            sval[t] = xj;
        else if (live && r < j)
            sval[t] = sval[t] - mul(a[rr * p.ld + j], xj);
        barrier();
    }
    if (live)
        x[rr * k + cc] = sval[t];
}

// ---------------------------------------------------------------- LDL (Bunch-Kaufman)

groupshared int g_kp;
groupshared int g_kstep;

// The diagonal's magnitude as the pivot tests see it (hetf2 reads the real part).
R diag_mag(T x)
{
    return UPPER != 0 ? abs(re(x)) : mag1(x);
}

// The conjugate for hermitian factorizations, the value for symmetric ones.
T hc(T x)
{
    return UPPER != 0 ? cj(x) : x;
}

T real_part(T x)
{
    return fromr(re(x));
}

void ldl(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    T* w = p.aux + z * p.saux;
    uint n = p.rows, ld = p.ld;
    const R alpha = (R(1) + sqrt(R(17))) / R(8);
    uint k = 0;
    while (k < n)
    {
        if (t == 0)
        {
            int kstep = 1;
            uint kp = k;
            R absakk = diag_mag(a[k * ld + k]);
            uint imax = k;
            R colmax = R(0);
            for (uint i = k + 1; i < n; i++)
            {
                R v = mag1(a[i * ld + k]);
                if (v > colmax)
                {
                    colmax = v;
                    imax = i;
                }
            }
            if (max(absakk, colmax) == R(0) || isnan(absakk))
            {
                if (p.info[z] == 0)
                    p.info[z] = int(k) + 1;
                kstep = 0;  // no update (LAPACK continues with the next column)
            }
            else if (!(absakk >= alpha * colmax))
            {
                R rowmax = R(0);
                for (uint j = k; j < imax; j++)
                    rowmax = max(rowmax, mag1(a[imax * ld + j]));
                for (uint j = imax + 1; j < n; j++)
                    rowmax = max(rowmax, mag1(a[j * ld + imax]));
                if (absakk >= alpha * colmax * (colmax / rowmax))
                    kp = k;
                else if (diag_mag(a[imax * ld + imax]) >= alpha * rowmax)
                    kp = imax;
                else
                {
                    kp = imax;
                    kstep = 2;
                }
            }
            g_kp = int(kp);
            g_kstep = kstep;
            uint steps = kstep == 0 ? 1u : uint(kstep);
            if (steps == 1)
                p.piv[z * p.spiv + k] = int(kp) + 1;
            else
            {
                p.piv[z * p.spiv + k] = -(int(kp) + 1);
                p.piv[z * p.spiv + k + 1] = -(int(kp) + 1);
            }
        }
        barrier();
        int kstep = g_kstep;
        uint kp = uint(g_kp);
        barrier();
        if (kstep == 0)
        {
            k += 1;
            continue;
        }
        uint kk = k + uint(kstep) - 1;
        if (kp != kk)
        {
            // Interchange rows and columns kk and kp of the trailing submatrix.
            for (uint i = kp + 1 + t; i < n; i += WG)
            {
                T tmp = a[i * ld + kk];
                a[i * ld + kk] = a[i * ld + kp];
                a[i * ld + kp] = tmp;
            }
            for (uint j = kk + 1 + t; j < kp; j += WG)
            {
                T tmp = hc(a[j * ld + kk]);
                a[j * ld + kk] = hc(a[kp * ld + j]);
                a[kp * ld + j] = tmp;
            }
            if (t == 0)
            {
                if (UPPER != 0)
                    a[kp * ld + kk] = cj(a[kp * ld + kk]);
                T tmp = a[kk * ld + kk];
                a[kk * ld + kk] = a[kp * ld + kp];
                a[kp * ld + kp] = tmp;
                if (kstep == 2)
                {
                    tmp = a[(k + 1) * ld + k];
                    a[(k + 1) * ld + k] = a[kp * ld + k];
                    a[kp * ld + k] = tmp;
                }
            }
            barrier();
        }
        if (UPPER != 0 && t == 0)
        {
            a[k * ld + k] = real_part(a[k * ld + k]);
            if (kstep == 2)
                a[(k + 1) * ld + k + 1] = real_part(a[(k + 1) * ld + k + 1]);
        }
        barrier();
        if (kstep == 1)
        {
            if (k + 1 < n)
            {
                // A22 -= d11 x x^T (x^H), then x *= d11, x = A[k+1.., k].
                T d11 = UPPER != 0 ? fromr(R(1) / re(a[k * ld + k])) : dv(ONE, a[k * ld + k]);
                uint m = n - k - 1;
                for (uint e = t; e < m * m; e += WG)
                {
                    uint i = k + 1 + e / m, j = k + 1 + e % m;
                    if (j <= i)
                    {
                        T upd = a[i * ld + j] + mul(a[i * ld + k], -mul(d11, hc(a[j * ld + k])));
                        a[i * ld + j] = (UPPER != 0 && i == j) ? real_part(upd) : upd;
                    }
                }
                barrier();
                for (uint i = k + 1 + t; i < n; i += WG)
                    a[i * ld + k] = mul(d11, a[i * ld + k]);
                barrier();
            }
        }
        else if (k + 2 < n)
        {
            T d11, d22, d21, dd, tt;
            if (UPPER != 0)
            {
                R d = mag(a[(k + 1) * ld + k]);
                d11 = fromr(re(a[(k + 1) * ld + k + 1]) / d);
                d22 = fromr(re(a[k * ld + k]) / d);
                tt = fromr(R(1) / (re(d11) * re(d22) - R(1)));
                d21 = a[(k + 1) * ld + k] / d;
                dd = fromr(re(tt) / d);
            }
            else
            {
                T e21 = a[(k + 1) * ld + k];
                d11 = dv(a[(k + 1) * ld + k + 1], e21);
                d22 = dv(a[k * ld + k], e21);
                tt = dv(ONE, mul(d11, d22) - ONE);
                dd = dv(tt, e21);
                d21 = ONE;
            }
            for (uint j = k + 2 + t; j < n; j += WG)
            {
                T ajk = a[j * ld + k], ajk1 = a[j * ld + k + 1];
                w[j] = mul(dd, mul(d11, ajk) - mul(d21, ajk1));
                w[n + j] = mul(dd, mul(d22, ajk1) - mul(cj(d21), ajk));
            }
            barrier();
            uint m = n - k - 2;
            for (uint e = t; e < m * m; e += WG)
            {
                uint i = k + 2 + e / m, j = k + 2 + e % m;
                if (j <= i)
                {
                    T upd = a[i * ld + j] - mul(a[i * ld + k], hc(w[j])) - mul(a[i * ld + k + 1], hc(w[n + j]));
                    a[i * ld + j] = (UPPER != 0 && i == j) ? real_part(upd) : upd;
                }
            }
            barrier();
            for (uint j = k + 2 + t; j < n; j += WG)
            {
                a[j * ld + k] = w[j];
                a[j * ld + k + 1] = w[n + j];
            }
            barrier();
        }
        k += uint(kstep);
    }
}

// LDL_PANEL: one panel of the blocked factorisation (LAPACK's sytrf, lower,
// as lasyf): columns p.k .. p.k + p.b - 1 of the matrix at a, Bunch-Kaufman
// pivoting as LDL's (`ldl`), the trailing matrix's updates delayed. The
// columns this panel factors are kept at aux, unscaled (X: L D) and scaled
// (L, at aux2), rows interchanged as the trailing matrix's, as row-major
// rows x (p.b + 1) matrices; the host subtracts X L^T (L^H) from the
// trailing matrix (rows and columns from p.k + p.b) after the panel. Each
// column is brought up to date against the panel's earlier ones before its
// pivot is chosen, on the same values LDL would see (in another order of
// additions). A 2 x 2 pivot at the panel's last column is left for the next
// panel (lasyf's kb = nb - 1): the column is brought up to date in a and
// its pivot left 0, so the next panel starts there. Scratch after X: the
// column being factored (u), the next (u2) and column imax (v), n each.
groupshared int g_imax;
groupshared int g_need;
groupshared uint ival[WG];

// The first i in [lo, hi) with the largest mag1(x[i]) above 0 (as LDL's
// scan: a larger magnitude, then the lower index; NaN never), or `none`,
// and its magnitude (0 for none), over the workgroup.
uint argmax_mag1(uint t, T* x, uint lo, uint hi, uint none, out R best)
{
    R m = R(0);
    uint im = none;
    for (uint i = lo + t; i < hi; i += WG)
    {
        R v = mag1(x[i]);
        if (v > m)
        {
            m = v;
            im = i;
        }
    }
    rval[t] = m;
    ival[t] = im;
    barrier();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (t < s)
        {
            R o = rval[t + s];
            uint oi = ival[t + s];
            if (o > rval[t] || (o == rval[t] && o > R(0) && oi < ival[t]))
            {
                rval[t] = o;
                ival[t] = oi;
            }
        }
        barrier();
    }
    best = rval[0];
    uint r = ival[0];
    barrier();
    return r;
}

// The largest mag1(x[j]) for j in [lo, hi) but `skip`, over the workgroup.
R max_mag1(uint t, T* x, uint lo, uint hi, uint skip)
{
    R m = R(0);
    for (uint j = lo + t; j < hi; j += WG)
        if (j != skip)
            m = max(m, mag1(x[j]));
    return reduce_max_real(t, m);
}

// Column c (rows from r0) of the matrix at a brought up to date against
// the panel's first `cols` columns: x_i = a_ic - sum_q X_iq conj?(L_cq).
// Lower element (i, c) for i >= c; above the diagonal, the symmetric one.
T ldl_current(T* a, T* X, T* L, uint ld, uint W, uint i, uint c, uint cols)
{
    uint r = max(i, c), q = min(i, c);
    T x = a[r * ld + q];
    for (uint j = 0; j < cols; j++)
        x = x - mul(X[r * W + j], hc(L[q * W + j]));
    if (UPPER != 0 && r == q)
        x = real_part(x);
    return (i < c && UPPER != 0) ? cj(x) : x;
}

void ldl_panel(uint t, uint z)
{
    T* a = p.a + z * p.sa;
    uint n = p.rows, ld = p.ld, nb = p.b, W = nb + 1;
    T* X = p.aux + z * p.saux;
    T* L = p.aux2 + z * p.saux2;
    T* u = X + n * W;
    T* u2 = u + n;
    T* v = u2 + n;
    int* piv = p.piv + z * p.spiv;
    const R alpha = (R(1) + sqrt(R(17))) / R(8);
    for (uint e = t; e < n * W; e += WG)
    {
        X[e] = ZERO;
        L[e] = ZERO;
    }
    uint P = p.k, end = min(P + nb, n);
    uint k = (P > 0 && piv[P - 1] == 0) ? P - 1 : P;  // a column the last panel left
    uint c = 0;  // the panel's columns so far
    barrier();
    while (k < end)
    {
        // Column k, current, at u.
        for (uint i = k + t; i < n; i += WG)
            u[i] = ldl_current(a, X, L, ld, W, i, k, c);
        barrier();
        R colmax;
        uint imax0 = argmax_mag1(t, u, k + 1, n, k, colmax);
        if (t == 0)
        {
            R absakk = diag_mag(u[k]);
            uint imax = imax0;
            g_imax = int(imax);
            g_need = 0;
            g_kp = int(k);
            g_kstep = 1;
            if (max(absakk, colmax) == R(0) || isnan(absakk))
            {
                if (p.info[z] == 0)
                    p.info[z] = int(k) + 1;
                g_kstep = 0;
            }
            else if (!(absakk >= alpha * colmax))
                g_need = 1;
        }
        barrier();
        uint imax = uint(g_imax);
        if (g_need != 0)
        {
            // Column imax, current, at v (rows from k).
            for (uint j = k + t; j < n; j += WG)
                v[j] = ldl_current(a, X, L, ld, W, j, imax, c);
            barrier();
            R rowmax = max_mag1(t, v, k, n, imax);
            if (t == 0)
            {
                R absakk = diag_mag(u[k]), colmax = mag1(u[imax]);
                if (absakk >= alpha * colmax * (colmax / rowmax))
                    g_kp = int(k);
                else if (diag_mag(v[imax]) >= alpha * rowmax)
                    g_kp = int(imax);
                else
                {
                    g_kp = int(imax);
                    g_kstep = 2;
                }
            }
            barrier();
        }
        int kstep = g_kstep;
        uint kp = uint(g_kp);
        barrier();
        if (kstep == 2 && k + 1 == end && end < n)
        {
            // Left for the next panel: column k current in a, pivot 0.
            for (uint i = k + t; i < n; i += WG)
                a[i * ld + k] = u[i];
            barrier();
            break;
        }
        if (t == 0)
        {
            if (kstep == 2)
            {
                piv[k] = -(int(kp) + 1);
                piv[k + 1] = -(int(kp) + 1);
            }
            else
                piv[k] = int(kp) + 1;
        }
        if (kstep == 0)
        {
            for (uint i = k + t; i < n; i += WG)
                a[i * ld + k] = u[i];
            barrier();
            k += 1;
            c += 1;
            continue;
        }
        uint kk = k + uint(kstep) - 1;
        if (kp != kk)
        {
            // As LDL's interchange, on the values not yet current, and the
            // panel's rows kk and kp with them.
            for (uint i = kp + 1 + t; i < n; i += WG)
            {
                T tmp = a[i * ld + kk];
                a[i * ld + kk] = a[i * ld + kp];
                a[i * ld + kp] = tmp;
            }
            for (uint j = kk + 1 + t; j < kp; j += WG)
            {
                T tmp = hc(a[j * ld + kk]);
                a[j * ld + kk] = hc(a[kp * ld + j]);
                a[kp * ld + j] = tmp;
            }
            for (uint j = t; j < c; j += WG)
            {
                T tmp = X[kk * W + j];
                X[kk * W + j] = X[kp * W + j];
                X[kp * W + j] = tmp;
                tmp = L[kk * W + j];
                L[kk * W + j] = L[kp * W + j];
                L[kp * W + j] = tmp;
            }
            if (t == 0)
            {
                if (UPPER != 0)
                    a[kp * ld + kk] = cj(a[kp * ld + kk]);
                T tmp = a[kk * ld + kk];
                a[kk * ld + kk] = a[kp * ld + kp];
                a[kp * ld + kp] = tmp;
                if (kstep == 2)
                {
                    tmp = a[(k + 1) * ld + k];
                    a[(k + 1) * ld + k] = a[kp * ld + k];
                    a[kp * ld + k] = tmp;
                }
            }
            barrier();
        }
        // The pivot's columns, current (u, and u2 for a 2 x 2).
        for (uint i = k + t; i < n; i += WG)
        {
            u[i] = ldl_current(a, X, L, ld, W, i, k, c);
            if (kstep == 2 && i > k)
                u2[i] = ldl_current(a, X, L, ld, W, i, k + 1, c);
        }
        barrier();
        if (kstep == 1)
        {
            T d11 = UPPER != 0 ? fromr(R(1) / re(u[k])) : dv(ONE, u[k]);
            if (t == 0)
                a[k * ld + k] = u[k];
            for (uint i = k + 1 + t; i < n; i += WG)
            {
                T l = mul(d11, u[i]);
                X[i * W + c] = u[i];
                L[i * W + c] = l;
                a[i * ld + k] = l;
            }
        }
        else
        {
            T d11, d22, d21, dd, tt;
            if (UPPER != 0)
            {
                R d = mag(u[k + 1]);
                d11 = fromr(re(u2[k + 1]) / d);
                d22 = fromr(re(u[k]) / d);
                tt = fromr(R(1) / (re(d11) * re(d22) - R(1)));
                d21 = u[k + 1] / d;
                dd = fromr(re(tt) / d);
            }
            else
            {
                T e21 = u[k + 1];
                d11 = dv(u2[k + 1], e21);
                d22 = dv(u[k], e21);
                tt = dv(ONE, mul(d11, d22) - ONE);
                dd = dv(tt, e21);
                d21 = ONE;
            }
            if (t == 0)
            {
                a[k * ld + k] = u[k];
                a[(k + 1) * ld + k] = u[k + 1];
                a[(k + 1) * ld + k + 1] = u2[k + 1];
            }
            for (uint j = k + 2 + t; j < n; j += WG)
            {
                T ajk = u[j], ajk1 = u2[j];
                T w1 = mul(dd, mul(d11, ajk) - mul(d21, ajk1));
                T w2 = mul(dd, mul(d22, ajk1) - mul(cj(d21), ajk));
                X[j * W + c] = ajk;
                X[j * W + c + 1] = ajk1;
                L[j * W + c] = w1;
                L[j * W + c + 1] = w2;
                a[j * ld + k] = w1;
                a[j * ld + k + 1] = w2;
            }
        }
        barrier();
        k += uint(kstep);
        c += uint(kstep);
    }
}

void ldl_solve(uint t, uint z, uint g)
{
    T* a = p.a + z * p.sa;
    T* b = p.aux + z * p.saux;
    int* piv = p.piv + z * p.spiv;
    uint n = p.rows, ld = p.ld, nr = p.cols;
    // Indices stay in range on every path, also those a lane does not take
    // (lavapipe's code performs loads there too: see eig.slang's qr): the
    // pivot is decoded before the branch, and k / k + 1 / k - 1 are clamped.
    for (uint c = g * WG + t; c < nr; c += p.b * WG)
    {
        // L D y = P b
        uint k = 0;
        while (k < n)
        {
            int pk = piv[min(k, n - 1)];
            uint kp = min(uint(abs(pk) - 1), n - 1);
            if (pk > 0)
            {
                if (kp != k)
                {
                    T tmp = b[k * nr + c];
                    b[k * nr + c] = b[kp * nr + c];
                    b[kp * nr + c] = tmp;
                }
                T bk = b[k * nr + c];
                for (uint i = k + 1; i < n; i++)
                    b[i * nr + c] = b[i * nr + c] - mul(a[i * ld + k], bk);
                T inv = UPPER != 0 ? fromr(R(1) / re(a[k * ld + k])) : dv(ONE, a[k * ld + k]);
                b[k * nr + c] = mul(inv, b[k * nr + c]);
                k += 1;
            }
            else
            {
                uint k1 = min(k + 1, n - 1);  // (k + 1 < n in a 2 x 2 block)
                if (kp != k1)
                {
                    T tmp = b[k1 * nr + c];
                    b[k1 * nr + c] = b[kp * nr + c];
                    b[kp * nr + c] = tmp;
                }
                T bk0 = b[k * nr + c], bk1 = b[k1 * nr + c];
                for (uint i = k + 2; i < n; i++)
                    b[i * nr + c] = b[i * nr + c] - mul(a[i * ld + k], bk0);
                for (uint i = k + 2; i < n; i++)
                    b[i * nr + c] = b[i * nr + c] - mul(a[i * ld + k1], bk1);
                T akm1k = a[k1 * ld + k];
                T akm1 = dv(a[k * ld + k], hc(akm1k));
                T ak = dv(a[k1 * ld + k1], akm1k);
                T denom = mul(akm1, ak) - ONE;
                T bkm1 = dv(b[k * nr + c], hc(akm1k));
                T bkk = dv(b[k1 * nr + c], akm1k);
                b[k * nr + c] = dv(mul(ak, bkm1) - bkk, denom);
                b[k1 * nr + c] = dv(mul(akm1, bkk) - bkm1, denom);
                k += 2;
            }
        }
        // L^T x = y (L^H for hermitian), then undo the interchanges.
        int kb = int(n) - 1;
        while (kb >= 0)
        {
            uint k2 = uint(max(kb, 0));
            int pk = piv[k2];
            uint kp = min(uint(abs(pk) - 1), n - 1);
            if (pk > 0)
            {
                T s = ZERO;
                for (uint i = k2 + 1; i < n; i++)
                    s += mul(hc(a[i * ld + k2]), b[i * nr + c]);
                b[k2 * nr + c] = b[k2 * nr + c] - s;
                if (kp != k2)
                {
                    T tmp = b[k2 * nr + c];
                    b[k2 * nr + c] = b[kp * nr + c];
                    b[kp * nr + c] = tmp;
                }
                kb -= 1;
            }
            else
            {
                uint km1 = max(k2, 1u) - 1;  // (k2 >= 1 in a 2 x 2 block)
                T s = ZERO, s1 = ZERO;
                for (uint i = k2 + 1; i < n; i++)
                {
                    s += mul(hc(a[i * ld + k2]), b[i * nr + c]);
                    s1 += mul(hc(a[i * ld + km1]), b[i * nr + c]);
                }
                b[k2 * nr + c] = b[k2 * nr + c] - s;
                b[km1 * nr + c] = b[km1 * nr + c] - s1;
                if (kp != k2)
                {
                    T tmp = b[k2 * nr + c];
                    b[k2 * nr + c] = b[kp * nr + c];
                    b[kp * nr + c] = tmp;
                }
                kb -= 2;
            }
        }
    }
}

[shader("compute")]
// LDL_CONV: L at aux (rows x rows, row-major, unit lower) from LDL's factors
// at a and piv, as LAPACK's syconv ('L', 'C'): the 2 x 2 blocks' off-diagonal
// D entries zeroed, and each later interchange applied to the earlier
// columns. A thread per column (grid x: columns / WG; grid y: matrices).
// Thread 0 of group 0 also writes, at info, the rows' order (P^T b =
// b[order], sytrs2's interchanges) and then each row's kind (0: a 1 x 1
// block; 1 and 2: the first and second rows of a 2 x 2 block).
void ldl_conv(uint t, uint z, uint g)
{
    T* a = p.a + z * p.sa;
    T* l = p.aux + z * p.saux;
    int* piv = p.piv + z * p.spiv;
    int* ord = p.info + z * 2 * p.rows;
    uint n = p.rows, ld = p.ld;
    uint j = g * WG + t;
    if (j < n)
    {
        for (uint i = 0; i < n; i++)
            l[i * n + j] = i > j ? a[i * ld + j] : (i == j ? ONE : ZERO);
        uint s = 0;
        while (s < n)
        {
            int ps = piv[s];
            uint kp = min(uint(abs(ps) - 1), n - 1);
            uint r = ps > 0 ? s : min(s + 1, n - 1);  // (the row a step swaps)
            if (ps < 0 && s == j)
                l[r * n + j] = ZERO;  // (D's off-diagonal entry)
            if (s > j && kp != r)
            {
                T tmp = l[r * n + j];
                l[r * n + j] = l[kp * n + j];
                l[kp * n + j] = tmp;
            }
            s += ps > 0 ? 1 : 2;
        }
    }
    if (g == 0 && t == 0)
    {
        for (uint i = 0; i < n; i++)
            ord[i] = int(i);
        uint s = 0;
        while (s < n)
        {
            int ps = piv[s];
            uint kp = min(uint(abs(ps) - 1), n - 1);
            uint r = ps > 0 ? s : min(s + 1, n - 1);
            int tmp = ord[r];
            ord[r] = ord[kp];
            ord[kp] = tmp;
            ord[n + s] = ps > 0 ? 0 : 1;
            if (ps < 0)
                ord[n + r] = 2;
            s += ps > 0 ? 1 : 2;
        }
    }
}

// LDL_DIAG: B at aux (rows x cols, row stride cols) times D^-1, D the block
// diagonal of LDL's factors at a, with the row kinds LDL_CONV wrote at info;
// each block as LDL_SOLVE divides it. Columns as LDL_SOLVE's.
void ldl_diag(uint t, uint z, uint g)
{
    T* a = p.a + z * p.sa;
    T* b = p.aux + z * p.saux;
    int* kind = p.info + z * 2 * p.rows + p.rows;
    uint n = p.rows, ld = p.ld, nr = p.cols;
    for (uint c = g * WG + t; c < nr; c += p.b * WG)
    {
        for (uint i = 0; i < n; i++)
        {
            int kd = kind[i];
            if (kd == 0)
            {
                T inv = UPPER != 0 ? fromr(R(1) / re(a[i * ld + i])) : dv(ONE, a[i * ld + i]);
                b[i * nr + c] = mul(inv, b[i * nr + c]);
            }
            else if (kd == 1)
            {
                uint i1 = min(i + 1, n - 1);
                T akm1k = a[i1 * ld + i];
                T akm1 = dv(a[i * ld + i], hc(akm1k));
                T ak = dv(a[i1 * ld + i1], akm1k);
                T denom = mul(akm1, ak) - ONE;
                T bkm1 = dv(b[i * nr + c], hc(akm1k));
                T bkk = dv(b[i1 * nr + c], akm1k);
                b[i * nr + c] = dv(mul(ak, bkm1) - bkk, denom);
                b[i1 * nr + c] = dv(mul(akm1, bkk) - bkm1, denom);
            }
        }
    }
}

[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    uint t = lid.x;
    switch (OP)
    {
    case FACTOR_LASWP: laswp(t, gid.x); break;
    case FACTOR_TRI_INV: tri_inv(t, gid.x); break;
    case FACTOR_CHOL_BLOCK: chol_block(t, gid.x); break;
    case FACTOR_LARFT: larft(t, gid.x); break;
    case FACTOR_SVD_ROUND: svd_round(t, gid.x, gid.y); break;
    case FACTOR_SVD_SMALL: svd_small(t, gid.x); break;
    case FACTOR_SVD_SMALLS: svd_smalls(t, gid.x); break;
    case FACTOR_SVD_NORMS: svd_norms(t, gid.x); break;
    case FACTOR_EIG_COLS: eig_cols(t, gid.x, gid.y); break;
    case FACTOR_EIG_SMALL: eig_small(t, gid.x); break;
    case FACTOR_LDL: ldl(t, gid.x); break;
    case FACTOR_LU_SOLVE: lu_solve_small(t, gid.x, gid.y); break;
    case FACTOR_LDL_SOLVE: ldl_solve(t, gid.y, gid.x); break;
    case FACTOR_LDL_CONV: ldl_conv(t, gid.y, gid.x); break;
    case FACTOR_LDL_DIAG: ldl_diag(t, gid.y, gid.x); break;
    case FACTOR_LDL_PANEL: ldl_panel(t, gid.x); break;
    default: eig_rows(t, gid.x, gid.y); break;  // FACTOR_EIG_ROWS
    }
}
