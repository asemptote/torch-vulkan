// axis T: c64=float2 c128=double2
// axis V: w=uint n=uint
//
// General (nonsymmetric) eigendecomposition for csrc/dense.cpp (M14), in
// complex arithmetic (real matrices are converted first). One workgroup per
// matrix; matrices are row-major n x n, matrix z at a + z * n * n.
//
// OP (EIG_*):
//   HESSENBERG  reduce A (at a) to upper Hessenberg form H by Householder
//               similarities, accumulating the unitary Z (at z, A = Z H Z^H);
//               aux is scratch for the reflector (n per matrix)
//   QR          up to `budget` shifted QR sweeps (single Wilkinson shift,
//               Givens rotations chasing the bulge) on H, accumulated into Z,
//               deflating from the bottom; state[4 z] is the last unconverged
//               row (-1 when H is triangular: the complex Schur form), and
//               state[4 z + 1] the sweeps since the last deflation
//   VECTORS     eigenvectors of the triangular T (at a): column k of X (at
//               aux, n x n) solves (T - t_kk) x = 0 with x_k = 1 by back
//               substitution, one thread per k; small pivots are replaced by
//               smin (aux2[z].x), as LAPACK's ztrevc does
//
// HESSENBERG and QR several matrices a workgroup, for small matrices (M229):
//   HESS_PACKED HESSENBERG, SL = 64 lanes a matrix (n <= 64), SM = WG / SL
//               matrices a workgroup; each sum over the matrix's lanes by
//               the same tree as HESSENBERG's (whose lanes past n add
//               zeros), so the same results bit for bit. pad = the batch
//   QR_PACKED   QR the same way: every matrix's sweeps advance a step at a
//               time in lockstep (a deflation scan, or a rotation: its
//               Givens, rows, columns), so that the workgroup's barriers
//               stay uniform; each matrix's arithmetic QR's, in its order
//               (the same bits). pad = the batch
//
// HESSENBERG by columns, as LAPACK's gehd2, for large matrices (M222): the
// same arithmetic as HESSENBERG's, column p.k at a time, in three
// dispatches over workgroups (x: a block, y: the matrix), so that none
// takes a matrix's O(n^3) work on one workgroup:
//   REFLECT     zlarfg on column k (a workgroup a matrix): v (at aux, n per
//               matrix, v[k+1] = 1), tau (at aux2[z]; 0 where H(k) = I),
//               column k written; Z (at z) set to I at k = 0
//   LEFT        H <- P^H H on columns k+1.., a thread a column
//   RIGHT       H <- H P and Z <- Z P on columns k+1.., a thread a row
//   LEFT_SPREAD, RIGHT_SPREAD  LEFT and RIGHT, each column's (row's) sum
//               over 16 (32) lanes of a workgroup (M226)
//   NORMALISE   each column of the n x n matrix at aux scaled to unit norm,
//               its largest component real (geev's), a thread a column
//   VECTOR_ROWS VECTORS for rows p.k .. p.budget - 1 of every column, a
//               thread a column over workgroups, the blocks of rows taken
//               from the bottom up: each sum in VECTORS' order (M223)
//
// The multishift QR for large matrices (M224), one matrix (zi 0) at a time,
// its windows' updates of the rest of H and Z by matrix products on the host:
//   SCAN        deflate: hi up past negligible subdiagonals (-1 when H is
//               triangular), then l, the top of the bottom unreduced block
//               [l, hi], at state[4 zi + 2]
//   CHASE       a chain of p.m single-shift bulges (shifts at p.shifts),
//               two rows apart, moved down rows p.t0 .. p.t0 + p.adv - 1 of
//               the block [p.l, p.l + p.nact) (the leading bulge's row):
//               the rotations applied within the window of rows and
//               columns [p.l + p.w0, + p.wc), and accumulated into U (at
//               aux, wc x wc), with which APPLY updates the rest
//   APPLY       the window's U applied to the rest: H's rows w0 .. w0 + wc
//               right of the window (U^H R), its columns above it (A U),
//               and Z's columns (Z U); a workgroup a tile of TS columns or
//               rows (p.k tiles of the first kind, p.budget of the second)

#include "opcodes.slang"

#if defined(T_c64)
typedef float S;
#else
typedef double S;
#endif
#include "_complex.slang"

struct Params
{
    T* a;
    T* z;
    T* aux;
    T* aux2;
    int* state;
    uint n;
    uint budget;
    uint k;
    uint pad;
    T* shifts;  // (CHASE)
    uint l;
    uint nact;
    uint m;
    uint t0;
    uint adv;
    uint w0;
    uint wc;
    uint pad2;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)]
const int OP = EIG_HESSENBERG;

#define WG 256
groupshared T sval[WG];
groupshared S rval[WG];

void barrier()
{
    AllMemoryBarrierWithGroupSync();
}

T czero() { return T(S(0), S(0)); }
T cone() { return T(S(1), S(0)); }
S abs1(T x) { return abs(x.x) + abs(x.y); }
S norm2(T x) { return x.x * x.x + x.y * x.y; }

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

S reduce_sum_real(uint t, S v)
{
    rval[t] = v;
    barrier();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (t < s)
            rval[t] += rval[t + s];
        barrier();
    }
    S r = rval[0];
    barrier();
    return r;
}

// ---------------------------------------------------------------- Hessenberg reduction

void hessenberg(uint t, uint zi)
{
    uint n = p.n;
    T* h = p.a + zi * n * n;
    T* q = p.z + zi * n * n;
    T* v = p.aux + zi * n;
    for (uint e = t; e < n * n; e += WG)
        q[e] = (e / n == e % n) ? cone() : czero();
    barrier();
    for (uint k = 0; k + 2 < n; k++)
    {
        // zlarfg on x = h[k+1 .. n, k]
        S part = S(0);
        for (uint i = k + 2 + t; i < n; i += WG)
            part += norm2(h[i * n + k]);
        S xnorm2 = reduce_sum_real(t, part);
        T alpha = h[(k + 1) * n + k];
        if (xnorm2 == S(0) && alpha.y == S(0))
            continue;  // H(k) = I
        S beta = (alpha.x < S(0) ? S(1) : S(-1)) * sqrt(norm2(alpha) + xnorm2);
        T tau = T((beta - alpha.x) / beta, -alpha.y / beta);
        T scale = cdiv(cone(), alpha - T(beta, S(0)));
        for (uint i = k + 1 + t; i < n; i += WG)
            v[i] = i == k + 1 ? cone() : cmul(h[i * n + k], scale);
        barrier();
        // Left: H <- P^H H on columns k+1.., P = I - tau v v^H (column k is (.., beta, 0..)).
        T ctau = cconj(tau);
        for (uint j = k + 1 + t; j < n; j += WG)
        {
            T w = czero();
            for (uint i = k + 1; i < n; i++)
                w += cmul(cconj(v[i]), h[i * n + j]);
            w = cmul(ctau, w);
            for (uint i = k + 1; i < n; i++)
                h[i * n + j] -= cmul(v[i], w);
        }
        barrier();
        if (t == 0)
        {
            h[(k + 1) * n + k] = T(beta, S(0));
            for (uint i = k + 2; i < n; i++)
                h[i * n + k] = czero();
        }
        // Right: H <- H P and Z <- Z P on columns k+1.. of every row.
        for (uint r = t; r < 2 * n; r += WG)
        {
            T* row = r < n ? h + r * n : q + (r - n) * n;
            T w = czero();
            for (uint j = k + 1; j < n; j++)
                w += cmul(row[j], v[j]);
            w = cmul(w, tau);
            for (uint j = k + 1; j < n; j++)
                row[j] -= cmul(w, cconj(v[j]));
        }
        barrier();
    }
}

// ---------------------------------------------------------------- Hessenberg by columns

// (Indices past the matrix are clamped for loads and only stores are
// skipped: lavapipe's code performs loads on paths a lane does not take;
// see the note in qr.)
void reflect(uint t, uint zi)
{
    uint n = p.n, k = p.k;
    T* h = p.a + zi * n * n;
    T* v = p.aux + zi * n;
    if (k == 0)
    {
        T* q = p.z + zi * n * n;
        for (uint e = t; e < n * n; e += WG)
            q[e] = (e / n == e % n) ? cone() : czero();
    }
    S part = S(0);
    for (uint i = k + 2 + t; i < n; i += WG)
        part += norm2(h[i * n + k]);
    S xnorm2 = reduce_sum_real(t, part);
    T alpha = h[(k + 1) * n + k];
    barrier();  // (every lane has read alpha before lane 0 overwrites it with beta below)
    if (xnorm2 == S(0) && alpha.y == S(0))
    {
        if (t == 0)
            p.aux2[zi] = czero();  // H(k) = I
        return;
    }
    S beta = (alpha.x < S(0) ? S(1) : S(-1)) * sqrt(norm2(alpha) + xnorm2);
    T tau = T((beta - alpha.x) / beta, -alpha.y / beta);
    T scale = cdiv(cone(), alpha - T(beta, S(0)));
    // (each lane zeroes the entries of column k it has read)
    for (uint i = k + 1 + t; i < n; i += WG)
    {
        v[i] = i == k + 1 ? cone() : cmul(h[i * n + k], scale);
        h[i * n + k] = i == k + 1 ? T(beta, S(0)) : czero();
    }
    if (t == 0)
        p.aux2[zi] = tau;
}

void left(uint t, uint zi, uint bx)
{
    uint n = p.n, k = p.k;
    T tau = p.aux2[zi];
    if (tau.x == S(0) && tau.y == S(0))
        return;
    T* h = p.a + zi * n * n;
    T* v = p.aux + zi * n;
    uint j0 = k + 1 + bx * WG + t, j = min(j0, n - 1);
    T ctau = cconj(tau);
    T w = czero();
    for (uint i = k + 1; i < n; i++)
        w += cmul(cconj(v[i]), h[i * n + j]);
    w = cmul(ctau, w);
    if (j0 < n)
        for (uint i = k + 1; i < n; i++)
            h[i * n + j] -= cmul(v[i], w);
}

void right(uint t, uint zi, uint bx)
{
    uint n = p.n, k = p.k;
    T tau = p.aux2[zi];
    if (tau.x == S(0) && tau.y == S(0))
        return;
    T* v = p.aux + zi * n;
    uint r0 = bx * WG + t, r = min(r0, 2 * n - 1);
    T* row = r < n ? p.a + zi * n * n + r * n : p.z + zi * n * n + (r - n) * n;
    T w = czero();
    for (uint j = k + 1; j < n; j++)
        w += cmul(row[j], v[j]);
    w = cmul(w, tau);
    if (r0 < 2 * n)
        for (uint j = k + 1; j < n; j++)
            row[j] -= cmul(w, cconj(v[j]));
}

// LEFT and RIGHT with each column's (row's) sum spread over lanes, so many
// more workgroups share a column step (M226). LEFT_SPREAD: a workgroup 16
// columns, each summed by 16 lanes over every 16th row, those 16 partial
// sums then added in a fixed order (a tree in shared memory), the column
// updated by the same lanes. RIGHT_SPREAD: a workgroup 8 rows, each summed
// by 32 lanes over every 32nd column (the reads along a row, coalesced).
// No sums cross workgroups: each result is the same from run to run.
void left_spread(uint t, uint zi, uint bx)
{
    uint n = p.n, k = p.k;
    T tau = p.aux2[zi];
    if (tau.x == S(0) && tau.y == S(0))
        return;
    T* h = p.a + zi * n * n;
    T* v = p.aux + zi * n;
    uint c = t % 16, g = t / 16;
    uint j0 = k + 1 + bx * 16 + c, j = min(j0, n - 1);
    T w = czero();
    for (uint i = k + 1 + g; i < n; i += 16)
        w += cmul(cconj(v[i]), h[i * n + j]);
    sval[t] = w;
    barrier();
    for (uint s = 8; s > 0; s >>= 1)
    {
        if (g < s)
            sval[t] += sval[t + 16 * s];
        barrier();
    }
    w = cmul(cconj(tau), sval[c]);
    if (j0 < n)
        for (uint i = k + 1 + g; i < n; i += 16)
            h[i * n + j] -= cmul(v[i], w);
}

void right_spread(uint t, uint zi, uint bx)
{
    uint n = p.n, k = p.k;
    T tau = p.aux2[zi];
    if (tau.x == S(0) && tau.y == S(0))
        return;
    T* v = p.aux + zi * n;
    uint l = t % 32, rr = t / 32;
    uint r0 = bx * 8 + rr, r = min(r0, 2 * n - 1);
    T* row = r < n ? p.a + zi * n * n + r * n : p.z + zi * n * n + (r - n) * n;
    T w = czero();
    for (uint j = k + 1 + l; j < n; j += 32)
        w += cmul(row[j], v[j]);
    sval[t] = w;
    barrier();
    for (uint s = 16; s > 0; s >>= 1)
    {
        if (l < s)
            sval[t] += sval[t + s];
        barrier();
    }
    w = cmul(sval[rr * 32], tau);
    if (r0 < 2 * n)
        for (uint j = k + 1 + l; j < n; j += 32)
            row[j] -= cmul(w, cconj(v[j]));
}

// Column c of X (at aux): x / |x|, times conj(x_m) / |x_m| for its first
// largest |x_m| (as geev's).
void normalise(uint t, uint zi, uint bx)
{
    uint n = p.n, c0 = bx * WG + t, c = min(c0, n - 1);
    T* x = p.aux + zi * n * n;
    S ss = S(0), big = S(-1);
    uint m = 0;
    for (uint r = 0; r < n; r++)
    {
        S a2 = norm2(x[r * n + c]);
        ss += a2;
        if (a2 > big)
        {
            big = a2;
            m = r;
        }
    }
    S nrm = sqrt(ss);
    T xm = x[m * n + c];
    S am = sqrt(norm2(xm)) / nrm;
    T phase = cconj(T(xm.x / nrm, xm.y / nrm));
    phase = T(phase.x / am, phase.y / am);
    if (c0 < n)
        for (uint r = 0; r < n; r++)
        {
            T y = x[r * n + c];
            x[r * n + c] = cmul(T(y.x / nrm, y.y / nrm), phase);
        }
}

// VECTORS' back substitution for rows [p.k, p.budget) of column c (rows
// below already done): the same sums, in the same order, so that no thread
// walks a whole column's O(n^2) in one dispatch (M223).
void vector_rows(uint t, uint zi, uint bx)
{
    uint n = p.n, r0 = p.k, r1 = p.budget;
    T* tm = p.a + zi * n * n;
    T* x = p.aux + zi * n * n;
    S smin = p.aux2[zi].x;
    uint k0 = bx * WG + t, k = min(k0, n - 1);  // (lanes past n load, but do not store)
    T lam = tm[k * n + k];
    for (uint j1 = r1; j1 > r0; j1--)
    {
        uint u = j1 - 1;
        T val = u == k ? cone() : czero();
        if (u < k)
        {
            T s = czero();
            for (uint m = u + 1; m <= k; m++)
                s += cmul(tm[u * n + m], x[m * n + k]);
            T dd = tm[u * n + u] - lam;
            if (abs1(dd) < smin)
                dd = T(smin, S(0));
            val = -cdiv(s, dd);
        }
        if (k0 < n)
            x[u * n + k] = val;
    }
}

// ---------------------------------------------------------------- shifted QR

// G = [[c, s], [-conj(s), c]] with G (f, g)^T = (r, 0)^T.
void givens(T f, T g, out S c, out T s)
{
    S af = cabs(f), ag = cabs(g);
    if (ag == S(0))
    {
        c = S(1);
        s = czero();
        return;
    }
    if (af == S(0))
    {
        c = S(0);
        s = cconj(g) / ag;
        return;
    }
    S r = sqrt(af * af + ag * ag);
    c = af / r;
    s = cmul(f / af, cconj(g)) / r;
}

// H <- G H G^H on rows/columns k, k+1 (rows from col0 on the left, columns
// up to row1 on the right), Z <- Z G^H.
void rotate(uint t, T* h, T* q, uint n, uint k, uint col0, uint row1, S c, T s)
{
    T ns = -cconj(s);
    for (uint j = col0 + t; j < n; j += WG)
    {
        T x = h[k * n + j], y = h[(k + 1) * n + j];
        h[k * n + j] = c * x + cmul(s, y);
        h[(k + 1) * n + j] = cmul(ns, x) + c * y;
    }
    barrier();
    T cs = cconj(s);
    for (uint r = t; r < (row1 + 1) + n; r += WG)
    {
        T* row = r <= row1 ? h + r * n : q + (r - row1 - 1) * n;
        T x = row[k], y = row[k + 1];
        row[k] = c * x + cmul(cs, y);
        row[k + 1] = c * y - cmul(s, x);
    }
    barrier();
}

void qr(uint t, uint zi)
{
    uint n = p.n;
    T* h = p.a + zi * n * n;
    T* q = p.z + zi * n * n;
#if defined(T_c64)
    const S eps = S(5.9604644775390625e-8);
#else
    const S eps = S(1.1102230246251565e-16);
#endif
    int hi = p.state[4 * zi];
    int its = p.state[4 * zi + 1];
    for (uint sweep = 0; sweep < p.budget && hi >= 0; sweep++)
    {
        // Deflate: the lowest l with a negligible subdiagonal h[l, l-1].
        int l = 0;
        for (int m = hi; m > 0; m--)
        {
            uint u = uint(max(m, 1));  // (m >= 1; see the note on the shift below)
            T sub = h[u * n + u - 1];
            S near = abs1(h[(u - 1) * n + u - 1]) + abs1(h[u * n + u]);
            if (abs1(sub) <= eps * near || abs1(sub) < S(1.17549435e-38))
            {
                l = m;
                break;
            }
        }
        if (l == hi)
        {
            barrier();
            if (t == 0 && hi > 0)
                h[hi * n + hi - 1] = czero();
            barrier();
            hi--;
            its = 0;
            continue;
        }
        if (t == 0 && l > 0)
            h[l * n + l - 1] = czero();
        barrier();
        // Wilkinson shift: the eigenvalue of the trailing 2 x 2 nearer h[hi, hi];
        // an exceptional shift every 10 sweeps without deflation.
        // (hi >= 1 here. But lavapipe's generated code also performs loads on
        // paths a lane does not take, e.g. these for a lane that deflated
        // above with hi = 0, and a loop's first loads before its condition:
        // every index is kept in range even where it is not used.)
        uint u = uint(max(hi, 1));
        T a = h[(u - 1) * n + u - 1], b = h[(u - 1) * n + u], cc = h[u * n + u - 1], d = h[u * n + u];
        T mu;
        its++;
        if (its % 10 == 0)
        {
            mu = d + T(S(0.75) * abs1(cc), S(0));
        }
        else
        {
            T half = (a - d) * S(0.5);
            T disc = cmul(half, half) + cmul(b, cc);
            // sqrt of disc (principal), sign chosen to move away from half
            S r = cabs(disc);
            T root = T(sqrt(max(S(0.5) * (r + disc.x), S(0))), S(0));
            S im = sqrt(max(S(0.5) * (r - disc.x), S(0)));
            root.y = disc.y < S(0) ? -im : im;
            if (half.x * root.x + half.y * root.y < S(0))
                root = -root;
            T den = half + root;
            mu = (den.x == S(0) && den.y == S(0)) ? d : d - cdiv(cmul(b, cc), den);
        }
        // One sweep on rows/columns l .. hi.
        for (int k = l; k < hi; k++)
        {
            // The column the rotation zeroes: l itself, then the bulge at k - 1.
            // (Choosing the index, not the loaded value: a compiler may load
            // both sides of a branch, and h[k * n + k - 1] for k = 0 is out of
            // bounds.)
            uint col = k == l ? uint(l) : uint(k - 1);
            T f = h[uint(k) * n + col] - (k == l ? mu : czero());
            T g = h[uint(min(k + 1, hi)) * n + col];  // (in range also for the load at k = hi)
            S c;
            T s;
            givens(f, g, c, s);
            barrier();
            rotate(t, h, q, n, uint(k), k == l ? uint(l) : uint(k - 1), uint(min(k + 2, hi)), c, s);
            if (k > l)
            {
                if (t == 0)
                    h[(k + 1) * n + k - 1] = czero();
                barrier();
            }
        }
    }
    barrier();
    if (t == 0)
    {
        p.state[4 * zi] = hi;
        p.state[4 * zi + 1] = its;
    }
}

// ---------------------------------------------------------------- packed: several matrices a workgroup (M229)

#define SL 64          // lanes a matrix (n <= SL)
#define SM (WG / SL)   // matrices a workgroup
groupshared uint s_act[SM];

// The sum of each matrix's SL lanes, in reduce_sum_real's order for lanes
// at or past n holding zeros (its first two levels add zeros)
S seg_sum_real(uint t, uint l, S v)
{
    rval[t] = v;
    barrier();
    for (uint s = SL / 2; s > 0; s >>= 1)
    {
        if (l < s)
            rval[t] += rval[t + s];
        barrier();
    }
    S r = rval[t - l];
    barrier();
    return r;
}

void hess_packed(uint t, uint g)
{
    uint n = p.n, l = t % SL, zi = g * SM + t / SL;
    bool live = zi < p.pad;
    uint zc = live ? zi : 0;
    T* h = p.a + zc * n * n;
    T* q = p.z + zc * n * n;
    T* v = p.aux + zc * n;
    if (live)
        for (uint e = l; e < n * n; e += SL)
            q[e] = (e / n == e % n) ? cone() : czero();
    barrier();
    for (uint k = 0; k + 2 < n; k++)
    {
        // zlarfg on x = h[k+1 .. n, k] (HESSENBERG's)
        S part = S(0);
        uint i0 = k + 2 + l;
        if (live && i0 < n)
            part = norm2(h[min(i0, n - 1) * n + k]);  // (indices kept in range: see qr's note on lavapipe)
        S xnorm2 = seg_sum_real(t, l, part);
        T alpha = h[(k + 1) * n + k];
        bool go = live && !(xnorm2 == S(0) && alpha.y == S(0));  // (else H(k) = I)
        S beta = (alpha.x < S(0) ? S(1) : S(-1)) * sqrt(norm2(alpha) + xnorm2);
        T tau = T((beta - alpha.x) / beta, -alpha.y / beta);
        T scale = cdiv(cone(), alpha - T(beta, S(0)));
        uint iv = k + 1 + l;
        if (go && iv < n)
            v[iv] = iv == k + 1 ? cone() : cmul(h[min(iv, n - 1) * n + k], scale);
        barrier();
        // Left: H <- P^H H on columns k+1..
        T ctau = cconj(tau);
        uint j = min(k + 1 + l, n - 1);
        if (go && k + 1 + l < n)
        {
            T w = czero();
            for (uint i = k + 1; i < n; i++)
                w += cmul(cconj(v[i]), h[i * n + j]);
            w = cmul(ctau, w);
            for (uint i = k + 1; i < n; i++)
                h[i * n + j] -= cmul(v[i], w);
        }
        barrier();
        if (go && l == 0)
        {
            h[(k + 1) * n + k] = T(beta, S(0));
            for (uint i = k + 2; i < n; i++)
                h[i * n + k] = czero();
        }
        // Right: H <- H P and Z <- Z P on columns k+1.. of every row.
        if (go)
            for (uint r = l; r < 2 * n; r += SL)
            {
                T* row = r < n ? h + r * n : q + (r - n) * n;
                T w = czero();
                for (uint jj = k + 1; jj < n; jj++)
                    w += cmul(row[jj], v[jj]);
                w = cmul(w, tau);
                for (uint jj = k + 1; jj < n; jj++)
                    row[jj] -= cmul(w, cconj(v[jj]));
            }
        barrier();
    }
}

void qr_packed(uint t, uint g)
{
    uint n = p.n, ln = t % SL, slot = t / SL, zi = g * SM + slot;
    bool live = zi < p.pad;
    uint zc = live ? zi : 0;
    T* h = p.a + zc * n * n;
    T* q = p.z + zc * n * n;
#if defined(T_c64)
    const S eps = S(5.9604644775390625e-8);
#else
    const S eps = S(1.1102230246251565e-16);
#endif
    int hi = live ? p.state[4 * zc] : -1;
    int its = live ? p.state[4 * zc + 1] : 0;
    uint sweep = 0;
    bool rotating = false;  // (in a sweep, at row k; else the next step is a scan)
    int l = 0, k = 0, lf = 0;
    T mu = czero();
    S c = S(1);
    T s = czero();
    for (;;)
    {
        // a step while any matrix of the workgroup has one to take
        bool act = live && hi >= 0 && (rotating || sweep < p.budget);
        if (ln == 0)
            s_act[slot] = act ? 1u : 0u;
        barrier();
        bool any = false;
        for (uint i = 0; i < SM; i++)
            any = any || s_act[i] != 0u;
        barrier();
        if (!any)
            break;
        bool scan = act && !rotating, rot = act && rotating;
        // (1, reads) scan: the lowest l with a negligible subdiagonal, as
        // QR's; rotation: the Givens rotation at row k
        if (scan)
        {
            lf = 0;
            for (int m = hi; m > 0; m--)
            {
                uint u = uint(max(m, 1));
                T sub = h[u * n + u - 1];
                S near = abs1(h[(u - 1) * n + u - 1]) + abs1(h[u * n + u]);
                if (abs1(sub) <= eps * near || abs1(sub) < S(1.17549435e-38))
                {
                    lf = m;
                    break;
                }
            }
        }
        if (rot)
        {
            uint col = k == l ? uint(max(l, 0)) : uint(max(k - 1, 0));
            T f = h[uint(max(k, 0)) * n + col] - (k == l ? mu : czero());
            T gg = h[uint(max(min(k + 1, hi), 0)) * n + col];
            givens(f, gg, c, s);
        }
        barrier();
        // (2, writes) scan: deflate, or start a sweep; rotation: rows k, k + 1
        bool fresh = false;
        if (scan)
        {
            sweep++;
            if (lf == hi)
            {
                if (ln == 0 && hi > 0)
                    h[hi * n + hi - 1] = czero();
                hi--;
                its = 0;
            }
            else
            {
                if (ln == 0 && lf > 0)
                    h[lf * n + lf - 1] = czero();
                l = lf;
                fresh = true;
            }
        }
        if (rot)
        {
            uint uk = uint(max(k, 0)), col0 = k == l ? uint(max(l, 0)) : uint(max(k - 1, 0));
            T ns = -cconj(s);
            for (uint j = col0 + ln; j < n; j += SL)
            {
                T x = h[uk * n + j], y = h[(uk + 1) * n + j];
                h[uk * n + j] = c * x + cmul(s, y);
                h[(uk + 1) * n + j] = cmul(ns, x) + c * y;
            }
        }
        barrier();
        // (3) a fresh sweep's shift (QR's Wilkinson shift); rotation: columns
        // k, k + 1 of H's rows to min(k + 2, hi) and of Z, the bulge's zero
        if (fresh)
        {
            uint u = uint(max(hi, 1));
            T a = h[(u - 1) * n + u - 1], b = h[(u - 1) * n + u], cc = h[u * n + u - 1], d = h[u * n + u];
            its++;
            if (its % 10 == 0)
            {
                mu = d + T(S(0.75) * abs1(cc), S(0));
            }
            else
            {
                T half = (a - d) * S(0.5);
                T disc = cmul(half, half) + cmul(b, cc);
                S r = cabs(disc);
                T root = T(sqrt(max(S(0.5) * (r + disc.x), S(0))), S(0));
                S im = sqrt(max(S(0.5) * (r - disc.x), S(0)));
                root.y = disc.y < S(0) ? -im : im;
                if (half.x * root.x + half.y * root.y < S(0))
                    root = -root;
                T den = half + root;
                mu = (den.x == S(0) && den.y == S(0)) ? d : d - cdiv(cmul(b, cc), den);
            }
            k = l;
            rotating = l < hi;
        }
        if (rot)
        {
            uint uk = uint(max(k, 0)), row1 = uint(max(min(k + 2, hi), 0));
            T cs = cconj(s);
            for (uint r = ln; r < (row1 + 1) + n; r += SL)
            {
                T* row = r <= row1 ? h + r * n : q + (r - row1 - 1) * n;
                T x = row[uk], y = row[uk + 1];
                row[uk] = c * x + cmul(cs, y);
                row[uk + 1] = c * y - cmul(s, x);
            }
            if (k > l && ln == 0)
                h[(uk + 1) * n + uk - 1] = czero();
            k++;
            rotating = k < hi;
        }
        barrier();
    }
    if (live && ln == 0)
    {
        p.state[4 * zc] = hi;
        p.state[4 * zc + 1] = its;
    }
}

// ---------------------------------------------------------------- multishift QR (M224)

bool negligible(T* h, uint n, uint u)
{
#if defined(T_c64)
    const S eps = S(5.9604644775390625e-8);
#else
    const S eps = S(1.1102230246251565e-16);
#endif
    T sub = h[u * n + u - 1];
    S near = abs1(h[(u - 1) * n + u - 1]) + abs1(h[u * n + u]);
    return abs1(sub) <= eps * near || abs1(sub) < S(1.17549435e-38);
}

// (the same test as qr's, from the bottom; one lane)
void scan(uint t, uint zi)
{
    uint n = p.n;
    T* h = p.a + zi * n * n;
    if (t != 0)
        return;
    int hi = p.state[4 * zi];
    int its = p.state[4 * zi + 1];
    while (hi > 0 && negligible(h, n, uint(hi)))
    {
        h[uint(hi) * n + uint(hi) - 1] = czero();
        hi--;
        its = 0;
    }
    if (hi == 0)
        hi = -1;
    int l = 0;
    for (int m = hi; m > 0; m--)
    {
        if (negligible(h, n, uint(m)))
        {
            h[uint(m) * n + uint(m) - 1] = czero();
            l = m;
            break;
        }
    }
    p.state[4 * zi] = hi;
    p.state[4 * zi + 1] = its;
    p.state[4 * zi + 2] = l;
}

groupshared S gc[64];
groupshared T gs[64];
groupshared int gk[64];

// Bulge j's step at time tt is row k = tt - 2 j of the block: a rotation of
// rows k, k + 1 (zeroing column k - 1's bulge; at k = 0 bringing in shift
// j), then of columns k, k + 1. Bulges two rows apart touch disjoint rows
// and columns, and a rotation's left and right parts commute with the
// others', so each time step's rotations run together: the same similarity
// as the m sweeps one after another, in exact arithmetic (Braman, Byers and
// Mathias's chains of small bulges, with 2 x 2 rotations).
void chase(uint t, uint zi)
{
    uint n = p.n, l = p.l, N = p.nact, m = p.m, wc = p.wc, w0 = p.l + p.w0;
    T* h = p.a + zi * n * n;
    T* u = p.aux;
    for (uint i = t; i < wc * wc; i += WG)
        u[i] = i / wc == i % wc ? cone() : czero();
    barrier();
    for (uint tt = p.t0; tt < p.t0 + p.adv; tt++)
    {
        if (t < m)
        {
            int k = int(tt) - 2 * int(t);
            bool live = k >= 0 && k <= int(N) - 2;
            uint kk = uint(clamp(k, 0, int(N) - 2));
            uint r = l + kk, col = kk == 0 ? l : r - 1;
            T f = h[r * n + col] - (kk == 0 ? p.shifts[min(t, m - 1)] : czero());
            T g = h[(r + 1) * n + col];
            S c;
            T s;
            givens(f, g, c, s);
            gk[t] = live ? k : -1;
            gc[t] = c;
            gs[t] = s;
        }
        barrier();
        // rows k, k + 1 of the window's columns from k - 1
        for (uint i = t; i < m * wc; i += WG)
        {
            uint j = i / wc;
            int k = gk[j];
            uint col = w0 + i % wc;
            uint kk = uint(clamp(k, 0, int(N) - 2)), r = l + kk, col0 = kk == 0 ? l : r - 1;  // (in range also where unused)
            if (k >= 0 && col >= col0)
            {
                S c = gc[j];
                T s = gs[j];
                T x = h[r * n + col], y = h[(r + 1) * n + col];
                h[r * n + col] = c * x + cmul(s, y);
                h[(r + 1) * n + col] = kk > 0 && col == col0 ? czero() : cmul(-cconj(s), x) + c * y;
            }
        }
        barrier();
        // columns k, k + 1 of the window's rows up to k + 2, and of U
        for (uint i = t; i < m * 2 * wc; i += WG)
        {
            uint j = i / (2 * wc), q = i % (2 * wc);
            int k = gk[j];
            uint kk = uint(clamp(k, 0, int(N) - 2));
            uint row1 = l + min(kk + 2, N - 1);
            uint uc = uint(clamp(int(l + kk) - int(w0), 0, int(wc) - 2));  // (U's column k)
            bool inh = q < wc;
            uint row = inh ? w0 + q : 0;
            if (k >= 0 && (!inh || row <= row1))
            {
                S c = gc[j];
                T cs = cconj(gs[j]), s = gs[j];
                T* rp = inh ? h + row * n + l + kk : u + (q - min(q, wc)) * wc + uc;
                T x = rp[0], y = rp[1];
                rp[0] = c * x + cmul(cs, y);
                rp[1] = c * y - cmul(s, x);
            }
        }
        barrier();
    }
}

// APPLY's tile: TS columns (or rows) of a window of at most 4 m + 4 = 132
// rows (m <= 32 shifts: csrc/dense.cpp), a lane ACC outputs, each entry of
// U loaded once for them (8 in float32; 2 in float64, where 8 took longer
// on the HD 530). V=w for devices with 32 KiB of shared memory or more
// (the tile 16.5 KiB), V=n within the 16 KiB every device has (8.25 KiB).
#if defined(V_w)
#if defined(T_c64)
#define TS 16
#define ACC 8
#else
#define TS 8
#define ACC 2
#endif
#else
#if defined(T_c64)
#define TS 8
#define ACC 4
#else
#define TS 4
#define ACC 2
#endif
#endif
groupshared T tile[132 * TS];

void apply(uint t, uint bx)
{
    uint n = p.n, wc = p.wc, w0 = p.l + p.w0;
    T* h = p.a;
    T* u = p.aux;
    if (bx < p.k)
    {
        // H's rows w0 .. w0 + wc, columns j0 .. j0 + TS right of the window: U^H R
        uint j0 = w0 + wc + bx * TS;
        for (uint i = t; i < wc * TS; i += WG)
        {
            uint j = min(j0 + i % TS, n - 1);
            tile[i] = h[(w0 + i / TS) * n + j];
        }
        barrier();
        // (a lane ACC outputs of one row r)
        for (uint i = t; i < wc * (TS / ACC); i += WG)
        {
            uint r = i / (TS / ACC), jb = (i % (TS / ACC)) * ACC;
            T acc[ACC];
            for (uint e = 0; e < ACC; e++)
                acc[e] = czero();
            for (uint q = 0; q < wc; q++)
            {
                T uq = cconj(u[q * wc + r]);
                for (uint e = 0; e < ACC; e++)
                    acc[e] += cmul(uq, tile[q * TS + jb + e]);
            }
            for (uint e = 0; e < ACC; e++)
                if (j0 + jb + e < n)
                    h[(w0 + r) * n + j0 + jb + e] = acc[e];
        }
        return;
    }
    // rows i0 .. i0 + TS of H above the window (A U), then of Z (Z U)
    uint b = bx - p.k;
    bool inz = b >= p.budget;
    uint i0 = (inz ? b - p.budget : b) * TS, rows = inz ? n : w0;
    T* base = inz ? p.z : h;
    for (uint i = t; i < wc * TS; i += WG)
    {
        uint r = min(i0 + i / wc, max(rows, 1) - 1);
        tile[i] = base[r * n + w0 + i % wc];
    }
    barrier();
    // (a lane ACC rows of one column c)
    for (uint i = t; i < wc * (TS / ACC); i += WG)
    {
        uint c = i % wc, ib = (i / wc) * ACC;
        T acc[ACC];
        for (uint e = 0; e < ACC; e++)
            acc[e] = czero();
        for (uint q = 0; q < wc; q++)
        {
            T uq = u[q * wc + c];
            for (uint e = 0; e < ACC; e++)
                acc[e] += cmul(tile[(ib + e) * wc + q], uq);
        }
        for (uint e = 0; e < ACC; e++)
            if (i0 + ib + e < rows)
                base[(i0 + ib + e) * n + w0 + c] = acc[e];
    }
}

// ---------------------------------------------------------------- eigenvectors of T

void vectors(uint t, uint zi)
{
    uint n = p.n;
    T* tm = p.a + zi * n * n;
    T* x = p.aux + zi * n * n;
    S smin = p.aux2[zi].x;
    for (uint k0 = t; k0 < n; k0 += WG)
    {
        uint k = min(k0, n - 1);  // (lanes past n still perform the first loads: see the note in qr)
        T lam = tm[k * n + k];
        for (uint j = k + 1; j < n; j++)
            x[j * n + k] = czero();
        x[k * n + k] = cone();
        for (int j = int(k) - 1; j >= 0; j--)
        {
            uint u = uint(max(j, 0));  // (j >= 0; see the note in qr)
            T s = czero();
            for (uint m = u + 1; m <= k; m++)
                s += cmul(tm[u * n + m], x[min(m, n - 1) * n + k]);
            T dd = tm[u * n + u] - lam;
            if (abs1(dd) < smin)
                dd = T(smin, S(0));
            x[u * n + k] = -cdiv(s, dd);
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    switch (OP)
    {
    case EIG_HESSENBERG: hessenberg(lid.x, gid.x); break;
    case EIG_QR: qr(lid.x, gid.x); break;
    case EIG_REFLECT: reflect(lid.x, gid.y); break;
    case EIG_LEFT: left(lid.x, gid.y, gid.x); break;
    case EIG_RIGHT: right(lid.x, gid.y, gid.x); break;
    case EIG_LEFT_SPREAD: left_spread(lid.x, gid.y, gid.x); break;
    case EIG_RIGHT_SPREAD: right_spread(lid.x, gid.y, gid.x); break;
    case EIG_NORMALISE: normalise(lid.x, gid.y, gid.x); break;
    case EIG_VECTOR_ROWS: vector_rows(lid.x, gid.y, gid.x); break;
    case EIG_SCAN: scan(lid.x, gid.x); break;
    case EIG_CHASE: chase(lid.x, gid.x); break;
    case EIG_APPLY: apply(lid.x, gid.x); break;
    case EIG_HESS_PACKED: hess_packed(lid.x, gid.x); break;
    case EIG_QR_PACKED: qr_packed(lid.x, gid.x); break;
    default: vectors(lid.x, gid.x); break;  // EIG_VECTORS
    }
}
