//
// Layer norm over the last n elements of a contiguous tensor seen as [m, n]:
// one workgroup per row. OP:
//   LAYERNORM_FORWARD:  mean, rstd = 1 / sqrt(var + eps) (biased variance,
//                       two passes), y = (x - mean) * rstd * w + b
//   LAYERNORM_BACKWARD: gx = rstd * g w + bc * x + cc, with ds = sum(g w x),
//                       db = sum(g w), bc = (db mean - ds) rstd^3 / n and
//                       cc = -bc mean - db rstd / n (the CPU's formula)
//   LAYERNORM_RMS_FORWARD:  RMS norm: rstd = 1 / sqrt(mean(x^2) + eps),
//                       y = x * rstd * w (mean not written)
//   LAYERNORM_RMS_BACKWARD: gx = rstd * g w - x rstd^3 sum(g w x) / n
// w and b are optional (HAS_W, HAS_B; absent: 1 and 0).
//
// ROWS (specialisation constant 3; 0: off) keeps each thread's values of
// the row (j = tid + k G, k < ROWS) in registers, read once, for rows of at
// most ROWS * G values (M275): the passes after the first read them there
// rather than from memory. Each thread has the same values, in the same
// order, with the same arithmetic and the same reduction tree, so the
// results are the same bits. The host turns it on where measured faster
// (backward, which keeps g's values too, for shorter rows).
//
// f16 and bf16: x, g and out are 16-bit tensors, read as float32 and out
// rounded once (_store16.slang); w, b, mean, rstd and the arithmetic are
// the float32 kernel's (#134). f16w and bf16w also read w and b as 16-bit
// tensors of x's type (M129), where the host would otherwise copy them to
// float32 on every call; the values, and so the results, are the same.

#if defined(T_f16w)
#define T_f16 1
#define W16 1
#elif defined(T_bf16w)
#define T_bf16 1
#define W16 1
#endif

#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
typedef S16 X;  // x, g, out
#define LOAD(v) load16(v)
#define STORE(v) store16(v)
#else
typedef T X;
#define LOAD(v) (v)
#define STORE(v) (v)
#endif

#if defined(W16)
typedef S16 WT;  // w, b
#define WLOAD(v) load16(v)
#else
typedef T WT;
#define WLOAD(v) (v)
#endif

#include "_fmath.slang"
#include "_slot.slang"
#include "opcodes.slang"

struct Params
{
    X* x;            // 0
    X* g;            // 8   grad_output (backward)
    WT* w;           // 16
    WT* b;           // 24
    X* out;          // 32  y (forward) or gx (backward)
    T* mean;         // 40  [m]: written (forward) or read (backward)
    T* rstd;         // 48
    uint m;          // 56
    uint n;          // 60
    uint ngroups;    // 64
    uint _pad;       // 68
    slot64 eps;      // 72  raw slot (_slot.slang): T bits (float in the low word)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int OP = LAYERNORM_FORWARD;
[vk::constant_id(1)] const int HAS_W = 0;
[vk::constant_id(2)] const int HAS_B = 0;
[vk::constant_id(3)] const int ROWS = 0;
// PARAMS (M277, with ROWS): each thread reads its values of w and b once,
// before its rows, instead of on every row (the same values, so the same
// bits); the host then gives each workgroup many rows. Only with ROWS up to
// PMAX (at 16 the registers are too few).
[vk::constant_id(4)] const int PARAMS = 0;
static const uint PMAX = 8;

static const uint KMAX = 16;  // (ROWS <= KMAX)

static const uint G = 256;
groupshared T shared_[G];

T param(slot64 bits)
{
#if defined(T_f64)
    return slot_double(bits);
#else
    return slot_float(bits);
#endif
}

// The sum of v over the workgroup's threads: a tree in shared memory,
// shared_[t] += shared_[t + s] for t < s, s = 128, 64, ..., 1, a barrier
// after each step. SUBGROUP_TAIL (layernormsg.slang, M276): the steps with
// s below the subgroup's L lanes (8 to 32, pinned by vkcore, every subgroup
// full) by shuffles instead: each subgroup takes shared_[0..L) into its
// lanes, and at each step every lane l adds lane l ^ s's value. For l < s
// that is the tree's r[l] + r[l + s]; lanes above take copies (the same sum,
// added the other way round, which changes nothing but perhaps a NaN's
// payload), and each ends with the total: lane 0's is the tree's, the same
// pairs in the same order, so the same bits, without those steps' barriers
// or a broadcast.
T reduce_sum(T v, uint tid)
{
    shared_[tid] = v;
    GroupMemoryBarrierWithGroupSync();
#if defined(SUBGROUP_TAIL)
    uint lanes = WaveGetLaneCount(), lane = WaveGetLaneIndex();
    for (uint s = G / 2; s >= lanes; s >>= 1)
    {
        if (tid < s)
            shared_[tid] += shared_[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    T r = shared_[lane];
    for (uint s = lanes / 2; s > 0; s >>= 1)
        r = r + WaveReadLaneAt(r, lane ^ s);
#else
    for (uint s = G / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            shared_[tid] += shared_[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    T r = shared_[0];
#endif
    GroupMemoryBarrierWithGroupSync();
    return r;
}

T weight(uint j) { return HAS_W != 0 ? WLOAD(p.w[j]) : T(1); }
// w[j] and b[j] for the thread's k-th value of a row (j = tid + k G): kept
// (PARAMS) or read.
#define WK(k, j) (PARAMS != 0 && k < PMAX ? wv[min(k, PMAX - 1)] : weight(j))
#define BK(k, j) (PARAMS != 0 && k < PMAX ? bv[min(k, PMAX - 1)] : WLOAD(p.b[j]))

[shader("compute")]
[numthreads(G, 1, 1)]
void main(uint3 tid3: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint tid = tid3.x;
    T n = T(p.n);
    // (PARAMS: the thread's values of w and b, for every row; 1 and 0 where
    // absent or not kept)
    T wv[PMAX], bv[PMAX];
    [ForceUnroll]
    for (uint k = 0; k < PMAX; k++)
    {
        uint j = tid + k * G;
        bool in = PARAMS != 0 && k < uint(ROWS) && j < p.n;
        wv[k] = in ? weight(j) : T(1);
        bv[k] = in && HAS_B != 0 ? WLOAD(p.b[j]) : T(0);
    }
    for (uint row = gid.x; row < p.m; row += p.ngroups)
    {
        uint base = row * p.n;
        if (ROWS != 0)
        {
            // The same passes as below, over the values kept in xv (and gv).
            T xv[KMAX], gv[KMAX];
            bool backward = OP == LAYERNORM_BACKWARD || OP == LAYERNORM_RMS_BACKWARD;
            [ForceUnroll]
            for (uint k = 0; k < KMAX; k++)
            {
                uint j = tid + k * G;
                bool in = k < uint(ROWS) && j < p.n;
                xv[k] = in ? LOAD(p.x[base + j]) : T(0);
                gv[k] = backward && in ? LOAD(p.g[base + j]) : T(0);
            }
            if (OP == LAYERNORM_RMS_FORWARD)
            {
                T q = T(0);
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                    if (k < uint(ROWS) && tid + k * G < p.n)
                        q += xv[k] * xv[k];
                T rstd = T(1) / sqrt(reduce_sum(q, tid) / n + param(p.eps));
                if (tid == 0)
                    p.rstd[row] = rstd;
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    uint j = tid + k * G;
                    if (k < uint(ROWS) && j < p.n)
                        p.out[base + j] = STORE(xv[k] * rstd * WK(k, j));
                }
            }
            else if (OP == LAYERNORM_RMS_BACKWARD)
            {
                T rstd = p.rstd[row];
                T ds = T(0);
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    uint j = tid + k * G;
                    if (k < uint(ROWS) && j < p.n)
                        ds += gv[k] * WK(k, j) * xv[k];
                }
                T bc = -reduce_sum(ds, tid) * rstd * rstd * rstd / n;
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    uint j = tid + k * G;
                    if (k < uint(ROWS) && j < p.n)
                        p.out[base + j] = STORE(rstd * gv[k] * WK(k, j) + bc * xv[k]);
                }
            }
            else if (OP == LAYERNORM_FORWARD)
            {
                T s = T(0);
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                    if (k < uint(ROWS) && tid + k * G < p.n)
                        s += xv[k];
                T mean = reduce_sum(s, tid) / n;
                T q = T(0);
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    if (k < uint(ROWS) && tid + k * G < p.n)
                    {
                        T d = xv[k] - mean;
                        q += d * d;
                    }
                }
                T var = reduce_sum(q, tid) / n;
                T rstd = T(1) / sqrt(max(var, T(0)) + param(p.eps));
                if (tid == 0)
                {
                    p.mean[row] = mean;
                    p.rstd[row] = rstd;
                }
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    uint j = tid + k * G;
                    if (k < uint(ROWS) && j < p.n)
                    {
                        T y = (xv[k] - mean) * rstd * WK(k, j);
                        p.out[base + j] = STORE(HAS_B != 0 ? y + BK(k, j) : y);
                    }
                }
            }
            else
            {
                T mean = p.mean[row], rstd = p.rstd[row];
                T ds = T(0), db = T(0);
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    uint j = tid + k * G;
                    if (k < uint(ROWS) && j < p.n)
                    {
                        T gw = gv[k] * WK(k, j);
                        ds += gw * xv[k];
                        db += gw;
                    }
                }
                ds = reduce_sum(ds, tid);
                db = reduce_sum(db, tid);
                T bc = (db * mean - ds) * rstd * rstd * rstd / n;
                T cc = -bc * mean - db * rstd / n;
                [ForceUnroll]
                for (uint k = 0; k < KMAX; k++)
                {
                    uint j = tid + k * G;
                    if (k < uint(ROWS) && j < p.n)
                        p.out[base + j] = STORE(rstd * gv[k] * WK(k, j) + bc * xv[k] + cc);
                }
            }
            continue;
        }
        if (OP == LAYERNORM_RMS_FORWARD)
        {
            T q = T(0);
            for (uint j = tid; j < p.n; j += G)
            {
                T v = LOAD(p.x[base + j]);
                q += v * v;
            }
            T rstd = T(1) / sqrt(reduce_sum(q, tid) / n + param(p.eps));
            if (tid == 0)
                p.rstd[row] = rstd;
            for (uint j = tid; j < p.n; j += G)
                p.out[base + j] = STORE(LOAD(p.x[base + j]) * rstd * weight(j));
        }
        else if (OP == LAYERNORM_RMS_BACKWARD)
        {
            T rstd = p.rstd[row];
            T ds = T(0);
            for (uint j = tid; j < p.n; j += G)
                ds += LOAD(p.g[base + j]) * weight(j) * LOAD(p.x[base + j]);
            T bc = -reduce_sum(ds, tid) * rstd * rstd * rstd / n;
            for (uint j = tid; j < p.n; j += G)
                p.out[base + j] = STORE(rstd * LOAD(p.g[base + j]) * weight(j) + bc * LOAD(p.x[base + j]));
        }
        else if (OP == LAYERNORM_FORWARD)
        {
            T s = T(0);
            for (uint j = tid; j < p.n; j += G)
                s += LOAD(p.x[base + j]);
            T mean = reduce_sum(s, tid) / n;
            T q = T(0);
            for (uint j = tid; j < p.n; j += G)
            {
                T d = LOAD(p.x[base + j]) - mean;
                q += d * d;
            }
            T var = reduce_sum(q, tid) / n;
            T rstd = T(1) / sqrt(max(var, T(0)) + param(p.eps));
            if (tid == 0)
            {
                p.mean[row] = mean;
                p.rstd[row] = rstd;
            }
            for (uint j = tid; j < p.n; j += G)
            {
                T y = (LOAD(p.x[base + j]) - mean) * rstd * weight(j);
                p.out[base + j] = STORE(HAS_B != 0 ? y + WLOAD(p.b[j]) : y);
            }
        }
        else
        {
            T mean = p.mean[row], rstd = p.rstd[row];
            T ds = T(0), db = T(0);
            for (uint j = tid; j < p.n; j += G)
            {
                T gw = LOAD(p.g[base + j]) * weight(j);
                ds += gw * LOAD(p.x[base + j]);
                db += gw;
            }
            ds = reduce_sum(ds, tid);
            db = reduce_sum(db, tid);
            T bc = (db * mean - ds) * rstd * rstd * rstd / n;
            T cc = -bc * mean - db * rstd / n;
            for (uint j = tid; j < p.n; j += G)
                p.out[base + j] = STORE(rstd * LOAD(p.g[base + j]) * weight(j) + bc * LOAD(p.x[base + j]) + cc);
        }
    }
}
