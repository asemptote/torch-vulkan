// axis T: f32=float f64=double f16=float bf16=float
//
// Batch norm and group norm backward over a contiguous tensor seen as
// [K, O, L] (batch norm: [N, C, HxW], slice o a channel; group norm:
// [1, N C, HxW], slice o an (n, c)). OP:
//   NORMGRAD_STATS:    LANES threads per slice o (G / LANES slices a
//                      workgroup; M230): sum_g[o] = sum of g,
//                      sum_gx[o] = sum of g (x - center[o]) (center 0
//                      without HAS_CENTER). FINISH (batch norm's training
//                      backward, center the batch mean): the workgroup goes
//                      on to the channel's coefficients, from invstd[o],
//                      the optional weight and norm = 1 / (K L):
//                        a[o] = invstd w, b[o] = (sum_gx norm) invstd^2,
//                        c[o] = sum_g norm, sum_gx[o] = sum_gx invstd
//                      (grad_weight; grad_bias is sum_g), each rounded as
//                      the separate launches rounded it. W16: weight is a
//                      16-bit tensor and grad_weight and grad_bias are also
//                      written in 16 bits, to out and gb16
//   NORMGRAD_APPLY_BN: gx = ((g - (x - center[o]) b[o]) - c[o]) a[o]
//                      (PyTorch's batch norm backward; TRAIN = 0: g a[o])
//   NORMGRAD_APPLY_GN: gx = a[o] g + b[o] x + c[o] (group norm's)
//   NORMGRAD_MOMENTS:  (batch norm forward) LANES threads per slice, as
//                      NORMGRAD_STATS: its mean into sum_g[o] and biased
//                      variance into sum_gx[o], of the values less the
//                      slice's first, in two passes, or (ONEPASS) in one
//                      by Welford's update and Chan et al.'s combination
//   NORMGRAD_AFFINE:   out = x a[o] + c[o] (batch norm's output)
//   NORMGRAD_MOMENTS_PART, NORMGRAD_MOMENTS_MERGE, NORMGRAD_STATS_PART,
//   NORMGRAD_STATS_MERGE: NORMGRAD_MOMENTS and NORMGRAD_STATS in P (parts)
//                      parts of the batch per slice, then the parts
//                      combined, where there are few long slices (M88)
//   NORMGRAD_MOMENTS_COLS, NORMGRAD_STATS_COLS: the _PART launches for
//                      L = 1 (batch norm channels last: [N H W, C, 1]),
//                      a workgroup per 64 slices and part of the rows, so
//                      that neighbouring threads read neighbouring
//                      channels; the same _MERGE after them (M113)
// The per-slice coefficients a, b, c come from the host.
//
// f16 and bf16: x, g and out are 16-bit tensors, read as float32 and out
// rounded once (_store16.slang); the other pointers and the arithmetic are
// the float32 kernel's (#134).

#include "opcodes.slang"

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
typedef S16 X;  // x, g, out
#define LOAD(v) load16(v)
#define STORE(v) store16(v)
#else
typedef T X;
#define LOAD(v) (v)
#define STORE(v) (v)
#endif

struct Params
{
    X* x;          // 0
    X* g;          // 8   grad_output
    T* center;     // 16  [O] (HAS_CENTER)
    T* a;          // 24  [O]
    T* b;          // 32
    T* c;          // 40
    X* out;        // 48  gx (APPLY)
    T* sum_g;      // 56  [O] (STATS)
    T* sum_gx;     // 64  [O] (STATS)
    uint outer;    // 72  K
    uint slices;   // 76  O
    uint inner;    // 80  L
    uint ngroups;  // 84
    T* invstd;     // 88  [O] (FINISH)
    T* weight;     // 96  [O] (FINISH, HAS_W; X with W16)
    T* gb16;       // 104 [O] (FINISH, W16: X)
    uint2 norm;    // 112 (FINISH) T's bits (float: the low word)
    uint flags;    // 120 (FINISH) HAS_W 1, W16 2
    uint parts;    // 124 (_PART, _MERGE) P
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int OP = NORMGRAD_STATS;
[vk::constant_id(1)] const int HAS_CENTER = 0;
[vk::constant_id(2)] const int TRAIN = 1;
[vk::constant_id(3)] const int FINISH = 0;
// NORMGRAD_MOMENTS and NORMGRAD_STATS: threads per slice, a power of two up
// to G; a workgroup takes G / LANES slices (short slices: M230)
[vk::constant_id(4)] const int LANES = 256;
// NORMGRAD_MOMENTS and NORMGRAD_MOMENTS_PART: one pass over x (Welford's
// update per thread, the threads' results combined by Chan et al.'s
// formula) rather than two (M230)
[vk::constant_id(5)] const int ONEPASS = 0;
<<<<<<< HEAD
// NORMGRAD_AFFINE, _APPLY_BN and _APPLY_GN on f16, bf16 (M260) and f32
// (M264): each thread takes four contiguous values a step, as vectors of
// four (L a multiple of 4, so that the four share a slice; x, g and out
// aligned to the four): the same arithmetic per value, a quarter of the
// accesses. NORMGRAD_MOMENTS, _STATS and their _PART launches: each thread
// takes groups of four contiguous values (FOR_X, FOR_XG), so its sums add
// the values in another order (M261, M264)
=======
// NORMGRAD_AFFINE, _APPLY_BN and _APPLY_GN on f16 and bf16: each thread
// takes four contiguous values a step, as vectors of four (L a multiple of
// 4, so that the four share a slice; x, g and out 8-byte aligned): the
// same arithmetic per value, a quarter of the accesses (M260).
// NORMGRAD_MOMENTS, _STATS and their _PART launches: each thread takes
// groups of four contiguous values (FOR_X, FOR_XG), so its sums add the
// values in another order (M261)
>>>>>>> origin/main
[vk::constant_id(6)] const int VEC = 0;

T scalar(uint2 w)
{
#if defined(T_f64)
    return asdouble(w.x, w.y);
#else
    return asfloat(w.x);
#endif
}

static const uint G = 256;
groupshared T shared_[G];

// Thread tid's walk over slice o's K L elements, i = tid, tid + n, ...
// (n = G, or LANES with lane tid), i = k L + j at offset (k O + o) L + j,
// without a division per element: the offset grows by a fixed step, and by
// O L - L more when j wraps.
struct SliceWalk
{
    uint j, off, dj, step, wrap, L;
    __init(uint tid, uint o, uint O, uint L, uint n = G)
    {
        uint k = tid / L;
        j = tid - k * L;
        off = (k * O + o) * L + j;
        uint dk = n / L;
        dj = n - dk * L;
        step = dk * O * L + dj;
        wrap = O * L - L;
        this.L = L;
    }
    [mutating] void next()
    {
        j += dj;
        off += step;
        uint c = select(j >= L, 1u, 0u);
        j -= c * L;
        off += c * wrap;
    }
};

T reduce_sum(T v, uint tid)
{
    shared_[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = G / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            shared_[tid] += shared_[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    T r = shared_[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

// reduce_sum within each run of LANES threads (lane = tid % LANES): the
// run's total, to all of its threads. LANES = G: reduce_sum's tree.
T reduce_lanes(T v, uint tid)
{
    shared_[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    uint lane = tid % uint(LANES);
    for (uint s = uint(LANES) / 2; s > 0; s >>= 1)
    {
        if (lane < s)
            shared_[tid] += shared_[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    T r = shared_[tid - lane];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

groupshared T shared_m[G];
groupshared T shared_q[G];

// One thread's values, count n, mean m and sum of squared deviations q
// (Welford), combined within each run of LANES threads by Chan et al.'s
// formula in reduce_lanes's tree: the run's mean, and its q into q.
T reduce_welford(uint n, T m, inout T q, uint tid)
{
    shared_[tid] = T(n);
    shared_m[tid] = m;
    shared_q[tid] = q;
    GroupMemoryBarrierWithGroupSync();
    uint lane = tid % uint(LANES);
    for (uint s = uint(LANES) / 2; s > 0; s >>= 1)
    {
        if (lane < s)
        {
            T na = shared_[tid], nb = shared_[tid + s];
            if (nb > T(0))
            {
                T n2 = na + nb, d = shared_m[tid + s] - shared_m[tid];
                T f = nb / n2;
                shared_m[tid] += d * f;
                shared_q[tid] += shared_q[tid + s] + d * d * na * f;
                shared_[tid] = n2;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    T r = shared_m[tid - lane];
    q = shared_q[tid - lane];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

// Batch norm's per-channel coefficients from slice o's sums (FINISH; see
// the header).
void finish(uint o, T sg, T sgx)
{
    uint f = p.flags;
    T inv = p.invstd[o];
    T nrm = scalar(p.norm);
    T scale = inv;
    if ((f & 1u) != 0)  // (no weight: its pointer is 0, never read)
    {
        T w;
        if ((f & 2u) != 0)
            w = T(LOAD(((X*)p.weight)[o]));
        else
            w = p.weight[o];
        scale = inv * w;
    }
    p.a[o] = scale;
    T dn = sgx * nrm;
    T i2 = inv * inv;
    p.b[o] = dn * i2;
    p.c[o] = sg * nrm;
    T gw = sgx * inv;
    p.sum_g[o] = sg;
    p.sum_gx[o] = gw;
    if ((f & 2u) != 0)
    {
        p.out[o] = STORE(gw);
        ((X*)p.gb16)[o] = STORE(sg);
    }
}

#if defined(T_f16) || defined(T_bf16) || defined(T_f32)
typedef vector<X, 4> X4;

// The element-wise ops on values 4 i to 4 i + 3, all of slice o (VEC), each
// value as the one-value loop computes it.
void elementwise4(uint i, uint o)
{
    float4 xv = float4(0), gv = float4(0);
    if (OP != NORMGRAD_APPLY_BN || TRAIN != 0)
    {
        X4 v = ((X4*)p.x)[i];
        xv = float4(LOAD(v.x), LOAD(v.y), LOAD(v.z), LOAD(v.w));
    }
    if (OP != NORMGRAD_AFFINE)
    {
        X4 v = ((X4*)p.g)[i];
        gv = float4(LOAD(v.x), LOAD(v.y), LOAD(v.z), LOAD(v.w));
    }
    float4 r;
    if (OP == NORMGRAD_AFFINE)
    {
        float a = p.a[o], c = p.c[o];
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            r[k] = xv[k] * a + c;
    }
    else if (OP == NORMGRAD_APPLY_BN)
    {
        float a = p.a[o];
        if (TRAIN != 0)
        {
            float ctr = HAS_CENTER != 0 ? p.center[o] : 0.0f, b = p.b[o], c = p.c[o];
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                r[k] = ((gv[k] - (xv[k] - ctr) * b) - c) * a;
        }
        else
        {
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                r[k] = gv[k] * a;
        }
    }
    else
    {
        float a = p.a[o], b = p.b[o], c = p.c[o];
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            r[k] = a * gv[k] + b * xv[k] + c;
    }
    ((X4*)p.out)[i] = X4(STORE(r.x), STORE(r.y), STORE(r.z), STORE(r.w));
}
#endif

// The statistics loops' walk over slice o: a thread takes value LANE_ and
// every STEP_-th after it (SliceWalk's order), at BASE_ plus the walk's
// offset, N_ values in all; BODY_ sees each as xv (FOR_X) or as xv and gv
<<<<<<< HEAD
// (FOR_XG). With VEC (16-bit or f32, L a multiple of 4), groups of four
=======
// (FOR_XG). With VEC (16-bit, L a multiple of 4), groups of four
>>>>>>> origin/main
// contiguous values instead: group LANE_ and every STEP_-th after it, each
// group's four in order, as one vector access (M261).
#define FOR_X1(LANE_, O_, BASE_, N_, STEP_, BODY_) \
    { \
        SliceWalk w1_ = SliceWalk(LANE_, O_, O, L, STEP_); \
        for (uint i_ = LANE_; i_ < (N_); i_ += (STEP_), w1_.next()) \
        { \
            T xv = LOAD(p.x[(BASE_) + w1_.off]); \
            BODY_ \
        } \
    }
#define FOR_XG1(LANE_, O_, BASE_, N_, STEP_, BODY_) \
    { \
        SliceWalk w1_ = SliceWalk(LANE_, O_, O, L, STEP_); \
        for (uint i_ = LANE_; i_ < (N_); i_ += (STEP_), w1_.next()) \
        { \
            T gv = LOAD(p.g[(BASE_) + w1_.off]); \
            T xv = LOAD(p.x[(BASE_) + w1_.off]); \
            BODY_ \
        } \
    }
<<<<<<< HEAD
#if defined(T_f16) || defined(T_bf16) || defined(T_f32)
=======
#if defined(T_f16) || defined(T_bf16)
>>>>>>> origin/main
#define FOR_X(LANE_, O_, BASE_, N_, STEP_, BODY_) \
    if (VEC != 0) \
    { \
        SliceWalk w4_ = SliceWalk(LANE_, O_, O, L / 4u, STEP_); \
        for (uint i_ = LANE_; i_ < (N_) / 4u; i_ += (STEP_), w4_.next()) \
        { \
            X4 xq_ = ((X4*)p.x)[(BASE_) / 4u + w4_.off]; \
            [ForceUnroll] \
            for (int e_ = 0; e_ < 4; e_++) \
            { \
                T xv = LOAD(xq_[e_]); \
                BODY_ \
            } \
        } \
    } \
    else \
        FOR_X1(LANE_, O_, BASE_, N_, STEP_, BODY_)
#define FOR_XG(LANE_, O_, BASE_, N_, STEP_, BODY_) \
    if (VEC != 0) \
    { \
        SliceWalk w4_ = SliceWalk(LANE_, O_, O, L / 4u, STEP_); \
        for (uint i_ = LANE_; i_ < (N_) / 4u; i_ += (STEP_), w4_.next()) \
        { \
            X4 gq_ = ((X4*)p.g)[(BASE_) / 4u + w4_.off]; \
            X4 xq_ = ((X4*)p.x)[(BASE_) / 4u + w4_.off]; \
            [ForceUnroll] \
            for (int e_ = 0; e_ < 4; e_++) \
            { \
                T gv = LOAD(gq_[e_]); \
                T xv = LOAD(xq_[e_]); \
                BODY_ \
            } \
        } \
    } \
    else \
        FOR_XG1(LANE_, O_, BASE_, N_, STEP_, BODY_)
#else
#define FOR_X(LANE_, O_, BASE_, N_, STEP_, BODY_) FOR_X1(LANE_, O_, BASE_, N_, STEP_, BODY_)
#define FOR_XG(LANE_, O_, BASE_, N_, STEP_, BODY_) FOR_XG1(LANE_, O_, BASE_, N_, STEP_, BODY_)
#endif

[shader("compute")]
[numthreads(G, 1, 1)]
void main(uint3 tid3: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint tid = tid3.x;
    uint L = p.inner, O = p.slices;
    if (OP == NORMGRAD_MOMENTS)
    {
        // (G / LANES slices a workgroup, LANES threads each: slice ob + run)
        uint count = p.outer * L, per = G / uint(LANES);
        uint lane = tid % uint(LANES), run = tid / uint(LANES);
        for (uint ob = gid.x * per; ob < O; ob += p.ngroups * per)
        {
            uint o = ob + run;
            uint n = o < O ? count : 0u;
            // (the values less the slice's first, c: sums of small values
            // where the mean is far from 0)
            T c = n > 0 ? LOAD(p.x[o * L]) : T(0);
            if (ONEPASS != 0)
            {
                uint k = 0;
                T m = T(0), q = T(0);
                FOR_X(lane, o, 0u, n, uint(LANES), {
                    T v = xv - c;
                    k++;
                    T d = v - m;
                    m += d / T(k);
                    q += d * (v - m);
                })
                m = reduce_welford(k, m, q, tid);
                if (lane == 0 && o < O)
                {
                    p.sum_g[o] = c + m;
                    p.sum_gx[o] = q / T(count);
                }
                continue;
            }
            T s = T(0);
            FOR_X(lane, o, 0u, n, uint(LANES), { s += xv - c; })
            T mean = c + reduce_lanes(s, tid) / T(count);
            T q = T(0);
            FOR_X(lane, o, 0u, n, uint(LANES), {
                T d = xv - mean;
                q += d * d;
            })
            T var = reduce_lanes(q, tid) / T(count);
            if (lane == 0 && o < O)
            {
                p.sum_g[o] = mean;
                p.sum_gx[o] = var;
            }
        }
        return;
    }
    if (OP == NORMGRAD_MOMENTS_PART)
    {
        // Workgroup w = o P + part (P = parts): the part's batch rows
        // [part kc, min(K, (part + 1) kc)), kc = ceil(K / P), of slice o:
        // their mean into a[w] and sum of squared deviations from it into
        // b[w], two passes as NORMGRAD_MOMENTS.
        uint P = p.parts, kc = (p.outer + P - 1) / P;
        for (uint w = gid.x; w < O * P; w += p.ngroups)
        {
            uint o = w / P, part = w - o * P;
            uint k0 = part * kc, k1 = min(p.outer, k0 + kc);
            uint count = k1 > k0 ? (k1 - k0) * L : 0u, base = k0 * O * L;
            // (less the part's first value, as NORMGRAD_MOMENTS)
            T c = count > 0 ? LOAD(p.x[base + o * L]) : T(0);
            if (ONEPASS != 0)
            {
                // (with LANES = G here)
                uint k = 0;
                T m = T(0), q = T(0);
                FOR_X(tid, o, base, count, G, {
                    T v = xv - c;
                    k++;
                    T d = v - m;
                    m += d / T(k);
                    q += d * (v - m);
                })
                m = reduce_welford(k, m, q, tid);
                if (tid == 0)
                {
                    p.a[w] = c + m;
                    p.b[w] = q;
                }
                continue;
            }
            T s = T(0);
            FOR_X(tid, o, base, count, G, { s += xv - c; })
            T mean = c + reduce_sum(s, tid) / T(max(count, 1u));
            T q = T(0);
            FOR_X(tid, o, base, count, G, {
                T d = xv - mean;
                q += d * d;
            })
            q = reduce_sum(q, tid);
            if (tid == 0)
            {
                p.a[w] = mean;
                p.b[w] = q;
            }
        }
        return;
    }
    if (OP == NORMGRAD_MOMENTS_COLS || OP == NORMGRAD_STATS_COLS)
    {
        // Workgroup w = block P + part: slices block 64 + (tid % 64), rows
        // [part kc, min(K, (part + 1) kc)), each thread every 4th row from
        // tid / 64; the 4 threads of a slice combined in shared memory. Into
        // a[o P + part] and b[o P + part] as NORMGRAD_MOMENTS_PART, or
        // sum_g and sum_gx as NORMGRAD_STATS_PART.
        uint P = p.parts, kc = (p.outer + P - 1) / P, blocks = (O + 63) / 64;
        for (uint w = gid.x; w < blocks * P; w += p.ngroups)
        {
            uint blk = w / P, part = w - blk * P;
            uint k0 = part * kc, k1 = min(p.outer, k0 + kc), cnt = k1 > k0 ? k1 - k0 : 0u;
            uint o = blk * 64 + (tid & 63u), r = tid >> 6;
            bool ok = o < O;
            if (OP == NORMGRAD_MOMENTS_COLS)
            {
                T s = T(0);
                if (ok)
                    for (uint k = k0 + r; k < k1; k += 4)
                        s += LOAD(p.x[k * O + o]);
                shared_[tid] = s;
                GroupMemoryBarrierWithGroupSync();
                if (tid < 64)
                    shared_[tid] = (((shared_[tid] + shared_[tid + 64]) + shared_[tid + 128]) + shared_[tid + 192]) /
                                   T(max(cnt, 1u));
                GroupMemoryBarrierWithGroupSync();
                T mean = shared_[tid & 63u];
                GroupMemoryBarrierWithGroupSync();
                T q = T(0);
                if (ok)
                    for (uint k = k0 + r; k < k1; k += 4)
                    {
                        T d = LOAD(p.x[k * O + o]) - mean;
                        q += d * d;
                    }
                shared_[tid] = q;
                GroupMemoryBarrierWithGroupSync();
                if (tid < 64 && ok)
                {
                    p.a[o * P + part] = mean;
                    p.b[o * P + part] = ((shared_[tid] + shared_[tid + 64]) + shared_[tid + 128]) + shared_[tid + 192];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            else
            {
                T ctr = HAS_CENTER != 0 && ok ? p.center[o] : T(0);
                T sg = T(0), sgx = T(0);
                if (ok)
                    for (uint k = k0 + r; k < k1; k += 4)
                    {
                        T gv = LOAD(p.g[k * O + o]);
                        sg += gv;
                        sgx += gv * (LOAD(p.x[k * O + o]) - ctr);
                    }
                shared_[tid] = sg;
                GroupMemoryBarrierWithGroupSync();
                if (tid < 64 && ok)
                    p.sum_g[o * P + part] = ((shared_[tid] + shared_[tid + 64]) + shared_[tid + 128]) + shared_[tid + 192];
                GroupMemoryBarrierWithGroupSync();
                shared_[tid] = sgx;
                GroupMemoryBarrierWithGroupSync();
                if (tid < 64 && ok)
                    p.sum_gx[o * P + part] = ((shared_[tid] + shared_[tid + 64]) + shared_[tid + 128]) + shared_[tid + 192];
                GroupMemoryBarrierWithGroupSync();
            }
        }
        return;
    }
    if (OP == NORMGRAD_MOMENTS_MERGE)
    {
        // One thread per slice: the parts' means and squared deviations
        // combined (Chan et al.), mean into sum_g and biased variance into
        // sum_gx, as NORMGRAD_MOMENTS writes them.
        uint P = p.parts, kc = (p.outer + P - 1) / P;
        for (uint o = gid.x * G + tid; o < O; o += p.ngroups * G)
        {
            T total = T(p.outer * L), mean = T(0);
            for (uint part = 0; part < P; part++)
            {
                uint k0 = part * kc, k1 = min(p.outer, k0 + kc);
                if (k1 > k0)
                    mean += p.a[o * P + part] * (T((k1 - k0) * L) / total);
            }
            T m2 = T(0);
            for (uint part = 0; part < P; part++)
            {
                uint k0 = part * kc, k1 = min(p.outer, k0 + kc);
                if (k1 > k0)
                {
                    T d = p.a[o * P + part] - mean;
                    m2 += p.b[o * P + part] + T((k1 - k0) * L) * d * d;
                }
            }
            p.sum_g[o] = mean;
            p.sum_gx[o] = m2 / total;
        }
        return;
    }
    if (OP == NORMGRAD_STATS_PART)
    {
        // NORMGRAD_STATS over part `part` of the batch rows of slice o
        // (workgroup w = o P + part, as NORMGRAD_MOMENTS_PART): the sums into
        // sum_g[w] and sum_gx[w].
        uint P = p.parts, kc = (p.outer + P - 1) / P;
        for (uint w = gid.x; w < O * P; w += p.ngroups)
        {
            uint o = w / P, part = w - o * P;
            uint k0 = part * kc, k1 = min(p.outer, k0 + kc);
            uint count = k1 > k0 ? (k1 - k0) * L : 0u, base = k0 * O * L;
            T ctr = HAS_CENTER != 0 ? p.center[o] : T(0);
            T sg = T(0), sgx = T(0);
            FOR_XG(tid, o, base, count, G, {
                sg += gv;
                sgx += gv * (xv - ctr);
            })
            sg = reduce_sum(sg, tid);
            sgx = reduce_sum(sgx, tid);
            if (tid == 0)
            {
                p.sum_g[w] = sg;
                p.sum_gx[w] = sgx;
            }
        }
        return;
    }
    if (OP == NORMGRAD_STATS_MERGE)
    {
        // One thread per slice: the parts' sums (x and g point at
        // NORMGRAD_STATS_PART's sum_g and sum_gx), then as NORMGRAD_STATS.
        uint P = p.parts;
        for (uint o = gid.x * G + tid; o < O; o += p.ngroups * G)
        {
            T sg = T(0), sgx = T(0);
            for (uint part = 0; part < P; part++)
            {
                sg += ((T*)p.x)[o * P + part];
                sgx += ((T*)p.g)[o * P + part];
            }
            if (FINISH != 0)
                finish(o, sg, sgx);
            else
            {
                p.sum_g[o] = sg;
                p.sum_gx[o] = sgx;
            }
        }
        return;
    }
    if (OP == NORMGRAD_STATS)
    {
        // (G / LANES slices a workgroup, as NORMGRAD_MOMENTS)
        uint count = p.outer * L, per = G / uint(LANES);
        uint lane = tid % uint(LANES), run = tid / uint(LANES);
        for (uint ob = gid.x * per; ob < O; ob += p.ngroups * per)
        {
            uint o = ob + run;
            uint n = o < O ? count : 0u;
            T ctr = HAS_CENTER != 0 && o < O ? p.center[o] : T(0);
            T sg = T(0), sgx = T(0);
            FOR_XG(lane, o, 0u, n, uint(LANES), {
                sg += gv;
                sgx += gv * (xv - ctr);
            })
            sg = reduce_lanes(sg, tid);
            sgx = reduce_lanes(sgx, tid);
            if (lane == 0 && o < O && FINISH != 0)
                finish(o, sg, sgx);
            else if (lane == 0 && o < O)
            {
                p.sum_g[o] = sg;
                p.sum_gx[o] = sgx;
            }
        }
        return;
    }
    // (VEC: i counts groups of four values, and L is in fours)
    if (VEC != 0)
        L /= 4u;
    uint total = p.outer * O * L;
    uint i0 = gid.x * G + tid, stride = p.ngroups * G;
    uint q0 = i0 / L, sq = stride / L;
    uint j = i0 - q0 * L, o = q0 % O;
    uint dj = stride - sq * L, dout = sq % O;
    for (uint i = i0; i < total; i += stride)
    {
        if (i != i0)  // (o, j) for i: slice (i / L) % O, position i % L
        {
            j += dj;
            uint c = select(j >= L, 1u, 0u);
            j -= c * L;
            o += dout + c;
            o -= select(o >= O, O, 0u);
        }
#if defined(T_f16) || defined(T_bf16) || defined(T_f32)
        if (VEC != 0)
        {
            elementwise4(i, o);
            continue;
        }
#endif
        if (OP == NORMGRAD_AFFINE)
        {
            p.out[i] = STORE(LOAD(p.x[i]) * p.a[o] + p.c[o]);
            continue;
        }
        T gv = LOAD(p.g[i]);
        if (OP == NORMGRAD_APPLY_BN)
        {
            if (TRAIN != 0)
            {
                T ctr = HAS_CENTER != 0 ? p.center[o] : T(0);
                p.out[i] = STORE(((gv - (LOAD(p.x[i]) - ctr) * p.b[o]) - p.c[o]) * p.a[o]);
            }
            else
            {
                p.out[i] = STORE(gv * p.a[o]);
            }
        }
        else
        {
            p.out[i] = STORE(p.a[o] * gv + p.b[o] * LOAD(p.x[i]) + p.c[o]);
        }
    }
}
