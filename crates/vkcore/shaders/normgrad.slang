// axis T: f32=float f64=double f16=float bf16=float
//
// Batch norm and group norm backward over a contiguous tensor seen as
// [K, O, L] (batch norm: [N, C, HxW], slice o a channel; group norm:
// [1, N C, HxW], slice o an (n, c)). OP:
//   NORMGRAD_STATS:    one workgroup per slice o: sum_g[o] = sum of g,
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
//   NORMGRAD_MOMENTS:  (batch norm forward) one workgroup per slice: its
//                      mean into sum_g[o] and biased variance into
//                      sum_gx[o], in two passes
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

// Thread tid's walk over slice o's K L elements, i = tid, tid + G, ...,
// i = k L + j at offset (k O + o) L + j, without a division per element:
// the offset grows by a fixed step, and by O L - L more when j wraps.
struct SliceWalk
{
    uint j, off, dj, step, wrap, L;
    __init(uint tid, uint o, uint O, uint L)
    {
        uint k = tid / L;
        j = tid - k * L;
        off = (k * O + o) * L + j;
        uint dk = G / L;
        dj = G - dk * L;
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

[shader("compute")]
[numthreads(G, 1, 1)]
void main(uint3 tid3: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint tid = tid3.x;
    uint L = p.inner, O = p.slices;
    if (OP == NORMGRAD_MOMENTS)
    {
        uint count = p.outer * L;
        for (uint o = gid.x; o < O; o += p.ngroups)
        {
            T s = T(0);
            SliceWalk w = SliceWalk(tid, o, O, L);
            for (uint i = tid; i < count; i += G, w.next())
                s += LOAD(p.x[w.off]);
            T mean = reduce_sum(s, tid) / T(count);
            T q = T(0);
            w = SliceWalk(tid, o, O, L);
            for (uint i = tid; i < count; i += G, w.next())
            {
                T d = LOAD(p.x[w.off]) - mean;
                q += d * d;
            }
            T var = reduce_sum(q, tid) / T(count);
            if (tid == 0)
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
            T s = T(0);
            SliceWalk sw = SliceWalk(tid, o, O, L);
            for (uint i = tid; i < count; i += G, sw.next())
                s += LOAD(p.x[base + sw.off]);
            T mean = reduce_sum(s, tid) / T(max(count, 1u));
            T q = T(0);
            sw = SliceWalk(tid, o, O, L);
            for (uint i = tid; i < count; i += G, sw.next())
            {
                T d = LOAD(p.x[base + sw.off]) - mean;
                q += d * d;
            }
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
            SliceWalk sw = SliceWalk(tid, o, O, L);
            for (uint i = tid; i < count; i += G, sw.next())
            {
                T gv = LOAD(p.g[base + sw.off]);
                sg += gv;
                sgx += gv * (LOAD(p.x[base + sw.off]) - ctr);
            }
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
        uint count = p.outer * L;
        for (uint o = gid.x; o < O; o += p.ngroups)
        {
            T ctr = HAS_CENTER != 0 ? p.center[o] : T(0);
            T sg = T(0), sgx = T(0);
            SliceWalk w = SliceWalk(tid, o, O, L);
            for (uint i = tid; i < count; i += G, w.next())
            {
                T gv = LOAD(p.g[w.off]);
                sg += gv;
                sgx += gv * (LOAD(p.x[w.off]) - ctr);
            }
            sg = reduce_sum(sg, tid);
            sgx = reduce_sum(sgx, tid);
            if (tid == 0 && FINISH != 0)
                finish(o, sg, sgx);
            else if (tid == 0)
            {
                p.sum_g[o] = sg;
                p.sum_gx[o] = sgx;
            }
        }
        return;
    }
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
