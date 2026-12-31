// axis T: f32=float f64=double i32=int i64=I64 b8=uint8_t f16=half bf16=uint16_t
//
// Tree reduction of `in` over its reduced dims, one result per output index.
// Each workgroup reduces chunk c of output o's reduction range and writes
// out[o * nchunks + c]; with nchunks > 1 the host reduces those partials in a
// further pass (LEVEL0 = 0, input already of the accumulator type A).
//
// A (accumulator and output type) is T for floats and int64 for integers and
// bool, as in PyTorch's sums, and float32 for float16 and bfloat16 inputs
// (read as float32: _store16.slang; the CPU accumulates them in float too).
// OP codes must match csrc/reduce.cpp.

#include "_int64.slang"  // (the i64 variant's T: _int64.slang)
#include "opcodes.slang"
#include "_slot.slang"

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
#endif

#if defined(T_f32) || defined(T_f16) || defined(T_bf16)
typedef float A;
#define A_FLOAT 1
#elif defined(T_f64)
typedef double A;
#define A_FLOAT 1
#else
typedef I64 A;  // (int64 in words: _int64.slang)
#endif

// 128 bytes; every field naturally aligned.
struct Params
{
    T* in;          // 0
    A* out;         // 8   partials [n_out, nchunks] or the result [n_out]
    A* mean;        // 16  per-output mean (OP_SQDEV)
    uint ond;       // 24  number of outer (kept) dims, <= 4, innermost first
    uint rnd;       // 28  number of reduced dims, <= 4, innermost first
    slot64 alpha;   // 32  scale for FINAL (1/N for mean, 1/(N-ddof) for var), a raw slot: see param
    uint n_out;     // 40
    uint n_red;     // 44  elements reduced per output
    uint chunk;     // 48  elements per workgroup chunk
    uint nchunks;   // 52
    uint ngroups;   // 56  workgroups launched (grid-stride over n_out * nchunks)
    uint _pad;      // 60
    uint4 osz;      // 64  outer dims: sizes, input strides
    int4 ost;       // 80
    uint4 rsz;      // 96  reduced dims: sizes, input strides
    int4 rst;       // 112
};

[[vk::push_constant]] ConstantBuffer<Params> p;

// A raw 64-bit parameter slot as A (packed by the host per T: double bits for
// float64, float bits in the low word for float32, an int64 otherwise), so
// that only float64 kernels touch a double.
A param(slot64 bits)
{
#if defined(T_f64)
    return slot_double(bits);
#elif defined(T_f32) || defined(T_f16) || defined(T_bf16)
    return slot_float(bits);
#else
    return I64(bits.x, bits.y);
#endif
}

[vk::constant_id(0)] const int OP = 0;
[vk::constant_id(1)] const int LEVEL0 = 1;
[vk::constant_id(2)] const int FINAL = FINAL_NONE;  // FINAL_SCALE: * alpha, FINAL_SQRT_SCALE: sqrt(* alpha)
// 1: each thread reduces one (output, chunk) alone. Used when the reduced
// dims are strided and outputs are adjacent in memory (e.g. summing columns):
// neighbouring threads then read neighbouring addresses.
[vk::constant_id(3)] const int PER_THREAD = 0;
// L > 0 (a power of 2 below 256): L threads per output, 256 / L outputs per
// workgroup, for many outputs of a few dozen to a few hundred elements each
// (e.g. ResNet's global pool, a mean over 7 x 7): a workgroup per output
// leaves most of its 256 lanes idle and pays 8 barrier steps for each (M117).
[vk::constant_id(4)] const int ROW_LANES = 0;
// 1 (f16 and bf16 variants): the result written as T into the 16-bit result
// itself, not as float32 for a narrowing copy (M117). Also on the last pass
// of a multi-pass reduction (LEVEL0 = 0), whose input is then the float32
// partials (M172).
[vk::constant_id(5)] const int OUT16 = 0;

#define OP_SUM REDUCE_SUM
#define OP_PROD REDUCE_PROD
#define OP_MAX REDUCE_MAX
#define OP_MIN REDUCE_MIN
#define OP_SUMABS REDUCE_SUMABS
#define OP_SUMSQ REDUCE_SUMSQ
#define OP_MAXABS REDUCE_MAXABS
#define OP_MINABS REDUCE_MINABS
#define OP_SQDEV REDUCE_SQDEV
#define OP_ANY REDUCE_ANY
#define OP_ALL REDUCE_ALL

static const uint WG = 256;
groupshared A sdata[WG];

bool is_max_like() { return OP == OP_MAX || OP == OP_MAXABS || OP == OP_ANY; }
bool is_min_like() { return OP == OP_MIN || OP == OP_MINABS || OP == OP_ALL; }

A identity()
{
    if (OP == OP_PROD || OP == OP_ALL) return A(1);
#ifdef A_FLOAT
    if (is_max_like() && OP != OP_ANY) return A(-1.0 / 0.0);
    if (is_min_like() && OP != OP_ALL) return A(1.0 / 0.0);
#else
    if (is_max_like() && OP != OP_ANY) return i64_min();
    if (is_min_like() && OP != OP_ALL) return I64(0xffffffffu, 0x7fffffffu);
#endif
    return A(0);
}

A combine(A a, A b)
{
    if (OP == OP_PROD) return a * b;
    if (is_max_like() || is_min_like())
    {
#ifdef A_FLOAT
        if (isnan(a)) return a;  // NaN propagates, as in torch.max/amax
        if (isnan(b)) return b;
#endif
        return is_max_like() ? max(a, b) : min(a, b);
    }
    return a + b;
}

// acc += v, for float sums with Kahan's compensation c: a thread's running
// sum over thousands of elements otherwise loses ~n ulp (the CPU's and
// NumPy's pairwise sums do not). Infinities skip the compensation (inf - inf).
void accumulate(inout A acc, inout A c, A v)
{
#ifdef A_FLOAT
    if (OP == OP_SUM || OP == OP_SUMABS || OP == OP_SUMSQ || OP == OP_SQDEV)
    {
        A y = v - c;
        A t = acc + y;
        c = isinf(t) || isnan(t) ? A(0) : (t - acc) - y;
        acc = t;
        return;
    }
#endif
    acc = combine(acc, v);
}

// First-level transform of an input element.
A load(T x, uint o)
{
#if defined(T_b8)
    A v = A(x != T(0) ? 1 : 0);  // any nonzero byte is true (as on the CPU)
#elif defined(T_f16) || defined(T_bf16)
    A v = load16(x);
#else
    A v = A(x);
#endif
    if (LEVEL0 == 0) return v;
    switch (OP)
    {
    case OP_SUMABS:
    case OP_MAXABS:
    case OP_MINABS: return abs(v);
    case OP_SUMSQ: return v * v;
    case OP_SQDEV: { A d = v - p.mean[o]; return d * d; }
    case OP_ANY:
#if defined(T_f16) || defined(T_bf16)
    case OP_ALL: return v != A(0) ? A(1) : A(0);  // (on the value: -0 is zero, a raw bfloat16 0x8000 is not)
#else
    case OP_ALL: return x != T(0) ? A(1) : A(0);
#endif
    default: return v;
    }
}

// Element idx of in, transformed: in the f16 and bf16 variants a later
// pass (LEVEL0 = 0) reads the float32 partials of the pass before (M172).
A fetch(int idx, uint o)
{
#if defined(T_f16) || defined(T_bf16)
    if (LEVEL0 == 0)
        return ((A*)p.in)[idx];
#endif
    return load(p.in[idx], o);
}

int offset(uint index, uint nd, uint4 sz, int4 st)
{
    if (nd == 1) return int(index) * st[0];  // common case: no integer division
    int off = 0;
    for (uint d = 0; d < 4; d++)
    {
        if (d < nd)
        {
            off += int(index % sz[d]) * st[d];
            index /= sz[d];
        }
    }
    return off;
}

// offset(i, nd, sz, st) for i, i + n, i + 2 n, ... without a division per
// step (#293): i's digits in the dims' mixed radix, and n's, added digit by
// digit with a carry (each digit of n is below its dim's size, so one
// subtraction suffices). Past the last dim the walk is past the end, where
// the loops stop.
struct Walk
{
    uint4 dig, sd;
    int off;
    int step0;   // n's offset when n stays within the innermost dim
    bool inner;  // (n < sz[0]: most steps then only move the innermost digit)
    __init(uint i, uint n, uint nd, uint4 sz, int4 st)
    {
        inner = n < sz[0];
        step0 = int(n) * st[0];
        off = 0;
        dig = uint4(0);
        sd = uint4(0);
        for (uint d = 0; d < 4; d++)
        {
            if (d < nd)
            {
                dig[d] = i % sz[d];
                off += int(dig[d]) * st[d];
                i /= sz[d];
                sd[d] = n % sz[d];
                n /= sz[d];
            }
        }
    }
    [mutating] void next(uint nd, uint4 sz, int4 st)
    {
        if (inner && dig[0] + sd[0] < sz[0])
        {
            dig[0] += sd[0];
            off += step0;
            return;
        }
        uint carry = 0;
        for (uint d = 0; d < 4; d++)
        {
            if (d < nd)
            {
                uint v = dig[d] + sd[d] + carry;
                carry = v >= sz[d] ? 1u : 0u;
                v -= carry * sz[d];
                off += (int(v) - int(dig[d])) * st[d];
                dig[d] = v;
            }
        }
    }
};

// The result (or partial) for slot i of out.
void put(uint i, A v)
{
#if defined(T_f16) || defined(T_bf16)
    if (OUT16 != 0)
    {
        ((T*)p.out)[i] = store16(v);
        return;
    }
#endif
    p.out[i] = v;
}

A finish(A r)
{
#ifdef A_FLOAT
    if (FINAL == FINAL_SCALE) return r * A(param(p.alpha));
    if (FINAL == FINAL_SQRT_SCALE) return sqrt(r * A(param(p.alpha)));
#endif
    return r;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint work = p.n_out * p.nchunks;
    if (PER_THREAD != 0)
    {
        for (uint t = gid.x * WG + tid.x; t < work; t += p.ngroups * WG)
        {
            // Adjacent threads take adjacent outputs (coalesced reads).
            uint o = t % p.n_out;
            uint c = t / p.n_out;
            int base = offset(o, p.ond, p.osz, p.ost);
            uint end = min((c + 1) * p.chunk, p.n_red);
            A acc = identity(), comp = A(0);
            if (p.rnd == 1)
            {
                for (uint i = c * p.chunk; i < end; i++)
                    accumulate(acc, comp, fetch(base + int(i) * p.rst[0], o));
            }
            else
            {
                Walk wk = Walk(c * p.chunk, 1, p.rnd, p.rsz, p.rst);
                for (uint i = c * p.chunk; i < end; i++, wk.next(p.rnd, p.rsz, p.rst))
                    accumulate(acc, comp, fetch(base + wk.off, o));
            }
            put(o * p.nchunks + c, p.nchunks == 1 ? finish(acc) : acc);
        }
        return;
    }
    if (ROW_LANES != 0)
    {
        uint L = uint(ROW_LANES), per = WG / L;
        uint lane = tid.x % L;
        for (uint o0 = gid.x * per; o0 < p.n_out; o0 += p.ngroups * per)  // uniform per workgroup
        {
            uint o = o0 + tid.x / L;
            A acc = identity(), comp = A(0);
            if (o < p.n_out)
            {
                int base = offset(o, p.ond, p.osz, p.ost);
                if (p.rnd == 1)
                {
                    for (uint i = lane; i < p.n_red; i += L)
                        accumulate(acc, comp, fetch(base + int(i) * p.rst[0], o));
                }
                else
                {
                    Walk wk = Walk(lane, L, p.rnd, p.rsz, p.rst);
                    for (uint i = lane; i < p.n_red; i += L, wk.next(p.rnd, p.rsz, p.rst))
                        accumulate(acc, comp, fetch(base + wk.off, o));
                }
            }
            sdata[tid.x] = acc;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = L / 2; s > 0; s >>= 1)
            {
                if (lane < s)
                    sdata[tid.x] = combine(sdata[tid.x], sdata[tid.x + s]);
                GroupMemoryBarrierWithGroupSync();
            }
            if (lane == 0 && o < p.n_out)
                put(o, finish(sdata[tid.x]));
            GroupMemoryBarrierWithGroupSync();  // sdata is reused by the next outputs
        }
        return;
    }
    for (uint w = gid.x; w < work; w += p.ngroups)  // uniform per workgroup
    {
        uint o = w / p.nchunks;
        uint c = w % p.nchunks;
        int base = offset(o, p.ond, p.osz, p.ost);
        uint end = min((c + 1) * p.chunk, p.n_red);
        A acc = identity(), comp = A(0);
        if (p.rnd == 1)
        {
            for (uint i = c * p.chunk + tid.x; i < end; i += WG)
                accumulate(acc, comp, fetch(base + int(i) * p.rst[0], o));
        }
        else
        {
            Walk wk = Walk(c * p.chunk + tid.x, WG, p.rnd, p.rsz, p.rst);
            for (uint i = c * p.chunk + tid.x; i < end; i += WG, wk.next(p.rnd, p.rsz, p.rst))
                accumulate(acc, comp, fetch(base + wk.off, o));
        }
        sdata[tid.x] = acc;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = WG / 2; s > 0; s >>= 1)
        {
            if (tid.x < s)
                sdata[tid.x] = combine(sdata[tid.x], sdata[tid.x + s]);
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid.x == 0)
            put(w, p.nchunks == 1 ? finish(sdata[0]) : sdata[0]);
        GroupMemoryBarrierWithGroupSync();  // sdata is reused by the next work item
    }
}
