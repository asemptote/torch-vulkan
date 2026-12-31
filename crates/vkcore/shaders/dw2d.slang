// axis T: f32=float f16=half bf16=uint16_t
// axis KS: k3s1=int k3s2=int k5s1=int k5s2=int k7s1=int k7s2=int
//
// 2-D depthwise convolution (one input and one output channel per group),
// square K x K kernel, stride S and dilation 1, in strips (M235); K = 3, 5
// or 7 and S = 1 or 2 are compiled in (axis KS), so that every loop below
// unrolls and the window, the weights and the sums stay in registers:
//
//   y[n, c, oh, ow] = sum_{kh, kw} w[c, kh, kw] x[n, c, oh S - ph + kh, ow S - pw + kw]  (+ bias[c])
//
// Each lane computes R = 4 consecutive outputs of one row (a strip): it
// loads the strip's window of each of its K input rows ((R - 1) S + K
// values) once, and the channel's K K weights once. On Intel's GPUs the
// cost is the number of memory messages, not the bytes (docs/log/M235): so
// the windows, the weights and the outputs move as vectors of up to 4
// values (one message each) wherever the strip's window lies inside x and
// its outputs inside y, and value by value, with the tests, only at the
// planes' edges.
//
// Each output sums its taps exactly as dwconv.slang's MODE 0 does: kh
// outer, kw inner, from zero, taps outside x skipped (an infinite or NaN
// weight does not reach outputs whose window meets it only in the padding,
// as the CPU's), the bias added last; so the results are MODE 0's, bit for
// bit. Fused multiply-adds; float16 and bfloat16 sum in float32 and round
// once (to nearest even).
//
// Workgroup (x, c, n) takes strips 64 x to 64 x + 63 of plane (n, c), strip
// i being row i / spr's strip i % spr (spr strips per row); with i < 2^22
// (the host's limit) the quotient comes from a float reciprocal, corrected
// to the exact one (no integer divisions: on Intel GPUs these are sequences
// of dozens of instructions).
//
// 16-bit types: the host passes x and y 4-byte aligned; windows are read as
// the 32-bit words that hold them (up to one value past the window, inside
// x: p.xn).

#include "_half.slang"

struct Params
{
    T* x;          // 0   [N, C, H, W] contiguous
    T* w;          // 8   [C, 1, K, K] contiguous
    T* y;          // 16  [N, C, Ho, Wo] contiguous
    T* bias;       // 24  [C] (USE_BIAS)
    uint xn;       // 32  N C H W
    uint C;        // 36
    uint H;        // 40
    uint W;        // 44
    uint Ho;       // 48
    uint Wo;       // 52
    int ph;        // 56  padding before (negative crops)
    int pw;        // 60
    uint spr;      // 64  strips per row: ceil(Wo / R)
    uint per;      // 68  strips per plane: Ho spr (< 2^22)
    float rspr;    // 72  1 / spr
    uint pad_;     // 76
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int USE_BIAS = 0;

#if defined(KS_k3s1) || defined(KS_k3s2)
static const int K = 3;
#elif defined(KS_k5s1) || defined(KS_k5s2)
static const int K = 5;
#else
static const int K = 7;
#endif
#if defined(KS_k3s1) || defined(KS_k5s1) || defined(KS_k7s1)
static const int S = 1;
#else
static const int S = 2;
#endif
static const int R = 4;                  // outputs per strip
static const int WIN = (R - 1) * S + K;  // window values per row

#define WG 64

#if defined(T_f16) || defined(T_bf16)
typedef float A;
#else
typedef T A;
#endif

A ld(T v)
{
#if defined(T_bf16)
    return asfloat(uint(v) << 16);
#elif defined(T_f16)
    return float(v);
#else
    return v;
#endif
}

T st(A f)
{
#if defined(T_f16)
    return to_half(f);
#elif defined(T_bf16)
    if (isnan(f))
        return uint16_t(0x7fc0);
    uint u = asuint(f);
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return uint16_t(u >> 16);
#else
    return f;
#endif
}

#if !defined(T_f32)
// The value in half h (0 low, 1 high) of word d, widened as ld does.
A ld16(uint d, int h)
{
    uint u = h == 0 ? (d & 0xffffu) : (d >> 16);
    return ld(bit_cast<T>(uint16_t(u)));
}

// st(f)'s 16 bits.
uint st16(A f)
{
    return uint(bit_cast<uint16_t>(st(f)));
}
#endif

// xr[j] = q[j], j < N (N compile-time; q 4-byte aligned).
void load_run32<let N : int>(uint* q, out uint xr[N])
{
    [ForceUnroll]
    for (int j = 0; j + 4 <= N; j += 4)
    {
        uint4 v = loadAligned<4>((uint4*)(q + j));
        xr[j] = v.x;
        xr[j + 1] = v.y;
        xr[j + 2] = v.z;
        xr[j + 3] = v.w;
    }
    static const int J = N - N % 4;
    if (N % 4 == 3)
    {
        uint3 v = loadAligned<4>((uint3*)(q + J));
        xr[J] = v.x;
        xr[J + 1] = v.y;
        xr[J + 2] = v.z;
    }
    else if (N % 4 == 2)
    {
        uint2 v = loadAligned<4>((uint2*)(q + J));
        xr[J] = v.x;
        xr[J + 1] = v.y;
    }
    else if (N % 4 == 1)
        xr[J] = q[J];
}

// Values loaded for a run of N from element e on: N for float32; for
// 16-bit types the words holding them, N / 2 + 1 words.
#if defined(T_f32)
static const int REACH = WIN;
#else
static const int REACH = 2 * (WIN / 2 + 1);
#endif

// xr[j] = x[e + j], j < WIN, from the words or values from e on (REACH
// values, inside x).
void load_window(uint e, out A xr[WIN])
{
#if defined(T_f32)
    uint d[WIN];
    load_run32<WIN>((uint*)p.x + e, d);
    [ForceUnroll]
    for (int j = 0; j < WIN; j++)
        xr[j] = asfloat(d[j]);
#else
    static const int ND = WIN / 2 + 1;
    uint d[ND];
    load_run32<ND>((uint*)p.x + (e >> 1), d);
    bool odd = (e & 1u) != 0;
    [ForceUnroll]
    for (int j = 0; j < WIN; j++)
        xr[j] = odd ? ld16(d[(j + 1) >> 1], (j + 1) & 1) : ld16(d[j >> 1], j & 1);
#endif
}

void strip(uint i, uint c, uint n)
{
    int oh = int(float(i) * p.rspr), s = int(i) - oh * int(p.spr);
    if (s < 0)
    {
        oh--;
        s += int(p.spr);
    }
    else if (s >= int(p.spr))
    {
        oh++;
        s -= int(p.spr);
    }
    int ow0 = s * R;
    uint plane = n * p.C + c;

    A wk[K * K];
#if defined(T_f32)
    uint wd[K * K];
    load_run32<K * K>((uint*)p.w + c * uint(K * K), wd);
    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        wk[t] = asfloat(wd[t]);
#else
    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        wk[t] = ld(p.w[c * uint(K * K) + uint(t)]);
#endif

    A acc[R];
    [ForceUnroll]
    for (int r = 0; r < R; r++)
        acc[r] = A(0);

    int h0 = oh * S - p.ph, w0 = ow0 * S - p.pw;
    uint xplane = plane * p.H * p.W;
    if (w0 >= 0 && w0 + WIN <= int(p.W))
    {
        // (the window's columns all inside x)
        [ForceUnroll]
        for (int kh = 0; kh < K; kh++)
        {
            int ih = h0 + kh;
            if (ih < 0 || ih >= int(p.H))
                continue;
            uint e = xplane + uint(ih) * p.W + uint(w0);
            A xr[WIN];
            if (e + uint(REACH) <= p.xn)
                load_window(e, xr);
            else
            {
                [ForceUnroll]
                for (int j = 0; j < WIN; j++)
                    xr[j] = ld(p.x[e + uint(j)]);
            }
            [ForceUnroll]
            for (int r = 0; r < R; r++)
            {
                [ForceUnroll]
                for (int kw = 0; kw < K; kw++)
                    acc[r] = fma(xr[r * S + kw], wk[kh * K + kw], acc[r]);
            }
        }
    }
    else
    {
        bool colok[WIN];
        [ForceUnroll]
        for (int j = 0; j < WIN; j++)
            colok[j] = w0 + j >= 0 && w0 + j < int(p.W);
        [ForceUnroll]
        for (int kh = 0; kh < K; kh++)
        {
            int ih = h0 + kh;
            if (ih < 0 || ih >= int(p.H))
                continue;
            uint row = xplane + uint(ih) * p.W;
            A xr[WIN];
            [ForceUnroll]
            for (int j = 0; j < WIN; j++)
                xr[j] = colok[j] ? ld(p.x[row + uint(w0 + j)]) : A(0);
            [ForceUnroll]
            for (int r = 0; r < R; r++)
            {
                [ForceUnroll]
                for (int kw = 0; kw < K; kw++)
                {
                    if (colok[r * S + kw])
                        acc[r] = fma(xr[r * S + kw], wk[kh * K + kw], acc[r]);
                }
            }
        }
    }

    if (USE_BIAS != 0)
    {
        A b = ld(p.bias[c]);
        [ForceUnroll]
        for (int r = 0; r < R; r++)
            acc[r] = acc[r] + b;
    }
    uint o = (plane * p.Ho + uint(oh)) * p.Wo + uint(ow0);
#if defined(T_f32)
    if (ow0 + R <= int(p.Wo))
    {
        storeAligned<4>((float4*)(p.y + o), float4(acc[0], acc[1], acc[2], acc[3]));
        return;
    }
#else
    if (ow0 + R <= int(p.Wo) && (o & 1u) == 0)
    {
        uint2 v = uint2(st16(acc[0]) | (st16(acc[1]) << 16), st16(acc[2]) | (st16(acc[3]) << 16));
        storeAligned<4>((uint2*)((uint*)p.y + (o >> 1)), v);
        return;
    }
#endif
    [ForceUnroll]
    for (int r = 0; r < R; r++)
    {
        if (ow0 + r < int(p.Wo))
            p.y[o + uint(r)] = st(acc[r]);
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 gid: SV_GroupID)
{
    if (id.x < p.per)
        strip(id.x, gid.y, gid.z);
}
