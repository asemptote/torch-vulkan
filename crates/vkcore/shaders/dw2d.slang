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
// Each lane computes R outputs one above the other in a column (a strip):
// it loads the (R - 1) S + K input rows' K values under the strip once
// each, in order, and the channel's K K weights once. Neighbouring lanes
// take neighbouring columns, so that each load of a subgroup reads
// consecutive addresses (a stride of S), and an input element is read
// about K / S times in all (by neighbouring lanes in the same loads)
// rather than K K times; two divisions per strip find its place (dwconv.slang's MODE 0 spent eight per output and read every tap
// from memory). Each output sums its taps exactly as MODE 0 does:
// kh outer, kw inner, from zero, taps outside x skipped (an infinite or NaN
// weight does not reach outputs whose window meets it only in the padding,
// as the CPU's), the bias added last; so the results are MODE 0's, bit for
// bit. Fused multiply-adds; float16 and bfloat16 sum in float32 and round
// once (to nearest even).
//
// Workgroup (x, c, n) takes strips 64 x to 64 x + 63 of plane (n, c), strip
// i being column i % Wo of rows R (i / Wo) to R (i / Wo) + R - 1; with
// i < 2^22 (the host's limit) the quotient comes from a float reciprocal,
// corrected to the exact one (no integer division: on Intel GPUs these are
// sequences of dozens of instructions, which bounded MODE 0 and this
// kernel's first version, docs/log/M235).

#include "_half.slang"

struct Params
{
    T* x;          // 0   [N, C, H, W] contiguous
    T* w;          // 8   [C, 1, K, K] contiguous
    T* y;          // 16  [N, C, Ho, Wo] contiguous
    T* bias;       // 24  [C] (USE_BIAS)
    uint planes;   // 32  N C
    uint C;        // 36
    uint H;        // 40
    uint W;        // 44
    uint Ho;       // 48
    uint Wo;       // 52
    int ph;        // 56  padding before (negative crops)
    int pw;        // 60
    uint strips;   // 64  row blocks per plane: ceil(Ho / R)
    uint per;      // 68  strips per plane: strips Wo (< 2^22)
    float rwo;     // 72  1 / Wo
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
static const int R = 4;  // outputs per strip (docs/log/M235)
static const int WIN = (R - 1) * S + K;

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

void strip(uint i, uint c, uint n)
{
    int b = int(float(i) * p.rwo), ow = int(i) - b * int(p.Wo);
    if (ow < 0)
    {
        b--;
        ow += int(p.Wo);
    }
    else if (ow >= int(p.Wo))
    {
        b++;
        ow -= int(p.Wo);
    }
    uint plane = n * p.C + c;
    uint oh0 = uint(b) * uint(R);

    A wk[K * K];
    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        wk[t] = ld(p.w[c * uint(K * K) + uint(t)]);

    A acc[R];
    [ForceUnroll]
    for (int r = 0; r < R; r++)
        acc[r] = A(0);

    int h0 = int(oh0) * S - p.ph, w0 = ow * S - p.pw;
    bool colok[K];
    [ForceUnroll]
    for (int kw = 0; kw < K; kw++)
        colok[kw] = w0 + kw >= 0 && w0 + kw < int(p.W);
    uint xplane = plane * p.H * p.W;
    // Input row t of the strip's window is tap row kh = t - r S of output
    // r: going down the rows, each output meets its tap rows in order.
    [ForceUnroll]
    for (int t = 0; t < WIN; t++)
    {
        int ih = h0 + t;
        if (ih < 0 || ih >= int(p.H))
            continue;
        uint row = xplane + uint(ih) * p.W;
        A xr[K];
        [ForceUnroll]
        for (int kw = 0; kw < K; kw++)
            xr[kw] = colok[kw] ? ld(p.x[row + uint(w0 + kw)]) : A(0);
        [ForceUnroll]
        for (int r = 0; r < R; r++)
        {
            int kh = t - r * S;
            if (kh < 0 || kh >= K)
                continue;
            [ForceUnroll]
            for (int kw = 0; kw < K; kw++)
            {
                if (colok[kw])
                    acc[r] = fma(xr[kw], wk[kh * K + kw], acc[r]);
            }
        }
    }
    [ForceUnroll]
    for (int r = 0; r < R; r++)
    {
        uint oh = oh0 + uint(r);
        if (oh < p.Ho)
        {
            A v = acc[r];
            if (USE_BIAS != 0)
                v = v + ld(p.bias[c]);
            p.y[(plane * p.Ho + oh) * p.Wo + uint(ow)] = st(v);
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 gid: SV_GroupID)
{
    if (id.x < p.per)
        strip(id.x, gid.y, gid.z);
}
