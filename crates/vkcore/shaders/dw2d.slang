// axis T: f32=float f16=half bf16=uint16_t
//
// 2-D depthwise convolution (one input and one output channel per group),
// square K x K kernel (K = 3, 5 or 7), stride S (1 or 2), dilation 1, in
// strips (M235):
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
// Invocation i (a grid-stride loop) takes column i % Wo of row block i /
// Wo (rows R b to R b + R - 1, plane by plane).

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
    uint gstride;  // 68  grid stride
    uint total;    // 72  N C strips Wo
    uint pad_;     // 76
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int USE_BIAS = 0;
[vk::constant_id(1)] const int K = 3;
[vk::constant_id(2)] const int S = 1;
[vk::constant_id(3)] const int R = 4;

#define WG 64
#define KMAX 7
#define RMAX 8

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

void strip(uint i)
{
    uint ow = i % p.Wo, b = i / p.Wo;
    uint plane = b / p.strips;
    uint oh0 = (b - plane * p.strips) * uint(R);
    uint c = plane % p.C;
    const int WIN = (R - 1) * S + K;

    A wk[KMAX * KMAX];
    for (int t = 0; t < K * K; t++)
        wk[t] = ld(p.w[c * uint(K * K) + uint(t)]);

    A acc[RMAX];
    for (int r = 0; r < R; r++)
        acc[r] = A(0);

    int h0 = int(oh0) * S - p.ph, w0 = int(ow) * S - p.pw;
    bool colok[KMAX];
    for (int kw = 0; kw < K; kw++)
        colok[kw] = w0 + kw >= 0 && w0 + kw < int(p.W);
    uint xplane = plane * p.H * p.W;
    // Input row t of the strip's window is tap row kh = t - r S of output
    // r: going down the rows, each output meets its tap rows in order.
    for (int t = 0; t < WIN; t++)
    {
        int ih = h0 + t;
        if (ih < 0 || ih >= int(p.H))
            continue;
        uint row = xplane + uint(ih) * p.W;
        A xr[KMAX];
        for (int kw = 0; kw < K; kw++)
            xr[kw] = colok[kw] ? ld(p.x[row + uint(w0 + kw)]) : A(0);
        for (int r = 0; r < R; r++)
        {
            int kh = t - r * S;
            if (kh < 0 || kh >= K)
                continue;
            for (int kw = 0; kw < K; kw++)
            {
                if (colok[kw])
                    acc[r] = fma(xr[kw], wk[kh * K + kw], acc[r]);
            }
        }
    }
    for (int r = 0; r < R; r++)
    {
        uint oh = oh0 + uint(r);
        if (oh < p.Ho)
        {
            A v = acc[r];
            if (USE_BIAS != 0)
                v = v + ld(p.bias[c]);
            p.y[(plane * p.Ho + oh) * p.Wo + ow] = st(v);
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    for (uint i = id.x; i < p.total; i += p.gstride)
        strip(i);
}
