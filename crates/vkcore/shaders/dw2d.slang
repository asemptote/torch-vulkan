// axis T: f32=float f16=half bf16=uint16_t
//
// 2-D depthwise convolution (one input and one output channel per group),
// square K x K kernel (K = 3, 5 or 7), stride S (1 or 2), dilation 1, in
// strips (M235):
//
//   y[n, c, oh, ow] = sum_{kh, kw} w[c, kh, kw] x[n, c, oh S - ph + kh, ow S - pw + kw]  (+ bias[c])
//
// Each lane computes R consecutive outputs of one row (a strip): it loads
// the strip's window of each of the K input rows once ((R - 1) S + K
// values) and the channel's K K weights once, so that an input element is
// read about K / R times rather than K K times, with one division per strip
// to find its row (dwconv.slang's MODE 0 spent eight per output and read
// every tap from memory). Each output sums its taps exactly as MODE 0 does:
// kh outer, kw inner, from zero, taps outside x skipped (an infinite or NaN
// weight does not reach outputs whose window meets it only in the padding,
// as the CPU's), the bias added last; so the results are MODE 0's, bit for
// bit. Fused multiply-adds; float16 and bfloat16 sum in float32 and round
// once (to nearest even).
//
// Invocation i (a grid-stride loop) takes strip i of the N C planes' Ho
// strips-per-row strips, plane by plane.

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
    uint strips;   // 64  strips per row: ceil(Wo / R)
    uint gstride;  // 68  grid stride
    uint total;    // 72  N C Ho strips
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
#define WINMAX ((RMAX - 1) * 2 + KMAX)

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
    uint per = p.Ho * p.strips;
    uint plane = i / per, item = i - plane * per;
    uint oh = item / p.strips;
    uint ow0 = (item - oh * p.strips) * uint(R);
    uint c = plane % p.C;
    const int WIN = (R - 1) * S + K;

    A wk[KMAX * KMAX];
    for (int t = 0; t < K * K; t++)
        wk[t] = ld(p.w[c * uint(K * K) + uint(t)]);

    A acc[RMAX];
    for (int r = 0; r < R; r++)
        acc[r] = A(0);

    int h0 = int(oh) * S - p.ph, w0 = int(ow0) * S - p.pw;
    uint xplane = plane * p.H * p.W;
    if (w0 >= 0 && w0 + WIN <= int(p.W))
    {
        // (the window's columns all inside x: no tests per tap)
        for (int kh = 0; kh < K; kh++)
        {
            int ih = h0 + kh;
            if (ih < 0 || ih >= int(p.H))
                continue;
            uint row = xplane + uint(ih) * p.W + uint(w0);
            A xr[WINMAX];
            for (int j = 0; j < WIN; j++)
                xr[j] = ld(p.x[row + uint(j)]);
            for (int r = 0; r < R; r++)
            {
                for (int kw = 0; kw < K; kw++)
                    acc[r] = fma(xr[r * S + kw], wk[kh * K + kw], acc[r]);
            }
        }
    }
    else
    {
        // (window columns inside x: the same for every row)
        bool colok[WINMAX];
        for (int j = 0; j < WIN; j++)
            colok[j] = w0 + j >= 0 && w0 + j < int(p.W);
        for (int kh = 0; kh < K; kh++)
        {
            int ih = h0 + kh;
            if (ih < 0 || ih >= int(p.H))
                continue;
            uint row = xplane + uint(ih) * p.W;
            A xr[WINMAX];
            for (int j = 0; j < WIN; j++)
                xr[j] = colok[j] ? ld(p.x[row + uint(w0 + j)]) : A(0);
            for (int r = 0; r < R; r++)
            {
                for (int kw = 0; kw < K; kw++)
                {
                    if (colok[r * S + kw])
                        acc[r] = fma(xr[r * S + kw], wk[kh * K + kw], acc[r]);
                }
            }
        }
    }
    uint obase = (plane * p.Ho + oh) * p.Wo + ow0;
    for (int r = 0; r < R; r++)
    {
        if (ow0 + uint(r) < p.Wo)
        {
            A v = acc[r];
            if (USE_BIAS != 0)
                v = v + ld(p.bias[c]);
            p.y[obase + uint(r)] = st(v);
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
