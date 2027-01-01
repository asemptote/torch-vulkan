// axis T: f32=float f16=half bf16=uint16_t
// axis KK: k3=int k5=int k7=int
//
// The input's gradient of a 2-D depthwise convolution at stride 2 (one
// input and one output channel per group, square K x K kernel, dilation 1,
// padding >= 0; M235's dw2d.slang forward), gathered:
//
//   gx[n, c, ih, iw] = sum_{kh, kw: ih + ph - kh = 2 oh, iw + pw - kw = 2 ow} w[c, kh, kw] gy[n, c, oh, ow]
//
// K is compiled in (axis KK), so the loops below unroll. Each lane computes
// a block of 2 R = 8 input rows x 2 columns: rows ih0 .. ih0 + 7 and
// columns iw0, iw0 + 1, with ih0 + ph and iw0 + pw even, so that the
// block's rows alternate between the two row phases and its columns are
// one of each column phase, all compile-time. Its outputs need gy rows
// oh0 - (K - 1) / 2 .. oh0 + R - 1 (oh0 = (ih0 + ph) / 2) and columns
// ow0 - (K - 1) / 2 .. ow0, each loaded once: the lane goes up those rows,
// last to first, and adds each row's products into the elements it
// reaches. Going up the rows is going down the taps kh = (ih + ph) % 2,
// + 2, ... and along a row's columns down from ow0 the taps kw ascend, so
// each element sums its taps in dwconv.slang MODE 4's order (kh outer, kw
// inner, ascending, from zero, taps outside gy skipped; M191), and the
// results are MODE 4's, bit for bit.
//
// Workgroup (x, c, n) takes blocks 64 x .. 64 x + 63 of plane (n, c),
// block i being row block i / bw's column pair i % bw (bw pairs a row),
// the quotient from a float reciprocal corrected to the exact one.

#include "_half.slang"

struct Params
{
    T* gy;         // 0   [N, C, Ho, Wo] contiguous
    T* w;          // 8   [C, 1, K, K] contiguous
    T* gx;         // 16  [N, C, H, W] contiguous
    uint C;        // 24
    uint H;        // 28
    uint W;        // 32
    uint Ho;       // 36
    uint Wo;       // 40
    uint ph;       // 44  padding before (>= 0)
    uint pw;       // 48
    uint bw;       // 52  column pairs a row: ceil((W + pw % 2) / 2)
    uint per;      // 56  blocks a plane: bw ceil((H + ph % 2) / (2 R)) (< 2^22)
    float rbw;     // 60  1 / bw
};

[[vk::push_constant]] ConstantBuffer<Params> p;

#if defined(KK_k3)
static const int K = 3;
#elif defined(KK_k5)
static const int K = 5;
#else
static const int K = 7;
#endif
static const int R = 4;               // row pairs a block
static const int TH = (K + 1) / 2;    // taps along a dim of phase 0 (phase 1: K / 2)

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

void block(uint i, uint c, uint n)
{
    int v = int(float(i) * p.rbw), q = int(i) - v * int(p.bw);
    if (q < 0)
    {
        v--;
        q += int(p.bw);
    }
    else if (q >= int(p.bw))
    {
        v++;
        q -= int(p.bw);
    }
    int ih0 = 2 * R * v - int(p.ph & 1u), iw0 = 2 * q - int(p.pw & 1u);
    int oh0 = R * v + int(p.ph >> 1), ow0 = q + int(p.pw >> 1);
    uint plane = n * p.C + c;

    A wk[K * K];
    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        wk[t] = ld(p.w[c * uint(K * K) + uint(t)]);

    // acc[2 j + e]: row ih0 + j, column iw0 + e
    A acc[4 * R];
    [ForceUnroll]
    for (int t = 0; t < 4 * R; t++)
        acc[t] = A(0);

    bool colok[TH];
    [ForceUnroll]
    for (int m = 0; m < TH; m++)
        colok[m] = ow0 - m >= 0 && ow0 - m < int(p.Wo);
    uint gplane = plane * p.Ho * p.Wo;
    // gy row oh0 + u, u from R - 1 up to -(TH - 1)
    [ForceUnroll]
    for (int u = R - 1; u > -TH; u--)
    {
        int oh = oh0 + u;
        if (oh < 0 || oh >= int(p.Ho))
            continue;
        uint row = gplane + uint(oh) * p.Wo;
        A gr[TH];
        [ForceUnroll]
        for (int m = 0; m < TH; m++)
            gr[m] = colok[m] ? ld(p.gy[row + uint(ow0 - m)]) : A(0);
        [ForceUnroll]
        for (int j = 0; j < 2 * R; j++)
        {
            // element row j: phase j % 2, its taps' rows oh0 + j / 2 down
            int kh = (j & 1) + 2 * ((j >> 1) - u);
            if (kh < 0 || kh >= K)
                continue;
            [ForceUnroll]
            for (int e = 0; e < 2; e++)
            {
                [ForceUnroll]
                for (int m = 0; m < TH; m++)
                {
                    int kw = e + 2 * m;
                    if (kw < K && colok[m])
                        acc[2 * j + e] = fma(gr[m], wk[kh * K + kw], acc[2 * j + e]);
                }
            }
        }
    }
    uint xplane = plane * p.H * p.W;
    [ForceUnroll]
    for (int j = 0; j < 2 * R; j++)
    {
        int ih = ih0 + j;
        if (ih < 0 || ih >= int(p.H))
            continue;
        [ForceUnroll]
        for (int e = 0; e < 2; e++)
        {
            int iw = iw0 + e;
            if (iw >= 0 && iw < int(p.W))
                p.gx[xplane + uint(ih) * p.W + uint(iw)] = st(acc[2 * j + e]);
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 gid: SV_GroupID)
{
    if (id.x < p.per)
        block(id.x, gid.y, gid.z);
}
