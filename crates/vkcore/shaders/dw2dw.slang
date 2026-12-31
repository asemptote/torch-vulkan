// axis T: f32=float f16=half bf16=uint16_t
// axis KS: k3s1=int k3s2=int k5s1=int k5s2=int k7s1=int k7s2=int
//
// The weight's gradient of a 2-D depthwise convolution (dw2d.slang's: one
// input and one output channel per group, square K x K kernel, stride S,
// dilation 1; M235), in pieces:
//
//   part[piece, c, kh, kw] = sum_{(n, oh, ow) in the piece} gy[n, c, oh, ow] x[n, c, oh S - ph + kh, ow S - pw + kw]
//
// over the taps inside x, in float32 (the host sums the pieces and rounds
// once). Workgroup (piece, c) takes strips k0 .. k1 - 1 of channel c's
// N Ho' Wo strips (Ho' = ceil(Ho / R) row blocks a plane), strip j being
// column ow of rows R b .. R b + R - 1 of sample n (j = (n Ho' + b) Wo +
// ow); lane l takes strips k0 + l, k0 + l + 64, ..., stepping (n, b, ow)
// without divisions. For each strip a lane loads its R gradients, then goes
// down the (R - 1) S + K input rows under them once, loading each row's K
// values, and adds each product into its K K sums (every tap's sum in one
// pass over x and gy, where dwconv.slang's MODE 2 passes over them once a
// tap). The workgroup's 64 sums of each tap are then added in lane order.

#include "_half.slang"

struct Params
{
    T* x;          // 0   [N, C, H, W] contiguous
    T* gy;         // 8   [N, C, Ho, Wo] contiguous
    float* part;   // 16  [pieces, C, K, K]
    uint C;        // 24
    uint H;        // 28
    uint W;        // 32
    uint Ho;       // 36
    uint Wo;       // 40
    int ph;        // 44  padding before (negative crops)
    int pw;        // 48
    uint blocks;   // 52  row blocks a plane: ceil(Ho / R)
    uint per;      // 56  strips a plane: blocks Wo
    uint total;    // 60  strips a channel: N per
    uint kc;       // 64  strips a piece
    uint db;       // 68  64 / Wo
    uint dow;      // 72  64 % Wo
    uint pad_;     // 76
};

[[vk::push_constant]] ConstantBuffer<Params> p;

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
static const int R = 4;                  // outputs a strip (a column)
static const int WIN = (R - 1) * S + K;  // input rows a strip

#define WG 64

float ld(T v)
{
#if defined(T_bf16)
    return asfloat(uint(v) << 16);
#else
    return float(v);
#endif
}

groupshared float sums[K * K * WG];

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 lid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint piece = gid.x, c = gid.y, l = lid.x;
    uint k0 = piece * p.kc, k1 = min(p.total, k0 + p.kc);
    float acc[K * K];
    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        acc[t] = 0.0f;

    uint j = k0 + l;
    // (j's sample, row block and column, then stepped by 64 strips)
    uint n = j / p.per, rem = j - n * p.per;
    uint b = rem / p.Wo, ow = rem - b * p.Wo;
    for (; j < k1; j += WG)
    {
        uint plane = n * p.C + c;
        int oh = int(b) * R;
        float gr[R];
        [ForceUnroll]
        for (int r = 0; r < R; r++)
            gr[r] = oh + r < int(p.Ho) ? ld(p.gy[(plane * p.Ho + uint(oh + r)) * p.Wo + ow]) : 0.0f;
        int h0 = oh * S - p.ph, w0 = int(ow) * S - p.pw;
        bool colok[K];
        [ForceUnroll]
        for (int kw = 0; kw < K; kw++)
            colok[kw] = w0 + kw >= 0 && w0 + kw < int(p.W);
        uint xplane = plane * p.H * p.W;
        [ForceUnroll]
        for (int t = 0; t < WIN; t++)
        {
            int ih = h0 + t;
            if (ih < 0 || ih >= int(p.H))
                continue;
            uint row = xplane + uint(ih) * p.W;
            float xr[K];
            [ForceUnroll]
            for (int kw = 0; kw < K; kw++)
                xr[kw] = colok[kw] ? ld(p.x[row + uint(w0 + kw)]) : 0.0f;
            // window row t is tap row kh = t - r S of output r
            [ForceUnroll]
            for (int r = 0; r < R; r++)
            {
                int kh = t - r * S;
                if (kh >= 0 && kh < K && oh + r < int(p.Ho))
                {
                    [ForceUnroll]
                    for (int kw = 0; kw < K; kw++)
                    {
                        if (colok[kw])
                            acc[kh * K + kw] = fma(gr[r], xr[kw], acc[kh * K + kw]);
                    }
                }
            }
        }
        ow += p.dow;
        b += p.db;
        if (ow >= p.Wo)
        {
            ow -= p.Wo;
            b++;
        }
        while (b >= p.blocks)
        {
            b -= p.blocks;
            n++;
        }
    }

    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        sums[t * WG + int(l)] = acc[t];
    GroupMemoryBarrierWithGroupSync();
    if (l < uint(K * K))
    {
        float s = 0.0f;
        for (uint i = 0; i < WG; i++)
            s = s + sums[l * WG + i];
        p.part[(piece * p.C + c) * uint(K * K) + l] = s;
    }
}
