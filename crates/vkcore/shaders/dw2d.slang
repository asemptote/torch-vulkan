// axis T: f32=float f16=half bf16=uint16_t
// axis KS: k3s1=int k3s2=int k5s1=int k5s2=int k7s1=int k7s2=int
//
// 2-D depthwise convolution (one input and one output channel per group),
// square K x K kernel, stride S and dilation 1, by tiles in shared memory
// (M235); K = 3, 5 or 7 and S = 1 or 2 are compiled in (axis KS), so that
// the loops over taps unroll and the window, the weights and the sums stay
// in registers:
//
//   y[n, c, oh, ow] = sum_{kh, kw} w[c, kh, kw] x[n, c, oh S - ph + kh, ow S - pw + kw]  (+ bias[c])
//
// A workgroup computes a tile of TB R output rows x TC columns of one plane
// (TB TC <= 64 lanes, the host's choice: TC = min(Wo, 64)): it first loads
// the tile's input, (TB R - 1) S + K rows x (TC - 1) S + K columns, into
// shared memory, row by row with consecutive lanes on consecutive values
// (each value of x read from memory about once per tile, whole cache lines
// at a time; on Intel's GPUs the earlier versions, reading each lane's
// windows from memory, were bounded by the cache's traffic, docs/log/M235).
// Lane (tb, tc) then computes R outputs one above the other, rows
// tb R .. tb R + R - 1 of the tile at column tc, going down its window's
// (R - 1) S + K rows once.
//
// Each output sums its taps exactly as dwconv.slang's MODE 0 does: kh
// outer, kw inner, from zero, taps outside x skipped (an infinite or NaN
// weight does not reach outputs whose window meets it only in the padding,
// as the CPU's), the bias added last; so the results are MODE 0's, bit for
// bit. Fused multiply-adds; float16 and bfloat16 sum in float32 and round
// once (to nearest even).
//
// Grid: (tiles of the plane, c, n), tile x being column tile x % tcols of
// row tile x / tcols.

#include "_half.slang"

struct Params
{
    T* x;          // 0   [N, C, H, W] contiguous
    T* w;          // 8   [C, 1, K, K] contiguous
    T* y;          // 16  [N, C, Ho, Wo] contiguous
    T* bias;       // 24  [C] (USE_BIAS)
    uint C;        // 32
    uint H;        // 36
    uint W;        // 40
    uint Ho;       // 44
    uint Wo;       // 48
    int ph;        // 52  padding before (negative crops)
    int pw;        // 56
    uint tb;       // 60  TB: strips of R rows a tile
    uint tc;       // 64  TC: columns a tile
    uint tcols;    // 68  column tiles a row of tiles: ceil(Wo / TC)
    uint pad0;     // 72
    uint pad1;     // 76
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
static const int R = 4;                  // outputs per lane (a column)
static const int WIN = (R - 1) * S + K;  // window rows per lane

#define WG 64
// Shared values for the tile's input (the host keeps the tile within):
#define TILE 2048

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

groupshared A tile[TILE];

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 lid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint c = gid.y, n = gid.z, l = lid.x;
    uint ty = gid.x / p.tcols, tx = gid.x - ty * p.tcols;  // (uniform)
    int TB = int(p.tb), TC = int(p.tc);
    int oh0 = int(ty) * TB * R, ow0 = int(tx) * TC;
    int ih0 = oh0 * S - p.ph, iw0 = ow0 * S - p.pw;
    int rows = (TB * R - 1) * S + K, cols = (TC - 1) * S + K;
    uint plane = n * p.C + c;
    uint xplane = plane * p.H * p.W;

    // the tile's input, 0 outside x
    for (int tr = 0; tr < rows; tr++)
    {
        int ih = ih0 + tr;
        bool rok = ih >= 0 && ih < int(p.H);
        uint row = xplane + uint(rok ? ih : 0) * p.W;
        for (int cc = int(l); cc < cols; cc += WG)
        {
            int iw = iw0 + cc;
            tile[tr * cols + cc] = rok && iw >= 0 && iw < int(p.W) ? ld(p.x[row + uint(iw)]) : A(0);
        }
    }

    A wk[K * K];
    [ForceUnroll]
    for (int t = 0; t < K * K; t++)
        wk[t] = ld(p.w[c * uint(K * K) + uint(t)]);
    GroupMemoryBarrierWithGroupSync();

    int tb = int(float(l) / float(TC)), tc = int(l) - tb * TC;  // (corrected to the exact quotient)
    if (tc < 0)
    {
        tb--;
        tc += TC;
    }
    else if (tc >= TC)
    {
        tb++;
        tc -= TC;
    }
    if (tb >= TB)
        return;
    int oh = oh0 + tb * R, ow = ow0 + tc;
    if (oh >= int(p.Ho) || ow >= int(p.Wo))
        return;

    A acc[R];
    [ForceUnroll]
    for (int r = 0; r < R; r++)
        acc[r] = A(0);
    int h0 = oh * S - p.ph, w0 = ow * S - p.pw;  // (the window's corner in x)
    int base = tb * R * S * cols + tc * S;       // (and in the tile)
    if (h0 >= 0 && h0 + WIN <= int(p.H) && w0 >= 0 && w0 + K <= int(p.W))
    {
        // (the window all inside x)
        [ForceUnroll]
        for (int t = 0; t < WIN; t++)
        {
            A xr[K];
            [ForceUnroll]
            for (int kw = 0; kw < K; kw++)
                xr[kw] = tile[base + t * cols + kw];
            // window row t is tap row kh = t - r S of output r: going down
            // the rows, each output meets its tap rows in order
            [ForceUnroll]
            for (int r = 0; r < R; r++)
            {
                int kh = t - r * S;
                if (kh >= 0 && kh < K)
                {
                    [ForceUnroll]
                    for (int kw = 0; kw < K; kw++)
                        acc[r] = fma(xr[kw], wk[kh * K + kw], acc[r]);
                }
            }
        }
    }
    else
    {
        bool colok[K];
        [ForceUnroll]
        for (int kw = 0; kw < K; kw++)
            colok[kw] = w0 + kw >= 0 && w0 + kw < int(p.W);
        [ForceUnroll]
        for (int t = 0; t < WIN; t++)
        {
            int ih = h0 + t;
            if (ih < 0 || ih >= int(p.H))
                continue;
            A xr[K];
            [ForceUnroll]
            for (int kw = 0; kw < K; kw++)
                xr[kw] = tile[base + t * cols + kw];
            [ForceUnroll]
            for (int r = 0; r < R; r++)
            {
                int kh = t - r * S;
                if (kh >= 0 && kh < K)
                {
                    [ForceUnroll]
                    for (int kw = 0; kw < K; kw++)
                    {
                        if (colok[kw])
                            acc[r] = fma(xr[kw], wk[kh * K + kw], acc[r]);
                    }
                }
            }
        }
    }
    A b = USE_BIAS != 0 ? ld(p.bias[c]) : A(0);
    [ForceUnroll]
    for (int r = 0; r < R; r++)
    {
        if (oh + r < int(p.Ho))
        {
            A v = acc[r];
            if (USE_BIAS != 0)
                v = v + b;
            p.y[(plane * p.Ho + uint(oh + r)) * p.Wo + uint(ow)] = st(v);
        }
    }
}
