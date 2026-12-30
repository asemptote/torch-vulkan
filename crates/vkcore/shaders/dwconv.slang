// axis T: f32=float f64=double i32=int i64=I64 f16=half bf16=uint16_t
//
// Depthwise convolution (one input channel per group, M output channels per
// group), 1 to 3 spatial dims as D, H, W (size-1 dims for fewer), directly.
//   MODE 0, forward: one invocation per output,
//     y[n, g M + m, od, oh, ow] = sum_{j, t} w[g M + m, j, t] x[n, g CG + j, i(o, t)] (+ bias)
//   for the input channels j of the group (CG of them: 1 for a depthwise
//   convolution; more for a convolution with few output channels, which
//   this takes too, without im2col columns: docs/log/M75),
//   and within each the taps t = (kd, kh, kw) in order, the bias added last.
//   MODE 1, the weight's gradient: one workgroup per (tap, output channel),
//     gw[c M + m, t] = sum_{n, o} gy[n, c M + m, o] x[n, c, i(o, t)],
//   each lane summing its share of the positions (n outer, o inner, 64
//   apart), then a tree over the lanes.
//   MODE 2, the weight's gradient of a 2-D convolution with CG >= 1 input
//   channels per group, in pieces of the batch (see weight_grad_pieces).
//   MODE 3, the input's gradient of a depthwise convolution (CG = 1): one
//   invocation per input element (see input_grad); MODE 4 the same, one
//   invocation per block of stride-many elements (input_grad_block).
// i(o, t) = (od sd - pd + kd dd, oh sh - ph + kh dh, ow sw - pw + kw dw).
// Taps outside x are skipped, as in the CPU's (oneDNN's) depthwise
// convolution: an infinite or NaN weight does not reach the outputs whose
// window meets it only in the padding. Negative padding crops. Sums in T,
// fused multiply-adds for floats; float16 and bfloat16 sum in float32 and
// round once (to nearest even). Integers wrap, as the CPU's.

#include "_half.slang"
#include "_int64.slang"

struct Params
{
    T* x;          // 0   [N, C, Di, Hi, Wi] contiguous
    T* w;          // 8   [C M, KD, KH, KW] contiguous (MODE 1: written)
    T* y;          // 16  [N, C M, Do, Ho, Wo] contiguous (MODE 1: gy, read)
    T* bias;       // 24  [C M] (USE_BIAS)
    uint total;    // 32  outputs (MODE 1: N)
    uint gstride;  // 36  grid stride
    uint cm;       // 40  output channels (C M)
    uint m;        // 44  output channels per input channel
    uint4 osz;     // 48  Do, Ho, Wo, KD
    uint4 isz;     // 64  Di, Hi, Wi, KH
    uint4 st;      // 80  strides (d, h, w), KW
    uint4 dl;      // 96  dilations (d, h, w), CG (input channels per group; MODE 0)
    int4 pd;       // 112 padding before (d, h, w; negative crops), P (MODE 2)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int USE_BIAS = 0;
[vk::constant_id(1)] const int MODE = 0;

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

A mac(A acc, A a, A b)
{
#if defined(T_i32) || defined(T_i64)
    return acc + a * b;
#else
    return fma(a, b, acc);
#endif
}

groupshared A part[WG];

// MODE 2, the weight's gradient of a 2-D grouped or depthwise convolution
// in P (pd.w) pieces of the batch (M92): one workgroup per (tap t (x),
// weight row e = oc CG + j (y), piece (z)),
//   out[(piece C M CG + e) taps + t]
//     = sum_{n in the piece, o} gy[n, oc, o] x[n, (oc / M) CG + j, i(o, t)]
// in A (the host sums the pieces and rounds once), each lane's positions
// 64 apart with (oh, ow) stepped without a division per element.
void weight_grad_pieces(uint lane, uint t, uint e, uint piece)
{
    uint Ho = p.osz.y, Wo = p.osz.z, Hi = p.isz.y, Wi = p.isz.z;
    uint KH = p.isz.w, KW = p.st.w, CG = p.dl.w;
    uint L = Ho * Wo, plane = Hi * Wi, Cx = (p.cm / p.m) * CG, taps = KH * KW;
    uint oc = e / CG, j = e - oc * CG, c = (oc / p.m) * CG + j;
    int kh = int(t / KW), kw = int(t - uint(kh) * KW);
    int eh = kh * int(p.dl.y) - p.pd.y, ew = kw * int(p.dl.z) - p.pd.z;
    uint P = uint(p.pd.w), kc = (p.total + P - 1) / P;
    uint n0 = piece * kc, n1 = min(p.total, n0 + kc);
    uint doh = WG / Wo, dow = WG - doh * Wo;
    uint oh0 = lane / Wo, ow0 = lane - oh0 * Wo;
    A acc = A(0);
    for (uint n = n0; n < n1; n++)
    {
        uint xbase = (n * Cx + c) * plane, gbase = (n * p.cm + oc) * L;
        uint oh = oh0, ow = ow0;
        for (uint o = lane; o < L; o += WG)
        {
            int xh = int(oh * p.st.y) + eh, xw = int(ow * p.st.z) + ew;
            if (xh >= 0 && xh < int(Hi) && xw >= 0 && xw < int(Wi))
                acc = mac(acc, ld(p.y[gbase + o]), ld(p.x[xbase + uint(xh * int(Wi) + xw)]));
            ow += dow;
            oh += doh;
            uint wrap = select(ow >= Wo, 1u, 0u);
            ow -= wrap * Wo;
            oh += wrap;
        }
    }
    part[lane] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint h = WG / 2; h > 0; h /= 2)
    {
        if (lane < h)
            part[lane] = part[lane] + part[lane + h];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
        ((A*)p.w)[(piece * p.cm * CG + e) * taps + t] = part[0];
}

// MODE 3, the input's gradient of a depthwise convolution (CG = 1), p.x
// the output's gradient gy [N, C M, Do, Ho, Wo] and p.y the input's, gx
// [N, C, Di, Hi, Wi], written: one invocation per input element i gathers
// the outputs whose windows reach it,
//   gx[n, c, i] = sum_{m, t: i + pd - t dl = o st} w[c M + m, t] gy[n, c M + m, o],
// in one pass, where the transposed convolution would run a grouped
// convolution over phases and interleave them with a copy (M96).
void input_grad(uint i)
{
    uint Di = p.isz.x, Hi = p.isz.y, Wi = p.isz.z;
    uint r = i;
    int iw = int(r % Wi);
    r /= Wi;
    int ih = int(r % Hi);
    r /= Hi;
    int id = int(r % Di);
    input_grad_at(r / Di, id, ih, iw, i);
}

// MODE 4: MODE 3 for a block of st.x x st.y x st.z input elements a
// invocation (b counts blocks along w, then h, d and (n, c)), one of each
// phase: every lane then runs the same taps, where one element a lane
// alternated between phases with 1 and 2 taps along each dim (M191).
void input_grad_block(uint b)
{
    uint Di = p.isz.x, Hi = p.isz.y, Wi = p.isz.z;
    uint Bw = (Wi + p.st.z - 1u) / p.st.z, Bh = (Hi + p.st.y - 1u) / p.st.y, Bd = (Di + p.st.x - 1u) / p.st.x;
    uint r = b;
    uint bw = r % Bw;
    r /= Bw;
    uint bh = r % Bh;
    r /= Bh;
    uint bd = r % Bd;
    uint nc = r / Bd;
    for (uint dd = 0; dd < p.st.x; dd++)
    {
        uint id = bd * p.st.x + dd;
        if (id >= Di)
            break;
        for (uint hh = 0; hh < p.st.y; hh++)
        {
            uint ih = bh * p.st.y + hh;
            if (ih >= Hi)
                break;
            for (uint ww = 0; ww < p.st.z; ww++)
            {
                uint iw = bw * p.st.z + ww;
                if (iw >= Wi)
                    break;
                input_grad_at(nc, int(id), int(ih), int(iw), ((nc * Di + id) * Hi + ih) * Wi + iw);
            }
        }
    }
}

// gx[i] for input element i = (nc = n C + c, id, ih, iw).
void input_grad_at(uint nc, int id, int ih, int iw, uint i)
{
    uint Do = p.osz.x, Ho = p.osz.y, Wo = p.osz.z;
    uint KD = p.osz.w, KH = p.isz.w, KW = p.st.w;
    uint CG = p.dl.w;
    uint taps = KD * KH * KW, L = Do * Ho * Wo, C = p.cm / p.m * CG;
    uint c = nc % C;
    uint n = nc / C;
    uint g = c / CG, j = c % CG;
    A acc = A(0);
    int ed0 = id + p.pd.x, eh0 = ih + p.pd.y, ew0 = iw + p.pd.z;
    if (p.dl.x == 1u && p.dl.y == 1u && p.dl.z == 1u && ed0 >= 0 && eh0 >= 0 && ew0 >= 0)
    {
        // Without dilation, the taps that reach i along a dim are k = k0,
        // k0 + st, ... with k0 = (i + pd) mod st, from outputs o0, o0 - 1,
        // ...: one division per dim, not per tap.
        uint kd0 = uint(ed0) % p.st.x, kh0 = uint(eh0) % p.st.y, kw0 = uint(ew0) % p.st.z;
        int od0 = int((uint(ed0) - kd0) / p.st.x), oh0 = int((uint(eh0) - kh0) / p.st.y);
        int ow0 = int((uint(ew0) - kw0) / p.st.z);
        for (uint m = 0; m < p.m; m++)
        {
            uint oc = g * p.m + m;
            uint gbase = (n * p.cm + oc) * L, wbase = (oc * CG + j) * taps;
            int od = od0;
            for (uint kd = kd0; kd < KD && od >= 0; kd += p.st.x, od--)
            {
                if (od >= int(Do))
                    continue;
                int oh = oh0;
                for (uint kh = kh0; kh < KH && oh >= 0; kh += p.st.y, oh--)
                {
                    if (oh >= int(Ho))
                        continue;
                    uint grow = gbase + uint(od * int(Ho) + oh) * Wo, wrow = wbase + (kd * KH + kh) * KW;
                    int ow = ow0;
                    for (uint kw = kw0; kw < KW && ow >= 0; kw += p.st.z, ow--)
                    {
                        if (ow < int(Wo))
                            acc = mac(acc, ld(p.x[grow + uint(ow)]), ld(p.w[wrow + kw]));
                    }
                }
            }
        }
        p.y[i] = st(acc);
        return;
    }
    for (uint m = 0; m < p.m; m++)
    {
        uint oc = g * p.m + m;
        uint gbase = (n * p.cm + oc) * L, t = (oc * CG + j) * taps;
        for (uint kd = 0; kd < KD; kd++)
        {
            int ed = id + p.pd.x - int(kd * p.dl.x);
            uint od = uint(ed) / p.st.x;
            bool okd = ed >= 0 && od * p.st.x == uint(ed) && od < Do;
            for (uint kh = 0; kh < KH; kh++)
            {
                int eh = ih + p.pd.y - int(kh * p.dl.y);
                uint oh = uint(eh) / p.st.y;
                bool okh = okd && eh >= 0 && oh * p.st.y == uint(eh) && oh < Ho;
                for (uint kw = 0; kw < KW; kw++, t++)
                {
                    int ew = iw + p.pd.z - int(kw * p.dl.z);
                    uint ow = uint(ew) / p.st.z;
                    if (okh && ew >= 0 && ow * p.st.z == uint(ew) && ow < Wo)
                        acc = mac(acc, ld(p.x[gbase + (od * Ho + oh) * Wo + ow]), ld(p.w[t]));
                }
            }
        }
    }
    p.y[i] = st(acc);
}

// MODE 1: gw[oc, t] for the workgroup's tap t (x) and output channel oc (y).
void weight_grad(uint lane, uint t, uint oc)
{
    uint Do = p.osz.x, Ho = p.osz.y, Wo = p.osz.z;
    uint Di = p.isz.x, Hi = p.isz.y, Wi = p.isz.z;
    uint KH = p.isz.w, KW = p.st.w;
    uint L = Do * Ho * Wo, plane = Di * Hi * Wi, C = p.cm / p.m;
    int kw = int(t % KW), kh = int((t / KW) % KH), kd = int(t / (KW * KH));
    int ed = kd * int(p.dl.x) - p.pd.x, eh = kh * int(p.dl.y) - p.pd.y, ew = kw * int(p.dl.z) - p.pd.z;
    A acc = A(0);
    for (uint n = 0; n < p.total; n++)
    {
        uint xbase = (n * C + oc / p.m) * plane, gbase = (n * p.cm + oc) * L;
        for (uint o = lane; o < L; o += WG)
        {
            uint r = o;
            int xw = int(r % Wo) * int(p.st.z) + ew;
            r /= Wo;
            int xh = int(r % Ho) * int(p.st.y) + eh;
            int xd = int(r / Ho) * int(p.st.x) + ed;
            if (xd >= 0 && xd < int(Di) && xh >= 0 && xh < int(Hi) && xw >= 0 && xw < int(Wi))
                acc = mac(acc, ld(p.y[gbase + o]), ld(p.x[xbase + uint((xd * int(Hi) + xh) * int(Wi) + xw)]));
        }
    }
    part[lane] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint h = WG / 2; h > 0; h /= 2)
    {
        if (lane < h)
            part[lane] = part[lane] + part[lane + h];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
        p.w[oc * (p.osz.w * KH * KW) + t] = st(part[0]);
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 gid: SV_GroupID, uint3 lid: SV_GroupThreadID)
{
    if (MODE == 1)
    {
        weight_grad(lid.x, gid.x, gid.y);
        return;
    }
    if (MODE == 2)
    {
        weight_grad_pieces(lid.x, gid.x, gid.y, gid.z);
        return;
    }
    if (MODE == 3)
    {
        for (uint i = id.x; i < p.total; i += p.gstride)
            input_grad(i);
        return;
    }
    if (MODE == 4)
    {
        for (uint b = id.x; b < p.total; b += p.gstride)
            input_grad_block(b);
        return;
    }
    uint Do = p.osz.x, Ho = p.osz.y, Wo = p.osz.z;
    uint Di = p.isz.x, Hi = p.isz.y, Wi = p.isz.z;
    uint KD = p.osz.w, KH = p.isz.w, KW = p.st.w;
    uint plane = Di * Hi * Wi, taps = KD * KH * KW;
    for (uint i = id.x; i < p.total; i += p.gstride)
    {
        uint r = i;
        int ow = int(r % Wo);
        r /= Wo;
        int oh = int(r % Ho);
        r /= Ho;
        int od = int(r % Do);
        r /= Do;
        uint oc = r % p.cm;
        uint n = r / p.cm;
        uint CG = p.dl.w;
        uint xbase = (n * (p.cm / p.m) + oc / p.m) * CG * plane;
        uint t = oc * CG * taps;
        int d0 = od * int(p.st.x) - p.pd.x, h0 = oh * int(p.st.y) - p.pd.y, w0 = ow * int(p.st.z) - p.pd.z;
        A acc = A(0);
        for (uint j = 0; j < CG; j++, xbase += plane)
        {
            for (uint kd = 0; kd < KD; kd++)
            {
                int xd = d0 + int(kd * p.dl.x);
                bool okd = xd >= 0 && xd < int(Di);
                for (uint kh = 0; kh < KH; kh++)
                {
                    int xh = h0 + int(kh * p.dl.y);
                    bool okh = okd && xh >= 0 && xh < int(Hi);
                    uint row = xbase + uint((xd * int(Hi) + xh) * int(Wi));
                    for (uint kw = 0; kw < KW; kw++)
                    {
                        int xw = w0 + int(kw * p.dl.z);
                        if (okh && xw >= 0 && xw < int(Wi))
                            acc = mac(acc, ld(p.x[row + uint(xw)]), ld(p.w[t]));
                        t++;
                    }
                }
            }
        }
        if (USE_BIAS != 0)
            acc = acc + ld(p.bias[oc]);
        p.y[i] = st(acc);
    }
}
