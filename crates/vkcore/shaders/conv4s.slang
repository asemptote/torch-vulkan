// axis T: f32=float f16=half bf16=uint16_t f16h=half
// axis D: d1=int d2=int d3=int d5=int s2=int
// axis TILE: r8n1=int r4n2=int r8n2=int r4n1=int
// skip: T=f16h TILE=r8n1,r4n1
// skip: T=f32,f16,bf16 TILE=r8n2
// skip: T=f32 TILE=r4n1 D=d1,d2,d3,d5
// skip: D=s2 TILE=r4n2,r8n2
// (the tiles csrc/convolution.cpp's conv4s_tile picks: r4n2 on Mali, else
// r8n2 for float16 arithmetic, r4n1 for 16-bit storage on Intel, r8n1
// otherwise; and for s2, r4n1 grouped, M205)
//
// Direct convolution (stride 1, 1 to 3 spatial dims) for GPUs with 16-lane
// subgroups, on gemm4s.slang's scheme (A shared across a subgroup by
// shuffles), reading the input in place instead of an im2col copy:
//
//   y[n, g Cog + m, o] = sum_{c, t} W[g, m, c, t] x[n, g Cg + c, o + off(t)]
//
// over the zero-padded input x, whose spatial dims are flattened: an output
// position o is a "virtual column" v = (od Hp + oh) Wp + ow of the padded
// grid (Dp x Hp x Wp), and tap t = (kd, kh, kw) reads x at v + kd dd Hp Wp +
// kh dh Wp + kw dw. Columns with ow >= Wo or oh >= Ho (wrapping into the
// next row or plane) are computed and not stored.
//
// The host passes the padded input with Wp (2-D, 3-D) and each channel's
// plane a multiple of 4 values, 16-byte aligned (8 for 16-bit T), with
// slack after the last plane for the columns and taps read past the end;
// the weight as A [G, Cog, Cg KO, KW4]: rows of the KO = KD KH outer taps'
// KW inner taps, zero-padded to KW4 (a multiple of 4).
//
// A subgroup computes R rows x 16 NC 4 columns: lane l the columns
// 4 NC l .. 4 NC l + 4 NC - 1. The inner taps are taken 4 at a time (a
// group): lane i < R loads row i's 4 weights of the group (one 4-value
// piece of A) and the others take them by shuffles; the group's 4 taps read
// the lane's columns at 0, dw, 2 dw and 3 dw, which are 4-value windows of
// the NW 4-value pieces of the input row around them (dw is the variant's
// D, so the windows' shifts are compile-time constants). The next group
// starts dw pieces further on, so the pieces it shares with this one stay in
// registers: for dw = 1, one load of the input and one of A per 4 taps, where
// a product of im2col columns loads 4 of B. Sums are float32 with fused
// multiply-adds, rounded once (to nearest even) with the bias added, as
// gemm4s.slang's.
//
// f16h: float16 arithmetic (torch_vulkan.set_fp16_arithmetic): float16
// storage, products and sums in float16 (packed half2 multiply-adds), so a
// lane holds twice the columns in the same registers and a shuffle carries
// two taps' weights; the bias is added in float32 and the sum rounded once
// more. Sums of many products lose accuracy and overflow past 65504.
//
// s2 (axis D): stride 2 along both dims of a 2-D convolution, dilation 1
// (docs/log/M205). The virtual columns are then the output's, v = oh Wv +
// ow (Wv = wp, Wo rounded up to a multiple of 4), and a lane's 4 columns
// (one row: NC = 1) read the input from row 2 oh, column 2 ow (rows of
// off_h values): 4 columns' taps 0 .. 3 are values 0 .. 9 of 3 pieces, tap
// t of column j value 2 j + t, and the next group of taps starts a piece
// on, as for d1.
//
// Needs exactly 16 lanes per subgroup (vkcore: EXACT_SUBGROUP_KERNELS).

#include "_half.slang"
#include "_slot.slang"

#define WX 16  // lanes: a subgroup
// TILE: rows per subgroup (R) and 4-value column groups per lane (NC)
// (docs/log/M47's sweeps on the Mali-G57: 4 x 2 best there, also for
// float16 arithmetic; 8 x 1 on the HD 530, 8 x 2 for float16 arithmetic;
// 6 x 1, 4 x 1 and 4 subgroups per workgroup were tried; 4 x 1 for float16
// and bfloat16 storage on the HD 530, docs/log/M193: widened per tap, 8 rows
// spilled accumulators in the inner loop there)
#if defined(TILE_r4n2)
#define R 4
#define NC 2
#elif defined(TILE_r8n2)
#define R 8
#define NC 2
#elif defined(TILE_r4n1)
#define R 4
#define NC 1
#else
#define R 8
#define NC 1
#endif
#define WY 2
#if defined(D_d2)
#define DW 2
#elif defined(D_d3)
#define DW 3
#elif defined(D_d5)
#define DW 5
#elif defined(D_s2)
#define DW 1
#define STRIDE2 1
#else
#define DW 1
#endif
#if defined(STRIDE2)
#define NW (2 * NC + 1)  // (4 NC columns' taps 0 .. 3: values 0 .. 8 NC + 1)
#else
#define NW ((3 * DW + 3) / 4 + NC)  // 4-value pieces of the input row a group reads
#endif

struct Params
{
    T* x;            // 0: padded input
    T* w;            // 8: A [G, Cog, Cg KO, KW4]
    T* y;            // 16: output [N, G Cog, O]
    T* bias;         // 24: [G Cog] (USE_BIAS)
    uint cog;        // 32: rows per group
    uint cg;         // 36: channels per group
    uint ko;         // 40: outer taps
    uint kh;         // 44: outer taps along h (ko = kd kh)
    int off_d;       // 48: x offset per kd (dd Hp Wp)
    int off_h;       // 52: x offset per kh (dh Wp)
    uint nv;         // 56: virtual columns
    uint plane;      // 60: padded values per channel
    int x_sn;        // 64: x stride per sample
    int w_sm;        // 68: A's row stride (Cg KO KW4)
    int y_sn;        // 72: y stride per sample
    int y_sc;        // 76: y stride per channel (the output's positions)
    uint wp;         // 80: padded row (Wp; 1-D: nv)
    uint wo;         // 84: output row (Wo; 1-D: nv)
    uint hp;         // 88: padded rows per plane (3-D; else nv)
    uint ho;         // 92: output rows per plane (3-D; else nv)
    uint groups;     // 96
    uint kg;         // 100: groups of 4 inner taps (KW4 / 4)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int USE_BIAS = 0;

#if defined(T_f32)
typedef float4 S4;  // four values as stored
typedef float4 V4;  // and as computed
typedef float V;
V4 ld4(S4* q) { return loadAligned<16>(q); }
#elif defined(T_f16h)
typedef uint2 S4;
typedef half4 V4;
typedef half V;
V4 ld4(S4* q) { return bit_cast<half4>(loadAligned<8>(q)); }
#else
typedef uint2 S4;
typedef float4 V4;
typedef float V;
V4 ld4(S4* q)
{
    uint2 v = loadAligned<8>(q);
#if defined(T_f16)
    return float4(bit_cast<half4>(v));  // (exact)
#else
    return float4(asfloat(v.x << 16), asfloat(v.x & 0xffff0000u), asfloat(v.y << 16), asfloat(v.y & 0xffff0000u));
#endif
}
#endif

float ld(T v)
{
#if defined(T_bf16)
    return asfloat(uint(v) << 16);
#else
    return float(v);
#endif
}

T st(float f)
{
#if defined(T_f16) || defined(T_f16h)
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

// The input's pieces are kept as loaded (W4: 16-bit values for f16 and
// bf16 storage, widened per tap after the window is taken: widening each
// piece once as it was loaded ran 2x slower on the HD 530).
#if defined(T_f16)
typedef half4 W4;
W4 ldw(S4* q) { return bit_cast<half4>(loadAligned<8>(q)); }
V4 widen(W4 v) { return float4(v); }
#elif defined(T_bf16)
typedef vector<uint16_t, 4> W4;
W4 ldw(S4* q)
{
    uint2 v = loadAligned<8>(q);
    return W4(uint16_t(v.x & 0xffffu), uint16_t(v.x >> 16), uint16_t(v.y & 0xffffu), uint16_t(v.y >> 16));
}
V4 widen(W4 v) { return asfloat(uint4(v) << 16); }
#else
typedef V4 W4;
W4 ldw(S4* q) { return ld4(q); }
V4 widen(W4 v) { return v; }
#endif

// Values s .. s + 3 of the 8 in a, b.
W4 window(W4 a, W4 b, int s)
{
    if (s == 0)
        return a;
    if (s == 1)
        return W4(a.y, a.z, a.w, b.x);
    if (s == 2)
        return W4(a.z, a.w, b.x, b.y);
    return W4(a.w, b.x, b.y, b.z);
}

// s2: values t, t + 2, t + 4, t + 6 of the 12 in a, b, c (tap t of 4
// columns at stride 2).
W4 window2(W4 a, W4 b, W4 c, int t)
{
    if (t == 0)
        return W4(a.x, a.z, b.x, b.z);
    if (t == 1)
        return W4(a.y, a.w, b.y, b.w);
    if (t == 2)
        return W4(a.z, b.x, b.z, c.x);
    return W4(a.w, b.y, b.w, c.y);
}

[shader("compute")]
[numthreads(WX, WY, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint lane = WaveGetLaneIndex();
    uint n = gid.z / p.groups, grp = gid.z % p.groups;
    uint g = gid.x * WX + lane;  // this lane's column group (of 4 NC columns)
    uint row0 = gid.y * (WY * R) + tid.y * R;
#if defined(STRIDE2)
    // (this lane's 4 columns: output row oh, columns ow .. ow + 3, from
    // input row 2 oh, column 2 ow)
    uint v0 = g * 4u, oh0 = v0 / p.wp, ow0 = v0 % p.wp;
    S4* x4 = (S4*)p.x + (int(n) * p.x_sn + int(grp * p.cg * p.plane)) / 4 + int(2u * oh0 * uint(p.off_h) + 2u * ow0) / 4;
#else
    S4* x4 = (S4*)p.x + (int(n) * p.x_sn + int(grp * p.cg * p.plane)) / 4 + int(g * NC);
#endif
    // This lane's row of A (lanes past R repeat the rows, unused).
    uint arow = min(row0 + lane % R, p.cog - 1);
    S4* pa = (S4*)p.w + int(grp * p.cog + arow) * (p.w_sm / 4);

    V4 acc[R][NC];
    [ForceUnroll]
    for (int i = 0; i < R; i++)
        [ForceUnroll]
        for (int j = 0; j < NC; j++)
            acc[i][j] = V4(0);

    // (pointers stepped per channel and outer tap: no divisions in the loop)
    uint kd = p.ko / p.kh;
    S4* pab = pa;
    S4* xc = x4;
    for (uint c = 0; c < p.cg; c++)
    {
        S4* xd = xc;
        for (uint od = 0; od < kd; od++)
        {
            S4* xh = xd;
            for (uint oh = 0; oh < p.kh; oh++)
            {
                S4* xb = xh;
                W4 win[NW];
                [ForceUnroll]
                for (int i = 0; i < NW; i++)
                    win[i] = ldw(xb + i);
                for (uint kg = 0; kg < p.kg; kg++)
                {
#if defined(T_f16h)
                    uint2 av = loadAligned<8>(pab + int(kg));  // (4 halves: this group's taps of row lane % R)
#else
                    V4 av = ld4(pab + int(kg));
#endif
                    [ForceUnroll]
                    for (int t = 0; t < 4; t++)
                    {
                        V4 bv[NC];
#if defined(STRIDE2)
                        bv[0] = widen(window2(win[0], win[1], win[2], t));
#else
                        const int e = t * DW, e4 = e >> 2, s = e & 3;
                        [ForceUnroll]
                        for (int j = 0; j < NC; j++)
                            bv[j] = widen(window(win[e4 + j], win[e4 + j + (s == 0 ? 0 : 1)], s));
#endif
                        [ForceUnroll]
                        for (int i = 0; i < R; i++)
                        {
#if defined(T_f16h)
                            uint pair = WaveReadLaneAt(t < 2 ? av.x : av.y, i);
                            half a = bit_cast<half>(uint16_t((t % 2) == 0 ? pair & 0xffffu : pair >> 16));
#else
                            V a = WaveReadLaneAt(av[t], i);
#endif
                            [ForceUnroll]
                            for (int j = 0; j < NC; j++)
                                acc[i][j] += a * bv[j];
                        }
                    }
                    // The next group: DW pieces on; keep the pieces it shares.
                    xb = xb + DW;
                    [ForceUnroll]
                    for (int i = 0; i < NW; i++)
                        win[i] = i + DW < NW ? win[i + DW] : ldw(xb + i);
                }
                pab = pab + int(p.kg);
                xh = xh + p.off_h / 4;
            }
            xd = xd + p.off_d / 4;
        }
        xc = xc + int(p.plane / 4);
    }

    // Store the valid columns: v -> (od, oh, ow), stored at (od Ho + oh) Wo + ow.
    T* yb = p.y + int(n) * p.y_sn + int(grp * p.cog) * p.y_sc;
    [ForceUnroll]
    for (int j = 0; j < NC; j++)
    {
        [ForceUnroll]
        for (int e = 0; e < 4; e++)
        {
            uint v = (g * NC + uint(j)) * 4 + uint(e);
            if (v >= p.nv)
                continue;
            uint ow = v % p.wp, q = v / p.wp;
            uint oh = q % p.hp, od = q / p.hp;
            if (ow >= p.wo || oh >= p.ho)
                continue;
            uint idx = (od * p.ho + oh) * p.wo + ow;
            [ForceUnroll]
            for (int i = 0; i < R; i++)
            {
                uint m = row0 + uint(i);
                if (m < p.cog)
                {
                    float val = float(acc[i][j][e]);
                    if (USE_BIAS != 0)
                        val += ld(p.bias[grp * p.cog + m]);
                    yb[int(m) * p.y_sc + int(idx)] = st(val);
                }
            }
        }
    }
}
