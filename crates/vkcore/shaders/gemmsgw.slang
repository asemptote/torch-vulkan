// axis T: f32=float
//
// PROTOTYPE (M247): a 2-D convolution's weight gradient as gemmsg.slang's
// product, without im2col rows or a copy of g, in the orientation of the
// rows route it replaces (csrc/convolution.cpp's conv_weight_grad):
//   gw^T [C K, Co] = rows [C K, N L] @ g^T [N L, Co]
// A (m = C K rows, k = N L) is gathered as each lane loads it: row
// (c, kh, kw) and k = (n, oh, ow) give x[n, c, oh sh - ph + kh dh,
// ow sw - pw + kw dw], zero outside x; consecutive lanes take consecutive
// k, so at stride 1 consecutive ow along a row of x. B (n = Co columns) is
// g read where it lies, B[k, co] = g[n, co, l], staged k-first as gemmsg's
// KM. Otherwise gemmsg's loop: the same tile, broadcasts and order of
// multiply-adds; split k as gemmsg's SPLIT, added up by splitk.slang. The
// result is stored transposed, as gw [Co, C K].

struct Params
{
    float* g;
    float* x;
    float* c;
    uint m;   // C K
    uint n;   // Co
    uint k;   // N L
    uint kc;  // k per split (SPLIT)
    uint L, OW, C, H, W;
    int sh, sw, ph, pw, dh, dw;
    int c_sm, c_sn, c_sb;
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int KW = 3;
[vk::constant_id(1)] const int SPLIT = 0;
[vk::constant_id(2)] const int KK = 9;  // KH KW
[vk::constant_id(3)] const int PREFETCH = 0;

#define WG 128
#define BS_MAX 4096
groupshared float Bs[BS_MAX];
#define PS 32

// Thread t's values of B's block at k0 (zeros past k and n) into pre:
// row k0 + r, columns c, c + WG / S, ...
// (bn, bl): row k0 + r's sample and position, advanced by the caller.
void stage_load<let S : int, let NR : int>(uint r, uint c, uint k0, uint col0, uint bn, uint bl, inout float pre[PS])
{
    const uint CN = S * NR, E = S * CN / WG;
    uint k = k0 + r;
    bool kin = k < p.k;
    uint base = bn * p.n * p.L + bl;
    [ForceUnroll]
    for (uint i = 0; i < E; i++)
    {
        uint col = col0 + c + i * (WG / S);
        float v = 0;
        if (kin && col < p.n)
            v = p.g[base + col * p.L];
        pre[i] = v;
    }
}

void stage_store<let S : int, let NR : int>(uint r, uint c, float pre[PS])
{
    const uint CN = S * NR, E = S * CN / WG;
    [ForceUnroll]
    for (uint i = 0; i < E; i++)
    {
        uint cc = c + i * (WG / S);
        Bs[r * CN + (cc ^ r)] = pre[i];
    }
}

void run<let S : int, let NR : int, let MR : int>(uint t, uint lane, uint2 grp, uint z)
{
    uint klo = SPLIT != 0 ? z * p.kc : 0u;
    uint khi = SPLIT != 0 ? min(klo + p.kc, p.k) : p.k;
    const uint CN = S * NR;
    uint row0 = (grp.y * (WG / S) + t / S) * MR, col0 = grp.x * CN;
    float acc[MR][NR];
    [ForceUnroll]
    for (int i = 0; i < MR; i++)
        [ForceUnroll]
        for (int j = 0; j < NR; j++)
            acc[i][j] = 0;
    uint sr = t % uint(S), sc = t / uint(S);
    float pre[PS];
    // k's sample and position for B's row (bn, bl) and this lane's A (na,
    // oh, ow): divided once here, then advanced by S per block (no
    // divisions in the loop)
    uint kb = klo + sr, bn = kb / p.L, bl = kb - bn * p.L;
    uint ka0 = klo + lane, na = ka0 / p.L, la = ka0 - na * p.L;
    uint oh = la / p.OW, ow = la - oh * p.OW;
    if (PREFETCH != 0 && klo < khi)
        stage_load<S, NR>(sr, sc, klo, col0, bn, bl, pre);
    uint HW = p.H * p.W, OH = p.L / p.OW;
    for (uint k0 = klo; k0 < khi; k0 += S)
    {
        if (PREFETCH == 0)
        {
            stage_load<S, NR>(sr, sc, k0, col0, bn, bl, pre);
            bl += S;
            while (bl >= p.L)
            {
                bl -= p.L;
                bn++;
            }
        }
        stage_store<S, NR>(sr, sc, pre);
        // A: this lane's k = (n, oh, ow), then its MR rows (c, kh, kw)
        uint ka = k0 + lane;
        bool kin = ka < khi;
        int ih0 = int(oh) * p.sh - p.ph, iw0 = int(ow) * p.sw - p.pw;
        uint xbase = na * p.C * HW;
        float av[MR];
        [ForceUnroll]
        for (int i = 0; i < MR; i++)
        {
            av[i] = 0;
            uint row = row0 + i;
            uint ci = row / uint(KK), rr = row - ci * uint(KK);
            uint kh = rr / uint(KW), kw = rr - kh * uint(KW);
            int ih = ih0 + int(kh) * p.dh, iw = iw0 + int(kw) * p.dw;
            if (kin && row < p.m && ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W))
                av[i] = p.x[xbase + ci * HW + uint(ih) * p.W + uint(iw)];
        }
        ow += S;
        while (ow >= p.OW)
        {
            ow -= p.OW;
            oh++;
            if (oh == OH)
            {
                oh = 0;
                na++;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (PREFETCH != 0 && k0 + S < khi)
        {
            bl += S;
            while (bl >= p.L)
            {
                bl -= p.L;
                bn++;
            }
            stage_load<S, NR>(sr, sc, k0 + S, col0, bn, bl, pre);
        }
        [ForceUnroll]
        for (int kk = 0; kk < S; kk++)
        {
            float bv[NR];
            [ForceUnroll]
            for (int j = 0; j < NR; j++)
                bv[j] = Bs[kk * CN + ((lane + j * S) ^ kk)];
            [ForceUnroll]
            for (int i = 0; i < MR; i++)
            {
                float ai = WaveReadLaneAt(av[i], kk);
                [ForceUnroll]
                for (int j = 0; j < NR; j++)
                    acc[i][j] += ai * bv[j];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [ForceUnroll]
    for (int i = 0; i < MR; i++)
    {
        uint row = row0 + i;
        if (row >= p.m)
            continue;
        [ForceUnroll]
        for (int j = 0; j < NR; j++)
        {
            uint col = col0 + lane + uint(j * S);
            if (col >= p.n)
                continue;
            p.c[int(z) * p.c_sb + int(row) * p.c_sm + int(col) * p.c_sn] = acc[i][j];
        }
    }
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint S = WaveGetLaneCount(), lane = WaveGetLaneIndex();
    if (S == 8)
        run<8, 4, 8>(tid.x, lane, gid.xy, gid.z);
    else if (S == 16)
        run<16, 4, 4>(tid.x, lane, gid.xy, gid.z);
    else
        run<32, 4, 8>(tid.x, lane, gid.xy, gid.z);
}
