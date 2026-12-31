// axis T: f32=float
//
// PROTOTYPE (M247): a 2-D convolution's weight gradient as gemmsg.slang's
// product, without im2col rows or a copy of g:
//   gw [Co, C K] = sum over k = (n, oh, ow) of g[n, co, oh, ow] x~[k, (c, kh, kw)]
// A (m = Co rows, k = N L) is g read where it lies: k's sample n and
// position l at n Co L + co L + l. B (k x n = C K columns) is x gathered
// while staging: row k's (n, oh, ow) and column (c, kh, kw) give
// x[n, c, oh sh - ph + kh dh, ow sw - pw + kw dw], zero outside x. B is
// staged k-first (gemmsg's KM): consecutive threads take consecutive k of
// one column, so at stride 1 consecutive ow, and their loads are contiguous
// along a row of x. Otherwise gemmsg's loop: the same tile, broadcasts and
// order of multiply-adds; split k as gemmsg's SPLIT, added up by
// splitk.slang.

struct Params
{
    float* g;
    float* x;
    float* c;
    uint m;   // Co
    uint n;   // C K
    uint k;   // N L
    uint kc;  // k per split (SPLIT)
    uint L, OW, C, H, W;
    int sh, sw, ph, pw, dh, dw;
    int c_sm, c_sb;
    uint pad_;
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

// Thread t's place in B's block: row (k) r, first column c.
struct Stage
{
    uint r, c;
};

// Thread t's values of B's block at k0 (zeros past k and n) into pre.
void stage_load<let S : int, let NR : int>(Stage s, uint k0, uint col0, inout float pre[PS])
{
    const uint CN = S * NR, E = S * CN / WG;
    uint k = k0 + s.r;
    bool kin = k < p.k;
    // (n, oh, ow) of row k: once per block
    uint n = kin ? k / p.L : 0u;
    uint l = k - n * p.L;
    uint oh = l / p.OW, ow = l - oh * p.OW;
    int ih0 = int(oh) * p.sh - p.ph, iw0 = int(ow) * p.sw - p.pw;
    uint xbase = n * p.C * p.H * p.W;
    [ForceUnroll]
    for (uint i = 0; i < E; i++)
    {
        uint col = col0 + s.c + i * (WG / S);
        float v = 0;
        if (kin && col < p.n)
        {
            // (c, kh, kw) of the column: divisions by spec constants
            uint ci = col / uint(KK), r = col - ci * uint(KK);
            uint kh = r / uint(KW), kw = r - kh * uint(KW);
            int ih = ih0 + int(kh) * p.dh, iw = iw0 + int(kw) * p.dw;
            if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W))
                v = p.x[xbase + (ci * p.H + uint(ih)) * p.W + uint(iw)];
        }
        pre[i] = v;
    }
}

void stage_store<let S : int, let NR : int>(Stage s, float pre[PS])
{
    const uint CN = S * NR, E = S * CN / WG;
    [ForceUnroll]
    for (uint i = 0; i < E; i++)
    {
        uint c = s.c + i * (WG / S);
        Bs[s.r * CN + (c ^ s.r)] = pre[i];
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
    Stage s;
    s.r = t % uint(S);
    s.c = t / uint(S);
    float pre[PS];
    if (PREFETCH != 0 && klo < khi)
        stage_load<S, NR>(s, klo, col0, pre);
    uint CoL = p.m * p.L;
    for (uint k0 = klo; k0 < khi; k0 += S)
    {
        if (PREFETCH == 0)
            stage_load<S, NR>(s, k0, col0, pre);
        stage_store<S, NR>(s, pre);
        // A: g[n, row, l] for this lane's k
        uint ka = k0 + lane;
        uint na = ka / p.L;
        uint abase = na * CoL + (ka - na * p.L);
        float av[MR];
        [ForceUnroll]
        for (int i = 0; i < MR; i++)
        {
            av[i] = 0;
            if (row0 + i < p.m && ka < khi)
                av[i] = p.g[abase + (row0 + i) * p.L];
        }
        GroupMemoryBarrierWithGroupSync();
        if (PREFETCH != 0 && k0 + S < khi)
            stage_load<S, NR>(s, k0 + S, col0, pre);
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
            p.c[int(z) * p.c_sb + int(row) * p.c_sm + int(col)] = acc[i][j];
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
