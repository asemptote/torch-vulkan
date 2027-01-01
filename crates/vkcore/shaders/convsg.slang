// axis T: f32=float f16=float bf16=float
//
// PROTOTYPE (M271, behind TORCH_VK_CONV=implicit): a 3 x 3 stride-1 2-D
// convolution as gemmsg.slang's product, y[Co, N L] = w'[Co, K] @ cols[K, N L],
// with the columns never written: their values are read from a patch of x
// staged in shared memory. K runs over (cg, kh, kw, ci): 16 input channels
// c = 16 cg + ci at a time, whose w' the caller lays out as
// [Co, C / 16, 3, 3, 16]. For each group cg and kernel row kh the workgroup
// stages the 16 channels' input rows its 64 output positions need (one row
// per output row they span, nr of them, each Wp = Wo + 2 wide, zeros where
// the padding is), and then runs three of gemmsg's k-blocks (kw = 0, 1, 2)
// from it: block (cg, kh, kw)'s value for channel ci and output position
// (q, ow) is the patch's [ci][q][ow + kw].
//
// A workgroup of 128 threads in subgroups of 16 lanes computes 32 rows
// (output channels) x 64 columns (output positions n L + oh Wo + ow,
// consecutive across rows and images), as gemmsg's 32 x 64 tile: subgroup g
// rows 4 g .., lane l the columns l + 16 j (j < 4). Sums over k in the order
// above (not im2col's (c, kh, kw)), float32, rounded once.

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
#define ST S16
#define LD(x) load16(x)
#define STO(x) store16(x)
#else
#define ST T
#define LD(x) (x)
#define STO(x) (x)
#endif

struct Params
{
    ST* x;   // [N, C, H, W]
    ST* w;   // [Co, C / 16, 3, 3, 16]
    ST* y;   // [N, Co, Ho, Wo]
    uint C, H, W, Co, Ho, Wo;
    uint L;   // Ho Wo
    uint NL;  // N L
    int ph, pw;
    uint nr;  // the most output rows 64 consecutive positions span
    uint wp;  // Wo + 2
    uint lw;  // log2 of the staging's row width: wp rounded up to a power of 2
};

[[vk::push_constant]] ConstantBuffer<Params> p;
[vk::constant_id(0)] const int ABL = 0;  // SCRATCH: 1 no loads of x, 2 no multiply-adds, 3 as 1 with gemmsg's addresses

#define WG 128
#define S 16
#define MR 4
#define NR 4
#define CN 64
// the patch: nr rows x 16 channels x wp columns (csrc checks it fits)
#define XS_MAX 2816
groupshared T Xs[XS_MAX];
// per patch row q: x's offset of (n, c 0, oh, 0), and oh (-H: past the end)
#define NR_MAX 16
groupshared int Rb[NR_MAX];
groupshared int Ro[NR_MAX];
// a thread's values of the patch per stage (at most nr 16 2^lw / WG), PB loads at a time
#define PB 8

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x, lane = WaveGetLaneIndex();
    uint P0 = gid.x * CN;
    uint row0 = (gid.y * (WG / S) + t / S) * MR;
    uint R0 = P0 / p.Wo;  // the first output row (n Ho + oh) of the tile
    // this lane's columns: their patch offsets (row q, channel 0, column ow)
    uint base[NR];
    [ForceUnroll]
    for (int j = 0; j < NR; j++)
    {
        uint P = min(P0 + lane + uint(j * S), p.NL - 1);
        uint R = P / p.Wo;
        base[j] = (R - R0) * 16 * p.wp + (P - R * p.Wo);
    }
    if (t < p.nr)
    {
        uint R = R0 + t, n = R / p.Ho, oh = R - n * p.Ho;
        Rb[t] = (int(n) * int(p.C) * int(p.H) + int(oh)) * int(p.W);
        Ro[t] = R * p.Wo < p.NL ? int(oh) : -int(p.H) - 8;
    }
    GroupMemoryBarrierWithGroupSync();
    // staging: thread t's values are rows r = (t + WG e) >> lw (r = 16 q + ci)
    // at column (t + WG e) & (2^lw - 1), e < ne
    uint wmask = (1u << p.lw) - 1u;
    uint ne = (p.nr * 16u << p.lw) / WG;
    int HW = int(p.H) * int(p.W);
    uint K = (p.C / 16) * 144;
    T acc[MR][NR];
    [ForceUnroll]
    for (int i = 0; i < MR; i++)
        [ForceUnroll]
        for (int j = 0; j < NR; j++)
            acc[i][j] = T(0);
    for (uint cg = 0; cg < p.C / 16; cg++)
    {
        for (uint kh = 0; kh < 3; kh++)
        {
            int kofs = int(cg * 16) * HW + (int(kh) - p.ph) * int(p.W) - p.pw;
            GroupMemoryBarrierWithGroupSync();  // (the last block's reads of Xs)
            [loop]
            for (uint e0 = 0; e0 < ne; e0 += PB)
            {
                T pre[PB];
                [ForceUnroll]
                for (uint e = 0; e < PB; e++)
                {
                    uint idx = t + WG * (e0 + e), r = idx >> p.lw, col = idx & wmask;
                    uint q = r >> 4, ci = r & 15u;
                    T v = T(0);
                    if (ABL != 1 && ABL != 3 && e0 + e < ne && col < p.wp)
                    {
                        int ih = Ro[q] + int(kh) - p.ph, iw = int(col) - p.pw;
                        if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W))
                            v = LD(p.x[Rb[q] + int(ci) * HW + kofs + int(col)]);
                    }
                    pre[e] = v;
                }
                [ForceUnroll]
                for (uint e = 0; e < PB; e++)
                {
                    uint idx = t + WG * (e0 + e), r = idx >> p.lw, col = idx & wmask;
                    if (e0 + e < ne && col < p.wp)
                        Xs[r * p.wp + col] = pre[e];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            [loop]
            for (uint kw = 0; kw < (ABL == 2 ? 0u : 3u); kw++)
            {
                uint ka = ((cg * 3 + kh) * 3 + kw) * 16 + lane;
                T av[MR];
                [ForceUnroll]
                for (int i = 0; i < MR; i++)
                {
                    av[i] = T(0);
                    if (row0 + i < p.Co)
                        av[i] = LD(p.w[int(row0 + i) * int(K) + int(ka)]);
                }
                [ForceUnroll]
                for (int kk = 0; kk < S; kk++)
                {
                    T bv[NR];
                    [ForceUnroll]
                    for (int j = 0; j < NR; j++)
                        bv[j] = ABL == 3 ? Xs[uint(kk) * 64u + lane + uint(j * S) + kw] : Xs[uint(kk) * p.wp + base[j] + kw];
                    [ForceUnroll]
                    for (int i = 0; i < MR; i++)
                    {
                        T ai = WaveReadLaneAt(av[i], kk);
                        [ForceUnroll]
                        for (int j = 0; j < NR; j++)
                            acc[i][j] += ai * bv[j];
                    }
                }
            }
        }
    }
    [ForceUnroll]
    for (int j = 0; j < NR; j++)
    {
        uint P = P0 + lane + uint(j * S);
        if (P >= p.NL)
            continue;
        uint n = P / p.L, l = P - n * p.L;
        [ForceUnroll]
        for (int i = 0; i < MR; i++)
        {
            uint co = row0 + i;
            if (co < p.Co)
                p.y[(int(n) * int(p.Co) + int(co)) * int(p.L) + int(l)] = STO(acc[i][j]);
        }
    }
}
