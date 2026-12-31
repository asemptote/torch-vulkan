// axis T: f16=half bf16=uint16_t
// axis TILE: l=0 m=1 s=2
//
// A 2-D float16 or bfloat16 convolution as an implicit matrix product on
// cooperative matrices (csrc/convolution.cpp conv_implicit; docs/log/M110):
//   y[n, co, oh, ow] = sum over (kh, kw, c) of
//     w[co, (kh KW + kw) C + c] x[n, oh sh - ph + kh dh, ow sw - pw + kw dw, c]
//   (+ bias[co]), x zero outside its H x W (x indexed as channels last here;
//   CF reads it channels first),
// the product C = A B of gemmcm.slang with A the weight [Co, KH KW C] (taps
// outer, channels inner) and B [KH KW C, N OH OW] read from the input in
// place, channels last ([N, H, W, C]), instead of from im2col columns: the
// columns' KH KW-fold copy of the input is never written or read back. C
// is a multiple of 8, so each 16-byte piece of B that a thread stages (8
// values along k) is 8 channels of one input position under one tap: one
// aligned load, or zeros where the tap falls in the padding. The result is
// stored as [N, Co, OH OW] directly (the columns' product gave
// [Co, N OH OW], which then took a transposing copy).
//
// Everything else is gemmcm.slang's: tiles, fragments, staging in shared
// memory with the next block's pieces in flight during the products, float32
// sums rounded once (the bias added to them first, as gemmcm's beta Cin).
// The output is stored channels last instead with YL.
//
// SPLIT (too few output tiles to fill the GPU: ResNet's 512 channels at
// 7 x 7, M112): workgroup z sums k in [z kc, (z + 1) kc) and stores its
// float32 sums, without the bias, to ws [N, Z, Co, OH OW]; splitk.slang
// then adds the pieces up in a fixed order, adds the bias and rounds once
// into y.

#include "_gemm16.slang"

#if defined(T_bf16)
typealias E = BFloat16;
#else
typealias E = half;
#endif

using namespace linalg;

struct Params
{
    T* x;       // 0   [N, H, W, C]
    T* w;       // 8   [Co, KH KW C]
    T* y;       // 16  [N, Co, OH OW]
    T* bias;    // 24  [Co] (USE_BIAS)
    uint m;     // 32  Co
    uint n;     // 36  N OH OW
    uint k;     // 40  KH KW C, rounded up to a multiple of 8 (CF 2: the weight's rows padded with zeros)
    uint C;     // 44  (a multiple of 8, but for CF 2)
    uint H;     // 48
    uint W;     // 52
    uint OW;    // 56
    uint L;     // 60  OH OW
    uint KW;    // 64
    uint sh;    // 68  stride
    uint sw;    // 72
    uint dh;    // 76  dilation
    uint dw;    // 80
    int ph;     // 84  padding (before)
    int pw;     // 88
    uint kr;    // 92  KH KW C
    uint kc;    // 96  k per piece (SPLIT; a multiple of BK)
    uint splits; // 100 Z (SPLIT)
    float* ws;  // 104 [N, Z, Co, OH OW] (SPLIT)
    uint Cx;    // 112 x's channels (C GROUPS)
    uint mo;    // 116 y's channels (Co GROUPS)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int USE_BIAS = 0;
// The input's layout: 0 channels last ([N, H, W, C], one 16-byte load per
// piece), 1 channels first ([N, C, H, W], as PyTorch's default: 8 loads of
// one value per piece, a plane apart; consecutive threads then take
// consecutive output positions, so a subgroup's loads of one channel are
// contiguous along the input's rows), 2 channels first with C not a
// multiple of 8 (a piece's 8 values may lie under two or more taps: each
// value's own tap and bounds; e.g. 3 channels of an image).
[vk::constant_id(1)] const int CF = 0;
// The output's layout: 0 [N, Co, OH OW], 1 channels last ([N, OH OW, Co],
// what PyTorch makes of a channels-last input's result).
[vk::constant_id(2)] const int YL = 0;
[vk::constant_id(3)] const int SPLIT = 0;
// GROUPS (M113): workgroup z takes group z, whose m = Co / groups output
// channels are its rows of the weight and of y, and whose C = Cx / groups
// input channels start at channel z C of x.
[vk::constant_id(4)] const int GROUPS = 0;

// gemmcm.slang's tiles
#define LANES 32
#define BK 32
#if defined(TILE_l)
#define BM 128
#define BN 256
#define WM 4
#define WN 4
#elif defined(TILE_m)
#define BM 128
#define BN 128
#define WM 4
#define WN 4
#else
#define BM 64
#define BN 128
#define WM 2
#define WN 4
#endif
#define SG_COLS (BN / (16 * WN))
#define WG (LANES * (BM / (16 * WM)) * SG_COLS)
#define RK ((BK + 8) / 8)      // shared rows along k, in 16-byte units (8 values, plus 8 of padding)
#define PA (BM * BK / 8 / WG)  // 16-byte pieces per thread: A
#define PB (BN * BK / 8 / WG)  // and B

typealias FragA = CoopMat<E, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias FragB = CoopMat<E, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias FragC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

groupshared uint4 As[BM * RK];  // [m][k]
groupshared uint4 Bs[BN * RK];  // [n][k]
groupshared float Cs[WG / LANES * 256];

// The 8 weights of row gm from gk (a multiple of 8), zeros past the edges.
uint4 load_a(uint gm, uint gk, uint grp)
{
    if (gm < p.m && gk < p.k)
        return loadAligned<16>((uint4*)p.w + (int(grp * p.m + gm) * int(p.k) + int(gk)) / 8);  // (M207: load_b's)
    return uint4(0u);
}

// The 8 values of B from row gk (a multiple of 8) at the output position
// whose sample starts at x + base and whose window starts at (ih0, iw0):
// channels c..c+7 under tap (kh, kw), zeros in the padding and past k.
uint4 load_b(int base, int ih0, int iw0, uint gk)
{
    if (gk >= p.k)
        return uint4(0u);
    uint tap = gk / p.C, c = gk - tap * p.C, kh = tap / p.KW, kw = tap - kh * p.KW;
    if (CF == 2)
    {
        int plane = int(p.H * p.W);
        uint h[8];
        [ForceUnroll]
        for (uint i = 0; i < 8; i++)
        {
            int ih = ih0 + int(kh * p.dh), iw = iw0 + int(kw * p.dw);
            bool in = gk + i < p.kr && ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W);
            h[i] = in ? bits_of(p.x[base + int(c) * plane + ih * int(p.W) + iw]) : 0u;
            // (the next value's channel and tap)
            c++;
            if (c == p.C)
            {
                c = 0;
                kw++;
                if (kw == p.KW)
                {
                    kw = 0;
                    kh++;
                }
            }
        }
        return uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    }
    int ih = ih0 + int(kh * p.dh), iw = iw0 + int(kw * p.dw);
    if (ih < 0 || ih >= int(p.H) || iw < 0 || iw >= int(p.W))
        return uint4(0u);
    // (cast, then offset in pieces of 8: an 8- or 16-bit pointer offset and then cast read
    // the base's address on AMD's Windows driver, M207; the offset is a multiple of 8, as
    // the piece is 16-byte aligned and so is the operand, csrc/convolution.cpp)
    if (CF == 0)
        return loadAligned<16>((uint4*)p.x + (base + (ih * int(p.W) + iw) * int(p.Cx) + int(c)) / 8);
    int plane = int(p.H * p.W), at = base + int(c) * plane + ih * int(p.W) + iw;
    uint h[8];
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
        h[i] = bits_of(p.x[at + int(i) * plane]);
    return uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x, sg = t / LANES, lane = t % LANES;
    uint row0 = gid.y * BM, col0 = gid.x * BN;
    uint wr = (sg / SG_COLS) * WM * 16, wc = (sg % SG_COLS) * WN * 16;  // the subgroup's block of the tile
    uint klo = SPLIT != 0 ? gid.z * p.kc : 0u, khi = SPLIT != 0 ? min(klo + p.kc, p.k) : p.k;
    uint grp = GROUPS != 0 ? gid.z : 0u;

    // Each thread's pieces: of A, row ao and k offset aii; of B, the output
    // position bo (its sample's base and window corner, found once) and k
    // offset bii. Pieces of 8 values along k, BK / 8 per row.
    uint ao[PA], aii[PA], bo[PB], bii[PB];
    int bbase[PB], bih[PB], biw[PB];
    [ForceUnroll]
    for (uint s = 0; s < PA; s++)
    {
        uint v = t + s * WG;
        ao[s] = v / (BK / 8);
        aii[s] = (v % (BK / 8)) * 8;
    }
    [ForceUnroll]
    for (uint s = 0; s < PB; s++)
    {
        uint v = t + s * WG;
        bo[s] = CF == 0 ? v / (BK / 8) : v % BN;
        bii[s] = (CF == 0 ? v % (BK / 8) : v / BN) * 8;
        uint j = col0 + bo[s];
        if (j < p.n)
        {
            uint nj = j / p.L, l = j - nj * p.L, oh = l / p.OW, ow = l - oh * p.OW;
            bbase[s] = int(nj * p.H * p.W * p.Cx + grp * p.C * (CF == 0 ? 1u : p.H * p.W));
            bih[s] = int(oh * p.sh) - p.ph;
            biw[s] = int(ow * p.sw) - p.pw;
        }
        else
        {
            bbase[s] = 0;
            bih[s] = -0x40000000;  // (every tap above the input: zeros)
            biw[s] = 0;
        }
    }
    uint4 ra[PA], rb[PB];

    FragC acc[WM][WN];
    [ForceUnroll]
    for (uint i = 0; i < WM; i++)
        [ForceUnroll]
        for (uint j = 0; j < WN; j++)
            acc[i][j] = FragC(0.0);

    // the first block's pieces (csrc/convolution.cpp launches only k > 0,
    // and only pieces that start before k)
    [ForceUnroll]
    for (uint s = 0; s < PA; s++)
        ra[s] = load_a(row0 + ao[s], klo + aii[s], grp);
    [ForceUnroll]
    for (uint s = 0; s < PB; s++)
        rb[s] = load_b(bbase[s], bih[s], biw[s], klo + bii[s]);

    for (uint k0 = klo; k0 < khi; k0 += BK)
    {
        [ForceUnroll]
        for (uint s = 0; s < PA; s++)
            As[ao[s] * RK + aii[s] / 8] = ra[s];
        [ForceUnroll]
        for (uint s = 0; s < PB; s++)
            Bs[bo[s] * RK + bii[s] / 8] = rb[s];
        GroupMemoryBarrierWithGroupSync();
        uint k1 = k0 + BK;
        if (k1 < khi)
        {
            // the next block's pieces, in flight during the products
            [ForceUnroll]
            for (uint s = 0; s < PA; s++)
                ra[s] = load_a(row0 + ao[s], k1 + aii[s], grp);
            [ForceUnroll]
            for (uint s = 0; s < PB; s++)
                rb[s] = load_b(bbase[s], bih[s], biw[s], k1 + bii[s]);
        }
        [ForceUnroll]
        for (uint kk = 0; kk < BK; kk += 16)
        {
            FragA fa[WM];
            FragB fb[WN];
            [ForceUnroll]
            for (uint i = 0; i < WM; i++)
                fa[i] = FragA.Load<CoopMatMatrixLayout.RowMajor>(As, (wr + i * 16) * RK + kk / 8, RK);
            [ForceUnroll]
            for (uint j = 0; j < WN; j++)
                fb[j] = FragB.Load<CoopMatMatrixLayout.ColumnMajor>(Bs, (wc + j * 16) * RK + kk / 8, RK);
            [ForceUnroll]
            for (uint i = 0; i < WM; i++)
                [ForceUnroll]
                for (uint j = 0; j < WN; j++)
                    acc[i][j] = coopMatMulAdd<float, false>(fa[i], fb[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [ForceUnroll]
    for (uint i = 0; i < WM; i++)
    {
        [ForceUnroll]
        for (uint j = 0; j < WN; j++)
        {
            // (each subgroup its own fragment of Cs: no workgroup barrier)
            acc[i][j].Store<CoopMatMatrixLayout.RowMajor>(Cs, sg * 256, 16);
            GroupMemoryBarrierWithWaveSync();
            for (uint e = lane; e < 256; e += LANES)
            {
                uint gm = row0 + wr + i * 16 + e / 16, gn = col0 + wc + j * 16 + e % 16;
                if (SPLIT != 0 && gm < p.m && gn < p.n)
                {
                    uint nj = gn / p.L, l = gn - nj * p.L;
                    p.ws[((nj * p.splits + gid.z) * p.m + gm) * p.L + l] = Cs[sg * 256 + e];
                }
                else if (gm < p.m && gn < p.n)
                {
                    float v = Cs[sg * 256 + e];
                    uint co = grp * p.m + gm;
                    if (USE_BIAS != 0)
                        v += to_f(p.bias[co]);
                    uint nj = gn / p.L, l = gn - nj * p.L;
                    p.y[int(YL != 0 ? (nj * p.L + l) * p.mo + co : (nj * p.mo + co) * p.L + l)] = from_f(v);
                }
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
}
