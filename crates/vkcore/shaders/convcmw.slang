// axis T: f16=half bf16=uint16_t
// axis TILE: l=0 m=1 s=2
//
// The weight gradient of a 2-D float16 or bfloat16 convolution as an
// implicit matrix product on cooperative matrices, in pieces of the sum
// (csrc/convolution.cpp weight_grad_implicit; docs/log/M110):
//   ws[z, co, (kh KW + kw) C + c] = sum over output positions j = (n, oh, ow)
//     in piece z of g[n, co, oh OW + ow] x[n, oh sh - ph + kh dh, ow sw - pw + kw dw, c]
//   (x channels last, [N, H, W, C]; zero outside its H x W),
// the product C = A B of gemmcm.slang over k = N OH OW, with A the output's
// gradient g [N, Co, OH OW] read in place (AL: OH OW a multiple of 8, each
// 16-byte piece of 8 positions in one sample's row of g, one aligned load;
// otherwise 8 loads of one value, a piece crossing into the next sample's
// row where a row ends; or AT, M113: g channels last, 8 channels at one
// position in each load) and B
// [N OH OW, KH KW C] read from the input's windows in place instead of from
// im2col columns: each piece of B is 8 channels of one input position under
// one tap (C a multiple of 8), one aligned load or zeros in the padding.
// BF (C not a multiple of 8, e.g. an image's 3 channels): x is channels
// first ([N, C, H, W]) and each value of a piece is read on its own, under
// its own tap, zeros past n = KH KW C (M112).
// Workgroup z = piece G + group sums k in [piece kc, (piece + 1) kc) and
// stores its float32 sums to the workspace ws [Z, Co, KH KW C]; the caller
// adds the pieces up in a fixed order and rounds once. Grouped (G groups,
// M113): a group's m = Co / G rows of g against its C = Cx / G channels of x.

#include "_gemm16.slang"

#if defined(T_bf16)
typealias E = BFloat16;
#else
typealias E = half;
#endif

using namespace linalg;

struct Params
{
    T* x;        // 0   [N, H, W, C]
    T* g;        // 8   [N, Co, OH OW]
    float* ws;   // 16  [Z, Co, KH KW C]
    uint m;      // 24  Co
    uint n;      // 28  KH KW C (C a multiple of 8)
    uint k;      // 32  N OH OW
    uint kc;     // 36  k per piece (a multiple of BK)
    uint C;      // 40
    uint H;      // 44
    uint W;      // 48
    uint OW;     // 52
    uint L;      // 56  OH OW (a multiple of 8)
    uint KW;     // 60
    uint sh;     // 64  stride
    uint sw;     // 68
    uint dh;     // 72  dilation
    uint dw;     // 76
    int ph;      // 80  padding (before)
    int pw;      // 84
    uint Cx;     // 88  x's channels (C G)
    uint mo;     // 92  g's channels (m G)
    uint G;      // 96  groups
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int AL = 1;  // OH OW a multiple of 8
[vk::constant_id(1)] const int BF = 0;  // x channels first, B read one value at a time
// AT (M113): g channels last ([N OH OW, Co]), each piece of A 8 channels at
// one position, one aligned load whatever OH OW (m a multiple of 8), stored
// in shared memory [k][m] and loaded column major.
[vk::constant_id(2)] const int AT = 0;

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
#define RK ((BK + 8) / 8)      // shared rows in 16-byte units (8 values, plus 8 of padding): along k
#define RN ((BN + 8) / 8)      // along n
#define RM ((BM + 8) / 8)      // along m (AT)
#define PA (BM * BK / 8 / WG)  // 16-byte pieces per thread: A
#define PB (BN * BK / 8 / WG)  // and B

typealias FragA = CoopMat<E, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias FragB = CoopMat<E, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias FragC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

groupshared uint4 As[BM * RK];  // [m][k]; AT: [k][m], BK RM <= BM RK
groupshared uint4 Bs[BK * RN];  // [k][n]
groupshared float Cs[WG / LANES * 256];

// g's 8 values for channel gm at positions gj.. (gj a multiple of 8), zeros
// past the edges and the piece's end khi.
uint4 load_a(uint gm, uint gj, uint khi, uint grp)
{
    if (gm >= p.m || gj >= khi)
        return uint4(0u);
    uint nj = gj / p.L, l = gj - nj * p.L;
    uint off = (nj * p.mo + grp * p.m + gm) * p.L + l;
    if (AL != 0)
        return loadAligned<16>((uint4*)p.g + int(off) / 8);  // (M207: load_b's)
    uint v[8];
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
    {
        v[i] = 0u;
        if (gj + i < khi)
            v[i] = uint(bit_cast<uint16_t>(p.g[off]));
        off++;
        if (++l == p.L)
        {
            l = 0;
            off += (p.mo - 1) * p.L;  // (the next sample's row of channel gm)
        }
    }
    return uint4(v[0] | (v[1] << 16), v[2] | (v[3] << 16), v[4] | (v[5] << 16), v[6] | (v[7] << 16));
}

// AT: g's 8 channels gm.. (gm a multiple of 8) at position gj, zeros past
// the edges and the piece's end khi.
uint4 load_at(uint gj, uint gm, uint khi, uint grp)
{
    if (gj >= khi || gm >= p.m)
        return uint4(0u);
    return loadAligned<16>((uint4*)p.g + int(gj * p.mo + grp * p.m + gm) / 8);  // (M207: load_b's)
}

// The 8 values of B at position gj (row of k) from column gq (a multiple of
// 8): channels c..c+7 under tap (kh, kw), zeros in the padding and past
// the edges.
uint4 load_b(uint gj, uint gq, uint khi, uint grp)
{
    if (gj >= khi || gq >= p.n)
        return uint4(0u);
    uint nj = gj / p.L, l = gj - nj * p.L, oh = l / p.OW, ow = l - oh * p.OW;
    uint tap = gq / p.C, c = gq - tap * p.C, kh = tap / p.KW, kw = tap - kh * p.KW;
    if (BF != 0)
    {
        uint h[8];
        int plane = int(p.H * p.W), base = int(nj * p.Cx + grp * p.C) * plane;
        [ForceUnroll]
        for (uint i = 0; i < 8; i++)
        {
            int ih = int(oh * p.sh + kh * p.dh) - p.ph, iw = int(ow * p.sw + kw * p.dw) - p.pw;
            h[i] = 0u;
            if (gq + i < p.n && ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W))
                h[i] = uint(bit_cast<uint16_t>(p.x[base + int(c) * plane + ih * int(p.W) + iw]));
            // (the next value's channel and tap)
            if (++c == p.C)
            {
                c = 0;
                if (++kw == p.KW)
                {
                    kw = 0;
                    kh++;
                }
            }
        }
        return uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    }
    int ih = int(oh * p.sh + kh * p.dh) - p.ph, iw = int(ow * p.sw + kw * p.dw) - p.pw;
    if (ih < 0 || ih >= int(p.H) || iw < 0 || iw >= int(p.W))
        return uint4(0u);
    // (cast, then offset in pieces of 8: an 8- or 16-bit pointer offset and then cast read
    // the base's address on AMD's Windows driver, M207; the offset is a multiple of 8, as
    // the piece is 16-byte aligned and so is the operand, csrc/convolution.cpp)
    return loadAligned<16>((uint4*)p.x + int(((nj * p.H + uint(ih)) * p.W + uint(iw)) * p.Cx + grp * p.C + c) / 8);
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x, sg = t / LANES, lane = t % LANES;
    uint row0 = gid.y * BM, col0 = gid.x * BN;
    uint piece = gid.z / p.G, grp = gid.z - piece * p.G;
    uint klo = piece * p.kc, khi = min(klo + p.kc, p.k);
    uint wr = (sg / SG_COLS) * WM * 16, wc = (sg % SG_COLS) * WN * 16;  // the subgroup's block of the tile

    // Each thread's pieces: of A ([m][k], 8 values along k), row ao and k
    // offset aii; of B ([k][n], 8 along n), k row bo and column offset bii.
    uint ao[PA], aii[PA], bo[PB], bii[PB];
    [ForceUnroll]
    for (uint s = 0; s < PA; s++)
    {
        uint v = t + s * WG;
        ao[s] = AT != 0 ? v / (BM / 8) : v / (BK / 8);  // (AT: k row, then m offset)
        aii[s] = AT != 0 ? (v % (BM / 8)) * 8 : (v % (BK / 8)) * 8;
    }
    [ForceUnroll]
    for (uint s = 0; s < PB; s++)
    {
        uint v = t + s * WG;
        bo[s] = v / (BN / 8);
        bii[s] = (v % (BN / 8)) * 8;
    }
    uint4 ra[PA], rb[PB];

    FragC acc[WM][WN];
    [ForceUnroll]
    for (uint i = 0; i < WM; i++)
        [ForceUnroll]
        for (uint j = 0; j < WN; j++)
            acc[i][j] = FragC(0.0);

    // the first block's pieces (every piece has k: csrc/convolution.cpp
    // launches only pieces that start before k)
    [ForceUnroll]
    for (uint s = 0; s < PA; s++)
        ra[s] = AT != 0 ? load_at(klo + ao[s], row0 + aii[s], khi, grp) : load_a(row0 + ao[s], klo + aii[s], khi, grp);
    [ForceUnroll]
    for (uint s = 0; s < PB; s++)
        rb[s] = load_b(klo + bo[s], col0 + bii[s], khi, grp);

    for (uint k0 = klo; k0 < khi; k0 += BK)
    {
        [ForceUnroll]
        for (uint s = 0; s < PA; s++)
            As[ao[s] * (AT != 0 ? RM : RK) + aii[s] / 8] = ra[s];
        [ForceUnroll]
        for (uint s = 0; s < PB; s++)
            Bs[bo[s] * RN + bii[s] / 8] = rb[s];
        GroupMemoryBarrierWithGroupSync();
        uint k1 = k0 + BK;
        if (k1 < khi)
        {
            // the next block's pieces, in flight during the products
            [ForceUnroll]
            for (uint s = 0; s < PA; s++)
                ra[s] = AT != 0 ? load_at(k1 + ao[s], row0 + aii[s], khi, grp)
                                : load_a(row0 + ao[s], k1 + aii[s], khi, grp);
            [ForceUnroll]
            for (uint s = 0; s < PB; s++)
                rb[s] = load_b(k1 + bo[s], col0 + bii[s], khi, grp);
        }
        [ForceUnroll]
        for (uint kk = 0; kk < BK; kk += 16)
        {
            FragA fa[WM];
            FragB fb[WN];
            [ForceUnroll]
            for (uint i = 0; i < WM; i++)
                fa[i] = AT != 0 ? FragA.Load<CoopMatMatrixLayout.ColumnMajor>(As, kk * RM + (wr + i * 16) / 8, RM)
                                : FragA.Load<CoopMatMatrixLayout.RowMajor>(As, (wr + i * 16) * RK + kk / 8, RK);
            [ForceUnroll]
            for (uint j = 0; j < WN; j++)
                fb[j] = FragB.Load<CoopMatMatrixLayout.RowMajor>(Bs, kk * RN + (wc + j * 16) / 8, RN);
            [ForceUnroll]
            for (uint i = 0; i < WM; i++)
                [ForceUnroll]
                for (uint j = 0; j < WN; j++)
                    acc[i][j] = coopMatMulAdd<float, false>(fa[i], fb[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // the piece's sums, unscaled and unrounded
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
                if (gm < p.m && gn < p.n)
                    p.ws[int((piece * p.mo + grp * p.m + gm) * p.n + gn)] = Cs[sg * 256 + e];
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
}
