// axis T: f32=float f64=double f16=float bf16=float
// axis L: l8=8 l16=16 l32=32
//
// Batched GEMM with register tiles and subgroup broadcasts, for GPUs with
// subgroup size control, shuffles and broadcasts: C[b] = alpha * A[b] @ B[b]
// (+ beta * Cin[b] when USE_CIN), operands addressed through element
// strides as in gemm.slang (whose Params this is).
//
// A workgroup of WG threads in subgroups of S lanes computes a
// (WG / S) MR x S NR tile of C: subgroup g its rows g MR .., lane l the
// columns l + j S (j < NR). Per block of S values of k, the workgroup stages
// B's S x S NR block in shared memory and each lane loads A[row, k0 + l] for
// its subgroup's MR rows into registers; then for kk < S a lane reads its NR
// values of B's row kk from shared memory and takes A[row, k0 + kk] from
// lane kk by a broadcast (WaveReadLaneAt with a constant lane once the loop
// is unrolled): MR NR multiply-adds per NR shared-memory loads, against
// gemm.slang's 16 per 8. MR is 8, or 4 with 16 lanes: on Intel's HD 530 the
// 32 x 64 tile ran 4-13 % faster than 64 x 64 on large products and 1.5-2
// times on short k (1 x 1 convolutions), M245; a lane's 32 accumulators
// already press its registers there (64 spill).
//
// vkcore creates the pipeline with a required subgroup size (kernels.rs
// SUBGROUP_KERNELS: 16 lanes for float32, 8 for float64, whose lanes then
// have twice the registers), every subgroup full. The kernel is built once
// per subgroup size (axis L: gemmsg_f32_l16 runs 16 lanes), each with the
// shared memory its block needs: built once for all three and picking the
// size at run time, it declared 32 lanes' 16 KiB everywhere, and on the
// HD 530, where 16 lanes use 4 KiB, a subslice's 64 KiB then held only 4
// workgroups, 32 of its 56 threads; with 4 KiB, convolutions' products
// took 18-21% less time and ResNet-18's and MobileNetV2's training steps
// about 9% less (M249).
// On the UHD 620 at n = 2048: float32 about 2.2x gemm.slang, float64 about
// 1.35x.
//
// With 16 lanes the tile is also one of three shapes (TILE, chosen by
// csrc/linalg.cpp's sg_tile for the product's m and n): 32 x 64 (MR 4,
// NR 4), 64 x 32 (8, 2) or 128 x 16 (16, 1), so that few columns don't fill
// tiles mostly with padding (a 1 x 1 convolution's weight gradient with 16
// input channels ran 2.6x as fast on 128 x 16, M249). Each element of C is
// summed over k in the same order whatever the tile.
//
// B stored along k (b_sk = 1, as W.t() in x @ W.t(): a Linear's forward)
// is staged k-first instead (KM): consecutive threads read consecutive k
// of one column, so a warp's loads are contiguous rather than b_sn apart.
// Its block is then stored swizzled, row kk's column c at c ^ kk, which
// keeps both the k-first stores and the compute loop's reads of a row free
// of shared-memory bank conflicts (S <= 32 and CN a multiple of S). (Row-
// major staging of that layout read one value per 32-byte sector: on an
// AMD iGPU [8, 4096] x [4096, 4096] took 28 ms, 2.1 with KM; M121.)
//
// Split k (SPLIT = 1): workgroup z = batch * splits + s sums only k in
// [s kc, (s + 1) kc) (p.kc, a multiple of 32) and stores its sums, unscaled,
// to a workspace (p.c, with p.c's strides) that splitk.slang then adds up in
// a fixed order, scales and adds to Cin.
//
// B's block is staged through registers (M240): each thread's share of
// block k0 + S is loaded before block k0's multiply-adds and stored to
// shared memory after them, so the loads are in flight while the lanes
// compute (PREFETCH; on Intel's GPUs, where the registers this holds cost
// more than it saves, each block is loaded just before it is stored:
// csrc/linalg.cpp's gemmsg_spec). A thread's values keep one row (or, KM,
// one column) of the block and step by a fixed number of rows or columns,
// so their addresses are one offset per thread plus constants. With VEC
// (csrc/linalg.cpp's gemmsg_vec: B's address and strides multiples of 4
// values, and n, or with KM k, a multiple of 4) a thread reads fours along
// the direction B is contiguous in, in one load (one float4, or two 32-bit
// words of 16-bit values). Only where the values come from changes: Bs
// holds the same values, zeros past k and n, and the multiply-adds run in
// the same order, so results are bit-identical to the one-value-per-load
// staging. (On the 680M at 2048^2 that staging took about 43% of the time:
// M240.)
//
// f16 and bf16 read float16 / bfloat16 operands and write a result of the
// same type (_store16.slang), computing as f32 does: float32 products and
// sums, rounded once at the end, as the float32 product of widened copies
// that they replace, in one launch rather than four (M128). Split, they
// write float32 partial sums, as the f32 kernel's, which splitk.slang's
// 16-bit instances add up and round once (M171).

#include "_slot.slang"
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
    ST* a;
    ST* b;
    ST* c;
    ST* cin;
    slot64 alpha;
    slot64 beta;
    uint m;
    uint n;
    uint k;
    uint kc;  // k per split (SPLIT)
    int a_sm, a_sk, a_sb;
    int b_sk, b_sn, b_sb;
    int c_sm, c_sn, c_sb;
    int cin_sm, cin_sn, cin_sb;
    uint seg;      // SEG: columns in segments of seg
    int c_sseg;    // SEG: C's step between segments (its column step within one is c_sn)
    int cin_sseg;  // SEG: Cin's
};

[[vk::push_constant]] ConstantBuffer<Params> p;

T param(slot64 bits)
{
#if defined(T_f64)
    return slot_double(bits);
#else
    return slot_float(bits);
#endif
}

[vk::constant_id(0)] const int USE_CIN = 0;
[vk::constant_id(1)] const int SPLIT = 0;
[vk::constant_id(2)] const int VEC = 0;  // B's block read in fours (M240)
[vk::constant_id(3)] const int PREFETCH = 1;  // the next block's loads during this one's multiply-adds (M240)
[vk::constant_id(4)] const int TILE = 0;  // with 16 lanes: MR x NR 4 x 4, 8 x 2 or 16 x 1 (M249)
// C's (and Cin's) columns in segments of p.seg: column j at (j / seg) sseg +
// (j % seg) sn, so that a convolution's product over the batch's positions,
// j = n L + l, writes [N, Co, L] in place (M273). Only the stores move.
[vk::constant_id(5)] const int SEG = 0;
// HALF_TAIL (M278): k's last block holds at most S / 2 values (the host
// sets it where k % S is 1 to S / 2): that block takes only its first S / 2
// steps. The rest would add A's zeros past k times B's (0 * 0: the sums are
// the same bits, as no sum from +0 is ever -0).
[vk::constant_id(6)] const int HALF_TAIL = 0;

int col_offset(uint col, int sn, int sseg)
{
    if (SEG != 0)
    {
        uint q = col / p.seg;
        return int(q) * sseg + int(col - q * p.seg) * sn;
    }
    return int(col) * sn;
}

#define WG 128
// B's S x S NR block, within Vulkan's guaranteed 16 KiB of shared memory
// (float64 with 32 lanes takes NR = 2; csrc/linalg.cpp mirrors the tile
// shapes): this instance's lanes' only (M249).
#if defined(L_l8)
#define BS_MAX 256
#elif defined(L_l16)
#define BS_MAX 1024
#elif defined(T_f64)
#define BS_MAX 2048
#else
#define BS_MAX 4096
#endif
groupshared T Bs[BS_MAX];

// A thread's values of B's block: at most S S NR / WG of them (32), or with
// VEC one four (S = 8) or more (M240).
#define PS 36

#if defined(T_f32)
#define B_FOURS 1
// four of B's values at element offset off (a multiple of 4: VEC)
float4 load_b4(int off)
{
    return loadAligned<16>((float4*)p.b + off / 4);  // (cast, then offset: M207)
}
#elif defined(T_f16) || defined(T_bf16)
#define B_FOURS 1
S16 bits16(uint x)
{
#if defined(T_f16)
    return bit_cast<half>(uint16_t(x));
#else
    return uint16_t(x);
#endif
}
float4 load_b4(int off)
{
    uint2 w = loadAligned<8>((uint2*)p.b + off / 4);  // (cast, then offset: M207)
    return float4(LD(bits16(w.x & 0xffffu)), LD(bits16(w.x >> 16)), LD(bits16(w.y & 0xffffu)), LD(bits16(w.y >> 16)));
}
#endif

// Where thread t's values of B's block are: its first value's row r and
// column c in the block, and the element offset of its first value (block
// 0) and the steps between its values (rs rows, or with KM cs columns, of
// the block: one per WG values, or WG fours). Fixed for the whole product.
struct Stage
{
    uint r, c;
    int off, step;
};

Stage stage_of<let S : int, let NR : int, let KM : int>(uint t, uint col0, int bbase)
{
    const uint CN = S * NR;
    Stage g;
#if defined(B_FOURS)
    uint w = VEC != 0 ? 4u : 1u;  // values per load
#else
    uint w = 1u;
#endif
    // KM: fours (or values) down a column, S / w of them per column;
    // else along a row, CN / w per row (WG is a multiple of both)
    g.r = KM != 0 ? (t % (S / w)) * w : t / (CN / w);
    g.c = KM != 0 ? t / (S / w) : (t % (CN / w)) * w;
    g.off = bbase + int(g.r) * p.b_sk + int(col0 + g.c) * p.b_sn;
    g.step = KM != 0 ? int(WG / (S / w)) * p.b_sn : int(WG / (CN / w)) * p.b_sk;
    return g;
}

// Thread t's values of B's block at k0 (zeros past k and n) into pre.
void stage_load<let S : int, let NR : int, let KM : int>(Stage g, uint t, uint k0, uint col0, inout T pre[PS])
{
    const uint CN = S * NR;
    int koff = int(k0) * p.b_sk;
#if defined(B_FOURS)
    if (VEC != 0)
    {
        const uint UB = S * CN / 4, EV = (UB + WG - 1) / WG;
        [ForceUnroll]
        for (uint i = 0; i < EV; i++)
        {
            uint r = KM != 0 ? g.r : g.r + i * (WG / (CN / 4));
            uint c = KM != 0 ? g.c + i * (WG / (S / 4)) : g.c;
            float4 v = float4(0);
            // (fours lie wholly inside k and n or wholly outside: VEC)
            if (t + i * WG < UB && k0 + r < p.k && col0 + c < p.n)
                v = load_b4(g.off + koff + int(i) * g.step);
            [ForceUnroll]
            for (uint q = 0; q < 4; q++)
                pre[4 * i + q] = v[q];
        }
        return;
    }
#endif
    const uint E = S * CN / WG;
    [ForceUnroll]
    for (uint i = 0; i < E; i++)
    {
        uint r = KM != 0 ? g.r : g.r + i * (WG / CN);
        uint c = KM != 0 ? g.c + i * (WG / S) : g.c;
        T v = T(0);
        if (k0 + r < p.k && col0 + c < p.n)
            v = LD(p.b[g.off + koff + int(i) * g.step]);
        pre[i] = v;
    }
}

// pre (stage_load's) into Bs: row r's column c at c, or with KM at c ^ r.
void stage_store<let S : int, let NR : int, let KM : int>(Stage g, uint t, T pre[PS])
{
    const uint CN = S * NR;
#if defined(B_FOURS)
    if (VEC != 0)
    {
        const uint UB = S * CN / 4, EV = (UB + WG - 1) / WG;
        [ForceUnroll]
        for (uint i = 0; i < EV; i++)
        {
            uint r = KM != 0 ? g.r : g.r + i * (WG / (CN / 4));
            uint c = KM != 0 ? g.c + i * (WG / (S / 4)) : g.c;
            if (t + i * WG < UB)  // (with 8 lanes, half the threads)
            {
                [ForceUnroll]
                for (uint q = 0; q < 4; q++)
                {
                    uint rq = KM != 0 ? r + q : r, cq = KM != 0 ? c : c + q;
                    Bs[rq * CN + (KM != 0 ? cq ^ rq : cq)] = pre[4 * i + q];
                }
            }
        }
        return;
    }
#endif
    const uint E = S * CN / WG;
    [ForceUnroll]
    for (uint i = 0; i < E; i++)
    {
        uint r = KM != 0 ? g.r : g.r + i * (WG / CN);
        uint c = KM != 0 ? g.c + i * (WG / S) : g.c;
        Bs[r * CN + (KM != 0 ? c ^ r : c)] = pre[i];
    }
}

// Step kk of a block of k: row kk of B's block (in Bs) times lane kk's A
// values, added to this lane's acc.
void mad_step<let S : int, let NR : int, let MR : int, let KM : int>(int kk, uint lane, T av[MR], inout T acc[MR][NR])
{
    const uint CN = S * NR;
    T bv[NR];
    [ForceUnroll]
    for (int j = 0; j < NR; j++)
        bv[j] = Bs[kk * CN + (KM != 0 ? (lane + j * S) ^ kk : lane + j * S)];
    [ForceUnroll]
    for (int i = 0; i < MR; i++)
    {
        T ai = WaveReadLaneAt(av[i], kk);
        [ForceUnroll]
        for (int j = 0; j < NR; j++)
            acc[i][j] += ai * bv[j];
    }
}

void run<let S : int, let NR : int, let MR : int, let KM : int>(uint t, uint lane, uint2 grp, uint z)
{
    // split k: z = batch * splits + s sums k in [klo, khi)
    uint splits = SPLIT != 0 ? (p.k + p.kc - 1) / p.kc : 1u;
    int batch = int(z / splits);
    uint klo = SPLIT != 0 ? (z % splits) * p.kc : 0u;
    uint khi = SPLIT != 0 ? min(klo + p.kc, p.k) : p.k;
    const uint CN = S * NR;
    uint row0 = (grp.y * (WG / S) + t / S) * MR, col0 = grp.x * CN;
    int abase = batch * p.a_sb, bbase = batch * p.b_sb;
    T acc[MR][NR];
    [ForceUnroll]
    for (int i = 0; i < MR; i++)
        [ForceUnroll]
        for (int j = 0; j < NR; j++)
            acc[i][j] = T(0);
    // B's blocks (zeros past k and n) through registers, the next one's
    // loads issued before this one's multiply-adds; this lane's A values
    // (zeros past m and k), so the tail of k adds nothing.
    Stage g = stage_of<S, NR, KM>(t, col0, bbase);
    T pre[PS];
    if (PREFETCH != 0 && klo < khi)
        stage_load<S, NR, KM>(g, t, klo, col0, pre);
    for (uint k0 = klo; k0 < khi; k0 += S)
    {
        if (PREFETCH == 0)  // (this block's loads now: fewer registers held, csrc/linalg.cpp's gemmsg_spec)
            stage_load<S, NR, KM>(g, t, k0, col0, pre);
        stage_store<S, NR, KM>(g, t, pre);
        uint ka = k0 + lane;
        T av[MR];
        [ForceUnroll]
        for (int i = 0; i < MR; i++)
        {
            av[i] = T(0);
            if (row0 + i < p.m && ka < p.k)
                av[i] = LD(p.a[abase + int(row0 + i) * p.a_sm + int(ka) * p.a_sk]);
        }
        GroupMemoryBarrierWithGroupSync();
        if (PREFETCH != 0 && k0 + S < khi)
            stage_load<S, NR, KM>(g, t, k0 + S, col0, pre);
        // (a last block of at most S / 2 values of k: its first S / 2 steps
        // only, the rest adding A's zeros, M278; a loop of its own, so that
        // the other blocks' loop is today's)
        if (HALF_TAIL != 0 && khi - k0 <= uint(S / 2))
        {
            [ForceUnroll]
            for (int kk = 0; kk < S / 2; kk++)
                mad_step<S, NR, MR, KM>(kk, lane, av, acc);
        }
        else
        {
            [ForceUnroll]
            for (int kk = 0; kk < S; kk++)
                mad_step<S, NR, MR, KM>(kk, lane, av, acc);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    T alpha = param(p.alpha), beta = param(p.beta);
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
            if (SPLIT != 0)
            {
                // (unscaled; float32 for f16 and bf16, whose T is float)
                ((T*)p.c)[int(z) * p.c_sb + int(row) * p.c_sm + int(col) * p.c_sn] = acc[i][j];
                continue;
            }
            T v = alpha * acc[i][j];
            if (USE_CIN != 0)  // beta == 0 must ignore Cin entirely (it may hold NaN)
                v += beta * LD(p.cin[batch * p.cin_sb + int(row) * p.cin_sm + col_offset(col, p.cin_sn, p.cin_sseg)]);
            p.c[batch * p.c_sb + int(row) * p.c_sm + col_offset(col, p.c_sn, p.c_sseg)] = STO(v);
        }
    }
}

// B stored along k (KM) or not, the layout being known only at run time.
void run_layout<let S : int, let NR : int, let MR : int>(uint t, uint lane, uint2 grp, uint z)
{
    if (p.b_sk == 1 && p.b_sn != 1)
        run<S, NR, MR, 1>(t, lane, grp, z);
    else
        run<S, NR, MR, 0>(t, lane, grp, z);
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint lane = WaveGetLaneIndex();
#if defined(L_l8)
    run_layout<8, 4, 8>(tid.x, lane, gid.xy, gid.z);
#elif defined(L_l16)
#if !defined(T_f64)
    if (TILE == 1)
        run_layout<16, 2, 8>(tid.x, lane, gid.xy, gid.z);
    else if (TILE == 2)
        run_layout<16, 1, 16>(tid.x, lane, gid.xy, gid.z);
    else
#endif
        run_layout<16, 4, 4>(tid.x, lane, gid.xy, gid.z);
#elif defined(T_f64)
    run_layout<32, 2, 8>(tid.x, lane, gid.xy, gid.z);
#else
    run_layout<32, 4, 8>(tid.x, lane, gid.xy, gid.z);
#endif
}
