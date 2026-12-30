// axis T: f32=float f16=float bf16=float
//
// gwgrp.slang's grouped weight gradient for groups of 8 input and 8 output
// channels (ResNeXt-50's 256-channel layers), M195:
//
//   gw[g 8 + m, c, t] = sum_{n, o} gy[n, g 8 + m, o] x[n, g 8 + c, i(o, t)]
//
// gwgrp's tiles (16 or 32 rows, 144 columns) are half or more empty here. A
// workgroup of 64 invocations (8 x 8) takes group gid.y, 72 columns (c, t)
// of the group's 8 K (block gid.x: one for 3 x 3) and a piece of the
// N OH OW positions (gid.z). Per chunk of 32 positions it stages gy's 8 x 32
// block and the columns' 32 x 72 block in shared memory, position-major,
// neighbouring invocations on neighbouring positions of a column (so that
// their loads of x are neighbours; a column each, they were scattered and
// slower on the HD 530). Invocation (ty, tx) then sums all 8 rows against
// columns 4 tx .. 4 tx + 3, 32 + 4 tx .. 32 + 4 tx + 3 and 64 + tx (two
// float4 reads and one more) over positions ty, ty + 8, .. of the chunk,
// and the 8 partial sums are added in shared memory in order of ty at the
// end. Each piece's float32 sums go to out [pieces, G 8, 8 K], which the
// host adds up over the pieces in a fixed order and rounds once; 16-bit
// operands are widened as loaded, so f16 and bf16 give the f32 kernel's
// sums of their widened copies.

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
#define ST S16
#define LD(x) load16(x)
#else
#define ST float
#define LD(x) (x)
#endif

#define M 8      // rows: output channels a group
#define TX 8
#define TY 8     // positions split across ty
#define WG (TX * TY)
#define PC 32    // positions a chunk
#define CB (9 * TX)  // columns a workgroup: 8 TX as float4s, TX more
#define C4 (2 * TX)  // float4s of a position's first 8 TX columns

struct Params
{
    ST* x;      // 0: [N, G Cg, H, W]
    ST* gy;     // 8: [N, G Cog, OH, OW]
    float* out; // 16: [pieces, G Cog, Cg K]
    uint n;     // 24
    uint h, w;  // 28, 32
    uint oh, ow;// 36, 40
    uint cg, cog, groups;  // 44, 48, 52
    uint kh, kw;           // 56, 60
    int sh, sw, ph, pw;    // 64 .. 76
    int dh, dw;            // 80, 84
    uint ck;               // 88: Cg KH KW
    uint per;              // 92: positions per piece (a multiple of PC)
};

[[vk::push_constant]] ConstantBuffer<Params> p;

groupshared float4 cs4[PC * C4];  // columns 0 .. 8 TX - 1 of each position
groupshared float cs1[PC * TX];   // columns 8 TX .. 9 TX - 1
groupshared float4 gs4[PC * M / 4];
groupshared int pn[PC], ph0[PC], pw0[PC], po[PC];
groupshared int tc[CB], tkh[CB], tkw[CB];  // the block's columns: (c, kh, kw); c < 0 past Cg K

void put_col(int j, uint c, float v)
{
    if (c < 8 * TX)
        cs4[j * C4 + int(c / 4)][c % 4] = v;
    else
        cs1[j * TX + int(c - 8 * TX)] = v;
}

[shader("compute")]
[numthreads(WG, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x, tx = t % TX, ty = t / TX;
    uint grp = gid.y, col0 = gid.x * CB;
    uint npos = p.n * p.oh * p.ow, ohw = p.oh * p.ow;
    uint q0 = gid.z * p.per, q1 = min(q0 + p.per, npos);
    uint C = p.groups * p.cg, Co = p.groups * p.cog;

    // The block's columns, decoded once.
    for (uint cl = t; cl < CB; cl += WG)
    {
        uint col = col0 + cl, k = p.kh * p.kw;
        uint r = col % k;
        tc[cl] = col < p.ck ? int(col / k) : -1;
        tkh[cl] = int(r / p.kw);
        tkw[cl] = int(r % p.kw);
    }

    float acc[M][9];
    [ForceUnroll]
    for (int i = 0; i < M; i++)
        [ForceUnroll]
        for (int k = 0; k < 9; k++)
            acc[i][k] = 0.0;

    for (uint q = q0; q < q1; q += PC)
    {
        if (t < PC)
        {
            uint qq = q + t;
            uint n = qq / ohw, o = qq % ohw;
            pn[t] = qq < q1 ? int(n) : -1;
            po[t] = int(o);
            ph0[t] = int(o / p.ow) * p.sh - p.ph;
            pw0[t] = int(o % p.ow) * p.sw - p.pw;
        }
        GroupMemoryBarrierWithGroupSync();
        // gy's block, position-major
        for (uint e = t; e < PC * M; e += WG)
        {
            uint j = e / M, m = e % M;
            float v = 0.0;
            if (m < p.cog && pn[j] >= 0)
                v = LD(p.gy[(int(uint(pn[j]) * Co + grp * p.cog + m)) * int(ohw) + po[j]]);
            gs4[e / 4][e % 4] = v;
        }
        // the columns' block, neighbouring invocations on neighbouring positions
        for (uint e = t; e < PC * CB; e += WG)
        {
            int j = int(e % PC);
            uint cl = e / PC;
            float v = 0.0;
            int c = tc[cl], ih = ph0[j] + tkh[cl] * p.dh, iw = pw0[j] + tkw[cl] * p.dw;
            if (c >= 0 && pn[j] >= 0 && ih >= 0 && ih < int(p.h) && iw >= 0 && iw < int(p.w))
                v = LD(p.x[((pn[j] * int(C) + int(grp * p.cg) + c) * int(p.h) + ih) * int(p.w) + iw]);
            put_col(j, cl, v);
        }
        GroupMemoryBarrierWithGroupSync();
        for (int j = int(ty); j < PC; j += TY)
        {
            float a[M], b[9];
            [ForceUnroll]
            for (int i = 0; i < M; i += 4)
            {
                float4 v = gs4[(j * M + i) / 4];
                a[i] = v.x; a[i + 1] = v.y; a[i + 2] = v.z; a[i + 3] = v.w;
            }
            float4 b0 = cs4[j * C4 + int(tx)], b1 = cs4[j * C4 + TX + int(tx)];
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
            b[8] = cs1[j * TX + int(tx)];
            [ForceUnroll]
            for (int i = 0; i < M; i++)
                [ForceUnroll]
                for (int k = 0; k < 9; k++)
                    acc[i][k] += a[i] * b[k];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // This invocation's columns: 4 tx .. 4 tx + 3, 4 TX + 4 tx .., 8 TX + tx.
    uint cols[9];
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        cols[k] = 4 * tx + uint(k);
        cols[4 + k] = 4 * TX + 4 * tx + uint(k);
    }
    cols[8] = 8 * TX + tx;

    // The TY partial sums, added in order of ty (cs4 reused: M CB floats).
    [ForceUnroll]
    for (uint r = 0; r < TY; r++)
    {
        if (ty == r)
        {
            [ForceUnroll]
            for (int i = 0; i < M; i++)
                [ForceUnroll]
                for (int k = 0; k < 9; k++)
                {
                    uint e = uint(i) * CB + cols[k];
                    float prev = r == 0 ? 0.0 : cs4[e / 4][e % 4];
                    cs4[e / 4][e % 4] = r == 0 ? acc[i][k] : prev + acc[i][k];
                }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (ty != TY - 1)
        return;

    float* ob = p.out + int((gid.z * Co + grp * p.cog) * p.ck);
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        if (uint(i) >= p.cog)
            continue;
        [ForceUnroll]
        for (int k = 0; k < 9; k++)
        {
            uint col = col0 + cols[k];
            uint e = uint(i) * CB + cols[k];
            if (col < p.ck)
                ob[int(uint(i) * p.ck + col)] = cs4[e / 4][e % 4];
        }
    }
}
