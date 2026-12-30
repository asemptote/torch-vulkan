// axis T: f32=float f16=float bf16=float
// axis M: m4=int m8=int s8=int
//
// The weight's gradient of a 2-D grouped convolution with up to 32 input
// and output channels a group, as a product per group over the output
// positions with the im2col columns built in shared memory (M194, M195):
//
//   gw[g Cog + m, c, t] = sum_{n, o} gy[n, g Cog + m, o] x[n, g Cg + c, i(o, t)]
//
// A workgroup of 64 invocations (TX x TY) takes group gid.y, CB = 9 TX
// columns (c, t) of the group's Cg K (block gid.x) and a piece of the
// N OH OW positions (gid.z). Per chunk of PC positions it stages gy's
// RW x PC block and the columns' PC x CB block (zeros outside the input) in
// shared memory, position-major, so that an invocation reads its rows and 8
// of its 9 columns as float4s; then sums M rows against 9 columns per
// position: M 9 float32 multiply-adds per M / 4 + 3 shared-memory reads.
//
// - m4, m8: TX 16, TY 4; invocation (ty, tx) takes rows ty M .. (16 or 32
//   rows: up to 16 or 32 output channels a group) and every position.
// - s8 (8 rows, 72 columns: 8 channels a group and 3 x 3 taps): TX 8, TY 8;
//   every invocation takes all 8 rows and positions ty, ty + 8, .. of each
//   chunk, and the 8 partial sums are added in shared memory in order of ty
//   at the end (M195).
//
// Each piece's sums (float32 for every T) go to out [pieces, G Cog, Cg K],
// which the host adds up over the pieces in a fixed order and rounds once.
// 16-bit operands are widened as loaded (_store16.slang), so f16 and bf16
// give the f32 kernel's sums of their widened copies.

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
#define ST S16
#define LD(x) load16(x)
#else
#define ST float
#define LD(x) (x)
#endif

#if defined(M_s8)
#define M 8
#define TX 8
#define TY 8
#define RW 8   // rows staged
#define PS 8   // positions split across ty
#define PC 32
#elif defined(M_m8)
#define M 8
#define TX 16
#define TY 4
#define RW 32
#define PS 1
#define PC 16
#else
#define M 4
#define TX 16
#define TY 4
#define RW 16
#define PS 1
#define PC 16
#endif
#define WG (TX * TY)
#define CB (9 * TX)  // columns per workgroup: 8 TX as float4s, TX more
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
    uint per;              // 92: positions per piece
};

[[vk::push_constant]] ConstantBuffer<Params> p;

groupshared float4 cs4[PC * C4];  // columns 0 .. 8 TX - 1 of each position
groupshared float cs1[PC * TX];   // columns 8 TX .. 9 TX - 1
groupshared float4 gs4[PC * RW / 4];
groupshared int pn[PC], ph0[PC], pw0[PC], po[PC];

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
    uint rb = PS == 1 ? ty * M : 0u;  // this invocation's first row

    // The columns this invocation stages (t, t + WG, t + 2 WG of the
    // block): (c, kh, kw), decoded once.
    int sc[3], skh[3], skw[3];
    [ForceUnroll]
    for (int s = 0; s < 3; s++)
    {
        uint cl = t + uint(s) * WG, col = col0 + cl;
        uint k = p.kh * p.kw;
        uint c = col / k, r = col % k;
        sc[s] = (cl < CB && col < p.ck) ? int(c) : -1;
        skh[s] = int(r / p.kw);
        skw[s] = int(r % p.kw);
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
        // gy's block, position-major: rows m < Cog of this group
        for (uint e = t; e < PC * RW; e += WG)
        {
            uint j = e / RW, m = e % RW;
            float v = 0.0;
            if (m < p.cog && pn[j] >= 0)
                v = LD(p.gy[(int(uint(pn[j]) * Co + grp * p.cog + m)) * int(ohw) + po[j]]);
            gs4[e / 4][e % 4] = v;
        }
        // the columns' block
        [ForceUnroll]
        for (int s = 0; s < 3; s++)
        {
            uint cl = t + uint(s) * WG;
            if (cl >= CB)
                continue;
            for (int j = 0; j < PC; j++)
            {
                float v = 0.0;
                int ih = ph0[j] + skh[s] * p.dh, iw = pw0[j] + skw[s] * p.dw;
                if (sc[s] >= 0 && pn[j] >= 0 && ih >= 0 && ih < int(p.h) && iw >= 0 && iw < int(p.w))
                    v = LD(p.x[((pn[j] * int(C) + int(grp * p.cg) + sc[s]) * int(p.h) + ih) * int(p.w) + iw]);
                put_col(j, cl, v);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (int j = int(PS == 1 ? 0u : ty); j < PC; j += PS)
        {
            float a[M], b[9];
            [ForceUnroll]
            for (int i = 0; i < M; i += 4)
            {
                float4 v = gs4[(j * RW + int(rb) + i) / 4];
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

#if PS > 1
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
    [ForceUnroll]
    for (int i = 0; i < M; i++)
        [ForceUnroll]
        for (int k = 0; k < 9; k++)
        {
            uint e = uint(i) * CB + cols[k];
            acc[i][k] = cs4[e / 4][e % 4];
        }
#endif

    float* ob = p.out + int((gid.z * Co + grp * p.cog) * p.ck);
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        uint m = rb + uint(i);
        if (m >= p.cog)
            continue;
        [ForceUnroll]
        for (int k = 0; k < 9; k++)
        {
            uint col = col0 + cols[k];
            if (col < p.ck)
                ob[int(m * p.ck + col)] = acc[i][k];
        }
    }
}
