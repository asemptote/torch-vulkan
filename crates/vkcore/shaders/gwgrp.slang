// axis T: f32=float f16=float bf16=float
// axis M: m4=int m8=int
//
// The weight's gradient of a 2-D grouped convolution with up to 32 input
// and output channels a group, more than 8 of either (ResNeXt's 3 x 3
// layers of 16 and 32), as a product per group over the output positions
// with the im2col columns built in shared memory (M194):
//
//   gw[g Cog + m, c, t] = sum_{n, o} gy[n, g Cog + m, o] x[n, g Cg + c, i(o, t)]
//
// A workgroup (64 invocations: 4 x 16) takes group gid.y, 144 columns
// (c, t) of the group's Cg K (block gid.x) and a piece of the N OH OW
// positions (gid.z). Per chunk of PC positions it stages gy's Cog x PC block
// and the columns' PC x 144 block (zeros outside the input) in shared memory;
// invocation (ty, tx) then sums rows ty M .. ty M + M - 1 against columns
// tx 9 .. tx 9 + 8: M 9 float32 multiply-adds per M + 9 shared-memory
// reads. Each piece's sums (float32 for every T) go to out [pieces, G Cog,
// Cg K], which the host adds up over the pieces in a fixed order and rounds
// once. 16-bit operands are widened as loaded (_store16.slang), so f16 and
// bf16 give the f32 kernel's sums of their widened copies.

#if defined(T_f16) || defined(T_bf16)
#include "_store16.slang"
#define ST S16
#define LD(x) load16(x)
#else
#define ST float
#define LD(x) (x)
#endif

#if defined(M_m8)
#define M 8
#else
#define M 4
#endif
#define TX 16
#define TY 4
#define TN 9
#define CB (TX * TN)  // columns per workgroup
#define PC 16         // positions per chunk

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

groupshared float cs[PC * CB];
groupshared float gs[TY * M * PC];
groupshared int pn[PC], ph0[PC], pw0[PC], po[PC];

[shader("compute")]
[numthreads(TX * TY, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint t = tid.x, tx = t % TX, ty = t / TX;
    uint grp = gid.y, col0 = gid.x * CB;
    uint npos = p.n * p.oh * p.ow, ohw = p.oh * p.ow;
    uint q0 = gid.z * p.per, q1 = min(q0 + p.per, npos);
    uint C = p.groups * p.cg, Co = p.groups * p.cog;

    // The columns this invocation stages (t, t + 64, t + 128 of the block):
    // (c, kh, kw), decoded once.
    int sc[3], skh[3], skw[3];
    [ForceUnroll]
    for (int s = 0; s < 3; s++)
    {
        uint col = col0 + t + uint(s) * (TX * TY);
        uint k = p.kh * p.kw;
        uint c = col / k, r = col % k;
        sc[s] = (t + uint(s) * (TX * TY) < CB && col < p.ck) ? int(c) : -1;
        skh[s] = int(r / p.kw);
        skw[s] = int(r % p.kw);
    }

    float acc[M][TN];
    [ForceUnroll]
    for (int i = 0; i < M; i++)
        [ForceUnroll]
        for (int j = 0; j < TN; j++)
            acc[i][j] = 0.0;

    for (uint q = q0; q < q1; q += PC)
    {
        if (t < PC)
        {
            uint qq = q + t;
            int valid = qq < q1 ? 1 : 0;
            uint n = qq / ohw, o = qq % ohw;
            pn[t] = valid != 0 ? int(n) : -1;
            po[t] = int(o);
            ph0[t] = int(o / p.ow) * p.sh - p.ph;
            pw0[t] = int(o % p.ow) * p.sw - p.pw;
        }
        GroupMemoryBarrierWithGroupSync();
        // gy's block: rows m < Cog of this group, PC positions
        for (uint e = t; e < TY * M * PC; e += TX * TY)
        {
            uint m = e / PC, j = e % PC;
            float v = 0.0;
            if (m < p.cog && pn[j] >= 0)
                v = LD(p.gy[(int(uint(pn[j]) * Co + grp * p.cog + m)) * int(ohw) + po[j]]);
            gs[e] = v;
        }
        // the columns' block
        [ForceUnroll]
        for (int s = 0; s < 3; s++)
        {
            uint c = t + uint(s) * (TX * TY);
            if (c >= CB)
                continue;
            for (int j = 0; j < PC; j++)
            {
                float v = 0.0;
                int ih = ph0[j] + skh[s] * p.dh, iw = pw0[j] + skw[s] * p.dw;
                if (sc[s] >= 0 && pn[j] >= 0 && ih >= 0 && ih < int(p.h) && iw >= 0 && iw < int(p.w))
                    v = LD(p.x[((pn[j] * int(C) + int(grp * p.cg) + sc[s]) * int(p.h) + ih) * int(p.w) + iw]);
                cs[j * CB + int(c)] = v;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (int j = 0; j < PC; j++)
        {
            float a[M], b[TN];
            [ForceUnroll]
            for (int i = 0; i < M; i++)
                a[i] = gs[(ty * M + uint(i)) * PC + uint(j)];
            [ForceUnroll]
            for (int k = 0; k < TN; k++)
                b[k] = cs[j * CB + int(tx * TN) + k];
            [ForceUnroll]
            for (int i = 0; i < M; i++)
                [ForceUnroll]
                for (int k = 0; k < TN; k++)
                    acc[i][k] += a[i] * b[k];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float* ob = p.out + int((gid.z * Co + grp * p.cog) * p.ck);
    [ForceUnroll]
    for (int i = 0; i < M; i++)
    {
        uint m = ty * M + uint(i);
        if (m >= p.cog)
            continue;
        [ForceUnroll]
        for (int k = 0; k < TN; k++)
        {
            uint col = col0 + tx * TN + uint(k);
            if (col < p.ck)
                ob[int(m * p.ck + col)] = acc[i][k];
        }
    }
}
