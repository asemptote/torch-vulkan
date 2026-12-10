// axis S: b2=uint16_t b4=uint b8=uint2
// (8-byte elements as two words: no 64-bit integers, which Mali GPUs lack)
//
// im2col of a 2-D convolution's input into the rows the convolutions'
// products read (csrc/convolution.cpp conv_forward), by element size (any
// dtype; zero bits are zero in each):
//   out[r rs + n L + oh OW + ow] = x[n, c, oh sh - ph + kh dh, ow sw - pw + kw dw]
//   (0 outside x), r = (c KH + kh) KW + kw, L = OH OW.
// One workgroup per plane (r, n) at a time, its threads along the plane's
// L outputs (several planes for L <= 128): contiguous writes, and (oh, ow)
// stepped without a division per element. The padding is read as zeros,
// not copied first. The generic strided copy this replaces (copy8.slang
// over a 6-dim view of the padded input) took up to 6 divisions per
// element (M90).

struct Params
{
    S* x;          // 0
    S* out;        // 8
    uint planes;   // 16  C KH KW N
    uint ngroups;  // 20
    uint N;        // 24
    uint H;        // 28
    uint W;        // 32
    uint OH;       // 36
    uint OW;       // 40
    uint KH;       // 44
    uint KW;       // 48
    uint sh;       // 52  stride
    uint sw;       // 56
    uint dh;       // 60  dilation
    uint dw;       // 64
    int ph;        // 68  padding
    int pw;        // 72
    uint rs;       // 76  out's row stride (elements)
    uint xsn;      // 80  x's strides (elements)
    uint xsc;      // 84
    uint xsh;      // 88
    uint xsw;      // 92
};

[[vk::push_constant]] ConstantBuffer<Params> p;

static const uint G = 256;

[shader("compute")]
[numthreads(G, 1, 1)]
void main(uint3 tid3: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint tid = tid3.x;
    uint L = p.OH * p.OW;
    // Planes of up to G / 2 outputs: P = G / L planes per workgroup, L
    // threads each (one output); otherwise one plane, G threads along it.
    uint P = L <= G / 2 ? G / L : 1u, T = P > 1 ? L : G;
    uint q = tid / T, j0 = tid - q * T;
    // (T / OW rows and T % OW positions per step)
    uint doh = T / p.OW, dow = T - doh * p.OW;
    uint oh0 = j0 / p.OW, ow0 = j0 - oh0 * p.OW;
    for (uint first = gid.x * P; first < p.planes; first += p.ngroups * P)  // uniform per workgroup
    {
        uint plane = first + q;
        if (q >= P || plane >= p.planes)
            continue;
        uint r = plane / p.N, n = plane - r * p.N;
        uint t = r / p.KW, kw = r - t * p.KW;
        uint c = t / p.KH, kh = t - c * p.KH;
        int ih0 = int(kh * p.dh) - p.ph, iw0 = int(kw * p.dw) - p.pw;
        uint xbase = n * p.xsn + c * p.xsc;
        uint obase = r * p.rs + n * L;
        uint oh = oh0, ow = ow0;
        for (uint j = j0; j < L; j += T)
        {
            int ih = int(oh * p.sh) + ih0, iw = int(ow * p.sw) + iw0;
            bool inside = ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W);
            S v = S(0);
            if (inside)
                v = p.x[xbase + uint(ih) * p.xsh + uint(iw) * p.xsw];
            p.out[obase + j] = v;
            ow += dow;
            oh += doh;
            uint wrap = select(ow >= p.OW, 1u, 0u);
            ow -= wrap * p.OW;
            oh += wrap;
        }
    }
}
