// axis S: b2=uint16_t b4=uint b8=uint2
// (8-byte elements as two words: no 64-bit integers, which Mali GPUs lack)
//
// im2col of a 2-D convolution's input into the rows the convolutions'
// products read (csrc/convolution.cpp conv_forward), by element size (any
// dtype; zero bits are zero in each):
//   out[r rs + n L + oh OW + ow] = x[n, c, oh sh - ph + kh dh, ow sw - pw + kw dw]
//   (0 outside x), r = (c KH + kh) KW + kw, L = OH OW.
// One thread per output position (c, n, oh, ow) and chunk of taps (kh, kw):
// its position found once (the divisions), then a read and a write per tap,
// the writes of one tap contiguous along the threads (M272). The taps come
// in chunks (the chunk count, taps / chunk, past 1 only for few positions)
// so small inputs with large kernels still fill the GPU. The padding is read
// as zeros, not copied first. (M90's kernel, a workgroup per plane (r, n),
// took as long as a copy twice the rows' size: a division chain per plane,
// and planes of 196 or 49 outputs a workgroup each.)

struct Params
{
    S* x;          // 0
    S* out;        // 8
    uint items;    // 16  C N L chunks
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
    uint CN;       // 96  C N
    uint chunk;    // 100 taps per item
};

[[vk::push_constant]] ConstantBuffer<Params> p;

static const uint G = 256;

[shader("compute")]
[numthreads(G, 1, 1)]
void main(uint3 tid3: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint L = p.OH * p.OW, taps = p.KH * p.KW;
    for (uint g = gid.x * G + tid3.x; g < p.items; g += p.ngroups * G)
    {
        uint q = g / L, l = g - q * L;
        uint s = q / p.CN, cn = q - s * p.CN;
        uint c = cn / p.N, n = cn - c * p.N;
        uint oh = l / p.OW, ow = l - oh * p.OW;
        int ihb = int(oh * p.sh) - p.ph, iwb = int(ow * p.sw) - p.pw;
        uint xbase = n * p.xsn + c * p.xsc;
        uint t0 = s * p.chunk, t1 = min(t0 + p.chunk, taps);
        uint kh = t0 / p.KW, kw = t0 - kh * p.KW;
        uint o = (c * taps + t0) * p.rs + n * L + l;
        for (uint t = t0; t < t1; t++)
        {
            int ih = ihb + int(kh * p.dh), iw = iwb + int(kw * p.dw);
            bool inside = ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W);
            S v = S(0);
            if (inside)
                v = p.x[xbase + uint(ih) * p.xsh + uint(iw) * p.xsw];
            p.out[o] = v;
            o += p.rs;
            kw++;
            uint wrap = select(kw == p.KW, 1u, 0u);
            kw -= wrap * p.KW;
            kh += wrap;
        }
    }
}
