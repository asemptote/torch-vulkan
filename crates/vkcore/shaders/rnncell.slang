// axis T: f32=float f64=double f16=float bf16=float
//
// PyTorch's fused RNN cells, which its LSTM and GRU layers call at every
// time step on every device but the CPU, in one launch each (#128,
// tts_angular): they were a dozen element-wise launches through a Python
// composite (python/torch_vulkan/_kernels.py, kept as the fallback). One
// thread per (row, hidden unit) of [B, H]; the gates are [B, G H] with G
// blocks of H (LSTM: i, f, g, o; GRU: r, z, n), the biases [G H].
//
// PHASE 0, LSTM (_thnn_fused_lstm_cell):
//   x_k = ((ig_k + hg_k) + bi_k) + bh_k   (no biases: ig_k + hg_k)
//   i, f, o = sigmoid(x_i, x_f, x_o), g = tanh(x_g)
//   cy = f cx + i g, hy = o tanh(cy), workspace [B, 4H] = i, f, g, o
// PHASE 1, its backward (_thnn_fused_lstm_cell_backward_impl), from
//   grad_hy and grad_cy (either may be absent), cx, cy and the workspace:
//   gcy = grad_cy + grad_hy o (1 - tanh(cy)^2), go = grad_hy tanh(cy) o (1 - o)
//   grad_gates = gcy g i (1 - i), gcy cx f (1 - f), gcy i (1 - g^2), go
//   grad_cx = gcy f
// PHASE 2, GRU (_thnn_fused_gru_cell), the biases added to each side first:
//   r = sigmoid(ir + hr), z = sigmoid(iz + hz), n = tanh(in + r hn)
//   hy = n + z (hx - n), workspace [B, 5H] = r, z, n, hx, hn
// PHASE 3, its backward (_thnn_fused_gru_cell_backward):
//   gn = grad_hy (1 - z) (1 - n^2), gz = grad_hy (hx - n) z (1 - z),
//   gr = gn hn r (1 - r); grad_input = gr, gz, gn; grad_hidden = gr, gz, gn r;
//   grad_hx = grad_hy z
// (the biases' gradients are sums over the rows, csrc/rnn.cpp's)
//
// Each operation in the composite's order, so float32 and float64 give the
// composite's bits (the shaders are compiled with -fp-mode precise: no fused
// multiply-adds). f16 and bf16 compute in float32 and round once at each
// store, as CUDA's fused cells do, where the composite rounded after every
// operation.

#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
typedef S16 S;
#define LD(v) load16(v)
#define ST(v) store16(v)
#else
typedef T S;
#define LD(v) (v)
#define ST(v) (v)
#endif
#include "_fmath.slang"

struct Params
{
    S* a;       // 0   fwd: input gates [B, G H]; bwd: grad_hy [B, H]
    S* b;       // 8   fwd: hidden gates [B, G H]; LSTM bwd: grad_cy [B, H]
    S* c;       // 16  LSTM: cx [B, H]; GRU fwd: hx [B, H]
    S* bi;      // 24  input bias [G H] (HAS_BIAS)
    S* bh;      // 32  hidden bias [G H] (HAS_BIAS)
    S* ws;      // 40  workspace: written by fwd, read by bwd
    S* y0;      // 48  fwd: hy [B, H]; bwd: grad gates [B, G H] (GRU: grad_input)
    S* y1;      // 56  LSTM fwd: cy [B, H]; LSTM bwd: grad_cx; GRU bwd: grad_hidden [B, 3H]
    S* y2;      // 64  LSTM bwd: cy (read); GRU bwd: grad_hx [B, H]
    uint n;     // 72  B H
    uint H;     // 76
    uint flags; // 80  HAS_BIAS 1, HAS_A 2 (LSTM bwd: grad_hy), HAS_B 4 (LSTM bwd: grad_cy)
    uint ngroups;  // 84
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int PHASE = 0;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint H = p.H;
    bool bias = (p.flags & 1u) != 0;
    for (uint t = gid.x * 256 + tid.x; t < p.n; t += p.ngroups * 256)
    {
        uint row = t / H, j = t - row * H;
        if (PHASE == 0)
        {
            uint g0 = row * 4 * H + j;
            T x[4];
            [ForceUnroll]
            for (uint k = 0; k < 4; k++)
            {
                T v = LD(p.a[g0 + k * H]) + LD(p.b[g0 + k * H]);
                if (bias)
                    v = (v + LD(p.bi[k * H + j])) + LD(p.bh[k * H + j]);
                x[k] = v;
            }
            T i = m_sigmoid(x[0]), f = m_sigmoid(x[1]), g = m_tanh(x[2]), o = m_sigmoid(x[3]);
            T cy = f * LD(p.c[t]) + i * g;
            p.y0[t] = ST(o * m_tanh(cy));
            p.y1[t] = ST(cy);
            p.ws[g0] = ST(i);
            p.ws[g0 + H] = ST(f);
            p.ws[g0 + 2 * H] = ST(g);
            p.ws[g0 + 3 * H] = ST(o);
        }
        else if (PHASE == 1)
        {
            uint g0 = row * 4 * H + j;
            T i = LD(p.ws[g0]), f = LD(p.ws[g0 + H]), g = LD(p.ws[g0 + 2 * H]), o = LD(p.ws[g0 + 3 * H]);
            T cx = LD(p.c[t]), tcy = m_tanh(LD(p.y2[t]));
            T gcy = (p.flags & 4u) != 0 ? LD(p.b[t]) : T(0);
            T go = T(0);
            if ((p.flags & 2u) != 0)
            {
                T ghy = LD(p.a[t]);
                gcy = gcy + (ghy * o) * (T(1) - tcy * tcy);
                go = ((ghy * tcy) * o) * (T(1) - o);
            }
            p.y0[g0] = ST(((gcy * g) * i) * (T(1) - i));
            p.y0[g0 + H] = ST(((gcy * cx) * f) * (T(1) - f));
            p.y0[g0 + 2 * H] = ST((gcy * i) * (T(1) - g * g));
            p.y0[g0 + 3 * H] = ST(go);
            p.y1[t] = ST(gcy * f);
        }
        else if (PHASE == 2)
        {
            uint g0 = row * 3 * H + j;
            T ig[3], hg[3];
            [ForceUnroll]
            for (uint k = 0; k < 3; k++)
            {
                ig[k] = LD(p.a[g0 + k * H]);
                hg[k] = LD(p.b[g0 + k * H]);
                if (bias)
                {
                    ig[k] = ig[k] + LD(p.bi[k * H + j]);
                    hg[k] = hg[k] + LD(p.bh[k * H + j]);
                }
            }
            T r = m_sigmoid(ig[0] + hg[0]), z = m_sigmoid(ig[1] + hg[1]);
            T nn = m_tanh(ig[2] + r * hg[2]);
            T hx = LD(p.c[t]);
            p.y0[t] = ST(nn + z * (hx - nn));
            uint w0 = row * 5 * H + j;
            p.ws[w0] = ST(r);
            p.ws[w0 + H] = ST(z);
            p.ws[w0 + 2 * H] = ST(nn);
            p.ws[w0 + 3 * H] = ST(hx);
            p.ws[w0 + 4 * H] = ST(hg[2]);
        }
        else
        {
            uint w0 = row * 5 * H + j, g0 = row * 3 * H + j;
            T r = LD(p.ws[w0]), z = LD(p.ws[w0 + H]), nn = LD(p.ws[w0 + 2 * H]);
            T hx = LD(p.ws[w0 + 3 * H]), hn = LD(p.ws[w0 + 4 * H]);
            T ghy = LD(p.a[t]);
            T gn = (ghy * (T(1) - z)) * (T(1) - nn * nn);
            T gz = ((ghy * (hx - nn)) * z) * (T(1) - z);
            T gr = ((gn * hn) * r) * (T(1) - r);
            p.y0[g0] = ST(gr);
            p.y0[g0 + H] = ST(gz);
            p.y0[g0 + 2 * H] = ST(gn);
            p.y1[g0] = ST(gr);
            p.y1[g0 + H] = ST(gz);
            p.y1[g0 + 2 * H] = ST(gn * r);
            p.y2[t] = ST(ghy * z);
        }
    }
}
