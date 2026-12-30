// axis T: f32=float f64=double f16=float bf16=float
//
// Fused LSTM and GRU cells (aten::_thnn_fused_lstm_cell, _thnn_fused_gru_cell
// and their backward), which PyTorch's nn.LSTM, nn.GRU, LSTMCell and GRUCell
// call once per time step on every device but the CPU. One thread per (row
// b, hidden unit j) of the [B, H] state, over n = B H; the gates are [B, kH]
// with gate q of unit j at column q H + j (k = 4 for LSTM: i, f, g, o; 3 for
// GRU: r, z, n). The formulas are CUDA's kernels' (aten/src/ATen/native/cuda/
// RNN.cu), which the composed version these replace followed too. OP:
//   RNN_LSTM_FORWARD   a = input gates, b = hidden gates, c = cx, bias1/2
//                      (HAS_BIAS): gates = a + b + bias1 + bias2;
//                      i, f, o = sigmoid, g = tanh; cy = f cx + i g,
//                      hy = o tanh(cy). out0 = hy, out1 = cy,
//                      ws = [i, f, g, o] (the workspace saved for backward)
//   RNN_LSTM_BACKWARD  a = grad_hy (HAS_A), b = grad_cy (HAS_B), c = cx,
//                      d = cy, ws: gcy = grad_cy + grad_hy o (1 - tanh(cy)^2),
//                      out0 = grad_gates [B, 4H], out1 = grad_cx = gcy f
//   RNN_GRU_FORWARD    a = input gates, b = hidden gates, c = hx, bias1/2:
//                      r = sigmoid(ir + hr), z = sigmoid(iz + hz),
//                      n = tanh(in + r hn), hy = n + z (hx - n) (biases
//                      added to each side first). out0 = hy,
//                      ws = [r, z, n, hx, hn] [B, 5H]
//   RNN_GRU_BACKWARD   a = grad_hy, ws: out0 = grad_input_gates [B, 3H],
//                      out1 = grad_hidden_gates [B, 3H], out2 = grad_hx
// (The bias gradients are the host's sums of the gate gradients over B.)
// All tensors contiguous; the biases [kH].
//
// f16 and bf16: the tensors are 16-bit, read as float32 and each output
// rounded once (_store16.slang); the arithmetic is the float32 kernel's
// (CUDA's accscalar_t), so cy and the activations feed the outputs
// unrounded.

#if defined(T_f16) || defined(T_bf16)
#define T_f32 1
#include "_store16.slang"
typedef S16 X;
#define LOAD(v) load16(v)
#define STORE(v) store16(v)
#else
typedef T X;
#define LOAD(v) (v)
#define STORE(v) (v)
#endif

#include "_fmath.slang"
#include "opcodes.slang"

struct Params
{
    X* a;        // 0
    X* b;        // 8
    X* c;        // 16
    X* d;        // 24
    X* bias1;    // 32
    X* bias2;    // 40
    X* ws;       // 48
    X* out0;     // 56
    X* out1;     // 64
    X* out2;     // 72
    uint n;      // 80  B H
    uint h;      // 84  H
    uint stride; // 88  grid stride (vkt_grid_1d)
    uint _pad;   // 92
};

[[vk::push_constant]] ConstantBuffer<Params> p;

[vk::constant_id(0)] const int OP = RNN_LSTM_FORWARD;
[vk::constant_id(1)] const int HAS_BIAS = 0;  // forward: bias1 and bias2
[vk::constant_id(2)] const int HAS_A = 1;     // LSTM backward: grad_hy given
[vk::constant_id(3)] const int HAS_B = 1;     // LSTM backward: grad_cy given

T one() { return T(1); }

void lstm_forward(uint i, uint row, uint j)
{
    uint h = p.h, g0 = row * 4u * h + j;
    T gate[4];
    [ForceUnroll]
    for (uint q = 0; q < 4; ++q)
    {
        uint at = g0 + q * h;
        T v = LOAD(p.a[at]) + LOAD(p.b[at]);
        if (HAS_BIAS != 0)
            v = v + LOAD(p.bias1[q * h + j]) + LOAD(p.bias2[q * h + j]);
        gate[q] = v;
    }
    T ig = m_sigmoid(gate[0]), fg = m_sigmoid(gate[1]), cg = m_tanh_cr(gate[2]), og = m_sigmoid(gate[3]);
    T cy = fg * LOAD(p.c[i]) + ig * cg;
    T hy = og * m_tanh_cr(cy);
    p.out0[i] = STORE(hy);
    p.out1[i] = STORE(cy);
    p.ws[g0] = STORE(ig);
    p.ws[g0 + h] = STORE(fg);
    p.ws[g0 + 2u * h] = STORE(cg);
    p.ws[g0 + 3u * h] = STORE(og);
}

void lstm_backward(uint i, uint row, uint j)
{
    uint h = p.h, g0 = row * 4u * h + j;
    T ig = LOAD(p.ws[g0]), fg = LOAD(p.ws[g0 + h]), cg = LOAD(p.ws[g0 + 2u * h]), og = LOAD(p.ws[g0 + 3u * h]);
    T cx = LOAD(p.c[i]);
    T tcy = m_tanh_cr(LOAD(p.d[i]));
    T gcy = HAS_B != 0 ? LOAD(p.b[i]) : T(0);
    T go = T(0);
    if (HAS_A != 0)
    {
        T ghy = LOAD(p.a[i]);
        gcy = gcy + ghy * og * (one() - tcy * tcy);
        go = ghy * tcy * og * (one() - og);
    }
    p.out0[g0] = STORE(gcy * cg * ig * (one() - ig));
    p.out0[g0 + h] = STORE(gcy * cx * fg * (one() - fg));
    p.out0[g0 + 2u * h] = STORE(gcy * ig * (one() - cg * cg));
    p.out0[g0 + 3u * h] = STORE(go);
    p.out1[i] = STORE(gcy * fg);
}

void gru_forward(uint i, uint row, uint j)
{
    uint h = p.h, g0 = row * 3u * h + j;
    T in_[3], hid[3];
    [ForceUnroll]
    for (uint q = 0; q < 3; ++q)
    {
        uint at = g0 + q * h;
        in_[q] = LOAD(p.a[at]);
        hid[q] = LOAD(p.b[at]);
        if (HAS_BIAS != 0)
        {
            in_[q] = in_[q] + LOAD(p.bias1[q * h + j]);
            hid[q] = hid[q] + LOAD(p.bias2[q * h + j]);
        }
    }
    T r = m_sigmoid(in_[0] + hid[0]);
    T z = m_sigmoid(in_[1] + hid[1]);
    T ng = m_tanh_cr(in_[2] + r * hid[2]);
    T hx = LOAD(p.c[i]);
    p.out0[i] = STORE(ng + z * (hx - ng));
    uint w0 = row * 5u * h + j;
    p.ws[w0] = STORE(r);
    p.ws[w0 + h] = STORE(z);
    p.ws[w0 + 2u * h] = STORE(ng);
    p.ws[w0 + 3u * h] = STORE(hx);
    p.ws[w0 + 4u * h] = STORE(hid[2]);
}

void gru_backward(uint i, uint row, uint j)
{
    uint h = p.h, w0 = row * 5u * h + j, g0 = row * 3u * h + j;
    T r = LOAD(p.ws[w0]), z = LOAD(p.ws[w0 + h]), ng = LOAD(p.ws[w0 + 2u * h]);
    T hx = LOAD(p.ws[w0 + 3u * h]), hn = LOAD(p.ws[w0 + 4u * h]);
    T ghy = LOAD(p.a[i]);
    T gn = ghy * (one() - z) * (one() - ng * ng);
    T gz = ghy * (hx - ng) * z * (one() - z);
    T gr = gn * hn * r * (one() - r);
    p.out0[g0] = STORE(gr);
    p.out0[g0 + h] = STORE(gz);
    p.out0[g0 + 2u * h] = STORE(gn);
    p.out1[g0] = STORE(gr);
    p.out1[g0 + h] = STORE(gz);
    p.out1[g0 + 2u * h] = STORE(gn * r);
    p.out2[i] = STORE(ghy * z);
}

[numthreads(64, 1, 1)]  // (vkt_grid_1d's workgroup size)
void main(uint3 gid: SV_DispatchThreadID)
{
    for (uint i = gid.x; i < p.n; i += p.stride)
    {
        uint row = i / p.h, j = i - row * p.h;
        if (OP == RNN_LSTM_FORWARD)
            lstm_forward(i, row, j);
        else if (OP == RNN_LSTM_BACKWARD)
            lstm_backward(i, row, j);
        else if (OP == RNN_GRU_FORWARD)
            gru_forward(i, row, j);
        else
            gru_backward(i, row, j);
    }
}
