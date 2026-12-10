// PyTorch's fused RNN cells for device "vk": _thnn_fused_lstm_cell,
// _thnn_fused_gru_cell and their backwards, which its LSTM and GRU layers
// call at every time step on every device but the CPU. Each is one launch of
// shaders/rnncell.slang (#128: tts_angular's LSTM stack spent most of its
// time in the dozen element-wise launches per step of the Python composite
// these replace). Where the kernel does not apply (another dtype, gates not
// [B, G H], 32-bit offsets passed), the composite's own at:: ops.

#include "vk.h"

#include <torch/library.h>

#include <optional>
#include <tuple>

namespace vk {
namespace {

struct RnnCellParams {
  uint64_t a, b, c, bi, bh, ws, y0, y1, y2;
  uint32_t n, H, flags, ngroups;
};
static_assert(sizeof(RnnCellParams) == 88, "must match shaders/rnncell.slang");

bool has(const std::optional<at::Tensor>& t) {
  return t.has_value() && t->defined();
}

// rnncell's dtype label for t, or nullptr.
const char* cell_label(const at::Tensor& t) {
  switch (t.scalar_type()) {
    case at::kFloat:
      return "f32";
    case at::kDouble:
      return dtype_label(at::kDouble);
    case at::kHalf:
    case at::kBFloat16:
      return storage_label(t.scalar_type());
    default:
      return nullptr;
  }
}

// Whether rnncell takes these tensors: on "vk", of one dtype it has, [B, G H]
// gates and [B, H] states (`states`), [G H] biases, offsets within 32 bits.
bool cell_usable(const at::Tensor& gates, int64_t G, std::initializer_list<const at::Tensor*> states,
                 std::initializer_list<const at::Tensor*> biases) {
  if (!is_vk(gates) || cell_label(gates) == nullptr || gates.dim() != 2 || gates.size(1) % G != 0) return false;
  int64_t B = gates.size(0), H = gates.size(1) / G;
  if (B == 0 || H == 0 || B * G * H > (int64_t(1) << 31) - 1) return false;
  for (const at::Tensor* s : states) {
    if (!is_vk(*s) || s->scalar_type() != gates.scalar_type() || s->dim() != 2 || s->size(0) != B ||
        s->size(1) != H) {
      return false;
    }
  }
  for (const at::Tensor* b : biases) {
    if (!is_vk(*b) || b->scalar_type() != gates.scalar_type() || b->dim() != 1 || b->size(0) != G * H) return false;
  }
  return true;
}

void cell_dispatch(uint32_t phase, const at::Tensor& like, RnnCellParams& p, int64_t B, int64_t H) {
  int64_t n = B * H;
  p.n = static_cast<uint32_t>(n);
  p.H = static_cast<uint32_t>(H);
  p.ngroups = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 65535));
  dispatch(std::string("rnncell_") + cell_label(like), {phase}, p, p.ngroups);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_lstm_cell(const at::Tensor& input_gates,
                                                                const at::Tensor& hidden_gates, const at::Tensor& cx,
                                                                const std::optional<at::Tensor>& input_bias,
                                                                const std::optional<at::Tensor>& hidden_bias) {
  bool bias = has(input_bias);
  if (bias != has(hidden_bias) || input_gates.sizes() != hidden_gates.sizes() ||
      hidden_gates.scalar_type() != input_gates.scalar_type() ||
      !(bias ? cell_usable(input_gates, 4, {&cx}, {&*input_bias, &*hidden_bias})
             : cell_usable(input_gates, 4, {&cx}, {}))) {
    at::Tensor gates = input_gates + hidden_gates;
    if (bias) gates = gates + *input_bias + *hidden_bias;
    auto chunked = gates.chunk(4, 1);
    at::Tensor i = chunked[0].sigmoid(), f = chunked[1].sigmoid(), g = chunked[2].tanh(), o = chunked[3].sigmoid();
    at::Tensor cy = f * cx + i * g;
    at::Tensor hy = o * cy.tanh();
    return {hy, cy, at::cat({i, f, g, o}, 1)};
  }
  int64_t B = input_gates.size(0), H = input_gates.size(1) / 4;
  at::Tensor ig = input_gates.contiguous(), hg = hidden_gates.contiguous(), c = cx.contiguous();
  at::Tensor hy = at::empty({B, H}, cx.options()), cy = at::empty({B, H}, cx.options());
  at::Tensor ws = at::empty({B, 4 * H}, input_gates.options());
  at::Tensor bi, bh;
  RnnCellParams p{};
  p.a = gpu_address(ig);
  p.b = gpu_address(hg);
  p.c = gpu_address(c);
  if (bias) {
    bi = input_bias->contiguous();
    bh = hidden_bias->contiguous();
    p.bi = gpu_address(bi);
    p.bh = gpu_address(bh);
  }
  p.ws = gpu_address_out(ws);
  p.y0 = gpu_address_out(hy);
  p.y1 = gpu_address_out(cy);
  p.flags = bias ? 1u : 0u;
  cell_dispatch(0, input_gates, p, B, H);
  return {hy, cy, ws};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_lstm_cell_backward(const std::optional<at::Tensor>& grad_hy,
                                                                         const std::optional<at::Tensor>& grad_cy,
                                                                         const at::Tensor& cx, const at::Tensor& cy,
                                                                         const at::Tensor& workspace, bool has_bias) {
  bool ghy = has(grad_hy), gcy_in = has(grad_cy);
  bool usable = cell_usable(workspace, 4, {&cx, &cy}, {}) &&
                (!ghy || cell_usable(workspace, 4, {&*grad_hy}, {})) &&
                (!gcy_in || cell_usable(workspace, 4, {&*grad_cy}, {}));
  at::Tensor grad_gates, grad_cx;
  if (!usable) {
    auto chunked = workspace.chunk(4, 1);
    const at::Tensor &i = chunked[0], &f = chunked[1], &g = chunked[2], &o = chunked[3];
    at::Tensor tcy = cy.tanh();
    at::Tensor gcy = gcy_in ? *grad_cy : at::zeros_like(cy);
    at::Tensor go = at::zeros_like(o);
    if (ghy) {
      gcy = gcy + *grad_hy * o * (1 - tcy * tcy);
      go = *grad_hy * tcy * o * (1 - o);
    }
    grad_gates = at::cat({gcy * g * i * (1 - i), gcy * cx * f * (1 - f), gcy * i * (1 - g * g), go}, 1);
    grad_cx = gcy * f;
  } else {
    int64_t B = workspace.size(0), H = workspace.size(1) / 4;
    at::Tensor ws = workspace.contiguous(), c = cx.contiguous(), cyc = cy.contiguous(), a, b;
    grad_gates = at::empty({B, 4 * H}, workspace.options());
    grad_cx = at::empty({B, H}, cx.options());
    RnnCellParams p{};
    if (ghy) {
      a = grad_hy->contiguous();
      p.a = gpu_address(a);
    }
    if (gcy_in) {
      b = grad_cy->contiguous();
      p.b = gpu_address(b);
    }
    p.c = gpu_address(c);
    p.ws = gpu_address(ws);
    p.y0 = gpu_address_out(grad_gates);
    p.y1 = gpu_address_out(grad_cx);
    p.y2 = gpu_address(cyc);
    p.flags = (ghy ? 2u : 0u) | (gcy_in ? 4u : 0u);
    cell_dispatch(1, workspace, p, B, H);
  }
  at::Tensor grad_bias = has_bias ? grad_gates.sum(0) : grad_gates.new_empty(0);
  return {grad_gates, grad_cx, grad_bias};
}

std::tuple<at::Tensor, at::Tensor> fused_gru_cell(const at::Tensor& input_gates, const at::Tensor& hidden_gates,
                                                  const at::Tensor& hx, const std::optional<at::Tensor>& input_bias,
                                                  const std::optional<at::Tensor>& hidden_bias) {
  bool bias = has(input_bias);
  if (bias != has(hidden_bias) || input_gates.sizes() != hidden_gates.sizes() ||
      hidden_gates.scalar_type() != input_gates.scalar_type() ||
      !(bias ? cell_usable(input_gates, 3, {&hx}, {&*input_bias, &*hidden_bias})
             : cell_usable(input_gates, 3, {&hx}, {}))) {
    at::Tensor ig = input_gates, hg = hidden_gates;
    if (bias) {
      ig = ig + *input_bias;
      hg = hg + *hidden_bias;
    }
    auto ic = ig.chunk(3, 1), hc = hg.chunk(3, 1);
    at::Tensor r = (ic[0] + hc[0]).sigmoid();
    at::Tensor z = (ic[1] + hc[1]).sigmoid();
    at::Tensor n = (ic[2] + r * hc[2]).tanh();
    at::Tensor hy = n + z * (hx - n);
    return {hy, at::cat({r, z, n, hx, hc[2]}, 1)};
  }
  int64_t B = input_gates.size(0), H = input_gates.size(1) / 3;
  at::Tensor ig = input_gates.contiguous(), hg = hidden_gates.contiguous(), h = hx.contiguous();
  at::Tensor hy = at::empty({B, H}, hx.options());
  at::Tensor ws = at::empty({B, 5 * H}, input_gates.options());
  at::Tensor bi, bh;
  RnnCellParams p{};
  p.a = gpu_address(ig);
  p.b = gpu_address(hg);
  p.c = gpu_address(h);
  if (bias) {
    bi = input_bias->contiguous();
    bh = hidden_bias->contiguous();
    p.bi = gpu_address(bi);
    p.bh = gpu_address(bh);
  }
  p.ws = gpu_address_out(ws);
  p.y0 = gpu_address_out(hy);
  p.flags = bias ? 1u : 0u;
  cell_dispatch(2, input_gates, p, B, H);
  return {hy, ws};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_gru_cell_backward(
    const at::Tensor& grad_hy, const at::Tensor& workspace, bool has_bias) {
  at::Tensor grad_input, grad_hidden, grad_hx;
  if (!cell_usable(workspace, 5, {&grad_hy}, {})) {
    auto chunked = workspace.chunk(5, 1);
    const at::Tensor &r = chunked[0], &z = chunked[1], &n = chunked[2], &hx = chunked[3], &hn = chunked[4];
    at::Tensor gn = grad_hy * (1 - z) * (1 - n * n);
    at::Tensor gz = grad_hy * (hx - n) * z * (1 - z);
    at::Tensor gr = gn * hn * r * (1 - r);
    grad_input = at::cat({gr, gz, gn}, 1);
    grad_hidden = at::cat({gr, gz, gn * r}, 1);
    grad_hx = grad_hy * z;
  } else {
    int64_t B = workspace.size(0), H = workspace.size(1) / 5;
    at::Tensor ws = workspace.contiguous(), a = grad_hy.contiguous();
    grad_input = at::empty({B, 3 * H}, workspace.options());
    grad_hidden = at::empty({B, 3 * H}, workspace.options());
    grad_hx = at::empty({B, H}, grad_hy.options());
    RnnCellParams p{};
    p.a = gpu_address(a);
    p.ws = gpu_address(ws);
    p.y0 = gpu_address_out(grad_input);
    p.y1 = gpu_address_out(grad_hidden);
    p.y2 = gpu_address_out(grad_hx);
    cell_dispatch(3, workspace, p, B, H);
  }
  at::Tensor empty = grad_input.new_empty(0);
  return {grad_input, grad_hidden, grad_hx, has_bias ? grad_input.sum(0) : empty,
          has_bias ? grad_hidden.sum(0) : empty};
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("_thnn_fused_lstm_cell", &vk::fused_lstm_cell);
  m.impl("_thnn_fused_lstm_cell_backward_impl", &vk::fused_lstm_cell_backward);
  m.impl("_thnn_fused_gru_cell", &vk::fused_gru_cell);
  m.impl("_thnn_fused_gru_cell_backward", &vk::fused_gru_cell_backward);
}
