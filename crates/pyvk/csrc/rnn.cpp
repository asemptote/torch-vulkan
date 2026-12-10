// Fused LSTM and GRU cells for device "vk": aten::_thnn_fused_lstm_cell,
// _thnn_fused_gru_cell and their backward, which nn.LSTM, nn.GRU,
// nn.LSTMCell and nn.GRUCell call once per time step on every device but
// the CPU. Each is one launch of shaders/rnn.slang (the gates' additions,
// activations and state update; the Python composition took 16 launches
// per LSTM step forward and 35 backward, M50), plus a sum over the batch
// for the bias gradients (M120). float32, float64 and 16-bit floats
// (computed in float32 and rounded once, as CUDA's kernels) run there;
// anything else, mixed dtypes, or shapes the kernel doesn't take, run
// composed from other ops.

#include "opcodes.h"
#include "vk.h"

#include <torch/library.h>

#include <cstddef>
#include <optional>
#include <tuple>

namespace vk {
namespace {

struct RnnParams {
  uint64_t a, b, c, d, bias1, bias2, ws, out0, out1, out2;
  uint32_t n, h, stride, pad;
};
static_assert(sizeof(RnnParams) == 96 && offsetof(RnnParams, n) == 80, "must match shaders/rnn.slang");

using OptTensor = std::optional<at::Tensor>;

bool kernel_dtype(at::ScalarType t) {
  return t == at::kFloat || (t == at::kDouble && vkt_has_float64()) ||
         (at::isReducedFloatingType(t) && storage_label(t) != nullptr);
}

// The kernel takes these: vk tensors of one floating dtype, [rows, cols]
// (each [rows, k h] gates or [rows, h] states as `shapes` says; biases
// [k h]), fewer than 2^31 elements each.
bool kernel_ok(std::initializer_list<std::pair<const at::Tensor*, std::pair<int64_t, int64_t>>> shapes,
               at::ScalarType t) {
  if (!kernel_dtype(t)) return false;
  for (const auto& [x, shape] : shapes) {
    if (x == nullptr) continue;
    if (!is_vk(*x) || x->scalar_type() != t || x->numel() >= (int64_t(1) << 31)) return false;
    bool ok = shape.first < 0 ? (x->dim() == 1 && x->size(0) == shape.second)
                              : (x->dim() == 2 && x->size(0) == shape.first && x->size(1) == shape.second);
    if (!ok) return false;
  }
  return true;
}

uint64_t in(const at::Tensor& x) { return gpu_address(x); }

void launch(uint32_t op, RnnParams& p, at::ScalarType t, int64_t rows, int64_t h, std::vector<uint32_t> spec) {
  p.n = static_cast<uint32_t>(rows * h);
  p.h = static_cast<uint32_t>(h);
  if (p.n == 0) return;
  uint32_t groups = 0;
  check(vkt_grid_1d(p.n, &groups, &p.stride));
  spec.insert(spec.begin(), op);
  dispatch(std::string("rnn_") + storage_label(t), spec, p, groups);
}

// ------------------------------------------------------------------ LSTM

std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_composed(const at::Tensor& ig, const at::Tensor& hg,
                                                             const at::Tensor& cx, const OptTensor& ib,
                                                             const OptTensor& hb) {
  at::Tensor gates = ig + hg;
  if (ib.has_value() && ib->defined()) gates = gates + *ib + *hb;
  auto c = gates.chunk(4, 1);
  at::Tensor i = c[0].sigmoid(), f = c[1].sigmoid(), g = c[2].tanh(), o = c[3].sigmoid();
  at::Tensor cy = f * cx + i * g;
  at::Tensor hy = o * cy.tanh();
  return {hy, cy, at::cat({i, f, g, o}, 1)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_lstm_cell(const at::Tensor& input_gates,
                                                               const at::Tensor& hidden_gates, const at::Tensor& cx,
                                                               const OptTensor& input_bias,
                                                               const OptTensor& hidden_bias) {
  bool bias = input_bias.has_value() && input_bias->defined();
  TORCH_CHECK(bias == (hidden_bias.has_value() && hidden_bias->defined()),
              "_thnn_fused_lstm_cell: input_bias and hidden_bias must both be given or both be None");
  at::ScalarType t = input_gates.scalar_type();
  int64_t rows = cx.dim() == 2 ? cx.size(0) : -2, h = cx.dim() == 2 ? cx.size(1) : -2;
  at::Tensor ig = input_gates.contiguous(), hg = hidden_gates.contiguous(), c = cx.contiguous();
  at::Tensor b1 = bias ? input_bias->contiguous() : at::Tensor(), b2 = bias ? hidden_bias->contiguous() : at::Tensor();
  if (!kernel_ok({{&ig, {rows, 4 * h}},
                  {&hg, {rows, 4 * h}},
                  {&c, {rows, h}},
                  {bias ? &b1 : nullptr, {-1, 4 * h}},
                  {bias ? &b2 : nullptr, {-1, 4 * h}}},
                 t)) {
    return lstm_composed(input_gates, hidden_gates, cx, input_bias, hidden_bias);
  }
  at::Tensor hy = at::empty({rows, h}, ig.options()), cy = at::empty({rows, h}, ig.options());
  at::Tensor ws = at::empty({rows, 4 * h}, ig.options());
  RnnParams p{};
  p.a = in(ig);
  p.b = in(hg);
  p.c = in(c);
  if (bias) {
    p.bias1 = in(b1);
    p.bias2 = in(b2);
  }
  p.ws = gpu_address_out(ws);
  p.out0 = gpu_address_out(hy);
  p.out1 = gpu_address_out(cy);
  launch(op::RNN_LSTM_FORWARD, p, t, rows, h, {bias ? 1u : 0u, 1u, 1u});
  return {hy, cy, ws};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_backward_composed(const OptTensor& grad_hy,
                                                                      const OptTensor& grad_cy, const at::Tensor& cx,
                                                                      const at::Tensor& cy, const at::Tensor& ws,
                                                                      bool has_bias) {
  auto c = ws.chunk(4, 1);
  const at::Tensor &i = c[0], &f = c[1], &g = c[2], &o = c[3];
  at::Tensor tcy = cy.tanh();
  at::Tensor gcy = grad_cy.has_value() && grad_cy->defined() ? *grad_cy : at::zeros_like(cy);
  at::Tensor go = at::zeros_like(o);
  if (grad_hy.has_value() && grad_hy->defined()) {
    gcy = gcy + *grad_hy * o * (1 - tcy * tcy);
    go = *grad_hy * tcy * o * (1 - o);
  }
  at::Tensor grad_gates = at::cat({gcy * g * i * (1 - i), gcy * cx * f * (1 - f), gcy * i * (1 - g * g), go}, 1);
  at::Tensor grad_bias = has_bias ? grad_gates.sum(0) : grad_gates.new_empty({0});
  return {grad_gates, gcy * f, grad_bias};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_lstm_cell_backward(const OptTensor& grad_hy,
                                                                        const OptTensor& grad_cy,
                                                                        const at::Tensor& cx, const at::Tensor& cy,
                                                                        const at::Tensor& workspace, bool has_bias) {
  bool ghy = grad_hy.has_value() && grad_hy->defined(), gcy = grad_cy.has_value() && grad_cy->defined();
  at::ScalarType t = workspace.scalar_type();
  int64_t rows = cx.dim() == 2 ? cx.size(0) : -2, h = cx.dim() == 2 ? cx.size(1) : -2;
  at::Tensor a = ghy ? grad_hy->contiguous() : at::Tensor(), b = gcy ? grad_cy->contiguous() : at::Tensor();
  at::Tensor c = cx.contiguous(), d = cy.contiguous(), ws = workspace.contiguous();
  if ((!ghy && !gcy) || !kernel_ok({{ghy ? &a : nullptr, {rows, h}},
                                    {gcy ? &b : nullptr, {rows, h}},
                                    {&c, {rows, h}},
                                    {&d, {rows, h}},
                                    {&ws, {rows, 4 * h}}},
                                   t)) {
    return lstm_backward_composed(grad_hy, grad_cy, cx, cy, workspace, has_bias);
  }
  at::Tensor grad_gates = at::empty({rows, 4 * h}, ws.options()), grad_cx = at::empty({rows, h}, ws.options());
  RnnParams p{};
  if (ghy) p.a = in(a);
  if (gcy) p.b = in(b);
  p.c = in(c);
  p.d = in(d);
  p.ws = in(ws);
  p.out0 = gpu_address_out(grad_gates);
  p.out1 = gpu_address_out(grad_cx);
  launch(op::RNN_LSTM_BACKWARD, p, t, rows, h, {0u, ghy ? 1u : 0u, gcy ? 1u : 0u});
  at::Tensor grad_bias = has_bias ? grad_gates.sum(0) : grad_gates.new_empty({0});
  return {grad_gates, grad_cx, grad_bias};
}

// ------------------------------------------------------------------- GRU

std::tuple<at::Tensor, at::Tensor> gru_composed(const at::Tensor& input_gates, const at::Tensor& hidden_gates,
                                                const at::Tensor& hx, const OptTensor& ib, const OptTensor& hb) {
  at::Tensor ig = input_gates, hg = hidden_gates;
  if (ib.has_value() && ib->defined()) {
    ig = ig + *ib;
    hg = hg + *hb;
  }
  auto i = ig.chunk(3, 1), g = hg.chunk(3, 1);
  at::Tensor r = (i[0] + g[0]).sigmoid();
  at::Tensor z = (i[1] + g[1]).sigmoid();
  at::Tensor n = (i[2] + r * g[2]).tanh();
  at::Tensor hy = n + z * (hx - n);
  return {hy, at::cat({r, z, n, hx, g[2]}, 1)};
}

std::tuple<at::Tensor, at::Tensor> fused_gru_cell(const at::Tensor& input_gates, const at::Tensor& hidden_gates,
                                                  const at::Tensor& hx, const OptTensor& input_bias,
                                                  const OptTensor& hidden_bias) {
  bool bias = input_bias.has_value() && input_bias->defined();
  TORCH_CHECK(bias == (hidden_bias.has_value() && hidden_bias->defined()),
              "_thnn_fused_gru_cell: input_bias and hidden_bias must both be given or both be None");
  at::ScalarType t = input_gates.scalar_type();
  int64_t rows = hx.dim() == 2 ? hx.size(0) : -2, h = hx.dim() == 2 ? hx.size(1) : -2;
  at::Tensor ig = input_gates.contiguous(), hg = hidden_gates.contiguous(), c = hx.contiguous();
  at::Tensor b1 = bias ? input_bias->contiguous() : at::Tensor(), b2 = bias ? hidden_bias->contiguous() : at::Tensor();
  if (!kernel_ok({{&ig, {rows, 3 * h}},
                  {&hg, {rows, 3 * h}},
                  {&c, {rows, h}},
                  {bias ? &b1 : nullptr, {-1, 3 * h}},
                  {bias ? &b2 : nullptr, {-1, 3 * h}}},
                 t)) {
    return gru_composed(input_gates, hidden_gates, hx, input_bias, hidden_bias);
  }
  at::Tensor hy = at::empty({rows, h}, ig.options()), ws = at::empty({rows, 5 * h}, ig.options());
  RnnParams p{};
  p.a = in(ig);
  p.b = in(hg);
  p.c = in(c);
  if (bias) {
    p.bias1 = in(b1);
    p.bias2 = in(b2);
  }
  p.ws = gpu_address_out(ws);
  p.out0 = gpu_address_out(hy);
  launch(op::RNN_GRU_FORWARD, p, t, rows, h, {bias ? 1u : 0u, 1u, 1u});
  return {hy, ws};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_gru_cell_backward(
    const at::Tensor& grad_hy, const at::Tensor& workspace, bool has_bias) {
  at::ScalarType t = workspace.scalar_type();
  int64_t rows = grad_hy.dim() == 2 ? grad_hy.size(0) : -2, h = grad_hy.dim() == 2 ? grad_hy.size(1) : -2;
  at::Tensor a = grad_hy.contiguous(), ws = workspace.contiguous();
  at::Tensor grad_input, grad_hidden, grad_hx;
  if (kernel_ok({{&a, {rows, h}}, {&ws, {rows, 5 * h}}}, t)) {
    grad_input = at::empty({rows, 3 * h}, ws.options());
    grad_hidden = at::empty({rows, 3 * h}, ws.options());
    grad_hx = at::empty({rows, h}, ws.options());
    RnnParams p{};
    p.a = in(a);
    p.ws = in(ws);
    p.out0 = gpu_address_out(grad_input);
    p.out1 = gpu_address_out(grad_hidden);
    p.out2 = gpu_address_out(grad_hx);
    launch(op::RNN_GRU_BACKWARD, p, t, rows, h, {0u, 1u, 1u});
  } else {
    auto c = workspace.chunk(5, 1);
    const at::Tensor &r = c[0], &z = c[1], &n = c[2], &hx = c[3], &hn = c[4];
    at::Tensor gn = grad_hy * (1 - z) * (1 - n * n);
    at::Tensor gz = grad_hy * (hx - n) * z * (1 - z);
    at::Tensor gr = gn * hn * r * (1 - r);
    grad_input = at::cat({gr, gz, gn}, 1);
    grad_hidden = at::cat({gr, gz, gn * r}, 1);
    grad_hx = grad_hy * z;
  }
  at::Tensor empty = grad_input.new_empty({0});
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
