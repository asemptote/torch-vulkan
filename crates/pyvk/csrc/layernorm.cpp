// Layer norm for device "vk": one workgroup per row (shaders/layernorm.slang)
// for the output and the input gradient, where PyTorch's decomposition took
// 12 kernels forward and 30 backward. The weight and bias gradients are sums
// over the rows (generic reductions). float32, float64 and 16-bit floats
// run here (16-bit: read and written in 16 bits, computed in float32); other
// dtypes go to the CPU.

#include "opcodes.h"
#include "vk.h"

#include <ATen/OpMathType.h>
#include <torch/library.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace vk {
namespace {

struct LayerNormParams {
  uint64_t x, g, w, b, out, mean, rstd;
  uint32_t m, n, ngroups, pad;
  uint64_t eps;
};
static_assert(sizeof(LayerNormParams) == 80 && offsetof(LayerNormParams, eps) == 72,
              "must match shaders/layernorm.slang");

// The CPU's _check_layer_norm_inputs, with its messages.
void check_inputs(const at::Tensor& input, at::IntArrayRef normalized_shape, const at::Tensor& weight,
                  const at::Tensor& bias) {
  int64_t k = static_cast<int64_t>(normalized_shape.size());
  TORCH_CHECK(k >= 1, "Expected normalized_shape to be at least 1-dimensional, i.e., ",
              "containing at least one element, but got normalized_shape = ", normalized_shape);
  TORCH_CHECK(!weight.defined() || weight.sizes().equals(normalized_shape),
              "Expected weight to be of same shape as normalized_shape, but got ", "weight of shape ", weight.sizes(),
              " and normalized_shape = ", normalized_shape);
  TORCH_CHECK(!bias.defined() || bias.sizes().equals(normalized_shape),
              "Expected bias to be of same shape as normalized_shape, but got ", "bias of shape ", bias.sizes(),
              " and normalized_shape = ", normalized_shape);
  if (input.dim() < k || !input.sizes().slice(input.dim() - k).equals(normalized_shape)) {
    std::stringstream ss;
    ss << "Given normalized_shape=" << normalized_shape << ", expected input with shape [*";
    for (int64_t size : normalized_shape) {
      ss << ", " << size;
    }
    ss << "], but got input of size" << input.sizes();
    TORCH_CHECK(false, ss.str());
  }
}

// A 16-bit x the kernels read as it is (their f16 and bf16 variants, which
// compute in float32), where the device has its storage.
bool direct16(at::ScalarType t) {
  return at::isReducedFloatingType(t) && storage_label(t) != nullptr;
}

// The dtype of the parameters and statistics the kernels take with x:
// float32 for a 16-bit x, else x's.
at::ScalarType stat_type(at::ScalarType t) {
  return at::isReducedFloatingType(t) ? at::kFloat : t;
}

// x float32, float64 or 16-bit (direct16), w and b of stat_type, or for a
// 16-bit x of x's type (the f16w / bf16w kernels: params16).
bool layernorm_kernel_ok(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  at::ScalarType t = x.scalar_type();
  bool dtype = t == at::kFloat || (t == at::kDouble && vkt_has_float64()) || direct16(t);
  for (const at::Tensor* p : {&w, &b}) {
    if (p->defined() && (!is_vk(*p) || (p->scalar_type() != stat_type(t) && !(direct16(t) && p->scalar_type() == t)))) {
      return false;
    }
  }
  return is_vk(x) && dtype && x.numel() < (int64_t(1) << 31);
}

std::vector<int64_t> stat_shape(const at::Tensor& input, int64_t k) {
  std::vector<int64_t> shape(input.sizes().begin(), input.sizes().end() - k);
  shape.insert(shape.end(), k, 1);
  return shape;
}

// An empty input (no rows, or rows of no elements), as the CPU: the output
// empty, the statistics of rows of nothing mean 0 and rstd NaN (the
// statistics in float32 for 16-bit inputs, as the non-empty path's).
bool empty_ok(const at::Tensor& input, const at::Tensor& w, const at::Tensor& b) {
  if (!is_vk(input) || !at::isFloatingType(input.scalar_type())) return false;
  for (const at::Tensor* p : {&w, &b}) {
    if (p->defined() && !is_vk(*p)) return false;
  }
  return true;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> empty_layer_norm(const at::Tensor& input, int64_t k) {
  at::ScalarType st = at::isReducedFloatingType(input.scalar_type()) ? at::kFloat : input.scalar_type();
  auto stats = input.options().dtype(st);
  return {at::empty(input.sizes(), input.options()), at::zeros(stat_shape(input, k), stats),
          at::full(stat_shape(input, k), std::numeric_limits<double>::quiet_NaN(), stats)};
}

// Whether the kernels keep each thread's values of a row in registers, read
// once (shaders/layernorm.slang's ROWS, M275): on by default on Intel, where
// measured faster (the HD 530); TORCH_VK_NORM_ROWS=1 (0) turns it on (off)
// everywhere. The results are the same bits.
bool rows_in_registers() {
  VK_PER_DEVICE(bool, on, [] {
    const char* env = std::getenv("TORCH_VK_NORM_ROWS");
    if (env != nullptr && *env != 0) return std::strcmp(env, "0") != 0;
    return vkt_vendor_id() == 0x8086;
  }());
  return on;
}

// The kernels' ROWS for rows of n values: the values a thread keeps (of its
// 256-thread workgroup), rounded up to a power of two, up to 16 forward and
// 8 backward (which keeps g's values too: at 16 each, 32 a thread, the HD
// 530's backward took twice as long as without); 0 (rows read from memory on
// every pass) for longer rows or where off.
constexpr int64_t kNormThreads = 256;
uint32_t rows_spec(int64_t n, bool backward) {
  int64_t most = backward ? 8 : 16;
  if (!rows_in_registers() || n > kNormThreads * most) return 0;
  uint32_t k = 1;
  while (k * kNormThreads < n) k *= 2;
  return k;
}

// Where the kernels keep a thread's values of a row in registers (rows_spec)
// up to 8 of them, they also read the thread's values of the weight and bias
// once, before its rows (shaders/_layernorm.slang's PARAMS, M277), and the
// grid is kParamGroups workgroups taking many rows each, so that those reads
// are shared: on the HD 530 10-34% faster at rows of 256 to 2048 values. With
// 16 values a thread (forward, rows of 2049 to 4096) the registers are too
// few: twice as slow. The results are the same bits.
constexpr int64_t kParamGroups = 256;

// Whether the kernels take their row sums' last steps, those below the
// subgroup size, by subgroup shuffles (shaders/layernormsg.slang, M276), for
// rows of up to kSubgroupSumsRow values: on by default on Intel, where
// measured faster (the HD 530: 14-22% at rows of 256, none slower up to 3000;
// at 4096, float32 forward took 0.6% longer); TORCH_VK_NORM_SG=1 (0) turns it
// on (off) everywhere where the device runs them with a fixed subgroup size
// (the same for every variant). The results are the same bits.
constexpr int64_t kSubgroupSumsRow = 3072;
bool subgroup_sums() {
  VK_PER_DEVICE(bool, on, [] {
    const char* env = std::getenv("TORCH_VK_NORM_SG");
    bool wanted = env != nullptr && *env != 0 ? std::strcmp(env, "0") != 0 : vkt_vendor_id() == 0x8086;
    return wanted && vkt_kernel_subgroup_size("layernormsg_f32") != 0;
  }());
  return on;
}

// (w16: w and b are 16-bit tensors of x's type t, read by the f16w / bf16w
// kernels)
void launch(uint32_t op, LayerNormParams& p, at::ScalarType t, bool has_w, bool has_b, bool w16 = false) {
  uint32_t rows = rows_spec(p.n, op == op::LAYERNORM_BACKWARD || op == op::LAYERNORM_RMS_BACKWARD);
  bool params = rows != 0 && rows <= 8 && (has_w || has_b);
  int64_t groups = std::min<int64_t>(p.m, params ? kParamGroups : kMaxGroups);
  p.ngroups = static_cast<uint32_t>(groups);
  std::string variant = std::string(storage_label(t)) + (w16 ? "w" : "");
  bool sg = p.n <= kSubgroupSumsRow && subgroup_sums();
  dispatch((sg ? "layernormsg_" : "layernorm_") + variant, {op, has_w ? 1u : 0u, has_b ? 1u : 0u, rows, params ? 1u : 0u},
           p, static_cast<uint32_t>(groups));
}

// 16-bit inputs: computed in float32 and rounded once (the kernels read and
// write 16 bits, direct16; without the storage, through float32 copies).
// Parameters may be of the input's dtype or float32 (the CPU's mixed rule),
// and are given to the kernels in float32. The saved statistics
// stay float32, as PyTorch's meta kernel (and CUDA) gives them and as
// PyTorch's tests (_refs.native_layer_norm) expect, where the CPU gives the
// input's dtype.
bool half_ok(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  if (!is_vk(x) || !at::isReducedFloatingType(x.scalar_type())) {
    return false;
  }
  for (const at::Tensor* p : {&w, &b}) {
    if (p->defined() && (!is_vk(*p) || (p->scalar_type() != x.scalar_type() && p->scalar_type() != at::kFloat))) {
      return false;
    }
  }
  return true;
}

at::Tensor as_float32(const at::Tensor& t) {
  return t.defined() ? t.to(at::kFloat) : t;
}

// Whether the kernels read a 16-bit x's parameters as they are (f16w,
// bf16w): direct16, and every defined one of x's type. Otherwise they are
// copied to float32 for the kernel, two launches a call (M129).
bool params16(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b) {
  at::ScalarType t = x.scalar_type();
  return direct16(t) && (!w.defined() || w.scalar_type() == t) && (!b.defined() || b.scalar_type() == t);
}

// A parameter as the kernel takes it: as it is where params16, else float32.
at::Tensor kernel_param(const at::Tensor& p, bool w16) {
  return w16 ? p : as_float32(p);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm(const at::Tensor& input,
                                                                 at::IntArrayRef normalized_shape,
                                                                 const std::optional<at::Tensor>& weight_opt,
                                                                 const std::optional<at::Tensor>& bias_opt,
                                                                 double eps) {
  at::Tensor weight = weight_opt.value_or(at::Tensor()), bias = bias_opt.value_or(at::Tensor());
  check_inputs(input, normalized_shape, weight, bias);
  // (the CPU's kernel: floating types only, even for an empty input)
  TORCH_CHECK_NOT_IMPLEMENTED(!is_vk(input) || at::isFloatingType(input.scalar_type()),
                              "\"LayerNormKernelImpl\" not implemented for '", input.scalar_type(), "'");
  int64_t k = static_cast<int64_t>(normalized_shape.size());
  int64_t n = c10::multiply_integers(normalized_shape);
  int64_t m = n == 0 ? 0 : input.numel() / n;
  bool half = half_ok(input, weight, bias) && m > 0 && n > 0;
  if (half && !direct16(input.scalar_type())) {
    auto [out, mean, rstd] =
        vk::native_layer_norm(as_float32(input), normalized_shape, as_float32(weight), as_float32(bias), eps);
    return {out.to(input.scalar_type()), mean, rstd};
  }
  if ((m == 0 || n == 0) && empty_ok(input, weight, bias)) return empty_layer_norm(input, k);
  bool w16 = half && params16(input, weight, bias);
  if (half) {  // (16-bit parameters as they are, or in float32, for the kernel)
    weight = kernel_param(weight, w16);
    bias = kernel_param(bias, w16);
  }
  if (!layernorm_kernel_ok(input, weight, bias) || m == 0 || n == 0) {
    auto s = on_cpu("aten::native_layer_norm", "", input, normalized_shape, weight_opt, bias_opt, eps);
    return {s[0].toTensor(), s[1].toTensor(), s[2].toTensor()};
  }
  at::ScalarType st = stat_type(input.scalar_type());
  at::Tensor x = input.contiguous();
  at::Tensor w = weight.defined() ? weight.contiguous() : weight, b = bias.defined() ? bias.contiguous() : bias;
  at::Tensor out = at::empty(input.sizes(), input.options());
  at::Tensor mean = at::empty(stat_shape(input, k), input.options().dtype(st));
  at::Tensor rstd = at::empty(stat_shape(input, k), input.options().dtype(st));
  LayerNormParams p{};
  p.x = gpu_address(x);
  p.w = w.defined() ? gpu_address(w) : 0;
  p.b = b.defined() ? gpu_address(b) : 0;
  p.out = gpu_address_out(out);
  p.mean = gpu_address_out(mean);
  p.rstd = gpu_address_out(rstd);
  p.m = static_cast<uint32_t>(m);
  p.n = static_cast<uint32_t>(n);
  p.eps = pack_param(eps, st);
  launch(op::LAYERNORM_FORWARD, p, input.scalar_type(), w.defined(), b.defined(), w16);
  return {out, mean, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_backward(
    const at::Tensor& grad_out, const at::Tensor& input, at::IntArrayRef normalized_shape, const at::Tensor& mean,
    const at::Tensor& rstd, const std::optional<at::Tensor>& weight_opt, const std::optional<at::Tensor>& bias_opt,
    std::array<bool, 3> mask) {
  at::Tensor weight = weight_opt.value_or(at::Tensor()), bias = bias_opt.value_or(at::Tensor());
  check_inputs(input, normalized_shape, weight, bias);
  int64_t k = static_cast<int64_t>(normalized_shape.size());
  int64_t n = c10::multiply_integers(normalized_shape);
  int64_t m = n == 0 ? 0 : input.numel() / n;
  bool half = half_ok(input, weight, bias) && m > 0 && n > 0 && is_vk(grad_out) && is_vk(mean) && is_vk(rstd) &&
              grad_out.scalar_type() == input.scalar_type() && grad_out.sizes().equals(input.sizes());
  if (half && !direct16(input.scalar_type())) {
    auto [gx, gw, gb] =
        vk::native_layer_norm_backward(as_float32(grad_out), as_float32(input), normalized_shape, as_float32(mean),
                                       as_float32(rstd), as_float32(weight), as_float32(bias), mask);
    return {gx.defined() ? gx.to(input.scalar_type()) : gx, gw.defined() ? gw.to(weight.scalar_type()) : gw,
            gb.defined() ? gb.to(bias.scalar_type()) : gb};
  }
  if ((m == 0 || n == 0) && empty_ok(input, weight, bias) && is_vk(grad_out)) {
    // (no rows: zero parameter gradients; rows of nothing: empty ones)
    auto zeros = [](const at::Tensor& p) { return at::zeros(p.sizes(), p.options()); };
    return {mask[0] ? at::empty(input.sizes(), input.options()) : at::Tensor(),
            mask[1] && weight.defined() ? zeros(weight) : at::Tensor(),
            mask[2] && bias.defined() ? zeros(bias) : at::Tensor()};
  }
  // (16-bit: x and grad_output as they are, all else in float32, the
  // parameter gradients in their dtype)
  at::ScalarType st = stat_type(input.scalar_type());
  bool w16 = half && params16(input, weight, bias);
  at::Tensor w = half ? kernel_param(weight, w16) : weight, b = half ? kernel_param(bias, w16) : bias;
  at::Tensor mu = half ? mean.to(st) : mean, rs = half ? rstd.to(st) : rstd;
  if (!layernorm_kernel_ok(input, w, b) || (st != input.scalar_type() && !half) || m == 0 || n == 0 ||
      !is_vk(grad_out) || grad_out.scalar_type() != input.scalar_type() || mu.scalar_type() != st ||
      rs.scalar_type() != st || !grad_out.sizes().equals(input.sizes())) {
    auto s = on_cpu("aten::native_layer_norm_backward", "", grad_out, input, normalized_shape, mean, rstd, weight_opt,
                    bias_opt, mask);
    return {s[0].toTensor(), s[1].toTensor(), s[2].toTensor()};
  }
  at::Tensor x = input.contiguous(), g = grad_out.contiguous();
  mu = mu.contiguous();
  rs = rs.contiguous();
  at::Tensor gx, gw, gb;
  if (mask[0]) {
    w = w.defined() ? w.contiguous() : w;
    gx = at::empty(input.sizes(), input.options());
    LayerNormParams p{};
    p.x = gpu_address(x);
    p.g = gpu_address(g);
    p.w = w.defined() ? gpu_address(w) : 0;
    p.out = gpu_address_out(gx);
    p.mean = gpu_address(mu);
    p.rstd = gpu_address(rs);
    p.m = static_cast<uint32_t>(m);
    p.n = static_cast<uint32_t>(n);
    launch(op::LAYERNORM_BACKWARD, p, input.scalar_type(), w.defined(), false, w16);
  }
  // (16-bit x and g as they are: x - mean and g * xhat are products of a
  // 16-bit and a float32 tensor, one launch each with the bits of widened
  // copies (#134), and g's sum accumulates in float32, where copying x and g
  // to float32 took two launches over the whole tensor: M129)
  at::Tensor g2 = g.view({m, n});
  if (mask[1] && weight.defined()) {
    at::Tensor xhat = (x.view({m, n}) - mu.view({m, 1})) * rs.view({m, 1});
    gw = (g2 * xhat).sum(0).view(normalized_shape).to(weight.scalar_type());
  }
  if (mask[2] && bias.defined()) {
    // (a 16-bit bias of g's dtype: the sum written as 16-bit by the
    // reduction itself, accumulated in float32 as the float32 sum: M172)
    gb = bias.scalar_type() == g2.scalar_type() ? g2.sum(0).view(normalized_shape)
                                                : g2.sum(0, false, st).view(normalized_shape).to(bias.scalar_type());
  }
  return {gx, gw, gb};
}

// PyTorch's rms_norm_composite (not exported), with tensor ops: in the
// opmath dtype, rstd = rsqrt(mean(x^2) + eps) over the last dims.
std::tuple<at::Tensor, at::Tensor> rms_norm_composite(const at::Tensor& input, at::IntArrayRef normalized_shape,
                                                      const std::optional<at::Tensor>& weight_opt,
                                                      std::optional<double> eps) {
  std::vector<int64_t> dims;
  for (size_t i = 0; i < normalized_shape.size(); ++i) dims.push_back(input.dim() - static_cast<int64_t>(i) - 1);
  at::ScalarType ot = at::toOpMathType(input.scalar_type());
  at::Tensor up = input.to(ot);
  bool dbl = ot == at::kDouble || ot == at::kComplexDouble;
  double e = eps.value_or(dbl ? std::numeric_limits<double>::epsilon()
                              : static_cast<double>(std::numeric_limits<float>::epsilon()));
  at::Tensor rstd = at::rsqrt(at::pow(up, 2).mean(dims, true).add_(e));
  at::Tensor out = up.mul(rstd);
  if (weight_opt.has_value() && weight_opt->defined()) out = out.mul(*weight_opt);
  return {out.contiguous().to(input.scalar_type()), rstd.contiguous()};
}

// RMS norm (rms_norm calls _fused_rms_norm, whose autograd formula calls
// _fused_rms_norm_backward): one workgroup per row as layer norm's, the
// weight gradient a sum over the rows. 16-bit inputs in float32 (rstd
// float32, as PyTorch's composite gives it; x and the outputs in 16 bits
// where the kernel can read them, direct16); other cases PyTorch's composite.
std::tuple<at::Tensor, at::Tensor> fused_rms_norm(const at::Tensor& input, at::IntArrayRef normalized_shape,
                                                  const std::optional<at::Tensor>& weight_opt,
                                                  std::optional<double> eps) {
  at::Tensor weight = weight_opt.value_or(at::Tensor());
  int64_t k = static_cast<int64_t>(normalized_shape.size());
  int64_t n = c10::multiply_integers(normalized_shape);
  int64_t m = n == 0 ? 0 : input.numel() / n;
  bool half = at::isReducedFloatingType(input.scalar_type());
  at::Tensor x = half && !direct16(input.scalar_type()) ? input.to(at::kFloat) : input;
  bool w16 = half && params16(x, weight, at::Tensor());
  at::Tensor w = half ? kernel_param(weight, w16) : weight;
  at::ScalarType st = stat_type(x.scalar_type());
  if (!layernorm_kernel_ok(x, w, at::Tensor()) || m == 0 || n == 0 || k < 1) {
    return rms_norm_composite(input, normalized_shape, weight_opt, eps);
  }
  double e = eps.value_or(st == at::kDouble ? std::numeric_limits<double>::epsilon()
                                            : static_cast<double>(std::numeric_limits<float>::epsilon()));
  x = x.contiguous();
  if (w.defined()) w = w.contiguous();
  at::Tensor out = at::empty(input.sizes(), x.options());
  at::Tensor rstd = at::empty(stat_shape(input, k), x.options().dtype(st));
  LayerNormParams p{};
  p.x = gpu_address(x);
  p.w = w.defined() ? gpu_address(w) : 0;
  p.out = gpu_address_out(out);
  p.rstd = gpu_address_out(rstd);
  p.m = static_cast<uint32_t>(m);
  p.n = static_cast<uint32_t>(n);
  p.eps = pack_param(e, st);
  launch(op::LAYERNORM_RMS_FORWARD, p, x.scalar_type(), w.defined(), false, w16);
  return {out.to(input.scalar_type()), rstd};
}

std::tuple<at::Tensor, at::Tensor> fused_rms_norm_backward(const at::Tensor& grad_out, const at::Tensor& input,
                                                           at::IntArrayRef normalized_shape, const at::Tensor& rstd,
                                                           const std::optional<at::Tensor>& weight_opt,
                                                           std::array<bool, 2> mask) {
  at::Tensor weight = weight_opt.value_or(at::Tensor());
  int64_t n = c10::multiply_integers(normalized_shape);
  int64_t m = n == 0 ? 0 : input.numel() / n;
  bool half = at::isReducedFloatingType(input.scalar_type());
  bool direct = half && direct16(input.scalar_type()) && grad_out.scalar_type() == input.scalar_type();
  at::Tensor x = half && !direct ? input.to(at::kFloat) : input;
  bool w16 = half && params16(x, weight, at::Tensor());
  at::Tensor w = half ? kernel_param(weight, w16) : weight;
  at::ScalarType st = stat_type(x.scalar_type());
  at::Tensor g = grad_out.to(x.scalar_type()).contiguous(), rs = rstd.to(st).contiguous();
  x = x.contiguous();
  at::Tensor gx, gw;
  if (mask[0]) {
    if (layernorm_kernel_ok(x, w, at::Tensor()) && m > 0 && n > 0 && is_vk(g) && is_vk(rs)) {
      gx = at::empty(input.sizes(), x.options());
      at::Tensor wc = w.defined() ? w.contiguous() : w;
      LayerNormParams p{};
      p.x = gpu_address(x);
      p.g = gpu_address(g);
      p.w = wc.defined() ? gpu_address(wc) : 0;
      p.out = gpu_address_out(gx);
      p.rstd = gpu_address(rs);
      p.m = static_cast<uint32_t>(m);
      p.n = static_cast<uint32_t>(n);
      launch(op::LAYERNORM_RMS_BACKWARD, p, x.scalar_type(), wc.defined(), false, w16);
    } else {  // (the formula with tensor ops)
      at::Tensor x2 = x.view({m, n}).to(st), g2 = g.view({m, n}).to(st), r2 = rs.view({m, 1});
      at::Tensor gw2 = w.defined() ? g2 * w.reshape({1, n}) : g2;
      gx = (r2 * gw2 - x2 * r2 * r2 * r2 * (gw2 * x2).sum(1, true) / n).view(input.sizes());
    }
    if (half) gx = gx.to(input.scalar_type());
  }
  if (mask[1] && weight.defined()) {
    gw = (g.view({m, n}).to(st) * x.view({m, n}).to(st) * rs.view({m, 1})).sum(0).view(normalized_shape);
    if (half) gw = gw.to(weight.scalar_type());
  }
  return {gx, gw};
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("native_layer_norm", &vk::native_layer_norm);
  m.impl("native_layer_norm_backward", &vk::native_layer_norm_backward);
  m.impl("_fused_rms_norm", &vk::fused_rms_norm);
  m.impl("_fused_rms_norm_backward", &vk::fused_rms_norm_backward);
}
