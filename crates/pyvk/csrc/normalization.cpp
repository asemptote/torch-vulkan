// Batch normalization and the CPU's attention entry point for device "vk"
// (M12), composed from existing kernels (reductions, element-wise ops,
// matmul). scaled_dot_product_attention's own kernel: attention.cpp.
//
// Batch norm has several aten entry points (native_batch_norm,
// _native_batch_norm_legit*, _batch_norm_with_update/_no_update) that
// differ in which statistics they update and return; all share
// batch_norm_impl, which matches the CPU's outputs (including empty saved
// statistics in eval mode and the unbiased running-variance update).

#include "vk.h"

#include <ATen/native/Resize.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace vk {

namespace {

// Shape [1, C, 1, ...] for broadcasting per-channel values over x.
std::vector<int64_t> channel_shape(const at::Tensor& x) {
  std::vector<int64_t> shape(x.dim(), 1);
  shape[1] = x.size(1);
  return shape;
}

std::vector<int64_t> reduce_dims(const at::Tensor& x) {
  std::vector<int64_t> dims = {0};
  for (int64_t d = 2; d < x.dim(); ++d) dims.push_back(d);
  return dims;
}

// (output, save_mean, save_invstd); updates running stats in place when
// training and they are given.
std::tuple<at::Tensor, at::Tensor, at::Tensor> batch_norm_impl(const at::Tensor& x,
                                                               const std::optional<at::Tensor>& weight,
                                                               const std::optional<at::Tensor>& bias,
                                                               const std::optional<at::Tensor>& running_mean,
                                                               const std::optional<at::Tensor>& running_var,
                                                               bool training, double momentum, double eps) {
  // (as the CPU: integer and bool inputs, whose running statistics would now
  // take the float32 update)
  TORCH_CHECK_NOT_IMPLEMENTED(at::isFloatingType(x.scalar_type()), "\"batch_norm\" not implemented for '",
                              x.scalar_type(), "'");
  // (the CPU's mixed-type rule: parameters may differ from the input only as
  // float parameters of a reduced-precision input)
  at::ScalarType params = at::ScalarType::Undefined;
  for (const auto* t : {&weight, &bias, &running_mean, &running_var}) {
    if (t->has_value() && (*t)->defined()) {
      if (params == at::ScalarType::Undefined) {
        params = (*t)->scalar_type();
      }
      if (params != x.scalar_type()) {
        TORCH_CHECK(at::isReducedFloatingType(x.scalar_type()), "mixed dtype (vk): all inputs must share same datatype.");
        TORCH_CHECK((*t)->scalar_type() == at::kFloat, "mixed dtype (vk): expect parameter to have scalar type of Float");
      }
    }
  }
  auto shape = channel_shape(x);
  // Statistics in float32 at least (as the CPU does for reduced precision).
  at::ScalarType acc = x.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
  // (the kernels read a 16-bit x as it is, where the device has its
  // storage, and compute in float32: normgrad.slang's f16 and bf16; in the
  // layout x.to(acc) would give: x's if dense, else suggest_memory_format's)
  bool direct = at::isReducedFloatingType(x.scalar_type()) && storage_label(x.scalar_type()) != nullptr;
  at::Tensor xf = !direct                            ? x.to(acc)
                  : x.is_non_overlapping_and_dense() ? x
                                                     : x.contiguous(x.suggest_memory_format());
  // (dedicated kernels for contiguous inputs: normgrad.slang's moments and
  // affine; others, e.g. channels-last, keep their layout through the
  // element-wise ops, in acc)
  int64_t C = x.size(1), n = x.numel() / std::max<int64_t>(C, 1);
  bool kernels = xf.is_contiguous() && dtype_label(acc) != nullptr && x.numel() > 0 &&
                 x.numel() < (int64_t(1) << 31);
  if (!kernels) xf = xf.to(acc);
  at::Tensor x3 = kernels ? xf.view({x.size(0), C, n / x.size(0)}) : at::Tensor();
  at::Tensor mean, invstd, save_mean, save_invstd;
  if (training) {
    auto dims = reduce_dims(x);
    at::Tensor var;
    if (kernels) {
      std::tie(mean, var) = slice_moments(x3);
    } else {
      mean = xf.mean(dims);
      var = (xf - mean.view(shape)).square().mean(dims);  // biased
    }
    invstd = at::rsqrt(var + eps);
    // The running statistics as the CPU updates them: momentum * batch +
    // (1 - momentum) * running, in float32 (float64 for float64) with the
    // momentum rounded to it first, from the unrounded batch statistics,
    // and rounded to the running statistics' dtype once (not twice, as
    // in-place mul_ then add_ in float16 would).
    double m = acc == at::kDouble ? momentum : static_cast<double>(static_cast<float>(momentum));
    double keep = acc == at::kDouble ? 1 - momentum : static_cast<double>(1.0f - static_cast<float>(momentum));
    if (running_mean.has_value() && running_mean->defined()) {
      running_mean->copy_(mean * m + running_mean->to(acc) * keep);
    }
    if (running_var.has_value() && running_var->defined()) {
      // (n = 1: 0 * inf, NaN, as on the CPU)
      at::Tensor unbiased = var * (static_cast<double>(n) / static_cast<double>(n - 1));
      running_var->copy_(unbiased * m + running_var->to(acc) * keep);
    }
    if (at::isReducedFloatingType(x.scalar_type()) && params != at::kFloat) {
      // (a 16-bit input without float32 parameters: the CPU keeps the saved
      // statistics in the input's dtype and normalises with those)
      mean = mean.to(x.scalar_type()).to(acc);
      invstd = invstd.to(x.scalar_type()).to(acc);
    }
    save_mean = mean;
    save_invstd = invstd;
  } else {
    TORCH_CHECK(running_mean.has_value() && running_mean->defined() && running_var.has_value() &&
                    running_var->defined(),
                "running_mean and running_var must be defined in evaluation mode");
    mean = running_mean->to(acc);
    invstd = at::rsqrt(running_var->to(acc) + eps);
    // (per channel, as PyTorch's meta kernel says for devices other than the CPU)
    save_mean = mean.clone();  // (a copy: mean may be running_mean itself, and outputs must not alias inputs)
    save_invstd = invstd;
  }
  // (out = x scale + shift, with the CPU's scale = invstd weight and shift =
  // bias - mean scale)
  at::Tensor scale = invstd;
  if (weight.has_value() && weight->defined()) {
    scale = scale * weight->to(acc);
  }
  at::Tensor shift = -(mean * scale);
  if (bias.has_value() && bias->defined()) {
    shift = bias->to(acc) - mean * scale;
  }
  at::Tensor out = kernels ? slice_affine(x3, scale, shift).view(x.sizes()).to(x.scalar_type())
                           : (xf * scale.view(shape) + shift.view(shape)).to(x.scalar_type());
  // (saved statistics in float32 for 16-bit inputs, as PyTorch's meta kernel
  // and decomposition say for devices other than the CPU and CUDA gives them:
  // FakeTensor and torch.compile go by the meta kernel. The CPU keeps them in
  // the input's dtype unless the parameters are float32; their values here
  // are the CPU's, rounded to that dtype.)
  at::ScalarType stat = at::isReducedFloatingType(x.scalar_type()) ? at::kFloat : x.scalar_type();
  return {out, save_mean.to(stat), save_invstd.to(stat)};
}

bool bn_ok(const at::Tensor& x) {
  at::ScalarType t = x.scalar_type();
  return is_vk(x) && x.dim() >= 2 && (at::isFloatingType(t) && storage_label(t) != nullptr);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm(
    const at::Tensor& x, const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean, const std::optional<at::Tensor>& running_var, bool training,
    double momentum, double eps) {
  if (!bn_ok(x)) {
    auto s = on_cpu("aten::native_batch_norm", "", x, weight, bias, running_mean, running_var, training, momentum,
                    eps);
    return {s[0].toTensor(), s[1].toTensor(), s[2].toTensor()};
  }
  return batch_norm_impl(x, weight, bias, running_mean, running_var, training, momentum, eps);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_legit(
    const at::Tensor& x, const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    at::Tensor& running_mean, at::Tensor& running_var, bool training, double momentum, double eps) {
  return batch_norm_impl(x, weight, bias, running_mean, running_var, training, momentum, eps);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_legit_no_stats(
    const at::Tensor& x, const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    bool training, double momentum, double eps) {
  return batch_norm_impl(x, weight, bias, std::nullopt, std::nullopt, training, momentum, eps);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_legit_no_training(
    const at::Tensor& x, const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    const at::Tensor& running_mean, const at::Tensor& running_var, double momentum, double eps) {
  return batch_norm_impl(x, weight, bias, running_mean, running_var, false, momentum, eps);
}

// (output, save_mean, save_invstd, reserve)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> batch_norm_with_update(
    const at::Tensor& x, const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    at::Tensor& running_mean, at::Tensor& running_var, double momentum, double eps) {
  auto [out, mean, invstd] = batch_norm_impl(x, weight, bias, running_mean, running_var, true, momentum, eps);
  return {out, mean, invstd, at::empty({0}, x.options().dtype(at::kByte))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> batch_norm_no_update(
    const at::Tensor& x, const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean, const std::optional<at::Tensor>& running_var, double momentum,
    double eps) {
  bool have_stats = running_mean.has_value() && running_mean->defined();
  auto [out, mean, invstd] =
      batch_norm_impl(x, weight, bias, running_mean, running_var, !have_stats, momentum, eps);
  return {out, mean, invstd, at::empty({0}, x.options().dtype(at::kByte))};
}

// ---------------------------------------------------------------- attention

// The CPU's fused attention kernel as math: (output, logsumexp [B, H, L]).
std::tuple<at::Tensor, at::Tensor> sdpa_flash_for_cpu(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                                      double dropout_p, bool is_causal,
                                                      const std::optional<at::Tensor>& attn_mask,
                                                      std::optional<double> scale) {
  // (in float32 for 16-bit inputs, as the CPU kernel accumulates)
  at::ScalarType acc = q.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
  at::Tensor qa = q.to(acc), ka = k.to(acc), va = v.to(acc);
  double s = scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(q.size(-1)));
  at::Tensor scores = at::matmul(qa, ka.transpose(-2, -1)) * s;
  if (is_causal) {
    int64_t L = q.size(-2), S = k.size(-2);
    at::Tensor keep = at::ones({L, S}, q.options().dtype(at::kBool)).tril();
    scores = scores.masked_fill(at::logical_not(keep), -std::numeric_limits<double>::infinity());
  }
  if (attn_mask.has_value() && attn_mask->defined()) {
    scores = attn_mask->scalar_type() == at::kBool
                 ? scores.masked_fill(at::logical_not(*attn_mask), -std::numeric_limits<double>::infinity())
                 : scores + attn_mask->to(acc);
  }
  at::Tensor lse = at::logsumexp(scores, -1);
  at::Tensor attn = at::exp(scores - lse.unsqueeze(-1));
  if (dropout_p > 0) {
    attn = at::dropout(attn, dropout_p, true);
  }
  // The CPU kernel returns logsumexp as [B, H, L] in float32 for float inputs.
  return {at::matmul(attn, va).to(q.scalar_type()), lse};
}

// out= forms: the functional kernels' results (via the dispatcher) in the
// given tensors (they ran on the CPU, whose eval-mode statistics differ in shape).
using BnOuts = std::tuple<at::Tensor&, at::Tensor&, at::Tensor&>;

BnOuts bn_assign(std::tuple<at::Tensor, at::Tensor, at::Tensor> r, at::Tensor& out, at::Tensor& save_mean,
                 at::Tensor& save_invstd) {
  at::Tensor* outs[] = {&out, &save_mean, &save_invstd};
  const at::Tensor results[] = {std::get<0>(r), std::get<1>(r), std::get<2>(r)};
  for (int i = 0; i < 3; ++i) {
    check_out_device(results[i], *outs[i]);
    check_out_cast(results[i].scalar_type(), *outs[i]);
    at::native::resize_output(*outs[i], results[i].sizes());
    outs[i]->copy_(results[i]);
  }
  return {out, save_mean, save_invstd};
}

BnOuts native_batch_norm_out(const at::Tensor& x, const std::optional<at::Tensor>& weight,
                             const std::optional<at::Tensor>& bias, const std::optional<at::Tensor>& running_mean,
                             const std::optional<at::Tensor>& running_var, bool training, double momentum, double eps,
                             at::Tensor& out, at::Tensor& save_mean, at::Tensor& save_invstd) {
  return bn_assign(at::native_batch_norm(x, weight, bias, running_mean, running_var, training, momentum, eps), out,
                   save_mean, save_invstd);
}

BnOuts native_batch_norm_legit_out(const at::Tensor& x, const std::optional<at::Tensor>& weight,
                                   const std::optional<at::Tensor>& bias, at::Tensor& running_mean,
                                   at::Tensor& running_var, bool training, double momentum, double eps,
                                   at::Tensor& out, at::Tensor& save_mean, at::Tensor& save_invstd) {
  return bn_assign(at::_native_batch_norm_legit(x, weight, bias, running_mean, running_var, training, momentum, eps), out,
                   save_mean, save_invstd);
}

BnOuts native_batch_norm_legit_no_stats_out(const at::Tensor& x, const std::optional<at::Tensor>& weight,
                                            const std::optional<at::Tensor>& bias, bool training, double momentum,
                                            double eps, at::Tensor& out, at::Tensor& save_mean,
                                            at::Tensor& save_invstd) {
  return bn_assign(at::_native_batch_norm_legit(x, weight, bias, training, momentum, eps), out, save_mean,
                   save_invstd);
}

BnOuts native_batch_norm_legit_no_training_out(const at::Tensor& x, const std::optional<at::Tensor>& weight,
                                               const std::optional<at::Tensor>& bias, const at::Tensor& running_mean,
                                               const at::Tensor& running_var, double momentum, double eps,
                                               at::Tensor& out0, at::Tensor& out1, at::Tensor& out2) {
  return bn_assign(at::_native_batch_norm_legit_no_training(x, weight, bias, running_mean, running_var, momentum, eps),
                   out0, out1, out2);
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  using namespace vk;
  m.impl("native_batch_norm", &vk::native_batch_norm);
  m.impl("_native_batch_norm_legit", &native_batch_norm_legit);
  m.impl("_native_batch_norm_legit.no_stats", &native_batch_norm_legit_no_stats);
  m.impl("_native_batch_norm_legit_no_training", &native_batch_norm_legit_no_training);
  m.impl("native_batch_norm.out", &native_batch_norm_out);
  m.impl("_native_batch_norm_legit.out", &native_batch_norm_legit_out);
  m.impl("_native_batch_norm_legit.no_stats_out", &native_batch_norm_legit_no_stats_out);
  m.impl("_native_batch_norm_legit_no_training.out", &native_batch_norm_legit_no_training_out);
  m.impl("_batch_norm_with_update", &batch_norm_with_update);
  m.impl("_batch_norm_no_update", &batch_norm_no_update);
  m.impl("_scaled_dot_product_flash_attention_for_cpu", &sdpa_flash_for_cpu);
}
