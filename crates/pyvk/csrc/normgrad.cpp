// Batch norm and group norm backward for device "vk" (shaders/normgrad.slang):
// one kernel for the per-slice sums of grad_output and grad_output * x, one
// element-wise kernel for the input gradient, and per-channel coefficients
// on the host side (small tensors), where PyTorch's decompositions took ~40
// kernels. The arithmetic is the decompositions' (which match the CPU):
// float32 for float32 and 16-bit inputs, float64 for float64; results in
// the input's dtype (grad_input) and the weight's (grad_weight, grad_bias).
// 16-bit x and grad_output are read as they are (the kernels' f16 and bf16
// variants), the input gradient written in 16 bits, rounded once (#134).
// Unusual arguments (shape mismatches, missing statistics, empty inputs)
// go to the CPU, for its checks and messages.

#include "opcodes.h"
#include "vk.h"

#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

namespace vk {
namespace {

struct NormGradParams {
  uint64_t x, g, center, a, b, c, out, sum_g, sum_gx;
  uint32_t outer, slices, inner, ngroups;
  uint64_t invstd = 0, weight = 0, gb16 = 0, norm = 0;  // (batch norm's FINISH)
  uint32_t flags = 0, parts = 0;
};
static_assert(sizeof(NormGradParams) == 128 && offsetof(NormGradParams, outer) == 72 &&
                  offsetof(NormGradParams, flags) == 120,
              "must match shaders/normgrad.slang");

bool defined(const std::optional<at::Tensor>& t) {
  return t.has_value() && t->defined();
}

// The dtype the kernels compute x in (float_compute_type); Undefined when
// they cannot take x.
at::ScalarType compute_type(const at::Tensor& x) {
  return float_compute_type(x.scalar_type()).value_or(at::ScalarType::Undefined);
}

// The kernel for x (16-bit: the f16 and bf16 variants, which read 16-bit x
// and g and write 16-bit out, all else float32).
std::string normgrad_kernel(const at::Tensor& x) {
  return std::string("normgrad_") + storage_label(x.scalar_type());
}

// Per-slice values for x: float32 for a 16-bit x.
at::TensorOptions slice_options(const at::Tensor& x) {
  return x.options().dtype(float_compute_type(x.scalar_type()).value_or(x.scalar_type()));
}

// x as the kernels take it, computing in t: a 16-bit x as it is where the
// device has 16-bit storage, otherwise x in t.
at::Tensor normgrad_input(const at::Tensor& x, at::ScalarType t) {
  bool direct = at::isReducedFloatingType(x.scalar_type()) && storage_label(x.scalar_type()) != nullptr;
  return direct ? x : x.to(t);
}

bool all_vk_float(std::initializer_list<const std::optional<at::Tensor>*> ts) {
  for (const auto* t : ts) {
    if (defined(*t) && (!is_vk(**t) || !at::isFloatingType((*t)->scalar_type()))) return false;
  }
  return true;
}

// Parts of the batch per slice for the _PART and _MERGE launches (M88), or
// 1. A workgroup per slice leaves most of the GPU idle where there are few
// long slices (batch norm's first layers: 64 channels of 32 x 112 x 112):
// there, P parts per slice, at least 512 workgroups in all, and a second
// launch to combine them.
int64_t batch_parts(int64_t K, int64_t O, int64_t L) {
  int64_t parts = std::min<int64_t>(K, (512 + O - 1) / O);
  return parts >= 2 && K * L >= 65536 ? parts : 1;
}

// L = 1 (batch norm channels last, [N H W, C, 1]): the _COLS launches,
// always with a _MERGE after them, in parts of at least 64 rows, enough for
// about 512 workgroups of 64 slices (M113).
int64_t cols_parts(int64_t K, int64_t O) {
  int64_t blocks = (O + 63) / 64;
  return std::clamp<int64_t>((512 + blocks - 1) / blocks, 1, std::max<int64_t>(1, K / 64));
}

// Threads per slice for NORMGRAD_MOMENTS and NORMGRAD_STATS (the kernels'
// LANES), a power of two from 16 to 256: a workgroup takes 256 / lanes
// slices, so that short slices (batch norm's last layers: 196 values a
// channel) do not each cost a workgroup's two tree reductions (M230).
// TORCH_VK_NORM_LANES=n forces n.
int64_t slice_lanes(int64_t count) {
  static const int64_t forced = [] {
    const char* e = std::getenv("TORCH_VK_NORM_LANES");
    int64_t n = e ? std::atoll(e) : 0;
    return n >= 16 && n <= 256 && (n & (n - 1)) == 0 ? n : 0;
  }();
  if (forced != 0) return forced;
  VK_PER_DEVICE(uint32_t, vendor, vkt_vendor_id());
  int64_t lanes = 256;
  if (vendor == 0x8086) {
    // (Intel: about 128 values a thread, measured on the HD 530)
    lanes = 16;
    while (lanes < 256 && lanes * 128 < count) lanes *= 2;
  } else if (vendor == 0x1002 && count <= 512) {
    lanes = 64;  // (AMD: only the shortest slices gain, measured on an RDNA GPU)
  }
  return lanes;
}

// Batch norm's training statistics in one pass over x (the kernels'
// ONEPASS: Welford's update and Chan et al.'s combination) rather than two
// (M230). TORCH_VK_NORM_ONEPASS=0 or 1 forces it.
bool moments_one_pass() {
  static const int forced = [] {
    const char* e = std::getenv("TORCH_VK_NORM_ONEPASS");
    return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  if (forced >= 0) return forced == 1;
  VK_PER_DEVICE(bool, measured, vkt_vendor_id() == 0x8086 || vkt_vendor_id() == 0x1002);
  return measured;
}

// Workgroups for the element-wise launches (NORMGRAD_AFFINE, _APPLY_BN,
// _APPLY_GN): each thread takes about `per` elements, a grid apart,
// finding its first element's channel with divisions and the rest's by
// steps, so that the divisions are not made for every element (M231).
// TORCH_VK_NORM_PER=n forces n.
int64_t elementwise_groups(int64_t total) {
  static const int64_t forced = [] {
    const char* e = std::getenv("TORCH_VK_NORM_PER");
    int64_t n = e ? std::atoll(e) : 0;
    return n >= 1 && n <= 64 ? n : 0;
  }();
  // (Intel: 8, measured on the HD 530, where one a thread left the launches
  // at two thirds of the bandwidth; AMD was as fast or faster with 1)
  VK_PER_DEVICE(int64_t, measured, vkt_vendor_id() == 0x8086 ? 8 : 1);
  int64_t per = forced != 0 ? forced : measured;
  return std::clamp<int64_t>((total + 256 * per - 1) / (256 * per), 1, kMaxGroups);
}

<<<<<<< HEAD
// Whether the launches over x [K, O, L] (and g, out) can take four values
// per access (normgrad.slang's VEC: the element-wise launches, M260, and the
// statistics', M261): L a multiple of 4 (each four in one slice) and the
// operands aligned to the four; x 16-bit with the f16 or bf16 kernel where
// vector16_enabled, or float32 where vector32_enabled (M264), both on by
// default on Intel.
bool four_values(const at::Tensor& x, std::initializer_list<uint64_t> addresses, int64_t L, bool sums = false) {
  bool wide = x.scalar_type() == at::kFloat;
  // (experiment: TORCH_VK_VEC32_STATS=0 keeps float32's sums one value a step)
  static const bool wide_sums = [] {
    const char* e = std::getenv("TORCH_VK_VEC32_STATS");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  if (wide && sums && !wide_sums) return false;
  if (L % 4 != 0 || !(wide ? vector32_enabled()
                           : at::isReducedFloatingType(x.scalar_type()) &&
                                 storage_label(x.scalar_type()) != nullptr && vector16_enabled())) {
=======
// Whether the launches over x [K, O, L] (and g, out) can take four 16-bit
// values per access (normgrad.slang's VEC: the element-wise launches, M260,
// and the statistics', M261): x 16-bit with the f16 or bf16 kernel, L a
// multiple of 4 (each four in one slice), the operands 8-byte aligned, and
// vector16_enabled (on by default on Intel).
bool four_values(const at::Tensor& x, std::initializer_list<uint64_t> addresses, int64_t L) {
  if (!at::isReducedFloatingType(x.scalar_type()) || storage_label(x.scalar_type()) == nullptr || L % 4 != 0 ||
      !vector16_enabled()) {
>>>>>>> origin/main
    return false;
  }
  for (uint64_t a : addresses) {
    if (a % (wide ? 16 : 8) != 0) return false;
  }
  return true;
}

// spec with VEC = 1 after it (the constants before it at their defaults)
// where vec.
std::vector<uint32_t> with_vec(std::vector<uint32_t> spec, bool vec) {
  if (vec) {
    const uint32_t defaults[6] = {0u, 0u, 1u, 0u, 256u, 0u};
    for (size_t i = spec.size(); i < 6; ++i) spec.push_back(defaults[i]);
    spec.push_back(1u);
  }
  return spec;
}

// The element-wise launch's spec and workgroups: VEC (four values a thread
// a step) where four_values allows it.
std::pair<std::vector<uint32_t>, int64_t> elementwise_launch(uint32_t op, bool center, bool train, bool vec,
                                                             int64_t total) {
  return {with_vec({op, center ? 1u : 0u, train ? 1u : 0u, 0u}, vec), elementwise_groups(vec ? total / 4 : total)};
}

// NORMGRAD_STATS_PART over P parts of the batch into scratch, then
// NORMGRAD_STATS_MERGE (with FINISH as given) with the rest of p as the
// one-launch NORMGRAD_STATS would have it.
void stats_in_parts(const at::Tensor& x, NormGradParams p, int64_t parts, bool center, uint32_t finish) {
  int64_t O = p.slices;
  bool cols = p.inner == 1;
  at::Tensor psg = at::empty({O * parts}, slice_options(x)), psgx = at::empty({O * parts}, slice_options(x));
  NormGradParams q = p;
  q.sum_g = gpu_address_out(psg);
  q.sum_gx = gpu_address_out(psgx);
  q.parts = static_cast<uint32_t>(parts);
  int64_t groups = std::min<int64_t>((cols ? (O + 63) / 64 : O) * parts, kMaxGroups);
  q.ngroups = static_cast<uint32_t>(groups);
<<<<<<< HEAD
  bool vec = !cols && four_values(x, {p.x, p.g}, p.inner, true);
=======
  bool vec = !cols && four_values(x, {p.x, p.g}, p.inner);
>>>>>>> origin/main
  dispatch(normgrad_kernel(x),
           with_vec({cols ? op::NORMGRAD_STATS_COLS : op::NORMGRAD_STATS_PART, center ? 1u : 0u, 1u, 0u}, vec), q,
           static_cast<uint32_t>(groups));
  p.x = gpu_address(psg);
  p.g = gpu_address(psgx);
  p.parts = static_cast<uint32_t>(parts);
  int64_t merge = std::min<int64_t>((O + 255) / 256, kMaxGroups);
  p.ngroups = static_cast<uint32_t>(merge);
  dispatch(normgrad_kernel(x), {op::NORMGRAD_STATS_MERGE, 0u, 1u, finish}, p, static_cast<uint32_t>(merge));
}

// x, g: [K, O, L] contiguous, of the compute type or both of one 16-bit
// dtype. (sum_g, sum_gx) per slice, in the compute type.
std::pair<at::Tensor, at::Tensor> stats(const at::Tensor& x, const at::Tensor& g, const at::Tensor& center,
                                        int64_t K, int64_t O, int64_t L) {
  at::Tensor sg = at::empty({O}, slice_options(x)), sgx = at::empty({O}, slice_options(x));
  NormGradParams p{};
  p.x = gpu_address(x);
  p.g = gpu_address(g);
  p.center = center.defined() ? gpu_address(center) : 0;
  p.sum_g = gpu_address_out(sg);
  p.sum_gx = gpu_address_out(sgx);
  p.outer = static_cast<uint32_t>(K);
  p.slices = static_cast<uint32_t>(O);
  p.inner = static_cast<uint32_t>(L);
  if (int64_t parts = L == 1 ? cols_parts(K, O) : batch_parts(K, O, L); parts > 1 || L == 1) {
    stats_in_parts(x, p, parts, center.defined(), 0u);
    return {sg, sgx};
  }
  int64_t lanes = slice_lanes(K * L), groups = std::min<int64_t>((O * lanes + 255) / 256, kMaxGroups);
  p.ngroups = static_cast<uint32_t>(groups);
  dispatch(normgrad_kernel(x),
           with_vec({op::NORMGRAD_STATS, center.defined() ? 1u : 0u, 1u, 0u, static_cast<uint32_t>(lanes)},
<<<<<<< HEAD
                    four_values(x, {p.x, p.g}, L, true)),
=======
                    four_values(x, {p.x, p.g}, L)),
>>>>>>> origin/main
           p, static_cast<uint32_t>(groups));
  return {sg, sgx};
}

// T's bits, as the kernels' scalar() reads them.
uint64_t scalar_bits(double v, at::ScalarType t) {
  uint64_t bits = 0;
  if (t == at::kDouble) {
    std::memcpy(&bits, &v, sizeof v);
  } else {
    float f = static_cast<float>(v);
    uint32_t b32;
    std::memcpy(&b32, &f, sizeof f);
    bits = b32;
  }
  return bits;
}

// Batch norm's training backward statistics and per-channel coefficients in
// one launch (NORMGRAD_STATS with FINISH): what stats() and eight small
// element-wise launches gave, with the same bits (#161). gw16 and gb16
// defined: the 16-bit grad_weight and grad_bias, written too (W16).
struct BnCoefficients {
  at::Tensor scale, proj, gmean, gb, gw;
};
BnCoefficients bn_backward_coefficients(const at::Tensor& x, const at::Tensor& g, const at::Tensor& mean,
                                        const at::Tensor& invstd, const at::Tensor& weight, const at::Tensor& gw16,
                                        const at::Tensor& gb16, at::ScalarType t, int64_t K, int64_t O, int64_t L) {
  auto opts = slice_options(x);
  BnCoefficients r{at::empty({O}, opts), at::empty({O}, opts), at::empty({O}, opts), at::empty({O}, opts),
                   at::empty({O}, opts)};
  bool w16 = gw16.defined();
  NormGradParams p{};
  p.x = gpu_address(x);
  p.g = gpu_address(g);
  p.center = gpu_address(mean);
  p.a = gpu_address_out(r.scale);
  p.b = gpu_address_out(r.proj);
  p.c = gpu_address_out(r.gmean);
  p.sum_g = gpu_address_out(r.gb);
  p.sum_gx = gpu_address_out(r.gw);
  p.out = w16 ? gpu_address_out(gw16) : 0;
  p.gb16 = w16 ? gpu_address_out(gb16) : 0;
  p.invstd = gpu_address(invstd);
  p.weight = weight.defined() ? gpu_address(weight) : 0;
  p.norm = scalar_bits(1.0 / static_cast<double>(K * L), t);
  p.flags = (weight.defined() ? 1u : 0u) | (w16 ? 2u : 0u);
  p.outer = static_cast<uint32_t>(K);
  p.slices = static_cast<uint32_t>(O);
  p.inner = static_cast<uint32_t>(L);
  if (int64_t parts = L == 1 ? cols_parts(K, O) : batch_parts(K, O, L); parts > 1 || L == 1) {
    stats_in_parts(x, p, parts, true, 1u);
    return r;
  }
  int64_t lanes = slice_lanes(K * L), groups = std::min<int64_t>((O * lanes + 255) / 256, kMaxGroups);
  p.ngroups = static_cast<uint32_t>(groups);
  dispatch(normgrad_kernel(x),
<<<<<<< HEAD
           with_vec({op::NORMGRAD_STATS, 1u, 1u, 1u, static_cast<uint32_t>(lanes)}, four_values(x, {p.x, p.g}, L, true)), p,
=======
           with_vec({op::NORMGRAD_STATS, 1u, 1u, 1u, static_cast<uint32_t>(lanes)}, four_values(x, {p.x, p.g}, L)), p,
>>>>>>> origin/main
           static_cast<uint32_t>(groups));
  return r;
}

at::Tensor apply(uint32_t op, const at::Tensor& x, const at::Tensor& g, const at::Tensor& center, const at::Tensor& a,
                 const at::Tensor& b, const at::Tensor& c, bool train, int64_t K, int64_t O, int64_t L) {
  at::Tensor out = at::empty(x.sizes(), x.options());
  NormGradParams p{};
  p.x = gpu_address(x);
  p.g = gpu_address(g);
  p.center = center.defined() ? gpu_address(center) : 0;
  p.a = gpu_address(a);
  p.b = b.defined() ? gpu_address(b) : 0;
  p.c = c.defined() ? gpu_address(c) : 0;
  p.out = gpu_address_out(out);
  p.outer = static_cast<uint32_t>(K);
  p.slices = static_cast<uint32_t>(O);
  p.inner = static_cast<uint32_t>(L);
  bool vec = four_values(x, {p.x, p.g, p.out}, L);
  auto [spec, groups] = elementwise_launch(op, center.defined(), train, vec, K * O * L);
  p.ngroups = static_cast<uint32_t>(groups);
  dispatch(normgrad_kernel(x), spec, p, static_cast<uint32_t>(groups));
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_backward(
    const at::Tensor& grad_out, const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean, const std::optional<at::Tensor>& running_var,
    const std::optional<at::Tensor>& save_mean, const std::optional<at::Tensor>& save_invstd, bool train, double eps,
    std::array<bool, 3> mask) {
  at::ScalarType t = compute_type(input);
  int64_t C = input.dim() >= 2 ? input.size(1) : 0;
  bool stats_given = train ? defined(save_mean) && defined(save_invstd) : defined(running_mean) && defined(running_var);
  std::optional<at::Tensor> g_opt = grad_out, x_opt = input;
  bool kernel = t != at::ScalarType::Undefined && input.dim() >= 2 && input.numel() > 0 &&
                input.numel() < (int64_t(1) << 31) && grad_out.sizes().equals(input.sizes()) && stats_given &&
                all_vk_float({&g_opt, &x_opt, &weight, &running_mean, &running_var, &save_mean, &save_invstd});
  for (const auto* s : {&weight, &running_mean, &running_var, &save_mean, &save_invstd}) {
    kernel = kernel && (!defined(*s) || (*s)->numel() == C);
  }
  if (!kernel) {
    auto s = on_cpu("aten::native_batch_norm_backward", "", grad_out, input, weight, running_mean, running_var,
                    save_mean, save_invstd, train, eps, mask);
    return {s[0].toTensor(), s[1].toTensor(), s[2].toTensor()};
  }
  int64_t K = input.size(0), L = input.numel() / (K * C);
  // (channels last, x and g as [N H W, C, 1]: slice o is channel o, its
  // values C apart, and the input's gradient channels last too, M113)
  bool last = input.dim() == 4 && !input.is_contiguous() &&
              input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
              grad_out.is_contiguous(at::MemoryFormat::ChannelsLast);
  at::Tensor x, g;
  if (last) {
    x = normgrad_input(input, t).contiguous(at::MemoryFormat::ChannelsLast).permute({0, 2, 3, 1});
    g = grad_out.to(x.scalar_type()).contiguous(at::MemoryFormat::ChannelsLast).permute({0, 2, 3, 1});
    K = input.numel() / C;
    L = 1;
  } else {
    x = normgrad_input(input, t).contiguous();
    g = grad_out.to(x.scalar_type()).contiguous();
  }
  // (the input's gradient back in the input's shape and memory format)
  auto shaped = [&](const at::Tensor& gx3) {
    return last ? gx3.permute({0, 3, 1, 2}).to(input.scalar_type())
                : gx3.to(input.scalar_type()).contiguous(input.suggest_memory_format());
  };
  at::Tensor mean, invstd;
  if (train) {
    mean = save_mean->to(t).contiguous().view({C});
    invstd = save_invstd->to(t).contiguous().view({C});
  } else {
    mean = running_mean->to(t).contiguous().view({C});
    invstd = at::rsqrt(running_var->to(t).view({C}) + eps);
  }
  // (the parameters' dtype: float32 for a 16-bit input with float32 parameters)
  at::ScalarType wt = input.scalar_type();
  for (const auto* s : {&save_invstd, &save_mean, &running_var, &running_mean, &weight}) {
    if (defined(*s)) wt = (*s)->scalar_type();
  }
  // Training: the statistics and every per-channel value in one launch, the
  // weight read as it is (float32, or the 16-bit x's dtype; a strided
  // weight takes the separate launches).
  bool w16 = wt != t;
  if (train && (!w16 || x.scalar_type() == wt) &&
      (!defined(weight) || (weight->scalar_type() == wt && weight->is_contiguous()))) {
    at::Tensor w = defined(weight) ? weight->view({C}) : at::Tensor();
    at::Tensor gw16 = w16 ? at::empty({C}, input.options().dtype(wt)) : at::Tensor();
    at::Tensor gb16 = w16 ? at::empty({C}, input.options().dtype(wt)) : at::Tensor();
    BnCoefficients k = bn_backward_coefficients(x, g, mean, invstd, w, gw16, gb16, t, K, C, L);
    at::Tensor gx;
    if (mask[0]) {
      gx = shaped(apply(op::NORMGRAD_APPLY_BN, x, g, mean, k.scale, k.proj, k.gmean, true, K, C, L));
    }
    return {gx, mask[1] ? (w16 ? gw16 : k.gw) : at::Tensor(), mask[2] ? (w16 ? gb16 : k.gb) : at::Tensor()};
  }
  at::Tensor sum_g, dot_p;
  if (mask[1] || mask[2] || (mask[0] && train)) {
    std::tie(sum_g, dot_p) = stats(x, g, mean, K, C, L);
  }
  at::Tensor gx, gw, gb;
  if (mask[0]) {
    double norm = 1.0 / static_cast<double>(K * L);
    at::Tensor scale = defined(weight) ? invstd * weight->to(t).view({C}) : invstd;
    at::Tensor proj, gmean;
    if (train) {
      proj = (dot_p * norm) * (invstd * invstd);
      gmean = sum_g * norm;
    }
    gx = shaped(apply(op::NORMGRAD_APPLY_BN, x, g, mean, scale.contiguous(), proj, gmean, train, K, C, L));
  }
  if (mask[1]) gw = (dot_p * invstd).to(wt);
  if (mask[2]) gb = sum_g.to(wt);
  return {gx, gw, gb};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> native_group_norm_backward(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean, const at::Tensor& rstd,
    const std::optional<at::Tensor>& gamma, int64_t N, int64_t C, int64_t HxW, int64_t group,
    std::array<bool, 3> mask) {
  at::ScalarType t = compute_type(input);
  std::optional<at::Tensor> g_opt = grad_out, x_opt = input, m_opt = mean, r_opt = rstd;
  bool kernel = t != at::ScalarType::Undefined && group > 0 && C % group == 0 && N > 0 && C > 0 && HxW > 0 &&
                input.numel() == N * C * HxW && input.numel() < (int64_t(1) << 31) &&
                grad_out.sizes().equals(input.sizes()) && mean.numel() == N * group && rstd.numel() == N * group &&
                (!defined(gamma) || gamma->numel() == C) && all_vk_float({&g_opt, &x_opt, &m_opt, &r_opt, &gamma});
  if (!kernel && N == 0 && t != at::ScalarType::Undefined && group > 0 && C > 0 && HxW > 0 && C % group == 0 &&
      input.numel() == 0 && all_vk_float({&g_opt, &x_opt, &m_opt, &r_opt, &gamma})) {
    // (no samples: the parameter gradients are zeros, as the CPU's)
    auto popts = input.options().dtype(defined(gamma) ? gamma->scalar_type() : input.scalar_type());
    return {mask[0] ? at::empty(input.sizes(), input.options()) : at::Tensor(),
            mask[1] ? at::zeros({C}, popts) : at::Tensor(), mask[2] ? at::zeros({C}, popts) : at::Tensor()};
  }
  if (!kernel) {
    auto s = on_cpu("aten::native_group_norm_backward", "", grad_out, input, mean, rstd, gamma, N, C, HxW, group,
                    mask);
    return {s[0].toTensor(), s[1].toTensor(), s[2].toTensor()};
  }
  int64_t cpg = C / group;
  at::Tensor x = normgrad_input(input, t).contiguous();
  at::Tensor g = grad_out.to(x.scalar_type()).contiguous();
  auto [db, ds] = stats(x, g, at::Tensor(), 1, N * C, HxW);  // [N C] each
  at::Tensor mu = mean.to(t).reshape({N, group}), rs = rstd.to(t).reshape({N, group});
  at::Tensor gm = defined(gamma) ? gamma->to(t).reshape({1, C}) : at::Tensor();
  at::Tensor gx, dgamma, dbias;
  if (mask[0]) {
    double s = 1.0 / static_cast<double>(HxW * cpg);
    at::Tensor dsv = (gm.defined() ? ds.view({N, C}) * gm : ds.view({N, C})).view({N, group, cpg}).sum(2);
    at::Tensor dbv = (gm.defined() ? db.view({N, C}) * gm : db.view({N, C})).view({N, group, cpg}).sum(2);
    at::Tensor c1 = gm.defined() ? rs.unsqueeze(-1) * gm.view({1, group, cpg}) : rs.unsqueeze(-1).expand({N, group, cpg});
    at::Tensor c2 = at::addcmul(-dsv, dbv, mu) * rs * rs * rs * s;
    at::Tensor c3 = -c2 * mu - dbv * rs * s;
    gx = apply(op::NORMGRAD_APPLY_GN, x, g, at::Tensor(), c1.contiguous().view({N * C}),
               c2.unsqueeze(-1).expand({N, group, cpg}).contiguous().view({N * C}),
               c3.unsqueeze(-1).expand({N, group, cpg}).contiguous().view({N * C}), true, 1, N * C, HxW)
             .to(input.scalar_type())
             .view(input.sizes())
             .contiguous(input.suggest_memory_format());  // (the input's memory format, as the CPU's)
  }
  at::ScalarType wt = defined(gamma) ? gamma->scalar_type() : input.scalar_type();
  if (mask[1]) {
    dgamma = ((ds.view({N, group, cpg}) - db.view({N, group, cpg}) * mu.unsqueeze(-1)) * rs.unsqueeze(-1))
                 .sum(0)
                 .reshape({C})
                 .to(wt);
  }
  if (mask[2]) dbias = db.view({N, C}).sum(0).to(wt);
  return {gx, dgamma, dbias};
}

}  // namespace

namespace {

// Group norm forward: each (n, group)'s mean and variance (slice_moments),
// then y = x a + c per (n, c) with a = rstd w[c] and c = b[c] - mean a, as the
// CPU's kernel. Inputs the CPU would refuse go to it, for its messages.
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_group_norm(const at::Tensor& input,
                                                                 const std::optional<at::Tensor>& weight,
                                                                 const std::optional<at::Tensor>& bias, int64_t N,
                                                                 int64_t C, int64_t HxW, int64_t group, double eps) {
  at::ScalarType t = compute_type(input);
  bool reduced = at::isReducedFloatingType(input.scalar_type());
  auto param_ok = [&](const std::optional<at::Tensor>& p) {
    return !defined(p) || (is_vk(*p) && p->dim() == 1 && p->numel() == C &&
                           (p->scalar_type() == input.scalar_type() || (reduced && p->scalar_type() == at::kFloat)));
  };
  bool kernel = t != at::ScalarType::Undefined && is_vk(input) && group > 0 && N > 0 && C > 0 && HxW > 0 &&
                C % group == 0 && input.numel() == N * C * HxW && input.numel() < (int64_t(1) << 31) &&
                param_ok(weight) && param_ok(bias);
  if (!kernel && N == 0 && is_vk(input) && t != at::ScalarType::Undefined && group > 0 && C > 0 && HxW > 0 &&
      C % group == 0 && input.numel() == 0 && param_ok(weight) && param_ok(bias)) {
    // (no samples: empty results, as the CPU's, its statistics in float32 only
    // for 16-bit inputs with float32 weight or bias)
    bool f32 = (defined(weight) && weight->scalar_type() == at::kFloat) || (defined(bias) && bias->scalar_type() == at::kFloat);
    at::Tensor stats = at::empty({0, group}, input.options().dtype(reduced && !f32 ? input.scalar_type() : t));
    return {at::empty(input.sizes(), input.options()), stats, stats.clone()};
  }
  if (!kernel && is_vk(input) && !at::isFloatingType(input.scalar_type())) {
    // (as the CPU's _check_group_norm_inputs, then GroupNormKernelImpl's dtype dispatch)
    TORCH_CHECK(group > 0, "Expected num groups to be greater than 0, got ", group);
    TORCH_CHECK(C % group == 0, "Expected number of channels in input to be divisible by num_groups, but got input of shape ",
                input.sizes(), " and num_groups=", group);
    for (const auto* p : {&weight, &bias}) {
      TORCH_CHECK(!defined(*p) || ((*p)->dim() == 1 && (*p)->numel() == C), "Expected ",
                  p == &weight ? "weight" : "bias", " to be a vector of size equal to the number of channels in input, but got ",
                  p == &weight ? "weight" : "bias", " of shape ", (*p)->sizes(), " and input of shape ", input.sizes());
    }
    TORCH_CHECK_NOT_IMPLEMENTED(false, "\"GroupNormKernelImpl\" not implemented for '", input.scalar_type(), "'");
  }
  if (!kernel) {
    auto s = on_cpu("aten::native_group_norm", "", input, weight, bias, N, C, HxW, group, eps);
    return {s[0].toTensor(), s[1].toTensor(), s[2].toTensor()};
  }
  bool mixed = (defined(weight) && weight->scalar_type() != input.scalar_type()) ||
               (defined(bias) && bias->scalar_type() != input.scalar_type());
  int64_t cpg = C / group;
  at::Tensor x = normgrad_input(input, t).contiguous();
  auto [mean, var] = slice_moments(x.view({1, N * group, cpg * HxW}));
  at::Tensor rstd = at::sqrt(var + eps).reciprocal();  // (1 / sqrt, as the CPU)
  at::Tensor r3 = rstd.view({N, group, 1}), m3 = mean.view({N, group, 1});
  at::Tensor a = defined(weight) ? r3 * weight->to(t).view({1, group, cpg}) : r3.expand({N, group, cpg});
  at::Tensor shift = -m3 * a;
  if (defined(bias)) {
    shift = shift + bias->to(t).view({1, group, cpg});
  }
  at::Tensor y = slice_affine(x.view({1, N * C, HxW}), a.reshape({N * C}), shift.reshape({N * C}))
                     .view(input.sizes())
                     .to(input.scalar_type());
  at::MemoryFormat fmt = input.suggest_memory_format();
  if (fmt != at::MemoryFormat::Contiguous) {
    y = y.contiguous(fmt);
  }
  at::ScalarType stat = mixed ? at::kFloat : input.scalar_type();
  return {y, mean.view({N, group}).to(stat), rstd.view({N, group}).to(stat)};
}

}  // namespace

std::pair<at::Tensor, at::Tensor> slice_moments(const at::Tensor& x3) {
  int64_t K = x3.size(0), O = x3.size(1), L = x3.size(2);
  at::Tensor mean = at::empty({O}, slice_options(x3)), var = at::empty({O}, slice_options(x3));
  NormGradParams p{};
  p.x = gpu_address(x3);
  p.sum_g = gpu_address_out(mean);
  p.sum_gx = gpu_address_out(var);
  p.outer = static_cast<uint32_t>(K);
  p.slices = static_cast<uint32_t>(O);
  p.inner = static_cast<uint32_t>(L);
  // (in parts of the batch where there are few long slices: batch_parts;
  // always for L = 1: cols_parts)
  if (int64_t parts = L == 1 ? cols_parts(K, O) : batch_parts(K, O, L); parts > 1 || L == 1) {
    bool cols = L == 1;
    at::Tensor pm = at::empty({O * parts}, slice_options(x3)), pq = at::empty({O * parts}, slice_options(x3));
    p.a = gpu_address_out(pm);
    p.b = gpu_address_out(pq);
    p.parts = static_cast<uint32_t>(parts);
    int64_t groups = std::min<int64_t>((cols ? (O + 63) / 64 : O) * parts, kMaxGroups);
    p.ngroups = static_cast<uint32_t>(groups);
    dispatch(normgrad_kernel(x3),
             with_vec({cols ? op::NORMGRAD_MOMENTS_COLS : op::NORMGRAD_MOMENTS_PART, 0u, 1u, 0u, 256u,
                       moments_one_pass() ? 1u : 0u},
<<<<<<< HEAD
                      !cols && four_values(x3, {p.x}, L, true)),
=======
                      !cols && four_values(x3, {p.x}, L)),
>>>>>>> origin/main
             p, static_cast<uint32_t>(groups));
    int64_t merge = std::min<int64_t>((O + 255) / 256, kMaxGroups);
    p.ngroups = static_cast<uint32_t>(merge);
    dispatch(normgrad_kernel(x3), {op::NORMGRAD_MOMENTS_MERGE, 0u, 1u}, p, static_cast<uint32_t>(merge));
    return {mean, var};
  }
  int64_t lanes = slice_lanes(K * L), groups = std::min<int64_t>((O * lanes + 255) / 256, kMaxGroups);
  p.ngroups = static_cast<uint32_t>(groups);
  dispatch(normgrad_kernel(x3),
           with_vec({op::NORMGRAD_MOMENTS, 0u, 1u, 0u, static_cast<uint32_t>(lanes), moments_one_pass() ? 1u : 0u},
<<<<<<< HEAD
                    four_values(x3, {p.x}, L, true)),
=======
                    four_values(x3, {p.x}, L)),
>>>>>>> origin/main
           p, static_cast<uint32_t>(groups));
  return {mean, var};
}

at::Tensor slice_affine(const at::Tensor& x3, const at::Tensor& a, const at::Tensor& c) {
  int64_t K = x3.size(0), O = x3.size(1), L = x3.size(2);
  at::Tensor ac = a.contiguous(), cc = c.contiguous();
  at::Tensor out = at::empty(x3.sizes(), x3.options());
  NormGradParams p{};
  p.x = gpu_address(x3);
  p.a = gpu_address(ac);
  p.c = gpu_address(cc);
  p.out = gpu_address_out(out);
  p.outer = static_cast<uint32_t>(K);
  p.slices = static_cast<uint32_t>(O);
  p.inner = static_cast<uint32_t>(L);
  bool vec = four_values(x3, {p.x, p.out}, L);
  auto [spec, groups] = elementwise_launch(op::NORMGRAD_AFFINE, false, true, vec, K * O * L);
  p.ngroups = static_cast<uint32_t>(groups);
  dispatch(normgrad_kernel(x3), spec, p, static_cast<uint32_t>(groups));
  return out;
}

}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("native_batch_norm_backward", &vk::native_batch_norm_backward);
  m.impl("native_group_norm_backward", &vk::native_group_norm_backward);
  m.impl("native_group_norm", &vk::native_group_norm);
}
