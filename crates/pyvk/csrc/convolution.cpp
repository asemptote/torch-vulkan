// Convolution for device "vk" (M12): convolution_overrideable and
// convolution_backward_overrideable (what aten::convolution dispatches to on
// a PrivateUse1 backend), for 1-3 spatial dims, groups, stride, padding,
// dilation and transposed convolution.
//
// Built from existing kernels:
//  - forward: im2col as a strided view of the padded input (one copy kernel)
//    and a batched GEMM against the weight (for one sample or one group,
//    the weight times the columns laid out as rows, the bias added by it);
//  - depthwise (one input channel per group): shaders/dwconv.slang, forward
//    and the weight's gradient in one launch each;
//  - transposed, with a stride: one convolution of the input for all the
//    stride's phases (sub-pixel convolution), interleaved into the output;
//    without (or where the phases would not save work): an ordinary
//    convolution of the (zero-inserted) input with the flipped, transposed
//    weight (no accumulation into overlapping windows);
//  - backward: grad_input is a transposed convolution, grad_weight a GEMM of
//    grad_output against the same columns, grad_bias a sum.

#include "vk.h"

#include <torch/library.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace vk {

namespace {
std::atomic<bool>& fp16_arithmetic_flag() {
  static std::atomic<bool> flag{[] {
    const char* env = std::getenv("TORCH_VK_FP16_ARITHMETIC");
    return env != nullptr && *env != 0 && std::strcmp(env, "0") != 0;
  }()};
  return flag;
}
}  // namespace

bool fp16_arithmetic() { return fp16_arithmetic_flag().load(std::memory_order_relaxed); }

namespace {

// Output length of one spatial dim of a (non-transposed) convolution.
int64_t conv_out_size(int64_t in, int64_t k, int64_t stride, int64_t pad_lo, int64_t pad_hi, int64_t dilation) {
  return (in + pad_lo + pad_hi - dilation * (k - 1) - 1) / stride + 1;
}

// im2col: [N, prod(O), C * prod(K)] columns of x (already padded) for kernel
// sizes k, stride, dilation, as one copy of a strided view.
at::Tensor im2col_view(const at::Tensor& xp, at::IntArrayRef k, at::IntArrayRef stride, at::IntArrayRef dilation,
                       at::IntArrayRef out) {
  int64_t s = static_cast<int64_t>(k.size());
  std::vector<int64_t> sizes = {xp.size(0)}, strides = {xp.stride(0)};
  for (int64_t d = 0; d < s; ++d) {
    sizes.push_back(out[d]);
    strides.push_back(xp.stride(2 + d) * stride[d]);
  }
  sizes.push_back(xp.size(1));
  strides.push_back(xp.stride(1));
  for (int64_t d = 0; d < s; ++d) {
    sizes.push_back(k[d]);
    strides.push_back(xp.stride(2 + d) * dilation[d]);
  }
  at::Tensor windows = xp.as_strided(sizes, strides, xp.storage_offset());  // [N, *O, C, *K]
  int64_t L = 1, CK = xp.size(1);
  for (int64_t d = 0; d < s; ++d) {
    L *= out[d];
    CK *= k[d];
  }
  return windows.reshape({xp.size(0), L, CK});
}

// Zero-pads the spatial dims of x: pad[d] = (lo, hi), negative values crop.
at::Tensor pad_spatial(const at::Tensor& x, const std::vector<std::pair<int64_t, int64_t>>& pad) {
  std::vector<int64_t> p;  // constant_pad_nd order: last dim first
  bool any = false;
  for (int64_t d = static_cast<int64_t>(pad.size()) - 1; d >= 0; --d) {
    p.push_back(pad[d].first);
    p.push_back(pad[d].second);
    any = any || pad[d].first != 0 || pad[d].second != 0;
  }
  return any ? at::constant_pad_nd(x, p, 0) : x;
}

// shaders/im2col.slang's Params.
struct Im2colParams {
  uint64_t x, out;
  uint32_t items, ngroups, N, H, W, OH, OW, KH, KW, sh, sw, dh, dw;
  int32_t ph, pw;
  uint32_t rs, xsn, xsc, xsh, xsw, cn, chunk;
};
static_assert(sizeof(Im2colParams) == 104, "must match shaders/im2col.slang");

// The rows conv_forward's products read, rows[r rs + n L + l] for
// r = (c KH + kh) KW + kw and l the output position, of a 2-D convolution's
// unpadded input x [N, C, H, W] (pad[d] = (lo, hi)), by shaders/im2col.slang
// (M90); false where it does not apply (not 2-D, an element size without a
// kernel, offsets past 32 bits): the caller copies a view of the padded
// input instead.
bool im2col_rows(const at::Tensor& x, const at::Tensor& rows, int64_t rs, const std::vector<int64_t>& k,
                 at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                 at::IntArrayRef dilation, const std::vector<int64_t>& out) {
  const char* label = x.itemsize() == 2 ? "b2" : x.itemsize() == 4 ? "b4" : x.itemsize() == 8 ? "b8" : nullptr;
  if (x.dim() != 4 || label == nullptr || x.scalar_type() != rows.scalar_type() || rows.numel() >= kKernelOffsets) {
    return false;
  }
  int64_t span = 0;
  for (int64_t d = 0; d < 4; ++d) {
    if (x.stride(d) < 0) return false;
    span += (x.size(d) - 1) * x.stride(d);
  }
  // One thread per output position and chunk of taps (im2col.slang): the
  // taps split only where the positions alone are under 64K threads.
  int64_t N = x.size(0), C = x.size(1), taps = k[0] * k[1], positions = C * N * out[0] * out[1];
  int64_t chunks = std::min<int64_t>(taps, std::max<int64_t>(1, (65536 + positions - 1) / std::max<int64_t>(positions, 1)));
  int64_t chunk = (taps + chunks - 1) / chunks;
  chunks = (taps + chunk - 1) / chunk;
  int64_t items = positions * chunks;
  if (span >= kKernelOffsets || items >= kKernelOffsets || positions == 0) {
    return false;
  }
  Im2colParams p{};
  p.x = gpu_address(x);
  p.out = gpu_address_out(rows);
  p.items = static_cast<uint32_t>(items);
  p.ngroups = static_cast<uint32_t>(std::min<int64_t>((items + 255) / 256, kMaxGroups));
  p.cn = static_cast<uint32_t>(C * N);
  p.chunk = static_cast<uint32_t>(chunk);
  p.N = static_cast<uint32_t>(N);
  p.H = static_cast<uint32_t>(x.size(2));
  p.W = static_cast<uint32_t>(x.size(3));
  p.OH = static_cast<uint32_t>(out[0]);
  p.OW = static_cast<uint32_t>(out[1]);
  p.KH = static_cast<uint32_t>(k[0]);
  p.KW = static_cast<uint32_t>(k[1]);
  p.sh = static_cast<uint32_t>(stride[0]);
  p.sw = static_cast<uint32_t>(stride[1]);
  p.dh = static_cast<uint32_t>(dilation[0]);
  p.dw = static_cast<uint32_t>(dilation[1]);
  p.ph = static_cast<int32_t>(pad[0].first);
  p.pw = static_cast<int32_t>(pad[1].first);
  p.rs = static_cast<uint32_t>(rs);
  p.xsn = static_cast<uint32_t>(x.stride(0));
  p.xsc = static_cast<uint32_t>(x.stride(1));
  p.xsh = static_cast<uint32_t>(x.stride(2));
  p.xsw = static_cast<uint32_t>(x.stride(3));
  dispatch(std::string("im2col_") + label, {}, p, p.ngroups);
  return true;
}

// Whether conv_forward's batched product over im2col columns writes its
// result as [N, Co, L] in place (gemmsg.slang's SEG, M273), rather than
// [Co, N L] and a transposing copy: by default on Intel, where the copy took
// 2-3% of ResNet-18's training step on the HD 530. TORCH_VK_CONV_SEG=0 or 1
// forces it (the same bits either way).
bool conv_segmented_store() {
  static const int forced = [] {
    const char* e = std::getenv("TORCH_VK_CONV_SEG");
    return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  if (forced >= 0) return forced == 1;
  VK_PER_DEVICE(bool, intel, vkt_vendor_id() == 0x8086);
  return intel;
}

// shaders/conv4s.slang's Params.
struct Conv4sParams {
  uint64_t x, w, y, bias;
  uint32_t cog, cg, ko, kh;
  int32_t off_d, off_h;
  uint32_t nv, plane;
  int32_t x_sn, w_sm, y_sn, y_sc;
  uint32_t wp, wo, hp, ho;
  uint32_t groups, kg;
};
static_assert(sizeof(Conv4sParams) == 104, "must match shaders/conv4s.slang");

// shaders/conv4s.slang's tiles (its axis TILE): label, rows per workgroup
// (WY R), columns per workgroup (16 lanes x 4 NC).
struct Conv4sTile {
  const char* label;
  int64_t rows, cols;
};
constexpr Conv4sTile kConv4sR8N1 = {"r8n1", 16, 64}, kConv4sR4N2 = {"r4n2", 8, 128}, kConv4sR8N2 = {"r8n2", 16, 128},
                     kConv4sR4N1 = {"r4n1", 8, 64};

bool arm_gpu() {
  VK_PER_DEVICE(bool, arm, vkt_vendor_id() == 0x13B5);
  return arm;
}

const char* dwconv_label(at::ScalarType t);

// Whether float16 (bfloat16) convolutions keep their columns, gradients and
// products in that dtype where its products have no cooperative matrices:
// where gemm() runs them on gemmsg.slang's 16-bit instances (M128), whose
// results have the bits of the float32 product of widened copies, so the
// convolution's result is the bits of the float32 route it replaces, rounded
// once, without the widening copies (M190). Elsewhere (Arm, which keeps
// gemm4s; a device without 16-bit storage) they are widened to float32 as
// before. TORCH_VK_CONV16=widen: always widened, for comparisons.
// one_by_one: whether the convolution is 1 x 1 with one group (its
// kernel's every dim 1), the only ones it holds for on Intel (M239).
bool conv16_gemmsg(at::ScalarType t, bool one_by_one) {
  // TORCH_VK_CONV16=widen turns it off, =gemmsg on where it runs, =gemmsg1x1
  // on for 1 x 1 convolutions only. By default on AMD (M190), and on Intel
  // for 1 x 1 convolutions only: on the HD 530 its 3 x 3 gradients made
  // ResNet-18's training step slower (M190, M239).
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_CONV16");
    if (e == nullptr) return 0;
    if (std::strcmp(e, "widen") == 0) return 1;
    if (std::strcmp(e, "gemmsg") == 0) return 2;
    return std::strcmp(e, "gemmsg1x1") == 0 ? 3 : 0;
  }();
  auto runs = [](at::ScalarType u) {
    uint32_t lanes = gemmsg_lanes();
    const char* label = storage_label(u);
    bool on = env == 2 || env == 3 || (env == 0 && (vkt_vendor_id() == 0x1002 || vkt_vendor_id() == 0x8086));
    return on && lanes != 0 && label != nullptr && !coop_matmul16(u) && dwconv_label(u) != nullptr &&
           vkt_kernel_subgroup_size((std::string("gemmsg_") + label).c_str()) == lanes;
  };
  VK_PER_DEVICE(bool, f16, runs(at::kHalf));
  VK_PER_DEVICE(bool, bf16, runs(at::kBFloat16));
  VK_PER_DEVICE(bool, all, env == 2 || (env == 0 && vkt_vendor_id() == 0x1002));
  if (!all && !one_by_one) return false;
  return t == at::kHalf ? f16 : t == at::kBFloat16 ? bf16 : false;
}

// Whether w [Co, C / groups, *K] is a 1 x 1 kernel with one group.
bool one_by_one(const at::Tensor& w, int64_t groups) {
  if (groups != 1 || w.dim() < 3) return false;
  for (int64_t d = 2; d < w.dim(); ++d) {
    if (w.size(d) != 1) return false;
  }
  return true;
}

// TORCH_VK_CONV16=widen1x1: 16-bit pointwise convolutions on gemmsg GPUs
// as before M192, on widened copies (forward and weight gradient).
bool conv16_pointwise() {
  static const bool on = [] {
    const char* env = std::getenv("TORCH_VK_CONV16");
    return env == nullptr || std::strcmp(env, "widen1x1") != 0;
  }();
  return on;
}

// The tile, from docs/log/M47's sweeps: on Mali 4 rows x 8 columns per lane
// (more rows spill float32 accumulators there), elsewhere (Intel) 8 x 4,
// and 8 x 8 for float16 arithmetic; on Intel 4 x 4 for float16 and bfloat16
// storage (docs/log/M193: widening their pieces per tap, 8 rows spilled
// accumulators in the HD 530's inner loop; 4 rows took 16-29% less time,
// though 2-D convolutions still trail float32's 8 x 4). The tiles sum each
// output in the same order: the bits do not depend on the tile.
// TORCH_VK_CONV4S_TILE=r8n1, r4n2 or r4n1 (16-bit storage only) chooses
// one, for comparisons.
const Conv4sTile& conv4s_tile(at::ScalarType t, bool half_math) {
  static const char* env = std::getenv("TORCH_VK_CONV4S_TILE");
  bool storage16 = !half_math && (t == at::kHalf || t == at::kBFloat16);
  if (env != nullptr && !half_math) {
    if (std::strcmp(env, "r8n1") == 0) return kConv4sR8N1;
    if (std::strcmp(env, "r4n2") == 0) return kConv4sR4N2;
    if (std::strcmp(env, "r4n1") == 0 && storage16) return kConv4sR4N1;
  }
  if (arm_gpu()) return kConv4sR4N2;
  if (half_math) return kConv4sR8N2;
  VK_PER_DEVICE(bool, intel, vkt_vendor_id() == 0x8086);
  return storage16 && intel ? kConv4sR4N1 : kConv4sR8N1;
}

// Whether a stride-1 convolution of type t with kw inner taps runs as
// shaders/conv4s.slang: where the device runs it (16-lane subgroups with
// shuffles: Intel's and Mali's Valhall GPUs) and it was measured faster than
// im2col columns and a matrix product (docs/log/M47): on Intel always; on
// Mali for float16 arithmetic, and float16 and bfloat16 with 5 or more
// inner taps (float32, and 16-bit types with 3 or 4 taps, stay with
// gemm4s's product, as fast or faster there). TORCH_VK_CONV=im2col never,
// =direct wherever it runs.
const std::string& conv_choice() {
  static const std::string choice = [] {
    const char* env = std::getenv("TORCH_VK_CONV");
    return std::string(env != nullptr ? env : "");
  }();
  return choice;
}

bool use_conv4s(at::ScalarType t, int64_t kw, bool half_math) {
  const std::string& choice = conv_choice();
  VK_PER_DEVICE(bool, runs, choice != "im2col" && vkt_kernel_subgroup_size("conv4s_f32_d1_r8n1") == 16);
  VK_PER_DEVICE(bool, f16, runs && has_feature(kFeatureFloat16) && has_feature(kFeatureInt16));
  VK_PER_DEVICE(bool, bf16, runs && has_feature(kFeatureInt16));
  bool can = t == at::kFloat ? runs : t == at::kHalf ? f16 : t == at::kBFloat16 ? bf16 : false;
  if (!can || choice == "direct" || !arm_gpu()) return can;
  return half_math || (t != at::kFloat && kw >= 5);
}

// The tile with which a stride-2 2-D convolution with dilation 1 runs as
// conv4s.slang's s2 variant (where use_conv4s; docs/log/M205), or nullptr
// where it doesn't. By default on Intel, where it was measured faster on the
// HD 530 than im2col columns and a product:
// - grouped, with 4 rows (4 x 4 a lane: 7-12% faster than 8 rows in float32
//   there), at least 8 outputs a group in float32 (with 4 it was no faster)
//   and 4 in 16-bit storage;
// - ungrouped with up to 32 input channels (a network's stem; with 64 it
//   was 12-16% slower), with conv4s_tile's tile and at least its rows a
//   subgroup of outputs.
// TORCH_VK_CONV4S_S2=0 never, =1 wherever it runs (with those tiles).
const Conv4sTile* conv4s_stride2(at::ScalarType t, bool half_math, int64_t groups, int64_t Cg, int64_t Cog) {
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_CONV4S_S2");
    return e == nullptr ? -1 : std::strcmp(e, "0") == 0 ? 0 : 1;
  }();
  if (env == 0 || half_math || arm_gpu()) return nullptr;  // (tiles of 8 columns a lane: no s2 variant)
  const Conv4sTile* tile = groups > 1 ? &kConv4sR4N1 : &conv4s_tile(t, half_math);
  if (tile->cols != 64) return nullptr;  // (TORCH_VK_CONV4S_TILE=r4n2: no s2 variant)
  VK_PER_DEVICE(bool, intel, vkt_vendor_id() == 0x8086);
  bool measured = groups > 1 ? Cog >= (t == at::kFloat ? 8 : 4) : Cg <= 32 && Cog >= tile->rows / 2;
  return env == 1 || (intel && measured) ? tile : nullptr;
}

// A convolution by shaders/conv4s.slang (where use_conv4s), reading
// the zero-padded input in place: no im2col columns. Stride 1, or stride 2
// where conv4s_stride2 says. The input is copied
// once into a buffer padded as the kernel needs (rows of Wp, a multiple of
// 4 values, for 2-D and 3-D; each channel's plane a multiple of 4; slack at
// the end for the columns and taps read past the last valid one), the
// weight into rows of KW taps padded to a multiple of 4. Returns an
// undefined tensor where it does not apply.
at::Tensor conv_direct(const at::Tensor& x_in, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                       at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad_in,
                       at::IntArrayRef dilation, int64_t groups, at::IntArrayRef out) {
  at::ScalarType t = x_in.scalar_type();
  int64_t s = x_in.dim() - 2, N = x_in.size(0), C = x_in.size(1), Co = w.size(0);
  bool half_math = t == at::kHalf && fp16_arithmetic();
  if (!use_conv4s(t, w.size(-1), half_math) || w.scalar_type() != t ||
      (bias.has_value() && bias->defined() && bias->scalar_type() != t)) {
    return {};
  }
  // Stride 2 (both dims of a 2-D convolution, dilation 1): conv4s's s2
  // variant, where conv4s_stride2 says (docs/log/M205).
  const Conv4sTile* s2_tile = s == 2 && stride[0] == 2 && stride[1] == 2 && dilation[0] == 1 && dilation[1] == 1
                                  ? conv4s_stride2(t, half_math, groups, C / groups, Co / groups)
                                  : nullptr;
  bool s2 = s2_tile != nullptr;
  for (int64_t d = 0; d < s && !s2; ++d) {
    if (stride[d] != 1) return {};
  }
  int64_t KW = w.size(-1), DW = dilation[s - 1];
  if (DW != 1 && DW != 2 && DW != 3 && DW != 5) return {};  // (the kernel's variants: axis D)
  // (fewer than 3 inner taps, padded to 4, waste half the work or more:
  // M46's transposed-convolution phases, with 2 taps, ran 1.5x slower)
  if (KW < 3) return {};
  int64_t Cg = C / groups, Cog = Co / groups;
  // On Intel, 1-D and 2-D stride-1 convolutions with 3 inner taps and 64 or
  // more input channels, ungrouped, take im2col columns and gemmsg's product
  // instead: since gemmsg's shared memory per lane count (M249) they ran
  // 4-37% faster that way on the HD 530 (3 x 3 with 128 channels at 28^2:
  // float32 16.7 -> 14.0 ms, bfloat16 20.1 -> 14.8), while with fewer
  // channels, more taps, 3-D or the 16-bit arithmetic the direct kernel
  // stays faster, up to 3x (M270). TORCH_VK_CONV=direct keeps them direct.
  VK_PER_DEVICE(bool, intel, vkt_vendor_id() == 0x8086);
  if (intel && !s2 && !half_math && s <= 2 && groups == 1 && KW == 3 && Cg >= 64 && conv_choice() != "direct") {
    return {};
  }
  // Crop for negative padding; then the padded sizes.
  at::Tensor x = x_in;
  std::vector<std::pair<int64_t, int64_t>> pad = pad_in;
  for (int64_t d = 0; d < s; ++d) {
    if (pad[d].first < 0) {
      x = x.narrow(2 + d, -pad[d].first, x.size(2 + d) + pad[d].first);
      pad[d].first = 0;
    }
    if (pad[d].second < 0) {
      x = x.narrow(2 + d, 0, x.size(2 + d) + pad[d].second);
      pad[d].second = 0;
    }
  }
  std::vector<int64_t> padded(s);
  for (int64_t d = 0; d < s; ++d) padded[d] = x.size(2 + d) + pad[d].first + pad[d].second;
  int64_t Wo = out[s - 1], Wp = s == 1 ? padded[0] : ceil_div(padded[s - 1], 4) * 4;
  int64_t Hp = s >= 2 ? padded[s - 2] : 1, Ho = s >= 2 ? out[s - 2] : 1, Dp = s == 3 ? padded[0] : 1,
          Do = s == 3 ? out[0] : 1;
  int64_t plane = ceil_div(Dp * Hp * Wp, 4) * 4;
  // (virtual columns: up to the last output's, rounded up to whole workgroups of columns)
  // (s2: the output's columns, rows of Wv, Wo rounded up to a multiple of 4)
  int64_t Wv = ceil_div(Wo, 4) * 4;
  int64_t nv = s2 ? (Ho - 1) * Wv + Wo : ((Do - 1) * Hp + (Ho - 1)) * Wp + Wo;
  if (s >= 2 && Wo < 8) return {};  // (mostly wrapped columns: the columns' product does better)
  // (few output positions, many channels: the product of columns did better
  // on both GPUs measured, e.g. 1024 channels over 242 frames)
  if (N * nv < 2048) return {};
  int64_t KH = s >= 2 ? w.size(-2) : 1, KD = s == 3 ? w.size(2) : 1, KO = KD * KH;
  int64_t off_h = s >= 2 ? dilation[s - 2] * Wp : 0, off_d = s == 3 ? dilation[0] * Hp * Wp : 0;
  const Conv4sTile& tile = s2 ? *s2_tile : conv4s_tile(t, half_math);
  int64_t cols = tile.cols;
  int64_t reach = ceil_div(nv, cols) * cols + (KD - 1) * off_d + (KH - 1) * off_h + (KW + 8) * DW + 32;
  if (s2) {
    // (the last lane's row 2 oh, columns up to 2 Wv, and its taps)
    int64_t ohm = (ceil_div(nv, cols) * cols - 1) / Wv;
    reach = (2 * ohm + KH - 1) * Wp + 2 * Wv + KW + 8 + 32;
  }
  int64_t slack = std::max<int64_t>(0, reach - plane);
  int64_t total = N * C * plane + slack;
  if (total >= (int64_t(1) << 31) || N * Co * (Do * Ho * Wo) >= (int64_t(1) << 31) || N * groups > 65535 ||
      Co * Cg * KO * (ceil_div(KW, 4) * 4) >= kKernelOffsets ||  // (the padded weight's offsets: docs/log/M56)
      ceil_div(nv, cols) > 65535 || ceil_div(Cog, tile.rows) > 65535) {
    return {};
  }
  at::Tensor xbuf = at::zeros({total}, x.options());
  {
    at::Tensor view = xbuf.narrow(0, 0, N * C * plane).view({N, C, plane}).narrow(2, 0, Dp * Hp * Wp);
    std::vector<int64_t> grid = {N, C};
    if (s == 3) grid.push_back(Dp);
    if (s >= 2) grid.push_back(Hp);
    grid.push_back(Wp);
    view = view.reshape(grid);
    for (int64_t d = 0; d < s; ++d) view = view.narrow(2 + d, pad[d].first, x.size(2 + d));
    view.copy_(x);
  }
  int64_t KW4 = ceil_div(KW, 4) * 4;
  at::Tensor a = at::zeros({Co, Cg * KO, KW4}, w.options());
  a.narrow(2, 0, KW).copy_(w.reshape({Co, Cg * KO, KW}));
  std::vector<int64_t> out_shape = {N, Co};
  out_shape.insert(out_shape.end(), out.begin(), out.end());
  at::Tensor y = at::empty(out_shape, x.options());
  bool use_bias = bias.has_value() && bias->defined();
  at::Tensor b = use_bias ? bias->contiguous() : at::Tensor();
  Conv4sParams p{};
  p.x = gpu_address(xbuf);
  p.w = gpu_address(a);
  p.y = gpu_address_out(y);
  p.bias = use_bias ? gpu_address(b) : 0;
  p.cog = static_cast<uint32_t>(Cog);
  p.cg = static_cast<uint32_t>(Cg);
  p.ko = static_cast<uint32_t>(KO);
  p.kh = static_cast<uint32_t>(KH);
  p.off_d = static_cast<int32_t>(off_d);
  p.off_h = static_cast<int32_t>(off_h);
  p.nv = static_cast<uint32_t>(nv);
  p.plane = static_cast<uint32_t>(plane);
  p.x_sn = static_cast<int32_t>(C * plane);
  p.w_sm = static_cast<int32_t>(Cg * KO * KW4);
  p.y_sc = static_cast<int32_t>(Do * Ho * Wo);
  p.y_sn = static_cast<int32_t>(Co * Do * Ho * Wo);
  p.wp = static_cast<uint32_t>(s2 ? Wv : s == 1 ? nv : Wp);
  p.wo = static_cast<uint32_t>(s == 1 ? nv : Wo);
  p.hp = static_cast<uint32_t>(s == 3 ? Hp : nv);
  p.ho = static_cast<uint32_t>(s == 3 ? Ho : nv);
  p.groups = static_cast<uint32_t>(groups);
  p.kg = static_cast<uint32_t>(KW4 / 4);
  dispatch(std::string("conv4s_") + (half_math ? "f16h" : storage_label(t)) +
               (s2 ? std::string("_s2_") : "_d" + std::to_string(DW) + "_") + tile.label,
           {use_bias ? 1u : 0u}, p,
           static_cast<uint32_t>(ceil_div(nv, cols)), static_cast<uint32_t>(ceil_div(Cog, tile.rows)),
           static_cast<uint32_t>(N * groups));
  return y;
}

// shaders/convcm.slang's Params.
struct ConvcmParams {
  uint64_t x, w, y, bias;
  uint32_t m, n, k, C, H, W, OW, L, KW, sh, sw, dh, dw;
  int32_t ph, pw;
  uint32_t kr, kc, splits;
  uint64_t ws;
  uint32_t Cx, mo;
};
static_assert(sizeof(ConvcmParams) == 120, "must match shaders/convcm.slang");

// Whether 2-D convolutions of 16-bit type t run as shaders/convcm.slang:
// where the device multiplies that type on cooperative matrices (gemmcm.slang)
// and runs the kernel in subgroups of 32. Its large tile needs 38 KiB of
// shared memory; with less (AMD's RDNA2 integrated GPUs' 32 KiB), the
// medium tile stands in for it, as in gemmcm.slang (M207, M241).
// TORCH_VK_CONV=im2col turns it off.
bool use_convcm(at::ScalarType t) {
  static const bool off = [] {
    const char* env = std::getenv("TORCH_VK_CONV");
    return env != nullptr && std::string(env) == "im2col";
  }();
  static const bool f16 = !off && coop_matmul16(at::kHalf) && vkt_kernel_subgroup_size("convcm_f16_l") == 32;
  static const bool bf16 = !off && coop_matmul16(at::kBFloat16) && vkt_kernel_subgroup_size("convcm_bf16_l") == 32;
  return t == at::kHalf ? f16 : t == at::kBFloat16 ? bf16 : false;
}

// An ungrouped 2-D float16 or bfloat16 convolution with more than one tap
// as an implicit product on cooperative matrices (shaders/convcm.slang,
// docs/log/M110): the weight as [Co, KH KW C], and the product reads the
// input's windows in place (channels last or first) instead of im2col
// columns, writing [N, Co, OH, OW] directly (channels last where the
// input or the weight is: the layout convolution() returns then). Any C:
// channels first, the weight's rows padded to a multiple of 8, where C is
// not a multiple of 8 (an image's 3 channels). Returns an
// undefined tensor where it does not apply.
at::Tensor conv_implicit(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                         at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                         at::IntArrayRef dilation, int64_t groups, at::IntArrayRef out) {
  at::ScalarType t = x.scalar_type();
  bool use_bias = bias.has_value() && bias->defined();
  if (x.dim() != 4 || groups < 1 || !use_convcm(t) || w.scalar_type() != t ||
      (use_bias && bias->scalar_type() != t)) {
    return {};
  }
  // (C and Cm: a group's input and output channels; Cx and Co: x's and y's)
  int64_t N = x.size(0), Cx = x.size(1), C = Cx / groups, H = x.size(2), W = x.size(3), Co = w.size(0),
          Cm = Co / groups, KH = w.size(2), KW = w.size(3);
  // (k8: the weight's rows padded to a multiple of 8 for C not one, whose
  // pieces of the input then take each value's own tap)
  int64_t L = out[0] * out[1], n = N * L, k = KH * KW * C, k8 = ceil_div(k, 8) * 8;
  bool any_c = C % 8 != 0;
  // (groups, M113: each group's product in its own workgroups (z), for
  // groups of a multiple of 8 channels; of 4, ResNeXt's first stage, it was
  // no faster than conv_few_outputs on the L40S, 0.42 ms against 0.40)
  if (KH * KW < 2 || k == 0 || x.numel() >= kKernelOffsets || N * Co * L >= kKernelOffsets ||
      Co * k8 >= kKernelOffsets || groups > kMaxGroups || (groups > 1 && any_c)) {
    return {};
  }
  int64_t bm = 0, bn = 0, splits = 1, kc = k8;
  const char* tile = groups > 1 && Cm <= 64 ? nullptr : coop_tile(Cm, n, k8, bm, bn);
  if (tile == nullptr && groups > 1) {
    tile = "s";  // (the small tile: a group's few rows, or too few tiles; its groups fill the GPU)
    bm = 64;
    bn = 128;
  } else if (tile == nullptr) {
    // Too few output tiles to fill the GPU (ResNet's 512 channels at 7 x 7):
    // the small tile with k split into pieces, enough for about two
    // workgroups per SM, of at least 16 blocks of k (M112). Unsplit, this
    // ran 15 % slower than the columns' product split along k.
    // (TORCH_VK_CONVCM=nosplit: the columns there, for comparisons)
    static const bool nosplit = [] {
      const char* env = std::getenv("TORCH_VK_CONVCM");
      return env != nullptr && std::string(env) == "nosplit";
    }();
    if (nosplit) {
      return {};
    }
    tile = "s";
    bm = 64;
    bn = 128;
    int64_t tiles = ceil_div(Co, bm) * ceil_div(n, bn), units = std::max<int64_t>(vkt_compute_units(), 32);
    splits = std::clamp<int64_t>(ceil_div(2 * units, tiles), 1, std::max<int64_t>(1, k8 / (16 * 32)));
    kc = ceil_div(ceil_div(k8, splits), 32) * 32;
    splits = ceil_div(k8, kc);
  }
  if (ceil_div(n, bn) > kMaxGroups || ceil_div(Co, bm) > kMaxGroups || N > kMaxGroups ||
      N * splits * Co * L >= kKernelOffsets) {
    return {};
  }
  // The input as it is where it is channels last (16-byte loads) or
  // contiguous (channels first); else a contiguous copy. Narrow outputs
  // (rows of fewer than 16 positions) read a channels-last copy: channels
  // first, a subgroup's loads of one channel span several short rows (on the
  // L40S, 256 channels at 14 x 14 took 0.156 ms, against 0.135 with the copy).
  // (TORCH_VK_CONVCM=last: the copy everywhere, for comparisons)
  static const bool copy_last = [] {
    const char* env = std::getenv("TORCH_VK_CONVCM");
    return env != nullptr && std::string(env) == "last";
  }();
  at::Tensor xl = x.permute({0, 2, 3, 1});
  bool last = !any_c && (xl.is_contiguous() || copy_last || out[1] < 16);
  at::Tensor xc = last ? xl.contiguous() : x.contiguous();
  if (last && gpu_address(xc) % 16 != 0) {
    last = false;  // (a view at an odd offset: not for 16-byte loads)
    xc = x.contiguous();
  }
  at::Tensor wc;  // [Co, KH, KW, C], rows padded to k8
  if (any_c) {
    wc = at::zeros({Co, k8}, w.options());
    wc.narrow(1, 0, k).view({Co, KH, KW, C}).copy_(w.permute({0, 2, 3, 1}));
  } else {
    wc = w.permute({0, 2, 3, 1}).contiguous();
  }
  at::Tensor b = use_bias ? bias->contiguous() : at::Tensor();
  if (gpu_address(wc) % 16 != 0) {
    return {};
  }
  // (channels last where the result is to be: convolution() keeps it so)
  bool y_last = x.suggest_memory_format() == at::MemoryFormat::ChannelsLast ||
                w.suggest_memory_format() == at::MemoryFormat::ChannelsLast;
  at::Tensor y = at::empty({N, Co, out[0], out[1]},
                           x.options().memory_format(y_last ? at::MemoryFormat::ChannelsLast
                                                            : at::MemoryFormat::Contiguous));
  ConvcmParams p{};
  p.x = gpu_address(xc);
  p.w = gpu_address(wc);
  p.y = gpu_address_out(y);
  p.bias = use_bias ? gpu_address(b) : 0;
  p.m = static_cast<uint32_t>(Cm);
  p.mo = static_cast<uint32_t>(Co);
  p.n = static_cast<uint32_t>(n);
  p.k = static_cast<uint32_t>(k8);
  p.kr = static_cast<uint32_t>(k);
  p.C = static_cast<uint32_t>(C);
  p.Cx = static_cast<uint32_t>(Cx);
  p.H = static_cast<uint32_t>(H);
  p.W = static_cast<uint32_t>(W);
  p.OW = static_cast<uint32_t>(out[1]);
  p.L = static_cast<uint32_t>(L);
  p.KW = static_cast<uint32_t>(KW);
  p.sh = static_cast<uint32_t>(stride[0]);
  p.sw = static_cast<uint32_t>(stride[1]);
  p.dh = static_cast<uint32_t>(dilation[0]);
  p.dw = static_cast<uint32_t>(dilation[1]);
  p.ph = static_cast<int32_t>(pad[0].first);
  p.pw = static_cast<int32_t>(pad[1].first);
  p.kc = static_cast<uint32_t>(kc);
  p.splits = static_cast<uint32_t>(splits);
  at::Tensor ws = splits > 1 ? at::empty({N * splits, Co, L}, x.options().dtype(at::kFloat)) : at::Tensor();
  if (splits > 1) {
    p.ws = gpu_address_out(ws);
    p.y = 0;
  }
  dispatch(std::string(t == at::kHalf ? "convcm_f16_" : "convcm_bf16_") + tile,
           {use_bias ? 1u : 0u, last ? 0u : any_c ? 2u : 1u, y_last ? 1u : 0u, splits > 1 ? 1u : 0u,
            groups > 1 ? 1u : 0u},
           p, static_cast<uint32_t>(ceil_div(n, bn)), static_cast<uint32_t>(ceil_div(Cm, bm)),
           static_cast<uint32_t>(groups > 1 ? groups : splits));
  if (splits > 1) {
    // (the pieces added up in a fixed order, the bias added, rounded once)
    at::Tensor bias3 = use_bias ? b.view({1, Co, 1}).expand({N, Co, L}) : at::Tensor();
    split_k_finish(ws, splits, y.view({N, Co, L}), use_bias ? &bias3 : nullptr);
  }
  return y;
}

// shaders/convcmw.slang's Params.
struct ConvcmwParams {
  uint64_t x, g, ws;
  uint32_t m, n, k, kc, C, H, W, OW, L, KW, sh, sw, dh, dw;
  int32_t ph, pw;
  uint32_t Cx, mo, G, pad_;
};
static_assert(sizeof(ConvcmwParams) == 104, "must match shaders/convcmw.slang");

// The weight's gradient of an ungrouped 2-D float16 or bfloat16 convolution
// with more than one tap, where use_convcm, as an implicit product on
// cooperative matrices (shaders/convcmw.slang, docs/log/M110): g read in
// place, the input channels last (a copy unless it is so already), and no
// im2col rows. The sum over the N OH OW output positions is split into
// pieces enough to fill the GPU, whose float32 sums are added up
// in a fixed order (a sum over the pieces) and rounded once as they are
// copied into the weight's layout. Needs stride 1 and C a multiple of 8, or
// C not one (any stride; x read one value at a time), and OH OW a multiple
// of 8 or at least 64 (g read one value at a time) (M112).
// Returns an undefined tensor where it does not apply.
at::Tensor weight_grad_implicit(const at::Tensor& x, const at::Tensor& g, at::IntArrayRef wsize,
                                at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                                at::IntArrayRef dilation, int64_t groups) {
  at::ScalarType t = x.scalar_type();
  static const bool f16 = vkt_kernel_subgroup_size("convcmw_f16_l") == 32;
  static const bool bf16 = vkt_kernel_subgroup_size("convcmw_bf16_l") == 32;
  if (x.dim() != 4 || groups < 1 || groups > kMaxGroups || !use_convcm(t) || !(t == at::kHalf ? f16 : bf16) ||
      g.scalar_type() != t) {
    return {};
  }
  // (C and Cm: a group's channels of x and of g, M113; Cx and Co: all of them)
  int64_t N = x.size(0), Cx = x.size(1), C = Cx / groups, H = x.size(2), W = x.size(3), Co = g.size(1),
          Cm = Co / groups, KH = wsize[2], KW = wsize[3], OW = g.size(3), L = g.size(2) * OW;
  int64_t n = KH * KW * C, k = N * L;
  // (C not a multiple of 8, e.g. an image's 3 channels: x read channels
  // first, one value at a time, each under its own tap; M112)
  bool bf = C % 8 != 0;
  // (stride 1 only, but for bf: with a stride, the rows are a quarter as
  // large, and the implicit product was no faster on the L40S: 64 to 128
  // channels from 56 x 56 at stride 2, 0.122 ms with the rows, 0.132
  // without; ResNet's stem, 3 channels at stride 2, see M112)
  // (grouped, M113: the rows are a product per group; any stride)
  // (groups of fewer than 8 channels: conv_grouped_weight_grad, which for
  // ResNeXt's groups of 4 at 56 x 56 took 0.46 ms against this one's 1.37)
  if (KH * KW < 2 || k == 0 || (!bf && groups == 1 && (stride[0] != 1 || stride[1] != 1)) ||
      (groups > 1 && C < 8) ||
      x.numel() >= kKernelOffsets ||
      g.numel() >= kKernelOffsets) {
    return {};
  }
  // (OH OW not a multiple of 8: g read one value at a time, which for
  // ResNet's 14 x 14 outputs took 0.190 ms against the rows' 0.215 on the
  // L40S, but for its 7 x 7 ones 0.214 against 0.185: not for fewer than 64
  // positions, whose pieces of 8 cross from one sample's row into the next
  // too often. There, with a group's output channels a multiple of 8, g
  // channels last instead (a copy unless it is so already), 8 channels at a
  // position in one load (AT, M113): on the L40S, ResNeXt's 1024 channels in
  // groups of 32 at 7 x 7 took 0.106 ms against the rows' 0.251, 64
  // channels 0.070 against 0.119, 2048 to 512 0.427 against 0.496, but 512
  // channels 0.196 against 0.182; at 14 x 14, AT was slower than one value
  // at a time for groups of 16, 0.181 ms against 0.150.
  // TORCH_VK_CONVCMW=noat: never AT, at: AT wherever a group's channels
  // allow, for comparisons; glast: the g-channels-last rule below)
  static const int at_env = [] {
    const char* env = std::getenv("TORCH_VK_CONVCMW");
    if (env == nullptr) return 0;
    std::string v(env);
    return v == "noat" ? 1 : v == "at" ? 2 : v == "glast" ? 3 : 0;
  }();
  bool aligned = L % 8 == 0;
  // (g channels last already, as in a channels-last model's backward: AT
  // whatever OH OW, reading g in place instead of copying it contiguous.
  // Off until measured on the L40S, the only GPU with cooperative matrices
  // it has been tested on so far: TORCH_VK_CONVCMW=glast turns it on.)
  bool g_last = at_env == 3 && g.dim() == 4 && !g.is_contiguous() &&
                g.is_contiguous(at::MemoryFormat::ChannelsLast);
  bool at_mode = Cm % 8 == 0 && at_env != 1 && ((!aligned && L < 64) || g_last || at_env == 2);
  if (!aligned && !at_mode && L < 64) {
    return {};
  }
  // ([N, H, W, C], or [N, C, H, W] for bf; [N, Co, OH, OW], or [N, OH, OW, Co] for AT)
  at::Tensor xc = bf ? x.contiguous() : x.permute({0, 2, 3, 1}).contiguous();
  at::Tensor gc = at_mode ? g.permute({0, 2, 3, 1}).contiguous() : g.contiguous();
  if ((!bf && gpu_address(xc) % 16 != 0) || ((aligned || at_mode) && gpu_address(gc) % 16 != 0)) {
    return {};
  }
  // (the small tile for 64 channels or fewer: half the large tile's rows
  // would be empty; the medium tile for the large one where it does not
  // fit in shared memory, M241)
  bool small = Cm <= 64;
  static const bool large_fits = has_feature(kFeatureShared38K);
  const char* tile = small ? "s" : large_fits ? "l" : "m";
  int64_t bm = small ? 64 : 128, bn = small || !large_fits ? 128 : 256, bk = 32;
  int64_t tiles = ceil_div(Cm, bm) * ceil_div(n, bn) * groups,
          units = std::max<int64_t>(vkt_compute_units(), 32);
  // pieces of at least 16 blocks of k, enough for about 8 subgroups per SM:
  // one large tile's workgroup, two small ones' (on the L40S, 64 to 128
  // channels at stride 2 from 56 x 56 took 0.149 ms in two large tiles per
  // SM, 0.137 in one, the workspace's float32 sums costing more than the
  // second gained; 64 channels at 56 x 56 0.232 ms in one small tile per SM,
  // 0.182 in two)
  int64_t splits = std::clamp<int64_t>(ceil_div(units * (small ? 2 : 1), tiles), 1,
                                       std::max<int64_t>(1, k / (16 * bk)));
  int64_t kc = ceil_div(ceil_div(k, splits), bk) * bk;
  splits = ceil_div(k, kc);
  if (ceil_div(n, bn) > kMaxGroups || ceil_div(Cm, bm) > kMaxGroups || splits * groups > kMaxGroups ||
      splits * Co * n >= kKernelOffsets) {
    return {};
  }
  at::Tensor ws = at::empty({splits, Co, n}, x.options().dtype(at::kFloat));
  ConvcmwParams p{};
  p.x = gpu_address(xc);
  p.g = gpu_address(gc);
  p.ws = gpu_address_out(ws);
  p.m = static_cast<uint32_t>(Cm);
  p.mo = static_cast<uint32_t>(Co);
  p.G = static_cast<uint32_t>(groups);
  p.n = static_cast<uint32_t>(n);
  p.k = static_cast<uint32_t>(k);
  p.kc = static_cast<uint32_t>(kc);
  p.C = static_cast<uint32_t>(C);
  p.Cx = static_cast<uint32_t>(Cx);
  p.H = static_cast<uint32_t>(H);
  p.W = static_cast<uint32_t>(W);
  p.OW = static_cast<uint32_t>(OW);
  p.L = static_cast<uint32_t>(L);
  p.KW = static_cast<uint32_t>(KW);
  p.sh = static_cast<uint32_t>(stride[0]);
  p.sw = static_cast<uint32_t>(stride[1]);
  p.dh = static_cast<uint32_t>(dilation[0]);
  p.dw = static_cast<uint32_t>(dilation[1]);
  p.ph = static_cast<int32_t>(pad[0].first);
  p.pw = static_cast<int32_t>(pad[1].first);
  dispatch(std::string(t == at::kHalf ? "convcmw_f16_" : "convcmw_bf16_") + tile,
           {aligned ? 1u : 0u, bf ? 1u : 0u, at_mode ? 1u : 0u}, p,
           static_cast<uint32_t>(ceil_div(n, bn)), static_cast<uint32_t>(ceil_div(Cm, bm)),
           static_cast<uint32_t>(splits * groups));
  at::Tensor sum = splits > 1 ? ws.sum(0) : ws[0];  // [Co, KH KW C], float32
  at::Tensor gw = at::empty(wsize, x.options());
  gw.copy_(sum.view({Co, KH, KW, C}).permute({0, 3, 1, 2}));  // (rounded once)
  return gw;
}

// shaders/dwconv.slang's Params.
struct DwconvParams {
  uint64_t x, w, y, bias;
  uint32_t total, gstride, cm, m;
  uint32_t osz[4], isz[4], st[4], dl[4];
  int32_t pd[4];
};
static_assert(sizeof(DwconvParams) == 128, "must match shaders/dwconv.slang");

// dwconv.slang's variant (axis T) for dtype t on this device, or null.
const char* dwconv_label(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "f32";
    case at::kDouble: return has_feature(kFeatureFloat64) ? "f64" : nullptr;
    case at::kInt: return "i32";
    case at::kLong: return "i64";
    case at::kHalf: return has_feature(kFeatureFloat16) && has_feature(kFeatureInt16) ? "f16" : nullptr;
    case at::kBFloat16: return has_feature(kFeatureInt16) ? "bf16" : nullptr;
    default: return nullptr;
  }
}

// Whether shaders/dwconv.slang can take a depthwise convolution (x [N, G,
// *S], w [G M, 1, *K], output [N, G M, *O]) of dtype t: a variant for t
// on this device, and 32-bit element offsets. TORCH_VK_DWCONV=0 turns it
// off (comparisons: depthwise convolutions then take the grouped products).
bool dwconv_ok(const at::Tensor& x, at::IntArrayRef wsize, int64_t groups, at::IntArrayRef out) {
  static const bool off = [] {
    const char* env = std::getenv("TORCH_VK_DWCONV");
    return env != nullptr && std::strcmp(env, "0") == 0;
  }();
  int64_t s = x.dim() - 2, Co = wsize[0], L = 1, taps = 1;
  if (off || dwconv_label(x.scalar_type()) == nullptr || x.size(1) != groups || wsize[1] != 1 || Co % groups != 0) {
    return false;
  }
  for (int64_t d = 0; d < s; ++d) {
    L *= out[d];
    taps *= wsize[2 + d];
  }
  return x.size(0) * Co * L < (int64_t(1) << 31) && x.numel() < (int64_t(1) << 31) && Co * taps < (int64_t(1) << 31);
}

// dwconv.slang's sizes, strides, dilations and padding for x [N, G, *S], a
// weight of size wsize, output sizes out (all contiguous).
DwconvParams dwconv_params(const at::Tensor& x, at::IntArrayRef wsize, at::IntArrayRef stride,
                           const std::vector<std::pair<int64_t, int64_t>>& pad, at::IntArrayRef dilation,
                           int64_t groups, at::IntArrayRef out) {
  int64_t s = x.dim() - 2;
  DwconvParams p{};
  p.cm = static_cast<uint32_t>(wsize[0]);
  p.m = static_cast<uint32_t>(wsize[0] / groups);
  uint32_t* ksz[3] = {&p.osz[3], &p.isz[3], &p.st[3]};  // (KD, KH, KW ride in the 4th lanes)
  for (int64_t e = 0; e < 3; ++e) {
    int64_t d = e - (3 - s);  // (the spatial dim, or < 0 for a leading size-1 dim)
    p.osz[e] = d < 0 ? 1 : static_cast<uint32_t>(out[d]);
    p.isz[e] = d < 0 ? 1 : static_cast<uint32_t>(x.size(2 + d));
    *ksz[e] = d < 0 ? 1 : static_cast<uint32_t>(wsize[2 + d]);
    p.st[e] = d < 0 ? 1 : static_cast<uint32_t>(stride[d]);
    p.dl[e] = d < 0 ? 1 : static_cast<uint32_t>(dilation[d]);
    p.pd[e] = d < 0 ? 0 : static_cast<int32_t>(pad[d].first);
  }
  p.dl[3] = static_cast<uint32_t>(wsize[1]);  // (CG: input channels per group)
  return p;
}

// shaders/dwconv.slang's forward (MODE 0) for x [N, G CG, *S], w [G M, CG,
// *K]: one launch, x read in place (taps outside it skipped; negative
// padding crops), each output's input channels and taps summed in order in
// T (float32 for 16-bit types, rounded once), the bias added last.
at::Tensor dwconv_forward(const at::Tensor& x_in, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                          at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                          at::IntArrayRef dilation, int64_t groups, at::IntArrayRef out) {
  at::ScalarType t = x_in.scalar_type();
  bool use_bias = bias.has_value() && bias->defined();
  at::Tensor x = x_in.contiguous(), wc = w.contiguous();
  std::vector<int64_t> out_shape = {x.size(0), w.size(0)};
  out_shape.insert(out_shape.end(), out.begin(), out.end());
  at::Tensor y = at::empty(out_shape, x.options());
  at::Tensor b = use_bias ? bias->contiguous() : at::Tensor();
  DwconvParams p = dwconv_params(x, w.sizes(), stride, pad, dilation, groups, out);
  p.x = gpu_address(x);
  p.w = gpu_address(wc);
  p.y = gpu_address_out(y);
  p.bias = use_bias ? gpu_address(b) : 0;
  p.total = static_cast<uint32_t>(y.numel());
  uint32_t ngroups = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(p.total), &ngroups, &p.gstride));
  dispatch(std::string("dwconv_") + dwconv_label(t), {use_bias ? 1u : 0u, 0u}, p, ngroups);
  return y;
}

// shaders/dw2d.slang's Params.
struct Dw2dParams {
  uint64_t x, w, y, bias;
  uint32_t planes, C, H, W, Ho, Wo;
  int32_t ph, pw;
  uint32_t strips, per;
  float rwo;
  uint32_t pad_;
};
static_assert(sizeof(Dw2dParams) == 80, "must match shaders/dw2d.slang");

// Whether 2-D depthwise convolutions take shaders/dw2d.slang (strips of
// outputs, MODE 0's sums bit for bit) rather than dwconv.slang's MODE 0:
// on Intel and AMD GPUs, where it was measured (docs/log/M235, M262);
// TORCH_VK_DW2D=0 or 1 turns it off or on everywhere.
bool dw2d_wanted() {
  static const int forced = [] {
    const char* env = std::getenv("TORCH_VK_DW2D");
    return env == nullptr || *env == '\0' ? -1 : std::strcmp(env, "0") == 0 ? 0 : 1;
  }();
  if (forced >= 0) return forced == 1;
  VK_PER_DEVICE(bool, measured, vkt_vendor_id() == 0x8086 || vkt_vendor_id() == 0x1002);
  return measured;
}

// Outputs per strip (a column) in shaders/dw2d.slang (its R).
constexpr int64_t kDw2dStrip = 4;

// A depthwise convolution x [N, C, H, W] by w [C, 1, K, K] (K = 3, 5 or 7),
// stride 1 or 2 in both dims, dilation 1, 32-bit offsets, by
// shaders/dw2d.slang (the same sums as dwconv_forward, bit for bit);
// undefined where it does not apply.
at::Tensor dw2d_forward(const at::Tensor& x_in, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                        at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                        at::IntArrayRef dilation, int64_t groups, at::IntArrayRef out) {
  at::ScalarType t = x_in.scalar_type();
  if (x_in.dim() != 4 || (t != at::kFloat && t != at::kHalf && t != at::kBFloat16) || !dw2d_wanted()) return {};
  int64_t C = x_in.size(1), K = w.size(2);
  if (w.size(0) != C || groups != C || w.size(3) != K || (K != 3 && K != 5 && K != 7) || dilation[0] != 1 ||
      dilation[1] != 1 || stride[0] != stride[1] || (stride[0] != 1 && stride[0] != 2) || out[0] < 1 || out[1] < 1) {
    return {};
  }
  int64_t N = x_in.size(0), Ho = out[0], Wo = out[1];
  int64_t strips = ceil_div(Ho, kDw2dStrip), per = strips * Wo, groups_x = ceil_div(per, int64_t{64});
  if (per >= (int64_t(1) << 22) || groups_x > 65535 || C > 65535 || N > 65535 ||
      N * C * Ho * Wo >= (int64_t(1) << 31)) {
    return {};
  }
  bool use_bias = bias.has_value() && bias->defined();
  at::Tensor x = x_in.contiguous(), wc = w.contiguous();
  at::Tensor y = at::empty({N, C, Ho, Wo}, x.options());
  at::Tensor b = use_bias ? bias->contiguous() : at::Tensor();
  Dw2dParams p{};
  p.x = gpu_address(x);
  p.w = gpu_address(wc);
  p.y = gpu_address_out(y);
  p.bias = use_bias ? gpu_address(b) : 0;
  p.planes = static_cast<uint32_t>(N * C);
  p.C = static_cast<uint32_t>(C);
  p.H = static_cast<uint32_t>(x.size(2));
  p.W = static_cast<uint32_t>(x.size(3));
  p.Ho = static_cast<uint32_t>(Ho);
  p.Wo = static_cast<uint32_t>(Wo);
  p.ph = static_cast<int32_t>(pad[0].first);
  p.pw = static_cast<int32_t>(pad[1].first);
  p.strips = static_cast<uint32_t>(strips);
  p.per = static_cast<uint32_t>(per);
  p.rwo = 1.0f / static_cast<float>(Wo);
  dispatch(std::string("dw2d_") + dwconv_label(t) + "_k" + std::to_string(K) + "s" + std::to_string(stride[0]),
           {use_bias ? 1u : 0u}, p, static_cast<uint32_t>(groups_x), static_cast<uint32_t>(C),
           static_cast<uint32_t>(N));
  return y;
}

// A depthwise convolution (one input channel per group: x [N, G, *S], w
// [G M, 1, *K]) by shaders/dw2d.slang where it applies (dw2d_forward), else
// shaders/dwconv.slang (dwconv_forward). Returns an undefined tensor where
// neither applies.
at::Tensor conv_depthwise(const at::Tensor& x_in, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                          at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                          at::IntArrayRef dilation, int64_t groups, at::IntArrayRef out) {
  at::ScalarType t = x_in.scalar_type();
  bool use_bias = bias.has_value() && bias->defined();
  if (w.scalar_type() != t || (use_bias && bias->scalar_type() != t) || !dwconv_ok(x_in, w.sizes(), groups, out)) {
    return {};
  }
  if (at::Tensor y = dw2d_forward(x_in, w, bias, stride, pad, dilation, groups, out); y.defined()) return y;
  return dwconv_forward(x_in, w, bias, stride, pad, dilation, groups, out);
}

// Output channels per group up to which a convolution is summed directly by
// shaders/dwconv.slang (each output its group's input channels and taps in
// order) instead of im2col columns and a product: there, columns Cg K times
// the input's size are written and read again for a product of only Cog
// rows (StarGAN's last convolution, 64 channels to 3 by 7 x 7 taps, took 24
// ms on an L40S for CUDA's 0.9: docs/log/M75). 16 on NVIDIA and AMD GPUs,
// where it was measured faster up to 16 (and mostly beyond); 4 elsewhere,
// where it is not measured but the products' tiles of 16 rows would be
// three-quarters empty. TORCH_VK_CONV_FEW=n sets it (0: never).
int64_t few_outputs_limit() {
  static const int64_t limit = [] {
    const char* env = std::getenv("TORCH_VK_CONV_FEW");
    if (env != nullptr) return int64_t(std::atoll(env));
    uint32_t vendor = vkt_vendor_id();
    return vendor == 0x10DE || vendor == 0x1002 ? int64_t(16) : int64_t(4);
  }();
  return limit;
}

// A convolution with few output channels per group (x [N, C, *S], w [Co,
// C/G, *K], Co/G <= few_outputs_limit()) by shaders/dwconv.slang
// (dwconv_forward). Returns an undefined tensor where it does not apply.
at::Tensor conv_few_outputs(const at::Tensor& x_in, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                            at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                            at::IntArrayRef dilation, int64_t groups, at::IntArrayRef out) {
  at::ScalarType t = x_in.scalar_type();
  bool use_bias = bias.has_value() && bias->defined();
  int64_t s = x_in.dim() - 2, Co = w.size(0), L = 1;
  for (int64_t d = 0; d < s; ++d) L *= out[d];
  if (Co / groups > few_outputs_limit() || dwconv_label(t) == nullptr || w.scalar_type() != t ||
      (use_bias && bias->scalar_type() != t) || x_in.size(0) * Co * L >= (int64_t(1) << 31) ||
      x_in.numel() >= (int64_t(1) << 31) || w.numel() >= (int64_t(1) << 31)) {
    return {};
  }
  return dwconv_forward(x_in, w, bias, stride, pad, dilation, groups, out);
}

// The weight's gradient of a depthwise convolution (x [N, G, *S], g [N, G M,
// *O], weight [G M, 1, *K]) by shaders/dwconv.slang: one workgroup per
// (tap, output channel) sums g x over the batch and positions. Returns an
// undefined tensor where it does not apply.
at::Tensor conv_depthwise_weight_grad(const at::Tensor& x_in, const at::Tensor& g_in, at::IntArrayRef wsize,
                                      at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                                      at::IntArrayRef dilation, int64_t groups) {
  at::IntArrayRef out = g_in.sizes().slice(2);
  int64_t taps = 1;
  for (size_t d = 2; d < wsize.size(); ++d) taps *= wsize[d];
  if (g_in.scalar_type() != x_in.scalar_type() || !dwconv_ok(x_in, wsize, groups, out) || taps > 65535 ||
      wsize[0] > 65535) {
    return {};
  }
  at::Tensor x = x_in.contiguous(), g = g_in.contiguous();
  at::Tensor gw = at::empty(wsize, x.options());
  DwconvParams p = dwconv_params(x, wsize, stride, pad, dilation, groups, out);
  p.x = gpu_address(x);
  p.w = gpu_address_out(gw);
  p.y = gpu_address(g);
  p.total = static_cast<uint32_t>(x.size(0));
  dispatch(std::string("dwconv_") + dwconv_label(x.scalar_type()), {0u, 1u}, p, static_cast<uint32_t>(taps),
           static_cast<uint32_t>(wsize[0]));
  return gw;
}

// Whether 1 x 1 convolutions take conv_pointwise (TORCH_VK_POINTWISE=0: not,
// for comparisons).
bool pointwise_on() {
  static const bool on = [] {
    const char* env = std::getenv("TORCH_VK_POINTWISE");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return on;
}

// Whether conv_pointwise repeats the weight for each sample (a contiguous
// [N, Co, C], for bmm's ordinary batched product reading x in place) where
// the broadcast one does not run in place: over L positions, on AMD's GPUs
// from 14 x 14 (M265: on the 680M MobileNetV2's 1 x 1 forwards at batch 8
// took 4.5 ms so against 9.8 for the columns route's transposing copies and
// product; 1.8-3.9 times as fast from 14 x 14, mixed at 7 x 7).
// TORCH_VK_CONV1X1_BMM=1: everywhere, at any L (for tests); 0: never.
bool pointwise_repeat(int64_t L) {
  VK_PER_DEVICE(int, mode, [] {
    const char* env = std::getenv("TORCH_VK_CONV1X1_BMM");
    if (env != nullptr && (std::strcmp(env, "0") == 0 || std::strcmp(env, "1") == 0)) return env[0] - '0';
    return vkt_vendor_id() == 0x1002 ? 2 : 0;
  }());
  return mode == 1 || (mode == 2 && L >= 196);
}

// Whether conv_pointwise takes a convolution of this shape: 1 x 1, stride 1,
// no padding, one group, and 8 to 16 output channels (MobileNet's narrow
// projections, and the input gradients of its expansions, M93), or more
// where bmm runs a broadcast weight's batch in place over the L positions
// (broadcast_bmm_in_place, M244) or takes the weight repeated
// (pointwise_repeat, M265). Fewer than 8: the few-outputs kernel.
bool pointwise_shape(const at::Tensor& x, const at::Tensor& w, at::IntArrayRef stride,
                     const std::vector<std::pair<int64_t, int64_t>>& pad, int64_t groups) {
  int64_t s = x.dim() - 2, Co = w.size(0), L = 1;
  if (!pointwise_on() || groups != 1 || Co < 8 || s < 1) return false;
  for (int64_t d = 0; d < s; ++d) {
    if (w.size(2 + d) != 1 || stride[d] != 1 || pad[d].first != 0 || pad[d].second != 0) return false;
    L *= x.size(2 + d);
  }
  return Co <= 16 || broadcast_bmm_in_place(L) || pointwise_repeat(L);
}

// A 1 x 1 convolution of pointwise_shape:
// y[n] = W [Co, C] @ x[n] [C, L], one batched product reading x in place,
// the bias as its beta, in place of the few-outputs kernel, which sums all C
// channels in each thread (M93), or of the positions layout's single
// product, which transposes x into its columns and the result back (M244).
// Where the broadcast weight's batch would not run in place (bmm's one
// product of the batches side by side, the same transposing copies), the
// weight repeated per sample where pointwise_repeat: the same sums in the
// same order (M265). Undefined where it does not apply.
at::Tensor conv_pointwise(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                          at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                          int64_t groups) {
  int64_t s = x.dim() - 2;
  at::ScalarType t = x.scalar_type();
  bool half = t == at::kHalf || t == at::kBFloat16;
  int64_t Co = w.size(0);
  if (!pointwise_shape(x, w, stride, pad, groups) || !at::isFloatingType(t) || w.scalar_type() != t ||
      (half && !coop_matmul16(t) && !(conv16_gemmsg(t, true) && conv16_pointwise())) ||
      (bias.has_value() && bias->defined() && bias->scalar_type() != t)) {
    return {};
  }
  int64_t N = x.size(0), C = x.size(1), L = 1;
  for (int64_t d = 0; d < s; ++d) L *= x.size(2 + d);
  at::Tensor xm = x.contiguous().view({N, C, L});
  at::Tensor wm = w.reshape({1, Co, C}).expand({N, Co, C});
  if (N > 1 && !broadcast_bmm_in_place(L) && pointwise_repeat(L)) wm = wm.contiguous();
  at::Tensor y = bias.has_value() && bias->defined()
                     ? at::baddbmm(bias->view({1, Co, 1}).expand({N, Co, L}), wm, xm)
                     : at::bmm(wm, xm);
  std::vector<int64_t> shape = x.sizes().vec();
  shape[1] = Co;
  return y.view(shape);
}

// shaders/dw2dw.slang's Params.
struct Dw2dwParams {
  uint64_t x, gy, part;
  uint32_t C, H, W, Ho, Wo;
  int32_t ph, pw;
  uint32_t blocks, per, total, kc, db, dow, pad_;
};
static_assert(sizeof(Dw2dwParams) == 80, "must match shaders/dw2dw.slang");

// The weight's gradient of a depthwise convolution that dw2d_forward takes
// (x [N, C, H, W], g [N, C, Ho, Wo], weight [C, 1, K, K]) by
// shaders/dw2dw.slang: a workgroup per (piece of the strips, channel) sums
// every tap in one pass over x and g, in float32; the pieces are summed
// here and rounded once (M235). Enough pieces for about 1024 workgroups.
// Where dw2d_wanted(). Undefined where it does not apply.
at::Tensor dw2d_weight_grad(const at::Tensor& x_in, const at::Tensor& g_in, at::IntArrayRef wsize,
                            at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                            at::IntArrayRef dilation, int64_t groups) {
  at::ScalarType t = x_in.scalar_type();
  if (x_in.dim() != 4 || (t != at::kFloat && t != at::kHalf && t != at::kBFloat16) || g_in.scalar_type() != t ||
      dwconv_label(t) == nullptr || !dw2d_wanted()) {
    return {};
  }
  int64_t N = x_in.size(0), C = x_in.size(1), K = wsize[2], Ho = g_in.size(2), Wo = g_in.size(3);
  if (wsize[0] != C || wsize[1] != 1 || groups != C || wsize[3] != K || (K != 3 && K != 5 && K != 7) ||
      dilation[0] != 1 || dilation[1] != 1 || stride[0] != stride[1] || (stride[0] != 1 && stride[0] != 2) ||
      g_in.size(1) != C || Ho < 1 || Wo < 1 || C > 65535) {
    return {};
  }
  int64_t blocks = ceil_div(Ho, kDw2dStrip), per = blocks * Wo, total = N * per;
  if (total >= (int64_t(1) << 31) || x_in.numel() >= (int64_t(1) << 31) || g_in.numel() >= (int64_t(1) << 31)) {
    return {};
  }
  int64_t pieces = std::clamp<int64_t>(ceil_div(int64_t{1024}, C), 1, std::min<int64_t>(ceil_div(total, int64_t{64}), 65535));
  int64_t kc = ceil_div(total, pieces);
  pieces = ceil_div(total, kc);
  at::Tensor x = x_in.contiguous(), g = g_in.contiguous();
  at::Tensor parts = at::empty({pieces, C, 1, K, K}, x.options().dtype(at::kFloat));
  Dw2dwParams p{};
  p.x = gpu_address(x);
  p.gy = gpu_address(g);
  p.part = gpu_address_out(parts);
  p.C = static_cast<uint32_t>(C);
  p.H = static_cast<uint32_t>(x.size(2));
  p.W = static_cast<uint32_t>(x.size(3));
  p.Ho = static_cast<uint32_t>(Ho);
  p.Wo = static_cast<uint32_t>(Wo);
  p.ph = static_cast<int32_t>(pad[0].first);
  p.pw = static_cast<int32_t>(pad[1].first);
  p.blocks = static_cast<uint32_t>(blocks);
  p.per = static_cast<uint32_t>(per);
  p.total = static_cast<uint32_t>(total);
  p.kc = static_cast<uint32_t>(kc);
  p.db = static_cast<uint32_t>(64 / Wo);
  p.dow = static_cast<uint32_t>(64 % Wo);
  dispatch(std::string("dw2dw_") + dwconv_label(t) + "_k" + std::to_string(K) + "s" + std::to_string(stride[0]), {},
           p, static_cast<uint32_t>(pieces), static_cast<uint32_t>(C));
  at::Tensor gw = pieces > 1 ? parts.sum(0) : parts.select(0, 0);
  return gw.to(t);
}

// Input channels per group (and output channels per group) up to which a
// grouped 2-D convolution's weight gradient is summed directly
// (conv_grouped_weight_grad), not by im2col columns and a batched product
// [Cog, N L] @ [N L, Cg K] per group, whose tiles are mostly empty for few
// channels per group (M92).
int64_t grouped_weight_grad_limit() {
  static const int64_t limit = [] {
    const char* env = std::getenv("TORCH_VK_GW_DIRECT");
    return env != nullptr ? int64_t(std::atoll(env)) : int64_t(8);
  }();
  return limit;
}

// The weight gradient of a 2-D grouped or depthwise convolution (x [N, G Cg,
// H, W], w [G Cog, Cg, KH, KW], Cg and Cog up to grouped_weight_grad_limit())
// by shaders/dwconv.slang's MODE 2: a workgroup per (tap, weight row, piece
// of the batch), enough pieces for 2048 workgroups or more, the pieces summed
// in A (float32 for 16-bit types) and rounded once (M92). Undefined where it
// does not apply.
at::Tensor conv_grouped_weight_grad(const at::Tensor& x_in, const at::Tensor& g_in, at::IntArrayRef wsize,
                                    at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                                    at::IntArrayRef dilation, int64_t groups) {
  at::ScalarType t = x_in.scalar_type();
  if (x_in.dim() != 4 || !at::isFloatingType(t) || g_in.scalar_type() != t || dwconv_label(t) == nullptr ||
      groups < 2) {
    return {};
  }
  int64_t N = x_in.size(0), Co = wsize[0], Cg = wsize[1], taps = wsize[2] * wsize[3];
  int64_t limit = grouped_weight_grad_limit();
  if (Cg > limit || Co / groups > limit || Co * Cg > 65535 || taps > 65535 || x_in.size(1) != groups * Cg ||
      x_in.numel() >= (int64_t(1) << 31) || g_in.numel() >= (int64_t(1) << 31)) {
    return {};
  }
  at::Tensor x = x_in.contiguous(), g = g_in.contiguous();
  int64_t blocks = taps * Co * Cg;
  int64_t pieces = std::clamp<int64_t>((2048 + blocks - 1) / blocks, 1, std::min<int64_t>(N, 65535));
  at::ScalarType acc = (t == at::kHalf || t == at::kBFloat16) ? at::kFloat : t;
  std::vector<int64_t> psize = {pieces};
  psize.insert(psize.end(), wsize.begin(), wsize.end());
  at::Tensor parts = at::empty(psize, x.options().dtype(acc));
  DwconvParams p = dwconv_params(x, wsize, stride, pad, dilation, groups, g.sizes().slice(2));
  p.x = gpu_address(x);
  p.w = gpu_address_out(parts);
  p.y = gpu_address(g);
  p.total = static_cast<uint32_t>(N);
  p.pd[3] = static_cast<int32_t>(pieces);
  dispatch(std::string("dwconv_") + dwconv_label(t), {0u, 2u}, p, static_cast<uint32_t>(taps),
           static_cast<uint32_t>(Co * Cg), static_cast<uint32_t>(pieces));
  at::Tensor gw = pieces > 1 ? parts.sum(0) : parts.select(0, 0);
  return gw.to(t);
}

// shaders/gwgrp.slang's Params.
struct GwgrpParams {
  uint64_t x, gy, out;
  uint32_t n, h, w, oh, ow, cg, cog, groups, kh, kw;
  int32_t sh, sw, ph, pw, dh, dw;
  uint32_t ck, per;
};
static_assert(sizeof(GwgrpParams) == 96, "must match shaders/gwgrp.slang");

// The weight gradient of a 2-D grouped convolution with more than
// grouped_weight_grad_limit() and up to 32 channels a group (input and
// output) by shaders/gwgrp.slang: per group a product over the positions
// with the columns built in shared memory, pieces of the positions summed
// in float32 and rounded once (M194). Undefined where it does not apply.
at::Tensor conv_grouped_weight_grad_tiles(const at::Tensor& x_in, const at::Tensor& g_in, at::IntArrayRef wsize,
                                          at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                                          at::IntArrayRef dilation, int64_t groups) {
  static const int64_t per_env = [] {
    const char* e = std::getenv("TORCH_VK_GWG_PER");
    return e != nullptr ? int64_t(std::atoll(e)) : int64_t(0);
  }();
  // (by default on AMD and Intel, where it was measured: M194;
  // TORCH_VK_GWG=1 wherever it runs, =0 never)
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_GWG");
    return e == nullptr ? -1 : std::strcmp(e, "0") == 0 ? 0 : 1;
  }();
  VK_PER_DEVICE(bool, measured, vkt_vendor_id() == 0x1002 || vkt_vendor_id() == 0x8086);
  bool on = env == 1 || (env == -1 && measured);
  at::ScalarType t = x_in.scalar_type();
  if (!on || x_in.dim() != 4 || !(t == at::kFloat || t == at::kHalf || t == at::kBFloat16) ||
      g_in.scalar_type() != t || dwconv_label(t) == nullptr || groups < 2) {
    return {};
  }
  int64_t N = x_in.size(0), Co = wsize[0], Cg = wsize[1], Cog = Co / groups, KH = wsize[2], KW = wsize[3];
  int64_t limit = grouped_weight_grad_limit();
  // Groups of 8 input and 8 output channels take gwgrp8.slang (8 rows, 72
  // columns a workgroup) before dwconv's MODE 2, by default on AMD and
  // Intel, where it was measured faster (M204: MODE 2 rereads x and gy for
  // every weight element; with 4 channels gwgrp8 was 2-3x slower than it);
  // TORCH_VK_GWG_SMALL=1 wherever this runs, =0 never.
  static const int small_env = [] {
    const char* e = std::getenv("TORCH_VK_GWG_SMALL");
    return e == nullptr ? -1 : std::strcmp(e, "0") == 0 ? 0 : 1;
  }();
  bool small = (small_env == 1 || (small_env == -1 && measured)) && Cg == 8 && Cog == 8;
  if (Cg > 32 || Cog > 32 || (!small && Cg <= limit && Cog <= limit) || x_in.size(1) != groups * Cg ||
      x_in.numel() >= (int64_t(1) << 31) || g_in.numel() >= (int64_t(1) << 31)) {
    return {};
  }
  at::Tensor x = x_in.contiguous(), g = g_in.contiguous();
  int64_t OH = g.size(2), OW = g.size(3), npos = N * OH * OW, ck = Cg * KH * KW;
  int64_t per = per_env > 0 ? per_env : 256;
  per = ceil_div(per, 16) * 16;
  int64_t pieces = ceil_div(npos, per);
  int64_t cb = small ? 72 : 144;  // (the variant's columns a workgroup)
  per = small ? ceil_div(per, 32) * 32 : per;
  pieces = ceil_div(npos, per);
  int64_t blocks = ceil_div(ck, cb);
  if (pieces > 65535 || groups > 65535 || pieces * Co * ck >= (int64_t(1) << 31)) {
    return {};
  }
  at::Tensor parts = at::empty({pieces, Co, ck}, x.options().dtype(at::kFloat));
  GwgrpParams p{};
  p.x = gpu_address(x);
  p.gy = gpu_address(g);
  p.out = gpu_address_out(parts);
  p.n = static_cast<uint32_t>(N);
  p.h = static_cast<uint32_t>(x.size(2));
  p.w = static_cast<uint32_t>(x.size(3));
  p.oh = static_cast<uint32_t>(OH);
  p.ow = static_cast<uint32_t>(OW);
  p.cg = static_cast<uint32_t>(Cg);
  p.cog = static_cast<uint32_t>(Cog);
  p.groups = static_cast<uint32_t>(groups);
  p.kh = static_cast<uint32_t>(KH);
  p.kw = static_cast<uint32_t>(KW);
  p.sh = static_cast<int32_t>(stride[0]);
  p.sw = static_cast<int32_t>(stride[1]);
  p.ph = static_cast<int32_t>(pad[0].first);
  p.pw = static_cast<int32_t>(pad[1].first);
  p.dh = static_cast<int32_t>(dilation[0]);
  p.dw = static_cast<int32_t>(dilation[1]);
  p.ck = static_cast<uint32_t>(ck);
  p.per = static_cast<uint32_t>(per);
  dispatch((small ? std::string("gwgrp8_") + dwconv_label(t)
                 : std::string("gwgrp_") + dwconv_label(t) + (Cog <= 16 ? "_m4" : "_m8")), {}, p,
           static_cast<uint32_t>(blocks), static_cast<uint32_t>(groups), static_cast<uint32_t>(pieces));
  at::Tensor gw = pieces > 1 ? parts.sum(0) : parts.select(0, 0);
  return gw.view(wsize).to(t);
}

// Whether a 16-bit convolution that reaches conv_forward's columns keeps
// them 16-bit (conv16_gemmsg): unless its float32 widening would have taken
// another route there, conv4s.slang's (which the 16-bit type does not take)
// or conv_pointwise's (float32 only without cooperative matrices). So the
// columns and products are the float32 route's, with the same bits.
bool conv16_columns(const at::Tensor& x, const at::Tensor& w, at::IntArrayRef stride,
                    const std::vector<std::pair<int64_t, int64_t>>& pad, int64_t groups) {
  at::ScalarType t = x.scalar_type();
  if (!conv16_gemmsg(t, one_by_one(w, groups)) || w.scalar_type() != t) {
    return false;
  }
  int64_t kw = w.size(-1);
  if (use_conv4s(at::kFloat, kw, false) && !use_conv4s(t, kw, t == at::kHalf && fp16_arithmetic())) {
    return false;
  }
  return !pointwise_shape(x, w, stride, pad, groups);
}

// Plain convolution: x [N, C, *S], w [Co, C/G, *K], symmetric or asymmetric
// zero padding pad[d] = (lo, hi).
at::Tensor conv_forward(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                        at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                        at::IntArrayRef dilation, int64_t groups) {
  int64_t s = x.dim() - 2, N = x.size(0), C = x.size(1), Co = w.size(0);
  std::vector<int64_t> k(w.sizes().begin() + 2, w.sizes().end()), out;
  for (int64_t d = 0; d < s; ++d) {
    out.push_back(conv_out_size(x.size(2 + d), k[d], stride[d], pad[d].first, pad[d].second, dilation[d]));
  }
  std::vector<int64_t> out_shape = {N, Co};
  out_shape.insert(out_shape.end(), out.begin(), out.end());
  int64_t L = 1;
  for (int64_t o : out) L *= o;
  if (N == 0 || Co == 0 || L == 0) {
    return at::zeros(out_shape, x.options());
  }
  if (at::Tensor y = conv_depthwise(x, w, bias, stride, pad, dilation, groups, out); y.defined()) {
    return y;
  }
  if (at::Tensor y = conv_direct(x, w, bias, stride, pad, dilation, groups, out); y.defined()) {
    return y;
  }
  if (at::Tensor y = conv_implicit(x, w, bias, stride, pad, dilation, groups, out); y.defined()) {
    return y;
  }
  if (at::Tensor y = conv_pointwise(x, w, bias, stride, pad, groups); y.defined()) {
    return y;
  }
  if (at::Tensor y = conv_few_outputs(x, w, bias, stride, pad, dilation, groups, out); y.defined()) {
    return y;
  }
  bool half = x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16;
  if (half && !coop_matmul16(x.scalar_type()) && !conv16_columns(x, w, stride, pad, groups)) {
    // (16-bit storage the direct kernel does not take: in float32, rounded
    // once; where 16-bit products run on cooperative matrices, the columns
    // below stay 16-bit and the product accumulates in float32, #134; and
    // where they run on gemmsg's 16-bit instances, with the float32 route's
    // bits, conv16_columns)
    std::optional<at::Tensor> bf;
    if (bias.has_value() && bias->defined()) bf = bias->to(at::kFloat);
    return conv_forward(x.to(at::kFloat), w.to(at::kFloat), bf, stride, pad, dilation, groups).to(x.scalar_type());
  }
  int64_t Kp = 1;
  for (int64_t v : k) Kp *= v;
  // Columns past the kernels' 32-bit offsets (docs/log/M56): the batch in
  // pieces whose columns stay within them (one sample's that do not: the
  // copy into the columns refuses them).
  int64_t per_sample = C * Kp * (half ? (L + 7) / 8 * 8 : (L + 3) / 4 * 4);
  if (N > 1 && N * per_sample >= kKernelOffsets) {
    int64_t step = std::max<int64_t>(1, (kKernelOffsets - 1) / per_sample);
    at::Tensor y = at::empty(out_shape, x.options());
    for (int64_t n0 = 0; n0 < N; n0 += step) {
      int64_t len = std::min(step, N - n0);
      y.narrow(0, n0, len).copy_(conv_forward(x.narrow(0, n0, len), w, bias, stride, pad, dilation, groups));
    }
    return y;
  }
  int64_t Cg = C / groups, Cog = Co / groups;
  if (N == 1) {
    // out[n, g] = W_g [Cog, Cg*K] @ cols[n, g] [Cg*K, L]: the columns are
    // rows along the output positions (for stride 1, runs of the input),
    // padded to a multiple of 4 positions (gemm4s.slang reads B's rows in
    // groups of 4 and stores only the first L columns), and the bias is the
    // product's beta * Cin (one rounding, as y + bias): the result comes out
    // as [N, Co, L], without the transposing copy and the separate pass that
    // the [N*L, Co] product needs.
    // (16-bit: to a multiple of 8, 16 bytes, which gemmcm.slang stages in
    // pieces)
    int64_t L4 = half ? (L + 7) / 8 * 8 : (L + 3) / 4 * 4;
    at::Tensor rows = at::empty({N, C * Kp, L4}, x.options());
    if (!im2col_rows(x, rows, L4, k, stride, pad, dilation, out)) {
      at::Tensor xp = pad_spatial(x, pad);
      std::vector<int64_t> sizes = {N, C}, strides = {xp.stride(0), xp.stride(1)};
      for (int64_t d = 0; d < s; ++d) {
        sizes.push_back(k[d]);
        strides.push_back(xp.stride(2 + d) * dilation[d]);
      }
      for (int64_t d = 0; d < s; ++d) {
        sizes.push_back(out[d]);
        strides.push_back(xp.stride(2 + d) * stride[d]);
      }
      rows.narrow(2, 0, L).view(sizes).copy_(xp.as_strided(sizes, strides, xp.storage_offset()));
    }
    int64_t batch = groups == 1 ? N : groups;
    at::Tensor wg = w.reshape({groups, Cog, Cg * Kp}).expand({batch, Cog, Cg * Kp});
    at::Tensor cg = rows.view({batch, Cg * Kp, L4}).narrow(2, 0, L);
    at::Tensor y;
    if (bias.has_value() && bias->defined()) {
      at::Tensor b = bias->view({groups == 1 ? 1 : groups, Cog, 1}).expand({batch, Cog, L});
      y = at::baddbmm(b, wg, cg);
    } else {
      y = at::bmm(wg, cg);
    }
    return y.view(out_shape);
  }
  // With a batch (#161): the rows layout with the batch among the
  // positions, out[g] [Cog, N L] = W_g [Cog, Cg*K] @ cols[g] [Cg*K, N L],
  // and the bias as the product's beta (one rounding: so 16-bit products
  // can run on cooperative matrices); then [G, Cog, N, L] to
  // [N, G Cog, L]. Grouped, on the L40S 1.2-1.8 times as fast in float32 as
  // the columns layout ([G, N L, Cg*K] @ [G, Cg*K, Cog], bias added after)
  // it replaced (M74); ungrouped, one product of N L columns in place of N
  // products of L (the rows layout above, per sample) and the output's
  // transposing copy: ResNet-18's 64-channel 56 x 56 layer at batch 32 1.5
  // times as fast in float32 and bfloat16 (M85).
  int64_t NL = N * L, NL8 = (NL + 7) / 8 * 8;
  at::Tensor rows = at::empty({C * Kp, NL8}, x.options());
  if (!im2col_rows(x, rows, NL8, k, stride, pad, dilation, out)) {
    at::Tensor xp = pad_spatial(x, pad);
    std::vector<int64_t> sizes = {C}, strides = {xp.stride(1)};
    for (int64_t d = 0; d < s; ++d) {
      sizes.push_back(k[d]);
      strides.push_back(xp.stride(2 + d) * dilation[d]);
    }
    sizes.push_back(N);
    strides.push_back(xp.stride(0));
    for (int64_t d = 0; d < s; ++d) {
      sizes.push_back(out[d]);
      strides.push_back(xp.stride(2 + d) * stride[d]);
    }
    rows.narrow(1, 0, NL).view(sizes).copy_(xp.as_strided(sizes, strides, xp.storage_offset()));
  }
  at::Tensor wg = w.reshape({groups, Cog, Cg * Kp});
  at::Tensor cg = rows.view({groups, Cg * Kp, NL8}).narrow(2, 0, NL);
  if (groups == 1 && conv_segmented_store()) {
    // (the product written as [N, Co, L] in place, without the copy below:
    // the same launch and bits, M273)
    at::Tensor y = at::empty({N, Co, L}, x.options()), cin;
    if (bias.has_value() && bias->defined()) cin = bias->view({1, Co, 1}).expand({1, Co, NL});
    if (gemmsg_segmented(wg, cg, y, cin.defined() ? &cin : nullptr, 1.0)) {
      return y.view(out_shape);
    }
  }
  at::Tensor y = bias.has_value() && bias->defined()
                     ? at::baddbmm(bias->view({groups, Cog, 1}).expand({groups, Cog, NL}), wg, cg)
                     : at::bmm(wg, cg);
  return y.view({groups, Cog, N, L}).permute({2, 0, 1, 3}).reshape(out_shape);
}

// Transposed convolution with a stride, by phases (sub-pixel convolution):
// x [N, Ci, *S], w [Ci, Co/G, *K]. Along a dim with stride s > 1, input i
// and tap k reach the uncropped output position o' = o + p = i s + k d.
// Splitting o' = q s + r, the outputs of phase r (0 <= r < s) take the taps
// with k d = r + t s, from input i = q - t: an ordinary stride-1
// convolution of x with T = floor(d (K - 1) / s) + 1 taps (the phase's taps
// at t, zeros where k d = r + t s has no k), the same input positions for
// every phase. So the s phases are one convolution with s Co output
// channels, whose result is interleaved into the output: about K / T times
// less work than convolving the zero-inserted input (s times for d = 1 and
// K a multiple of s; docs/log/M46). Dims with stride 1 stay ordinary
// (flipped kernel, dilation d). Returns an undefined tensor where this does
// not save work (no stride, or a dilation large enough that T >= K) or the
// input is empty.
at::Tensor conv_transpose_phases(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                                 at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef output_padding,
                                 at::IntArrayRef dilation, int64_t groups) {
  int64_t s = x.dim() - 2, N = x.size(0), Ci = x.size(1), Cog = w.size(1), Co = Cog * groups, Cig = Ci / groups;
  std::vector<int64_t> T(s), outlen(s), q0(s), qn(s);
  int64_t taps = 1, phase_taps = 1, P = 1;
  for (int64_t d = 0; d < s; ++d) {
    int64_t K = w.size(2 + d), S = x.size(2 + d), full = dilation[d] * (K - 1);
    outlen[d] = (S - 1) * stride[d] - 2 * padding[d] + full + output_padding[d] + 1;
    if (S == 0 || outlen[d] <= 0) return {};
    taps *= K;
    if (stride[d] == 1) {
      T[d] = K;
      phase_taps *= K;
      continue;
    }
    T[d] = full / stride[d] + 1;
    phase_taps *= T[d];
    P *= stride[d];
    // The phases' outputs q0 <= q < q0 + qn cover o' in [p, p + outlen).
    q0[d] = padding[d] / stride[d];
    qn[d] = ceil_div(padding[d] + outlen[d], stride[d]) - q0[d];
  }
  if (P == 1 || phase_taps >= taps || N == 0 || Co == 0) return {};

  // The phases' weight [G Cog P, Cig, *T]: per strided dim, the kernel
  // dilated (zeros between taps), zero-padded to T s, as [T, s] (tap d k = r
  // + t s), t reversed (the convolution's tap T - 1 - t reads input q - t);
  // other dims' kernels reversed.
  std::vector<int64_t> wshape = {Ci, Cog};
  for (int64_t d = 0; d < s; ++d) wshape.push_back(stride[d] == 1 ? w.size(2 + d) : T[d] * stride[d]);
  at::Tensor wd = w;
  bool dilate = false;
  for (int64_t d = 0; d < s; ++d) dilate = dilate || (stride[d] > 1 && wshape[2 + d] != w.size(2 + d));
  if (dilate) {
    wd = at::zeros(wshape, w.options());
    at::Tensor view = wd;
    for (int64_t d = 0; d < s; ++d) {
      if (stride[d] > 1) view = view.slice(2 + d, 0, dilation[d] * (w.size(2 + d) - 1) + 1, dilation[d]);
    }
    view.copy_(w);
  }
  // [G, Cig, Cog, (T, s) or K per dim] -> [G, Cog, s per strided dim, Cig, T or K per dim]
  std::vector<int64_t> split = {groups, Cig, Cog};
  std::vector<int64_t> phase_dims, tap_dims;
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] == 1) {
      tap_dims.push_back(static_cast<int64_t>(split.size()));
      split.push_back(w.size(2 + d));
    } else {
      tap_dims.push_back(static_cast<int64_t>(split.size()));
      split.push_back(T[d]);
      phase_dims.push_back(static_cast<int64_t>(split.size()));
      split.push_back(stride[d]);
    }
  }
  std::vector<int64_t> order = {0, 2};
  order.insert(order.end(), phase_dims.begin(), phase_dims.end());
  order.push_back(1);
  order.insert(order.end(), tap_dims.begin(), tap_dims.end());
  std::vector<int64_t> wpshape = {Co * P, Cig};
  for (int64_t d = 0; d < s; ++d) wpshape.push_back(T[d]);
  at::Tensor wp = wd.reshape(split).flip(tap_dims).permute(order).reshape(wpshape);
  std::optional<at::Tensor> bp;
  if (bias.has_value() && bias->defined()) {
    bp = bias->view({Co, 1}).expand({Co, P}).reshape({Co * P});
  }

  // The phases as one convolution: output q0 + j (j < qn) along a strided
  // dim reads inputs q - t, t < T, so the input is padded by T - 1 - q0
  // before (negative: cropped) and q0 + qn - S after; other dims as for a
  // stride-1 transposed convolution.
  std::vector<std::pair<int64_t, int64_t>> pad;
  std::vector<int64_t> ones(s, 1), dil(s, 1);
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] == 1) {
      int64_t full = dilation[d] * (w.size(2 + d) - 1);
      pad.push_back({full - padding[d], full - padding[d] + output_padding[d]});
      dil[d] = dilation[d];
    } else {
      pad.push_back({T[d] - 1 - q0[d], q0[d] + qn[d] - x.size(2 + d)});
    }
  }
  at::Tensor y = conv_forward(x, wp, bp, ones, pad, dil, groups);  // [N, Co P, *Q]

  // Interleave: out[n, c, j s + r - e] = y[n, c, r, j] per strided dim, e = p - q0 s.
  std::vector<int64_t> yshape = {N, Co}, zshape = {N, Co}, zorder = {0, 1}, zlen = {N, Co};
  int64_t ph = 0;
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] > 1) yshape.push_back(stride[d]);
  }
  for (int64_t d = 0; d < s; ++d) {
    yshape.push_back(stride[d] == 1 ? outlen[d] : qn[d]);
  }
  int64_t nphase = static_cast<int64_t>(phase_dims.size());
  for (int64_t d = 0; d < s; ++d) {
    zorder.push_back(2 + nphase + d);
    zshape.push_back(stride[d] == 1 ? outlen[d] : qn[d]);
    if (stride[d] > 1) {
      zorder.push_back(2 + ph++);
      zshape.push_back(stride[d]);
    }
    zlen.push_back(stride[d] == 1 ? outlen[d] : qn[d] * stride[d]);
  }
  at::Tensor z = y.view(yshape).permute(zorder).contiguous().view(zlen);
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] > 1) z = z.narrow(2 + d, padding[d] - q0[d] * stride[d], outlen[d]);
  }
  return z.contiguous();
}

at::Tensor conv_transpose_forward(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                                  at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef output_padding,
                                  at::IntArrayRef dilation, int64_t groups);

int64_t floor_div(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// Whether a strided transposed convolution takes conv_transpose_exact_phases,
// given the taps conv_transpose_phases would run (padded) against the real
// ones (exact) and the multiply-adds: on Intel where that saves a third of
// the taps or more (3 x 3 at stride 2: 16 for 9) and there are at least 2^25
// multiply-adds, as measured there (M234: 1.2 to 2.1 times faster from 38
// million; 5 x 5 at stride 2, 36 for 25, and 9 million or fewer were
// slower), and on AMD under the same rule (M262: 1.06 to 1.7 times faster
// on ResNet's 3 x 3 stride-2 input gradients). Other GPUs keep
// conv_transpose_phases until measured. TORCH_VK_CONVT_EXACT=0 or 1 forces it.
bool exact_phases_wanted(int64_t padded, int64_t exact, int64_t macs) {
  static const int forced = [] {
    const char* e = std::getenv("TORCH_VK_CONVT_EXACT");
    return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  if (forced >= 0) return forced == 1;
  VK_PER_DEVICE(bool, measured, vkt_vendor_id() == 0x8086 || vkt_vendor_id() == 0x1002);
  return measured && 2 * padded >= 3 * exact && macs >= (int64_t{1} << 25);
}

// Transposed convolution by phases, each phase with its own taps (M234).
// conv_transpose_phases gives every phase T = floor((K - 1) / s) + 1 taps
// along a strided dim, zeros where the phase has fewer: for a 3 x 3 kernel
// at stride 2, 16 taps' work per output pixel group for 9 real ones. Here
// phase r (0 <= r < s, dilation 1) convolves x with its own
// T_r = floor((K - 1 - r) / s) + 1 taps, k = r + t s reversed, and writes
// its outputs o = q s + r - p (q's covering [0, outlen)) into a strided
// slice of the output: the taps add up to K per dim, so no zeros, and the
// output is written once rather than interleaved and then cropped. It costs
// one convolution per phase. Undefined where it does not apply: a strided
// dim with dilation, K < s (phases without taps) or K a multiple of s (the
// phases' taps are already exact), an empty input or output.
at::Tensor conv_transpose_exact_phases(const at::Tensor& x, const at::Tensor& w,
                                       const std::optional<at::Tensor>& bias, at::IntArrayRef stride,
                                       at::IntArrayRef padding, at::IntArrayRef output_padding,
                                       at::IntArrayRef dilation, int64_t groups) {
  int64_t s = x.dim() - 2, N = x.size(0), Ci = x.size(1), Cog = w.size(1), Co = Cog * groups, Cig = Ci / groups;
  std::vector<int64_t> outlen(s), strided;
  bool saves = false;
  int64_t padded = 1, exact = 1, P = 1, positions = 1;
  for (int64_t d = 0; d < s; ++d) {
    int64_t K = w.size(2 + d), S = x.size(2 + d);
    outlen[d] = (S - 1) * stride[d] - 2 * padding[d] + dilation[d] * (K - 1) + output_padding[d] + 1;
    if (S == 0 || outlen[d] <= 0) return {};
    if (stride[d] == 1) continue;
    if (dilation[d] != 1 || K < stride[d]) return {};
    saves = saves || K % stride[d] != 0;
    padded *= ((K - 1) / stride[d] + 1) * stride[d];
    exact *= K;
    P *= stride[d];
    strided.push_back(d);
  }
  if (!saves || N == 0 || Co == 0) return {};
  int64_t taps = 1;
  for (int64_t d = 0; d < s; ++d) {
    positions *= outlen[d];
    taps *= w.size(2 + d);
  }
  int64_t macs = N * Co * positions * Cig * taps / P;
  if (!exact_phases_wanted(padded, exact, macs)) return {};

  // The convolution's weight [Co, Cig, *K]; stride-1 dims' kernels reversed.
  std::vector<int64_t> gshape = {groups, Cig, Cog};
  gshape.insert(gshape.end(), w.sizes().begin() + 2, w.sizes().end());
  std::vector<int64_t> wshape = {Co, Cig};
  wshape.insert(wshape.end(), w.sizes().begin() + 2, w.sizes().end());
  at::Tensor wc = w.reshape(gshape).transpose(1, 2).reshape(wshape);
  std::vector<int64_t> flip_dims;
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] == 1) flip_dims.push_back(2 + d);
  }
  if (!flip_dims.empty()) wc = wc.flip(flip_dims);

  std::vector<int64_t> oshape = {N, Co};
  oshape.insert(oshape.end(), outlen.begin(), outlen.end());
  at::Tensor out = at::empty(oshape, x.options());
  std::vector<int64_t> ones(s, 1), dil(s, 1);
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] == 1) dil[d] = dilation[d];
  }
  std::vector<int64_t> r(strided.size(), 0);
  while (true) {
    at::Tensor wk = wc;
    at::Tensor view = out;
    std::vector<std::pair<int64_t, int64_t>> pad;
    bool empty = false;
    for (int64_t d = 0, j = 0; d < s; ++d) {
      int64_t K = w.size(2 + d), S = x.size(2 + d);
      if (stride[d] == 1) {
        int64_t full = dilation[d] * (K - 1);
        pad.push_back({full - padding[d], full - padding[d] + output_padding[d]});
        continue;
      }
      // Taps k = rd + t s, t < T; output q reads x[q - t]. Outputs o = q s +
      // rd - p in [0, outlen): q in [qa, qb].
      int64_t rd = r[j++], st = stride[d], T = (K - 1 - rd) / st + 1;
      int64_t qa = floor_div(padding[d] - rd + st - 1, st), qb = floor_div(outlen[d] - 1 + padding[d] - rd, st);
      if (qb < qa) {
        empty = true;
        break;
      }
      wk = wk.slice(2 + d, rd, K, st).flip({2 + d});
      pad.push_back({T - 1 - qa, qb - (S - 1)});
      int64_t o0 = qa * st + rd - padding[d];
      view = view.slice(2 + d, o0, o0 + (qb - qa) * st + 1, st);
    }
    if (!empty) view.copy_(conv_forward(x, wk.contiguous(), bias, ones, pad, dil, groups));
    // Next phase.
    int64_t j = static_cast<int64_t>(r.size()) - 1;
    while (j >= 0 && ++r[j] == stride[strided[j]]) r[j--] = 0;
    if (j < 0) break;
  }
  return out;
}

// Transposed convolution whose strided dims all have one tap (K = 1, e.g.
// the gradient of a strided 1 x 1 convolution, ResNet's downsampling): input
// i reaches output i s - p alone, so the result is a stride-1 transposed
// convolution (1 x 1 along those dims) scattered into every s-th output,
// the rest bias (or zero). The zero-inserted input did s^dims times the
// work (M83). Undefined where it does not apply.
at::Tensor conv_transpose_single_taps(const at::Tensor& x, const at::Tensor& w,
                                      const std::optional<at::Tensor>& bias, at::IntArrayRef stride,
                                      at::IntArrayRef padding, at::IntArrayRef output_padding,
                                      at::IntArrayRef dilation, int64_t groups) {
  int64_t s = x.dim() - 2, N = x.size(0), Co = w.size(1) * groups;
  bool strided = false;
  std::vector<int64_t> outlen(s), st1(s, 1), pad1(s), opad1(s);
  for (int64_t d = 0; d < s; ++d) {
    int64_t K = w.size(2 + d), S = x.size(2 + d);
    outlen[d] = (S - 1) * stride[d] - 2 * padding[d] + dilation[d] * (K - 1) + output_padding[d] + 1;
    if (S == 0 || outlen[d] <= 0) return {};
    if (stride[d] > 1) {
      if (K != 1) return {};
      strided = true;
    } else {
      pad1[d] = padding[d];
      opad1[d] = output_padding[d];
    }
  }
  if (!strided || N == 0 || Co == 0) return {};
  // (along strided dims: length S, padding 0)
  at::Tensor y = conv_transpose_forward(x, w, bias, st1, pad1, opad1, dilation, groups);
  std::vector<int64_t> shape = {N, Co};
  shape.insert(shape.end(), outlen.begin(), outlen.end());
  at::Tensor out;
  if (bias.has_value() && bias->defined()) {
    std::vector<int64_t> bshape(s + 2, 1);
    bshape[1] = Co;
    out = bias->view(bshape).expand(shape).contiguous();
  } else {
    out = at::zeros(shape, y.options());
  }
  at::Tensor view = out, src = y;
  for (int64_t d = 0; d < s; ++d) {
    if (stride[d] == 1) continue;
    // inputs i with 0 <= i s - p < outlen
    int64_t sd = stride[d], p = padding[d];
    int64_t lo = ceil_div(p, sd), hi = std::min<int64_t>(x.size(2 + d), (outlen[d] - 1 + p) / sd + 1);
    if (hi <= lo) return out;
    view = view.slice(2 + d, lo * sd - p, (hi - 1) * sd - p + 1, sd);
    src = src.narrow(2 + d, lo, hi - lo);
  }
  view.copy_(src);
  return out;
}

std::vector<std::pair<int64_t, int64_t>> symmetric(at::IntArrayRef padding);

// The route of strided depthwise input gradients (depthwise_input_grad):
// TORCH_VK_DW_INPUT_GRAD=0: off (the transposed convolution by phases);
// =elem: MODE 3, an invocation per element (M96); =block: MODE 4, an
// invocation per block of stride-many elements (M191), the default on AMD
// and Intel.
int depthwise_input_grad_mode() {
  static const int mode = [] {
    const char* env = std::getenv("TORCH_VK_DW_INPUT_GRAD");
    if (env != nullptr && std::strcmp(env, "0") == 0) return 0;
    if (env != nullptr && std::strcmp(env, "elem") == 0) return 3;
    if (env != nullptr && std::strcmp(env, "block") == 0) return 4;
    uint32_t vendor = vkt_vendor_id();
    return vendor == 0x1002 || vendor == 0x8086 ? 4 : 3;
  }();
  return mode;
}

// shaders/dw2dx.slang's Params.
struct Dw2dxParams {
  uint64_t gy, w, gx;
  uint32_t C, H, W, Ho, Wo, ph, pw, bw, per;
  float rbw;
};
static_assert(sizeof(Dw2dxParams) == 64, "must match shaders/dw2dx.slang");

// The input's gradient (xsize [N, C, H, W]) of a stride-2 depthwise
// convolution that dw2d_forward takes, with padding >= 0, by
// shaders/dw2dx.slang: a lane per block of 8 x 2 input elements, each
// element's taps summed in MODE 4's order, so the bits are MODE 4's (M237).
// Where dw2d_wanted(). Undefined where it does not apply.
at::Tensor dw2d_input_grad(const at::Tensor& g_in, const at::Tensor& w, at::IntArrayRef xsize,
                           at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation,
                           int64_t groups) {
  at::ScalarType t = g_in.scalar_type();
  if (g_in.dim() != 4 || (t != at::kFloat && t != at::kHalf && t != at::kBFloat16) || w.scalar_type() != t ||
      dwconv_label(t) == nullptr || !dw2d_wanted()) {
    return {};
  }
  int64_t N = xsize[0], C = xsize[1], H = xsize[2], W = xsize[3], K = w.size(2);
  if (w.size(0) != C || w.size(1) != 1 || groups != C || w.size(3) != K || (K != 3 && K != 5 && K != 7) ||
      stride[0] != 2 || stride[1] != 2 || dilation[0] != 1 || dilation[1] != 1 || padding[0] < 0 ||
      padding[1] < 0 || g_in.size(1) != C || C > 65535 || N > 65535 || N * C * H * W >= (int64_t(1) << 31) ||
      g_in.numel() >= (int64_t(1) << 31)) {
    return {};
  }
  int64_t bw = ceil_div(W + padding[1] % 2, int64_t{2});
  int64_t per = bw * ceil_div(H + padding[0] % 2, 2 * kDw2dStrip), groups_x = ceil_div(per, int64_t{64});
  if (per >= (int64_t(1) << 22) || groups_x > 65535) return {};
  at::Tensor gx = at::empty(xsize, g_in.options());
  if (gx.numel() == 0) return gx;
  at::Tensor g = g_in.contiguous(), wc = w.contiguous();
  Dw2dxParams p{};
  p.gy = gpu_address(g);
  p.w = gpu_address(wc);
  p.gx = gpu_address_out(gx);
  p.C = static_cast<uint32_t>(C);
  p.H = static_cast<uint32_t>(H);
  p.W = static_cast<uint32_t>(W);
  p.Ho = static_cast<uint32_t>(g.size(2));
  p.Wo = static_cast<uint32_t>(g.size(3));
  p.ph = static_cast<uint32_t>(padding[0]);
  p.pw = static_cast<uint32_t>(padding[1]);
  p.bw = static_cast<uint32_t>(bw);
  p.per = static_cast<uint32_t>(per);
  p.rbw = 1.0f / static_cast<float>(bw);
  dispatch(std::string("dw2dx_") + dwconv_label(t) + "_k" + std::to_string(K), {}, p,
           static_cast<uint32_t>(groups_x), static_cast<uint32_t>(C), static_cast<uint32_t>(N));
  return gx;
}

// Whether the gradients of a 2-D depthwise convolution in float16 or
// bfloat16 (x [N, C, H, W], w [C, 1, K, K]) are all taken by the dw2d
// kernels where dw2d_wanted(): the stride-1 input gradient by dw2d.slang,
// the stride-2 one by dw2dx.slang (MODE 4 the route), the weight's by
// dw2dw.slang. They load 16-bit, sum in float32 and round once, as the
// float32 kernels on widened tensors and a rounding cast would: so
// convolution_backward runs them in 16-bit storage, without the widening
// casts (M238). (Where a size limit then turns one down, the route it falls
// to sums in float32 and rounds once too.)
bool dw2d_backward16(const at::Tensor& x, const at::Tensor& w, at::IntArrayRef stride, at::IntArrayRef padding,
                     at::IntArrayRef dilation, int64_t groups) {
  if (x.dim() != 4 || w.dim() != 4 || !dw2d_wanted()) return false;
  auto one = [](at::IntArrayRef v, int64_t i) { return v.size() == 1 ? v[0] : v[i]; };
  int64_t C = x.size(1), K = w.size(2), s0 = one(stride, 0), s1 = one(stride, 1);
  return groups == C && w.size(0) == C && w.size(1) == 1 && w.size(3) == K && (K == 3 || K == 5 || K == 7) &&
         one(dilation, 0) == 1 && one(dilation, 1) == 1 && s0 == s1 && (s0 == 1 || s0 == 2) &&
         one(padding, 0) >= 0 && one(padding, 1) >= 0 && (s0 == 1 || depthwise_input_grad_mode() == 4);
}

// The input's gradient of a strided depthwise convolution (x [N, G, *S], w
// [G M, 1, *K], g [N, G M, *O]) by shaders/dwconv.slang's MODE 3: one
// launch, each input element gathering the outputs whose windows reach it,
// in place of the transposed convolution by phases (padding, a grouped
// convolution with s^dims outputs per group, an interleaving copy: M96).
// TORCH_VK_DW_INPUT_GRAD=0: not, for comparisons. Undefined where it does
// not apply.
at::Tensor depthwise_input_grad(const at::Tensor& g_in, const at::Tensor& w, at::IntArrayRef xsize,
                                at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation,
                                int64_t groups) {
  // Measured on AMD's and Intel's GPUs (M191); elsewhere (the L40S pending)
  // M96's routes stay the default.
  static const uint32_t vendor = vkt_vendor_id();
  const int mode = depthwise_input_grad_mode();
  // Grouped (more than one input channel a group): MODE 4 for up to
  // TORCH_VK_GRP_INPUT_GRAD input channels a group, by default 16 on AMD,
  // 4 on Intel (where 8 was slower than the phases), and none elsewhere.
  static const int64_t grouped_limit = [] {
    const char* env = std::getenv("TORCH_VK_GRP_INPUT_GRAD");
    if (env != nullptr) return int64_t(std::atoll(env));
    return vendor == 0x1002 ? int64_t(16) : vendor == 0x8086 ? int64_t(4) : int64_t(0);
  }();
  int64_t CG = w.size(1);
  bool on = mode != 0 && (CG == 1 || (mode == 4 && CG <= grouped_limit));
  at::ScalarType t = g_in.scalar_type();
  int64_t s = g_in.dim() - 2, numel = 1;
  bool strided = false;
  for (int64_t d = 0; d < s; ++d) strided = strided || stride[d] > 1;
  for (int64_t v : xsize) numel *= v;
  if (!on || !strided || s > 3 || w.scalar_type() != t || dwconv_label(t) == nullptr || xsize[1] != groups * CG ||
      w.size(0) % groups != 0 || numel >= (int64_t(1) << 31) || g_in.numel() >= (int64_t(1) << 31) ||
      w.numel() >= (int64_t(1) << 31)) {
    return {};
  }
  if (CG == 1 && mode == 4) {  // MODE 4's bits, in blocks (M237)
    if (at::Tensor gx = dw2d_input_grad(g_in, w, xsize, stride, padding, dilation, groups); gx.defined()) return gx;
  }
  at::Tensor gx = at::empty(xsize, g_in.options());
  if (numel == 0) {
    return gx;
  }
  at::Tensor g = g_in.contiguous(), wc = w.contiguous();
  DwconvParams p = dwconv_params(gx, w.sizes(), stride, symmetric(padding), dilation, groups, g.sizes().slice(2));
  p.x = gpu_address(g);
  p.w = gpu_address(wc);
  p.y = gpu_address_out(gx);
  int64_t items = numel;
  if (mode == 4) {
    items = xsize[0] * xsize[1];
    for (int64_t d = 0; d < s; ++d) items *= ceil_div(xsize[2 + d], stride[d]);
  }
  p.total = static_cast<uint32_t>(items);
  uint32_t ngroups = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(p.total), &ngroups, &p.gstride));
  dispatch(std::string("dwconv_") + dwconv_label(t), {0u, static_cast<uint32_t>(mode)}, p, ngroups);
  return gx;
}

// Transposed convolution: x [N, Ci, *S], w [Ci, Co/G, *K].
at::Tensor conv_transpose_forward(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
                                  at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef output_padding,
                                  at::IntArrayRef dilation, int64_t groups) {
  if (at::Tensor y = conv_transpose_exact_phases(x, w, bias, stride, padding, output_padding, dilation, groups);
      y.defined()) {
    return y;
  }
  if (at::Tensor y = conv_transpose_phases(x, w, bias, stride, padding, output_padding, dilation, groups); y.defined()) {
    return y;
  }
  int64_t s = x.dim() - 2, N = x.size(0), Ci = x.size(1), Cog = w.size(1), Co = Cog * groups;
  if (at::Tensor y = conv_transpose_single_taps(x, w, bias, stride, padding, output_padding, dilation, groups);
      y.defined()) {
    return y;
  }
  // Insert stride - 1 zeros between input elements.
  std::vector<int64_t> dil_shape = {N, Ci};
  for (int64_t d = 0; d < s; ++d) {
    dil_shape.push_back(x.size(2 + d) == 0 ? 0 : (x.size(2 + d) - 1) * stride[d] + 1);
  }
  at::Tensor xd = x;
  bool strided = false;
  for (int64_t d = 0; d < s; ++d) strided = strided || stride[d] > 1;
  if (strided) {
    xd = at::zeros(dil_shape, x.options());
    at::Tensor view = xd;
    for (int64_t d = 0; d < s; ++d) {
      view = view.slice(2 + d, 0, dil_shape[2 + d], stride[d]);
    }
    view.copy_(x);
  }
  // The equivalent convolution: padding d (k - 1) - p (output_padding more at the end), flipped kernel.
  std::vector<std::pair<int64_t, int64_t>> pad;
  std::vector<int64_t> flip_dims, ones(s, 1);
  for (int64_t d = 0; d < s; ++d) {
    int64_t full = dilation[d] * (w.size(2 + d) - 1);
    pad.push_back({full - padding[d], full - padding[d] + output_padding[d]});
    flip_dims.push_back(2 + d);
  }
  // [Ci, Co/G, *K] -> per group [Co/G, Ci/G, *K], flipped.
  int64_t Cig = Ci / groups;
  std::vector<int64_t> gshape = {groups, Cig, Cog};
  gshape.insert(gshape.end(), w.sizes().begin() + 2, w.sizes().end());
  at::Tensor wt = w.reshape(gshape).transpose(1, 2);
  std::vector<int64_t> wshape = {Co, Cig};
  wshape.insert(wshape.end(), w.sizes().begin() + 2, w.sizes().end());
  wt = wt.reshape(wshape).flip(flip_dims);
  return conv_forward(xd, wt, bias, ones, pad, dilation, groups);
}

std::vector<std::pair<int64_t, int64_t>> symmetric(at::IntArrayRef padding) {
  std::vector<std::pair<int64_t, int64_t>> pad;
  for (int64_t p : padding) pad.push_back({p, p});
  return pad;
}

// Expands 1-element parameter lists to one per spatial dim.
std::vector<int64_t> per_dim(at::IntArrayRef v, int64_t s) {
  if (static_cast<int64_t>(v.size()) == s) return v.vec();
  TORCH_CHECK(v.size() == 1, "torch_vulkan: convolution parameter has ", v.size(), " values for ", s, " dims");
  return std::vector<int64_t>(s, v[0]);
}

// Whether vk computes the convolution; `half`: float16 and bfloat16 too
// (the forward: shaders/conv4s.slang in 16-bit storage where it applies,
// else in float32 and rounded once; other ops reach these dtypes through
// half_via_float).
bool conv_ok(const at::Tensor& x, const at::Tensor& w, bool half = false) {
  at::ScalarType t = x.scalar_type();
  bool t16 = half && (t == at::kHalf || t == at::kBFloat16) && storage_label(t) != nullptr;
  return is_vk(x) && is_vk(w) && x.dim() >= 3 && x.dim() <= 5 && w.dim() == x.dim() &&
         (t == at::kFloat || t == at::kInt || t == at::kLong || (t == at::kDouble && has_feature(kFeatureFloat64)) ||
          t16) &&
         w.scalar_type() == t;
}

at::Tensor convolution_compute(const at::Tensor& input, const at::Tensor& weight,
                               const std::optional<at::Tensor>& bias, at::IntArrayRef stride_,
                               at::IntArrayRef padding_, at::IntArrayRef dilation_, bool transposed,
                               at::IntArrayRef output_padding_, int64_t groups) {
  if (!conv_ok(input, weight, true) || (bias.has_value() && bias->defined() && bias->scalar_type() != input.scalar_type())) {
    // (convolution_overrideable has no CPU kernel; aten::convolution does.)
    return on_cpu("aten::convolution", "", input, weight, bias, stride_, padding_, dilation_, transposed,
                  output_padding_, groups)[0]
        .toTensor();
  }
  int64_t s = input.dim() - 2;
  auto stride = per_dim(stride_, s), padding = per_dim(padding_, s), dilation = per_dim(dilation_, s);
  auto output_padding = per_dim(output_padding_, s);
  if (transposed) {
    return conv_transpose_forward(input, weight, bias, stride, padding, output_padding, dilation, groups);
  }
  return conv_forward(input, weight, bias, stride, symmetric(padding), dilation, groups);
}

// The registered kernel: the result laid out as the meta kernel says (e.g.
// channels-last for channels-last inputs).
at::Tensor convolution(const at::Tensor& input, const at::Tensor& weight, const std::optional<at::Tensor>& bias,
                       at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, bool transposed,
                       at::IntArrayRef output_padding, int64_t groups) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  at::Tensor result =
      convolution_compute(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups);
  // (the CPU's rule, mkldnn's and the slow path's: channels-last output if
  // the input or the weight is channels-last; the meta kernel says
  // contiguous for meta tensors)
  for (auto fmt : {at::MemoryFormat::ChannelsLast, at::MemoryFormat::ChannelsLast3d}) {
    int64_t dims = fmt == at::MemoryFormat::ChannelsLast ? 4 : 5;
    if (input.dim() == dims && result.dim() == dims &&
        (input.suggest_memory_format() == fmt || weight.suggest_memory_format() == fmt)) {
      return result.contiguous(fmt);
    }
  }
  at::Tensor layout = at::convolution(meta_of(input), meta_of(weight), meta_of(bias), stride, padding, dilation,
                                      transposed, output_padding, groups);
  return laid_out_like(result, layout);
}

// grad_weight of a plain convolution: [Co, C/G, *K] = sum over N, L of
// grad_output x columns.
// The weight's gradient of a 1 x 1 convolution with stride 1, no padding
// and one group: sum_n g[n] [Co, L] @ x[n]^T [L, C], a batched product
// reading g and x in place (x transposed by its strides) and a sum over the
// batch, in place of the transposing copies of both into [Co, N L] and
// [N L, C] for one product (M94). In 16-bit, where 16-bit products run on
// cooperative matrices, the products and their sum are in float32, rounded
// once (coop_bmm_sum). Only while the per-sample
// products ([N, Co, C]) are at most half the size of g and x: past that,
// writing and summing them costs more than the copies (ResNeXt's last
// stages). TORCH_VK_POINTWISE_GW=0: not, for comparisons. Undefined where it
// does not apply.
at::Tensor pointwise_weight_grad(const at::Tensor& x, const at::Tensor& g, at::IntArrayRef wsize,
                                 at::IntArrayRef stride, const std::vector<std::pair<int64_t, int64_t>>& pad,
                                 int64_t groups) {
  static const bool on = [] {
    const char* env = std::getenv("TORCH_VK_POINTWISE_GW");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  at::ScalarType t = x.scalar_type();
  int64_t s = x.dim() - 2, N = x.size(0), C = x.size(1), Co = g.size(1), L = 1;
  bool half = t == at::kHalf || t == at::kBFloat16;
  // (16-bit on gemmsg: the float32 route's bits, as widening took it,
  // rounded once: by gemmsg_bmm_sum on the 16-bit operands where it runs,
  // else on widened copies, M192)
  bool gemmsg16 = half && !coop_matmul16(t) && conv16_gemmsg(t, true);
  if (!on || groups != 1 || N < 2 || !(t == at::kFloat || t == at::kDouble || (half && coop_matmul16(t)) || gemmsg16) ||
      g.scalar_type() != t) {
    return {};
  }
  for (int64_t d = 0; d < s; ++d) {
    if (wsize[2 + d] != 1 || stride[d] != 1 || pad[d].first != 0 || pad[d].second != 0) return {};
    L *= x.size(2 + d);
  }
  if (2 * Co * C > L * (C + Co)) {
    return {};
  }
  at::Tensor xm = x.contiguous().view({N, C, L}), gm = g.contiguous().view({N, Co, L});
  if (gemmsg16) {
    at::Tensor gw = at::empty({Co, C}, x.options());
    if (conv16_pointwise() && gemmsg_bmm_sum(gm, xm.transpose(1, 2), gw)) {
      return gw.view(wsize);
    }
    return at::bmm(gm.to(at::kFloat), xm.transpose(1, 2).to(at::kFloat)).sum(0).to(t).view(wsize);
  }
  if (half) {
    at::Tensor gw = at::empty({Co, C}, x.options());
    return coop_bmm_sum(gm, xm.transpose(1, 2), gw) ? gw.view(wsize) : at::Tensor();
  }
  return at::bmm(gm, xm.transpose(1, 2)).sum(0).view(wsize);
}

// Whether a 2-D weight gradient at stride 1, of C input channels and L
// output positions, that would take im2col columns and one product (float32,
// and 16-bit without cooperative matrices) takes the rows route below
// instead (M233). Measured on an Intel HD 530: from 14 x 14 outputs the
// rows were up to 1.9 times faster (64 channels at 56 x 56: 25.7 ms against
// 49.1 for a batch of 8), at 7 x 7 slower. On an AMD RDNA GPU only with 128
// channels or more (128 at 28 x 28: 7.4 ms against 8.9 for 16), slower with
// 32 or 64. Elsewhere, as M91 measured on the L40S, never.
// TORCH_VK_GW_ROWS_S1=0 or 1 forces it.
bool rows_at_stride1(int64_t C, int64_t L) {
  static const int forced = [] {
    const char* e = std::getenv("TORCH_VK_GW_ROWS_S1");
    return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  if (forced >= 0) return forced == 1;
  VK_PER_DEVICE(uint32_t, vendor, vkt_vendor_id());
  if (vendor == 0x8086) return L >= 100;
  if (vendor == 0x1002) return L >= 100 && C >= 128;
  return false;
}

// Whether a 2-D weight gradient at stride 1 that would take the columns
// route below (not rows_at_stride1's) builds im2col rows instead and reads
// them transposed in the columns' product (M267). On an AMD RDNA GPU from
// 100 output positions (the 680M, batch 8: 64 channels at 56 x 56 in 3.9 ms
// against 5.5 in float32, 3.3 against 5.4 in bfloat16; at 7 x 7 no clear
// gain). TORCH_VK_GW_ROWS_T=0 or 1 forces it (1: at any size).
bool rows_transposed(int64_t L) {
  static const int forced = [] {
    const char* e = std::getenv("TORCH_VK_GW_ROWS_T");
    return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  if (forced >= 0) return forced == 1;
  VK_PER_DEVICE(uint32_t, vendor, vkt_vendor_id());
  return vendor == 0x1002 && L >= 100;
}

at::Tensor conv_weight_grad(const at::Tensor& x, const at::Tensor& g, at::IntArrayRef wsize, at::IntArrayRef stride,
                            const std::vector<std::pair<int64_t, int64_t>>& pad, at::IntArrayRef dilation,
                            int64_t groups) {
  int64_t s = x.dim() - 2, N = x.size(0), C = x.size(1), Co = g.size(1);
  std::vector<int64_t> k(wsize.begin() + 2, wsize.end()), out(g.sizes().begin() + 2, g.sizes().end());
  int64_t L = 1, Kp = 1;
  for (int64_t o : out) L *= o;
  for (int64_t v : k) Kp *= v;
  int64_t Cg = C / groups, Cog = Co / groups;
  if (N == 0 || L == 0) {
    return at::zeros(wsize, x.options());
  }
  // (the implicit product first: for groups of 8 channels it beat
  // conv_grouped_weight_grad on the L40S, 0.25 ms against 0.49 for ResNeXt's
  // 256 channels at 28 x 28; it declines groups of fewer than 8, M113)
  if (at::Tensor gw = weight_grad_implicit(x, g, wsize, stride, pad, dilation, groups); gw.defined()) {
    return gw;
  }
  if (at::Tensor gw = conv_grouped_weight_grad_tiles(x, g, wsize, stride, pad, dilation, groups); gw.defined()) {
    return gw;
  }
  if (at::Tensor gw = dw2d_weight_grad(x, g, wsize, stride, pad, dilation, groups); gw.defined()) {
    return gw;
  }
  if (at::Tensor gw = conv_grouped_weight_grad(x, g, wsize, stride, pad, dilation, groups); gw.defined()) {
    return gw;
  }
  if (Cg == 1) {
    if (at::Tensor gw = conv_depthwise_weight_grad(x, g, wsize, stride, pad, dilation, groups); gw.defined()) {
      return gw;
    }
  }
  if (at::Tensor gw = pointwise_weight_grad(x, g, wsize, stride, pad, groups); gw.defined()) {
    return gw;
  }
  bool t16 = x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16;
  if (N > 1 && N * L * C * Kp >= kKernelOffsets && t16 && !coop_matmul16(x.scalar_type())) {
    // (16-bit on gemmsg, conv16_gemmsg: the pieces summed in float32, as the
    // widened route summed them, and rounded once)
    return conv_weight_grad(x.to(at::kFloat), g.to(at::kFloat), wsize, stride, pad, dilation, groups)
        .to(x.scalar_type());
  }
  if (N > 1 && N * L * C * Kp >= kKernelOffsets) {
    // (columns past 32-bit offsets: the sum over pieces of the batch, as conv_forward)
    int64_t step = std::max<int64_t>(1, (kKernelOffsets - 1) / (L * C * Kp));
    at::Tensor gw = at::zeros(wsize, x.options());
    for (int64_t n0 = 0; n0 < N; n0 += step) {
      int64_t len = std::min(step, N - n0);
      gw.add_(conv_weight_grad(x.narrow(0, n0, len), g.narrow(0, n0, len), wsize, stride, pad, dilation, groups));
    }
    return gw;
  }
  // (16-bit on cooperative matrices; 16-bit on gemmsg, conv16_gemmsg, takes
  // float32's routes below, for float32's bits)
  bool half = t16 && coop_matmul16(x.scalar_type());
  if (groups == 1 && s == 2 && Kp > 1 && (half || stride[0] > 1 || stride[1] > 1 || rows_at_stride1(C, L))) {
    // gw^T [C K, Co] = rows [C K, N L] @ g^T [N L, Co]: conv_forward's rows
    // by shaders/im2col.slang (contiguous writes) and a transposing copy of
    // g, which is C K / Co times smaller than the columns [N L, C K] the
    // product below needs (M91). (Not for 1 x 1 kernels, or float32 at
    // stride 1, where the product in this order was slower on the L40S,
    // except where rows_at_stride1 measured it faster: M233.)
    int64_t NL = N * L, NL8 = (NL + 7) / 8 * 8;
    at::Tensor rows = at::empty({C * Kp, NL8}, x.options());
    if (im2col_rows(x, rows, NL8, k, stride, pad, dilation, out)) {
      static const bool sum_on = [] {
        const char* env = std::getenv("TORCH_VK_GW_ROWS_SUM");
        return env == nullptr || std::strcmp(env, "0") != 0;
      }();
      if (half && sum_on && N > 1 && L % 8 == 0) {
        // gw [Co, C K] = sum_n g[n] [Co, L] @ rows[:, n L : (n + 1) L]^T: g
        // read in place, not copied to [N L, Co], and the batch as split-k
        // pieces summed in float32 (coop_bmm_sum, M97). (Positions a
        // multiple of 8, so that each sample's rows start 16-byte aligned for
        // gemmcm.slang's staged loads: elsewhere it ran 1.7-5.5x slower.)
        at::Tensor gw = at::empty({Co, C * Kp}, x.options());
        at::Tensor rt = rows.as_strided({N, L, C * Kp}, {L, 1, NL8});
        if (coop_bmm_sum(g.reshape({N, Co, L}), rt, gw)) {
          return gw.view(wsize);
        }
      }
      at::Tensor gt = g.reshape({N, Co, L}).permute({0, 2, 1}).reshape({NL, Co});
      return at::mm(rows.narrow(1, 0, NL), gt).t().reshape(wsize);
    }
  }
  if (groups == 1 && s == 2 && Kp > 1 && rows_transposed(L)) {
    // gw [Co, C K] = g [Co, N L] @ rows^T: the product in the columns' order
    // below, with its B operand the im2col rows [C K, N L] read transposed in
    // place, instead of columns [N L, C K] gathered by a generic strided copy
    // at well under copy speed (M267). The same k = N L, in the same order.
    int64_t NL = N * L, NL8 = (NL + 7) / 8 * 8;
    at::Tensor rows = at::empty({C * Kp, NL8}, x.options());
    if (im2col_rows(x, rows, NL8, k, stride, pad, dilation, out)) {
      at::Tensor gg = g.reshape({N, Co, L}).permute({1, 0, 2}).reshape({Co, NL});
      return at::mm(gg, rows.narrow(1, 0, NL).t()).view(wsize);
    }
  }
  at::Tensor cols = im2col_view(pad_spatial(x, pad), k, stride, dilation, out);      // [N, L, C*K]
  cols = cols.reshape({N * L, groups, Cg * Kp}).permute({1, 0, 2});                  // [G, N*L, Cg*K]
  at::Tensor gg = g.reshape({N, groups, Cog, L}).permute({1, 2, 0, 3}).reshape({groups, Cog, N * L});
  return at::bmm(gg, cols).reshape(wsize);                                            // [G, Cog, Cg*K]
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> convolution_backward_compute(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight, at::IntArrayRef stride_,
    at::IntArrayRef padding_, at::IntArrayRef dilation_, bool transposed, at::IntArrayRef output_padding_,
    int64_t groups, std::array<bool, 3> mask) {
  // (16-bit where the products run on cooperative matrices, #161, or on
  // gemmsg's 16-bit instances, conv16_gemmsg: the gradients' products in
  // 16-bit storage, accumulated in float32 and rounded once, as the
  // forward's; elsewhere half_via_float widens them to float32)
  at::ScalarType t = input.scalar_type();
  bool t16 = (t == at::kHalf || t == at::kBFloat16) &&
             (coop_matmul16(t) || conv16_gemmsg(t, one_by_one(weight, groups))) &&
             grad_output.scalar_type() == t && conv_ok(input, weight, true);
  // (depthwise ones the dw2d kernels take: 16-bit, with the widened route's
  // bits, the bias's gradient summed in float32 as there; M238)
  bool dw16 = !t16 && (t == at::kHalf || t == at::kBFloat16) && !transposed && grad_output.scalar_type() == t &&
              conv_ok(input, weight, true) && dw2d_backward16(input, weight, stride_, padding_, dilation_, groups);
  t16 = t16 || dw16;
  if (!(conv_ok(input, weight) || t16) || !is_vk(grad_output)) {
    std::vector<int64_t> bias_sizes = {transposed ? weight.size(1) * groups : weight.size(0)};
    auto stack = on_cpu("aten::convolution_backward", "", grad_output, input, weight, bias_sizes, stride_, padding_,
                        dilation_, transposed, output_padding_, groups, mask);
    return {stack[0].toTensor(), stack[1].toTensor(), stack[2].toTensor()};
  }
  int64_t s = input.dim() - 2;
  auto stride = per_dim(stride_, s), padding = per_dim(padding_, s), dilation = per_dim(dilation_, s);
  auto output_padding = per_dim(output_padding_, s);
  at::Tensor g = grad_output.contiguous();
  at::Tensor grad_input, grad_weight, grad_bias;
  if (!transposed) {
    if (mask[0]) {
      // The adjoint of a strided convolution is the transposed convolution;
      // output_padding recovers input sizes the stride rounded away.
      std::vector<int64_t> op;
      for (int64_t d = 0; d < s; ++d) {
        int64_t full = (g.size(2 + d) - 1) * stride[d] - 2 * padding[d] + dilation[d] * (weight.size(2 + d) - 1) + 1;
        op.push_back(input.size(2 + d) - full);
      }
      grad_input = depthwise_input_grad(g, weight, input.sizes(), stride, padding, dilation, groups);
      if (!grad_input.defined()) {
        grad_input = conv_transpose_forward(g, weight, std::nullopt, stride, padding, op, dilation, groups);
      }
    }
    if (mask[1]) {
      grad_weight = conv_weight_grad(input, g, weight.sizes(), stride, symmetric(padding), dilation, groups);
    }
  } else {
    if (mask[0]) {
      // The adjoint of a transposed convolution is the plain convolution;
      // output_padding can make that longer than the input (positions past
      // the input's end, which no input element reached): cropped.
      grad_input = conv_forward(g, weight, std::nullopt, stride, symmetric(padding), dilation, groups);
      for (int64_t d = 0; d < s; ++d) {
        grad_input = grad_input.narrow(2 + d, 0, input.size(2 + d));
      }
      grad_input = grad_input.contiguous();
    }
    if (mask[1]) {
      // y = A_W^T x for the plain convolution A_W using W [Ci, Co/G, *K] as
      // is (Co channels in, Ci out), so dL/dW is A_W's weight gradient with
      // grad_output as its input and `input` as its output gradient.
      grad_weight = conv_weight_grad(g, input, weight.sizes(), stride, symmetric(padding), dilation, groups);
    }
  }
  if (mask[2]) {
    std::vector<int64_t> dims = {0};
    for (int64_t d = 0; d < s; ++d) dims.push_back(2 + d);
    grad_bias = dw16 ? g.to(at::kFloat).sum(dims).to(t) : g.sum(dims);
  }
  return {grad_input, grad_weight, grad_bias};
}

// The registered kernel: gradients laid out as the meta kernel says (the
// input's and weight's memory format).
std::tuple<at::Tensor, at::Tensor, at::Tensor> convolution_backward(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight, at::IntArrayRef stride,
    at::IntArrayRef padding, at::IntArrayRef dilation, bool transposed, at::IntArrayRef output_padding,
    int64_t groups, std::array<bool, 3> mask) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  auto [gi, gw, gb] = convolution_backward_compute(grad_output, input, weight, stride, padding, dilation, transposed,
                                                   output_padding, groups, mask);
  std::vector<int64_t> bias_sizes = {transposed ? weight.size(1) * groups : weight.size(0)};
  auto [mi, mw, mb] = at::convolution_backward(meta_of(grad_output), meta_of(input), meta_of(weight), bias_sizes,
                                               stride, padding, dilation, transposed, output_padding, groups, mask);
  return {gi.defined() ? laid_out_like(gi, mi) : gi, gw.defined() ? laid_out_like(gw, mw) : gw, gb};
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("convolution_overrideable", &vk::convolution);
  m.impl("convolution_backward_overrideable", &vk::convolution_backward);
}

extern "C" void vkt_set_fp16_arithmetic(int enabled) { vk::fp16_arithmetic_flag().store(enabled != 0); }
extern "C" int vkt_fp16_arithmetic() { return vk::fp16_arithmetic() ? 1 : 0; }
