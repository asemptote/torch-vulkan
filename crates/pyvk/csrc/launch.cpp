// Strided element-wise launches: the push-constant layouts of
// shaders/_strided.slang (out, a, b) and shaders/_strided4.slang (out, a,
// b, c), planned with strided.h.

#include "opcodes.h"
#include "strided.h"
#include "vk.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace vk {

namespace {

// K element pointers, 6 - K raw parameter slots, then up to D = 12 / K
// merged dims: sizes and each operand's element strides (st[k][d]).
template <size_t K>
struct StridedLayout {
  static constexpr size_t D = 12 / K;
  uint64_t ptr[K];
  uint64_t param[6 - K];
  uint32_t n, ndim, stride, rev;  // (rev: _strided.slang's, operand a reversed per dim)
  uint32_t size[4];
  int32_t st[K][D];
};
static_assert(sizeof(StridedLayout<3>) == 128 && offsetof(StridedLayout<3>, size) == 64,
              "must match shaders/_strided.slang");
static_assert(sizeof(StridedLayout<4>) == 128 && offsetof(StridedLayout<4>, size) == 64,
              "must match shaders/_strided4.slang");

}  // namespace

uint64_t pack_param(const c10::Scalar& s, at::ScalarType t) {
  if (at::isIntegralType(t, /*includeBool=*/true)) {
    return static_cast<uint64_t>(s.toLong());
  }
  if (t == at::kDouble || t == at::kComplexDouble) {
    double v = s.toDouble();
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
  }
  float v = static_cast<float>(s.toDouble());
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

namespace {

// Kernels on the _strided layouts that touch each operand only at its own
// strided offsets (out[o.o] written; a[o.a], b[o.b], c[o.c] read; checked in
// each shader): for these, launch() declares to the stream exactly the bytes
// each operand spans in each dispatch, so independent element-wise ops, and
// the dispatches of the >4-dim loop, need no barrier between them. move's
// gather and scatter index with data and are left to whole allocations.
bool exact_operands(const char* kernel, const std::vector<uint32_t>& spec) {
  std::string_view name(kernel);
  std::string_view family = name.substr(0, name.find('_'));
  if (family == "move") {
    return !spec.empty() && (spec[0] == op::MOVE_COPY || spec[0] == op::MOVE_FILL);
  }
  for (std::string_view f : {"unary", "binary", "cunary", "cbinary", "cabs", "cast", "castw", "compare", "special",
                             "ternary", "where", "iota", "index"}) {
    if (family == f) return true;
  }
  return false;
}

// The bytes a strided operand spans: elements at ptr + itemsize * sum_d(i_d *
// stride[d]) for 0 <= i_d < size[d].
VktRange strided_range(uint64_t ptr, int64_t itemsize, size_t ndim, const uint32_t* size, const int32_t* stride,
                       bool write) {
  int64_t lo = 0, hi = 0;
  for (size_t d = 0; d < ndim; ++d) {
    int64_t reach = (static_cast<int64_t>(size[d]) - 1) * stride[d];
    (reach < 0 ? lo : hi) += reach;
  }
  return VktRange{ptr, ptr + static_cast<uint64_t>(lo * itemsize), ptr + static_cast<uint64_t>((hi + 1) * itemsize),
                  write ? 1u : 0u, 0};
}

// Launches `kernel` over `dims` (planned by strided.h), operand k at GPU
// address base[k] (0: absent) with elements of itemsize[k] bytes.
template <size_t K>
void launch_dims(const char* kernel, const std::vector<uint32_t>& spec, const StridedDims<K>& dims,
                 const std::array<uint64_t, K>& base, const std::array<int64_t, K>& itemsize,
                 c10::ArrayRef<uint64_t> bits) {
  StridedLayout<K> p{};
  constexpr size_t D = StridedLayout<K>::D;
  TORCH_CHECK(bits.size() <= std::size(p.param), "torch_vulkan: too many kernel parameters for ", kernel);
  std::copy(bits.begin(), bits.end(), p.param);
  bool exact = exact_operands(kernel, spec);
  std::vector<VktRange> ranges;
  // (for_each_dispatch chooses the kernel's dims, `inner`, and the length of
  // the outermost of them in each dispatch: dims past 32-bit offsets in pieces)
  for_each_dispatch<K>(dims, D, [&](int64_t count, const std::array<int64_t, K>& offsets, size_t inner,
                                    int64_t last) {
    p.ndim = static_cast<uint32_t>(inner);
    p.rev = 0;
    // Operand a's negative strides (copy_reversed) become reversed dims with
    // positive strides read from the lowest address, so that no kernel indexes
    // a pointer with a negative 32-bit offset (NVIDIA's driver faults on it);
    // `back` is how far that moves a's pointer back, in elements.
    int64_t back = 0;
    for (size_t d = 0; d < D; ++d) {
      int64_t size = d + 1 == inner ? last : d < inner ? dims.size[d] : 1;
      p.size[d] = static_cast<uint32_t>(size);
      for (size_t k = 0; k < K; ++k) {
        int64_t st = d < inner ? dims.stride[d][k] : 0;
        TORCH_CHECK(st >= 0 || (k == 1 && K == 3), "torch_vulkan: negative stride for an operand of ", kernel);
        if (st < 0) {
          p.rev |= 1u << d;
          back += (size - 1) * -st;
          st = -st;
        }
        p.st[k][d] = static_cast<int32_t>(st);
      }
    }
    p.n = static_cast<uint32_t>(count);
    uint32_t groups = 0;
    check(vkt_grid_1d(static_cast<uint64_t>(count), &groups, &p.stride));
    ranges.clear();
    for (size_t k = 0; k < K; ++k) {
      p.ptr[k] = base[k] != 0 ? base[k] + (offsets[k] - (k == 1 ? back : 0)) * itemsize[k] : 0;
      if (exact && p.ptr[k] != 0) {
        ranges.push_back(strided_range(p.ptr[k], itemsize[k], inner, p.size, p.st[k], k == 0));
      }
    }
    dispatch_declared(kernel, spec, p, ranges, groups);
  });
}

// 16-bit unary and binary kernels over one contiguous run (after merging
// dims) of a multiple of 4 values, every operand present 8-byte aligned and
// not broadcast: their f16v and bf16v versions, which take four values per
// access (shaders/unary.slang, binary.slang; M243). The same conversions and
// bits. On by default where measured faster: Intel (the HD 530); others keep
// the one-value kernels until measured (AMD, NVIDIA). TORCH_VK_VEC16=1 (0)
// turns them on (off) everywhere.
bool vector16_on() {
  VK_PER_DEVICE(bool, on, [] {
    const char* env = std::getenv("TORCH_VK_VEC16");
    if (env != nullptr && *env != 0) return std::strcmp(env, "0") != 0;
    return vkt_vendor_id() == 0x8086;
  }());
  return on;
}

// float32 unary and binary kernels likewise (unary_f32v, binary_f32v, M264):
// four values per 16-byte access, every operand present 16-byte aligned. On
// by default on Intel, where measured faster (the HD 530); TORCH_VK_VEC32=1
// (0) turns them on (off) everywhere.
bool vector32_on() {
  VK_PER_DEVICE(bool, on, [] {
    const char* env = std::getenv("TORCH_VK_VEC32");
    if (env != nullptr && *env != 0) return std::strcmp(env, "0") != 0;
    return vkt_vendor_id() == 0x8086;
  }());
  return on;
}

// 16-bit ones eight values per 16-byte access where their operands allow
// (f16w, bf16w: a multiple of 8 values, every operand 16-byte aligned; M264),
// where the four-value ones are on. On by default on Intel, where measured
// faster (the HD 530); TORCH_VK_VEC16W=1 (0) turns them on (off) everywhere.
bool vector16w_on() {
  VK_PER_DEVICE(bool, on, [] {
    const char* env = std::getenv("TORCH_VK_VEC16W");
    if (env != nullptr && *env != 0) return std::strcmp(env, "0") != 0;
    return vkt_vendor_id() == 0x8086;
  }());
  return on;
}

// The vector version's suffix ("v": four values per access, "w": eight
// 16-bit values) where kernel has one that its operands allow, with dims and
// itemsize rewritten for it; nullptr otherwise. 16-bit ternary kernels
// (lerp, addcmul, addcdiv, clamp) have the eight-value one only (M274).
template <size_t K>
const char* vector_suffix(const char* kernel, StridedDims<K>& dims, const std::array<uint64_t, K>& base,
                          std::array<int64_t, K>& itemsize) {
  std::string_view name(kernel);
  if (K == 4 && (name == "ternary_f16" || name == "ternary_bf16")) {
    // eight values per 16-byte access only (M274): a multiple of 8 values,
    // every operand present 16-byte aligned and contiguous
    if (dims.ndim() != 1 || dims.size[0] % 8 != 0 || dims.size[0] / 8 >= (int64_t(1) << 31) || !vector16_on() ||
        !vector16w_on()) {
      return nullptr;
    }
    for (size_t k = 0; k < K; ++k) {
      if (base[k] != 0 && (dims.stride[0][k] != 1 || base[k] % 16 != 0 || itemsize[k] != 2)) return nullptr;
    }
    dims.size[0] /= 8;
    for (size_t k = 0; k < K; ++k) itemsize[k] = base[k] != 0 ? 16 : itemsize[k];
    return "w";
  }
  bool wide = name == "unary_f32" || name == "binary_f32";
  if (K != 3 ||
      !(wide || name == "unary_f16" || name == "unary_bf16" || name == "binary_f16" || name == "binary_bf16") ||
      dims.ndim() != 1 || dims.size[0] % 4 != 0 || dims.size[0] / 4 >= (int64_t(1) << 31) ||
      !(wide ? vector32_on() : vector16_on())) {
    return nullptr;
  }
  int64_t item = wide ? 4 : 2;
  int64_t per = 4;
  if (!wide && dims.size[0] % 8 == 0 && vector16w_on()) {
    per = 8;
    for (size_t k = 0; k < K; ++k) {
      if (base[k] != 0 && base[k] % 16 != 0) per = 4;
    }
  }
  for (size_t k = 0; k < K; ++k) {
    if (base[k] != 0 && (dims.stride[0][k] != 1 || base[k] % (per * item) != 0 || itemsize[k] != item)) {
      return nullptr;
    }
  }
  dims.size[0] /= per;
  for (size_t k = 0; k < K; ++k) itemsize[k] = base[k] != 0 ? per * item : itemsize[k];
  return per == 8 ? "w" : "v";
}

// A contiguous copy (move.slang's MOVE_COPY) of 1-, 2- or 4-byte elements,
// one run after merging dims: as the widest elements, up to 16 bytes, that
// its length and both operands' addresses allow (a bfloat16 clone as uint4s,
// eight values per access; M243). Where vector16_on().
template <size_t K>
const char* move_wide(const char* kernel, const std::vector<uint32_t>& spec, StridedDims<K>& dims,
                      const std::array<uint64_t, K>& base, std::array<int64_t, K>& itemsize) {
  std::string_view name(kernel);
  if (K != 3 || !(name == "move_b1" || name == "move_b2" || name == "move_b4") || spec.size() != 1 ||
      spec[0] != op::MOVE_COPY || dims.ndim() != 1 || base[2] != 0 || dims.stride[0][0] != 1 ||
      dims.stride[0][1] != 1 || !vector16_on()) {
    return nullptr;
  }
  int64_t bytes = dims.size[0] * itemsize[0];
  for (int64_t w : {16, 8, 4}) {
    if (w > itemsize[0] && bytes % w == 0 && base[0] % w == 0 && base[1] % w == 0 &&
        bytes / w < (int64_t(1) << 31)) {
      dims.size[0] = bytes / w;
      itemsize[0] = itemsize[1] = w;
      return w == 16 ? "move_b16" : w == 8 ? "move_b8" : "move_b4";
    }
  }
  return nullptr;
}

// Whether strided copies of 1-, 2- and 4-byte elements move their innermost
// runs as wider elements (widen_copy_dims, M269). On by default: strided
// copies ran at one element per access, whatever its size; on the HD 530 a
// bfloat16 convolution output's permute took 4 times as long as the same
// bytes moved 8 at a time. TORCH_VK_MOVE_WIDE=0 turns it off (the same bytes
// either way).
bool move_wide_on() {
  static const bool on = [] {
    const char* env = std::getenv("TORCH_VK_MOVE_WIDE");
    return env == nullptr || *env == 0 || std::strcmp(env, "0") != 0;
  }();
  return on;
}

// A copy (operand 0 = operand 1) or fill (operand 0 only) of 1-, 2- or
// 4-byte elements over `dims` (innermost first) whose innermost dim is
// contiguous in every operand present, as the widest elements, up to 16
// bytes, that the run's length, the operands' addresses and every outer
// stride allow: dims, the strides and itemsize rewritten for them; the new
// element size, or 0 where none applies (M269). Operands past the second must
// be absent (base 0).
template <size_t K>
int64_t widen_copy_dims(StridedDims<K>& dims, const std::array<uint64_t, K>& base, std::array<int64_t, K>& itemsize) {
  int64_t item = itemsize[0];
  if (dims.ndim() == 0 || item > 4 || base[0] == 0 || !move_wide_on()) {
    return 0;
  }
  for (size_t k = 0; k < K; ++k) {
    if (base[k] != 0 && (k >= 2 || itemsize[k] != item || dims.stride[0][k] != 1)) return 0;
  }
  for (int64_t w : {16, 8, 4}) {
    int64_t per = w / item;
    bool fits = w > item && dims.size[0] % per == 0;
    for (size_t k = 0; fits && k < 2; ++k) {
      if (base[k] == 0) continue;
      fits = base[k] % w == 0;
      for (size_t d = 1; fits && d < dims.ndim(); ++d) fits = dims.stride[d][k] % per == 0;
    }
    if (!fits) continue;
    dims.size[0] /= per;
    for (size_t k = 0; k < 2; ++k) {
      if (base[k] == 0) continue;
      for (size_t d = 1; d < dims.ndim(); ++d) dims.stride[d][k] /= per;
      itemsize[k] = w;
    }
    return w;
  }
  return 0;
}

// move_b1, b2 or b4's MOVE_COPY or MOVE_FILL as move_b4, b8 or b16 where
// widen_copy_dims allows, a fill's value repeated across the wider element
// in `fill` (alpha's and beta's bits); nullptr otherwise.
template <size_t K>
const char* move_strided_wide(const char* kernel, const std::vector<uint32_t>& spec, StridedDims<K>& dims,
                              const std::array<uint64_t, K>& base, std::array<int64_t, K>& itemsize,
                              c10::ArrayRef<uint64_t> bits, std::array<uint64_t, 2>& fill) {
  std::string_view name(kernel);
  if (K != 3 || !(name == "move_b1" || name == "move_b2" || name == "move_b4") || spec.size() != 1 ||
      !(spec[0] == op::MOVE_COPY || (spec[0] == op::MOVE_FILL && base[1] == 0 && !bits.empty()))) {
    return nullptr;
  }
  int64_t item = itemsize[0];
  int64_t w = widen_copy_dims<K>(dims, base, itemsize);
  if (w == 0) {
    return nullptr;
  }
  if (spec[0] == op::MOVE_FILL) {
    // (the value's bits, the low `item` bytes of alpha's, in every `item` bytes)
    uint64_t v = bits[0] & (item == 4 ? 0xffffffffull : item == 2 ? 0xffffull : 0xffull), rep = 0;
    for (int64_t b = 0; b < 8; b += item) rep |= v << (8 * b);
    fill = {rep, rep};
  }
  return w == 16 ? "move_b16" : w == 8 ? "move_b8" : "move_b4";
}

// A float16/bfloat16 <-> float32 cast (cast.slang) of one contiguous run:
// castw.slang's version (M274), four values per access to float32 (a
// multiple of 4 values, the 16-bit source 8-byte aligned, the float32
// destination 16-byte aligned), eight from float32 (a multiple of 8, both
// 16-byte aligned), where the eight-value 16-bit kernels are on
// (vector16w_on: Intel); nullptr otherwise.
template <size_t K>
const char* cast_wide(const char* kernel, StridedDims<K>& dims, const std::array<uint64_t, K>& base,
                      std::array<int64_t, K>& itemsize) {
  std::string_view name(kernel);
  const char* wide = name == "cast_f16_f32"   ? "castw_h2f"
                     : name == "cast_bf16_f32" ? "castw_b2f"
                     : name == "cast_f32_f16"  ? "castw_f2h"
                     : name == "cast_f32_bf16" ? "castw_f2b"
                                               : nullptr;
  if (K != 3 || wide == nullptr) {
    return nullptr;
  }
  int64_t per = itemsize[0] == 4 ? 4 : 8;  // (to float32: 4)
  if (dims.ndim() != 1 || base[2] != 0 || dims.size[0] % per != 0 || dims.size[0] / per >= (int64_t(1) << 31) ||
      !vector16_on() || !vector16w_on()) {
    return nullptr;
  }
  for (size_t k = 0; k < 2; ++k) {
    if (dims.stride[0][k] != 1 || base[k] % std::min<int64_t>(16, per * itemsize[k]) != 0) return nullptr;
  }
  dims.size[0] /= per;
  itemsize[0] *= per;
  itemsize[1] *= per;
  return wide;
}

template <size_t K>
void launch(const char* kernel, const std::vector<uint32_t>& spec, const std::array<const at::Tensor*, K>& ops,
            c10::ArrayRef<uint64_t> bits) {
  const at::Tensor& out = *ops[0];
  if (out.numel() == 0) {
    return;
  }
  std::array<uint64_t, K> base{};
  std::array<int64_t, K> itemsize{};
  for (size_t k = 0; k < K; ++k) {
    base[k] = !ops[k] ? 0 : k == 0 ? gpu_address_out(*ops[k]) : gpu_address(*ops[k]);
    itemsize[k] = ops[k] ? ops[k]->itemsize() : 0;
  }
  StridedDims<K> dims = plan_operands<K>(out, ops);
  if (const char* wide = move_wide<K>(kernel, spec, dims, base, itemsize)) {
    launch_dims<K>(wide, spec, dims, base, itemsize, bits);
    return;
  }
  std::array<uint64_t, 2> fill{};
  if (const char* wide = move_strided_wide<K>(kernel, spec, dims, base, itemsize, bits, fill)) {
    launch_dims<K>(wide, spec, dims, base, itemsize, spec[0] == op::MOVE_FILL ? c10::ArrayRef<uint64_t>(fill) : bits);
    return;
  }
  if (const char* wide = cast_wide<K>(kernel, dims, base, itemsize)) {
    launch_dims<K>(wide, {}, dims, base, itemsize, bits);
    return;
  }
  if (const char* suffix = vector_suffix<K>(kernel, dims, base, itemsize)) {
    launch_dims<K>((std::string(kernel) + suffix).c_str(), spec, dims, base, itemsize, bits);
    return;
  }
  launch_dims<K>(kernel, spec, dims, base, itemsize, bits);
}

struct Copy8Layout {
  uint64_t out, a;
  uint32_t n, ndim, stride, rev;  // (rev: copy8.slang's, a reversed per dim)
  uint32_t size[8];
  int32_t so[8], sa[8];
};
static_assert(sizeof(Copy8Layout) == 128 && offsetof(Copy8Layout, size) == 32 && offsetof(Copy8Layout, sa) == 96,
              "must match shaders/copy8.slang");

std::vector<uint64_t> pack_params(c10::ArrayRef<c10::Scalar> params, at::ScalarType t) {
  std::vector<uint64_t> bits;
  for (const c10::Scalar& s : params) {
    bits.push_back(pack_param(s, t));
  }
  return bits;
}

}  // namespace

// (vector16_on, for the other files' four-value kernels: normgrad.cpp's,
// M260)
bool vector16_enabled() { return vector16_on(); }
bool vector32_enabled() { return vector32_on(); }

void launch_strided(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                    const at::Tensor* b, c10::ArrayRef<c10::Scalar> params) {
  launch<3>(kernel, spec, {&out, a, b}, pack_params(params, (a ? *a : out).scalar_type()));
}

namespace {

// dst = src over `dims` (planned by strided.h; strides may be negative) in
// one dispatch of shaders/copy8.slang, operands at GPU addresses out and a;
// false where it does not apply (not 5 to 8 dims, or past 32-bit offsets).
bool copy8_dims(const StridedDims<2>& dims, uint64_t out, uint64_t a, int64_t itemsize, const char* size_label) {
  if (dims.ndim() <= 4 || dims.ndim() > 8) {
    return false;
  }
  int64_t count = 1;
  std::array<int64_t, 2> span{};
  for (size_t d = 0; d < dims.ndim(); ++d) {
    count *= dims.size[d];
    for (size_t k = 0; k < 2; ++k) span[k] += (dims.size[d] - 1) * std::abs(dims.stride[d][k]);
  }
  if (count >= (int64_t(1) << 31) || span[0] >= (int64_t(1) << 31) || span[1] >= (int64_t(1) << 31)) {
    return false;
  }
  Copy8Layout p{};
  p.out = out;
  p.n = static_cast<uint32_t>(count);
  p.ndim = static_cast<uint32_t>(dims.ndim());
  int64_t back = 0;  // (a's negative strides as reversed dims, as in launch_dims)
  for (size_t d = 0; d < 8; ++d) {
    bool used = d < dims.ndim();
    int64_t sa = used ? dims.stride[d][1] : 0;
    if (sa < 0) {
      p.rev |= 1u << d;
      back += (dims.size[d] - 1) * -sa;
      sa = -sa;
    }
    p.size[d] = used ? static_cast<uint32_t>(dims.size[d]) : 1;
    p.so[d] = used ? static_cast<int32_t>(dims.stride[d][0]) : 0;
    p.sa[d] = static_cast<int32_t>(sa);
  }
  p.a = a - static_cast<uint64_t>(back * itemsize);
  uint32_t groups = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(count), &groups, &p.stride));
  // (copy8.slang writes out[o] and reads a[a] only: exact ranges, as launch())
  std::vector<VktRange> ranges = {strided_range(p.out, itemsize, dims.ndim(), p.size, p.so, true),
                                  strided_range(p.a, itemsize, dims.ndim(), p.size, p.sa, false)};
  dispatch_declared(std::string("copy8_") + size_label, {}, p, ranges, groups);
  return true;
}

}  // namespace

bool copy_many_dims(const at::Tensor& dst, const at::Tensor& src, const char* size_label) {
  if (dst.numel() == 0) {
    return false;
  }
  StridedDims<2> dims = plan_operands<2>(dst, {&dst, &src});
  std::array<uint64_t, 2> base = {gpu_address_out(dst), gpu_address(src)};
  std::array<int64_t, 2> itemsize = {dst.itemsize(), src.itemsize()};
  // (1-, 2- and 4-byte runs as wider elements where they allow, M269)
  int64_t w = widen_copy_dims<2>(dims, base, itemsize);
  return copy8_dims(dims, base[0], base[1], itemsize[0],
                    w == 16  ? "b16"
                    : w == 8 ? "b8"
                    : w == 4 ? "b4"
                             : size_label);
}

void copy_reversed(const at::Tensor& dst, const at::Tensor& src, const std::vector<int64_t>& dims) {
  TORCH_CHECK(dst.sizes() == src.sizes() && dst.itemsize() == src.itemsize(),
              "torch_vulkan: copy_reversed needs operands of one shape and element size");
  if (dst.numel() == 0) {
    return;
  }
  std::string kernel = move_kernel(src.itemsize());
  TORCH_CHECK(!kernel.empty(), "torch_vulkan: no copy kernel for elements of ", src.itemsize(), " bytes");
  std::vector<int64_t> strides = src.strides().vec();
  int64_t start = 0;  // (src's element offset of the first element read)
  for (int64_t d : dims) {
    start += (src.size(d) - 1) * strides[d];
    strides[d] = -strides[d];
  }
  int64_t itemsize = src.itemsize();
  uint64_t out = gpu_address_out(dst), a = gpu_address(src) + start * itemsize;
  // (dims in dst's memory order, M115: a flip of a channels-last weight, as
  // the transposed convolution of an input gradient flips one, wrote 512
  // elements apart and ran 11 times as long as a contiguous one's, M118)
  if (!copy8_dims(merge_in_memory_order<2>(dst.sizes(), {dst.strides().vec(), strides}), out, a, itemsize,
                  kernel.c_str() + kernel.find('_') + 1)) {
    // (move.slang's layout is _strided.slang's three operands: b absent)
    std::vector<int64_t> none(dst.dim(), 0);
    launch_dims<3>(kernel.c_str(), {op::MOVE_COPY},
                   merge_in_memory_order<3>(dst.sizes(), {dst.strides().vec(), strides, none}), {out, a, 0},
                   {itemsize, itemsize, 0}, {});
  }
}

void launch_strided_bits(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                         const at::Tensor* b, c10::ArrayRef<uint64_t> bits) {
  launch<3>(kernel, spec, {&out, a, b}, bits);
}

void launch_strided4(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                     const at::Tensor* b, const at::Tensor* c, c10::ArrayRef<c10::Scalar> params) {
  launch<4>(kernel, spec, {&out, a, b, c}, pack_params(params, out.scalar_type()));
}

void launch_strided4_bits(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                          const at::Tensor* b, const at::Tensor* c, c10::ArrayRef<uint64_t> bits) {
  launch<4>(kernel, spec, {&out, a, b, c}, bits);
}

std::string move_kernel(int64_t itemsize) {
  switch (itemsize) {
    case 1: return has_feature(kFeatureInt8) ? "move_b1" : "";
    case 2: return has_feature(kFeatureInt16) ? "move_b2" : "";
    case 4: return "move_b4";
    case 8: return "move_b8";
    case 16: return "move_b16";
    default: return "";
  }
}

}  // namespace vk
