// Shared declarations for the C++ PyTorch backend of torch_vulkan.
//
// The Rust runtime (crates/pyvk/src/ffi.rs) owns the Vulkan device, memory
// pool, kernel cache and command stream; this side implements PyTorch's
// backend interfaces (allocator, device guard, hooks) and aten kernels on the
// PrivateUse1 dispatch key, renamed to "vk" by the Python package.
#pragma once

#include <ATen/ATen.h>
#include <ATen/native/CPUFallback.h>

#include <array>
#include <initializer_list>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <ATen/MemoryOverlap.h>
#include <ATen/native/Resize.h>

#include <algorithm>
#include <vector>

#include "device.h"

#if defined(__ANDROID__)
// Android's libc++ matches exception types by type_info address, and this
// library (a Rust cdylib, its C++ symbols kept local) has its own copies of
// c10's typed errors' type_info: a c10::TypeError thrown here reached Python
// as RuntimeError, matched only as its base c10::Error. These checks throw
// with the type_info libtorch_python's handlers compare against instead
// (backend.cpp), so the Python exception types are PyTorch's.
namespace vk {
enum class TypedError { Index, Type, Value, NotImplemented };
[[noreturn]] void throw_typed(TypedError kind, const char* func, const char* file, uint32_t line, std::string msg);
}  // namespace vk
#define VK_TYPED_CHECK(kind, cond, ...)                                          \
  if (C10_UNLIKELY_OR_CONST(!(cond))) {                                          \
    ::vk::throw_typed(kind, __func__, __FILE__, static_cast<uint32_t>(__LINE__), \
                      std::string(TORCH_CHECK_MSG(cond, "", ##__VA_ARGS__)));    \
  }
#undef TORCH_CHECK_INDEX
#undef TORCH_CHECK_TYPE
#undef TORCH_CHECK_VALUE
#undef TORCH_CHECK_NOT_IMPLEMENTED
#define TORCH_CHECK_INDEX(cond, ...) VK_TYPED_CHECK(::vk::TypedError::Index, cond, __VA_ARGS__)
#define TORCH_CHECK_TYPE(cond, ...) VK_TYPED_CHECK(::vk::TypedError::Type, cond, __VA_ARGS__)
#define TORCH_CHECK_VALUE(cond, ...) VK_TYPED_CHECK(::vk::TypedError::Value, cond, __VA_ARGS__)
#define TORCH_CHECK_NOT_IMPLEMENTED(cond, ...) VK_TYPED_CHECK(::vk::TypedError::NotImplemented, cond, __VA_ARGS__)
#endif

extern "C" {
struct VktAlloc {
  void* handle;
  uint8_t* host;  // (unmapped memory: a key, not to be dereferenced)
  uint64_t address;
  uint64_t size;
  int32_t mapped;
  uint32_t device;  // (the device "vk:i" whose memory it is)
};
const char* vkt_last_error();
int vkt_alloc(uint64_t nbytes, VktAlloc* out);
int vkt_alloc_host(uint64_t nbytes, VktAlloc* out);
int vkt_read(uint64_t address, uint8_t* dst, uint64_t n);
int vkt_write(uint64_t address, const uint8_t* src, uint64_t n);
int vkt_copy(uint64_t dst, uint64_t src, uint64_t n);
void vkt_free(void* handle);
int vkt_synchronize();
int vkt_empty_cache();
void vkt_memory_stats(uint64_t* allocated, uint64_t* reserved, uint64_t* peak);
void vkt_reset_memory_peak();
int vkt_dispatch(const char* name, const uint32_t* spec, size_t nspec, const uint8_t* push, size_t npush, uint32_t gx,
                 uint32_t gy, uint32_t gz);
// For address `ptr` in a dispatch's push constants: the kernel touches memory
// through it only within [lo, hi) (GPU addresses), and writes it only if
// `write` (vkcore::Declared).
struct VktRange {
  uint64_t ptr, lo, hi;
  uint32_t write, pad;
};
int vkt_dispatch_declared(const char* name, const uint32_t* spec, size_t nspec, const uint8_t* push, size_t npush,
                          uint32_t gx, uint32_t gy, uint32_t gz, const VktRange* ranges, size_t nranges);
int vkt_grid_1d(uint64_t n, uint32_t* groups, uint32_t* stride);
int vkt_has_float64();
uint32_t vkt_vendor_id();
uint32_t vkt_capabilities();
uint32_t vkt_compute_units();  // the device's SMs or compute units, 0 if unknown
uint32_t vkt_kernel_subgroup_size(const char* name);  // lanes of a subgroup kernel (e.g. gemmsg_f32), 0 if unavailable
}

namespace vk {

constexpr c10::DeviceType kDevice = c10::DeviceType::PrivateUse1;

inline void check(int rc) {
  TORCH_CHECK(rc == 0, "torch_vulkan: ", vkt_last_error());
}

// Workgroups per dispatch dimension: Vulkan's guaranteed minimum of
// maxComputeWorkGroupCount.
constexpr int64_t kMaxGroups = 65535;

inline int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }

// Kernels address each operand with 32-bit element offsets from the address
// they are given (the tensor's first element), and count elements in 32
// bits: kKernelOffsets bounds both (docs/log/M56). Launchers that can meet
// larger tensors run them in pieces or refuse them (the CPU fallback, or an
// error), never letting an offset wrap.
constexpr int64_t kKernelOffsets = int64_t(1) << 31;

// Whether every element of `t` is within kKernelOffsets of its first
// (strides taken by magnitude), and it has fewer elements than that.
inline bool offsets_fit(const at::TensorBase& t) {
  if (t.numel() >= kKernelOffsets) return false;
  int64_t span = 0;
  for (int64_t d = 0; d < t.dim(); ++d) {
    if (t.size(d) > 1) span += (t.size(d) - 1) * std::abs(t.stride(d));
    if (span >= kKernelOffsets) return false;
  }
  return true;
}

// Workgroups of 256 threads for `threads` threads, at least 1 and at most
// kMaxGroups (kernels then loop over the rest).
inline uint32_t groups_for(int64_t threads) {
  return static_cast<uint32_t>(std::clamp<int64_t>((threads + 255) / 256, 1, kMaxGroups));
}

// `groups` workgroups (at most kMaxGroups^2) as a grid's two dimensions
// {x, y}: kernels that take them take workgroup gid.y * 65535 + gid.x, and
// skip those past the last (docs/log/M52).
inline std::pair<uint32_t, uint32_t> folded_groups(int64_t groups) {
  TORCH_CHECK(groups <= kMaxGroups * kMaxGroups, "torch_vulkan: ", groups, " workgroups are more than one dispatch takes");
  return {static_cast<uint32_t>(std::min(groups, kMaxGroups)), static_cast<uint32_t>(ceil_div(groups, kMaxGroups))};
}

// Waits for queued GPU work; raises IndexError if an indexing kernel met an
// out-of-range index since the last check (backend.cpp).
void synchronize();

// GPU address of the 4-byte device error word that indexing kernels set on
// an out-of-range index (backend.cpp).
uint64_t device_error_address();

// The bytes of `value` converted to `dtype`, as kernel parameter slots
// (backend.cpp).
std::array<uint64_t, 2> fill_bits(const at::Scalar& value, at::ScalarType dtype);

// Optional device features (bits of vkt_capabilities).
enum Feature : uint32_t {
  kFeatureFloat64 = 1,
  kFeatureInt16 = 2,
  kFeatureFloat16 = 4,
  kFeatureInt8 = 8,
  kFeatureCoopMatF16 = 16,   // float16 cooperative matrices (shaders/gemmcm.slang)
  kFeatureCoopMatBf16 = 32,  // bfloat16 cooperative matrices (shaders/gemmcm.slang)
  kFeatureShared32K = 64,    // >= 32 KiB of shared memory per workgroup (shaders/fft_reg.slang)
  kFeatureIntegrated = 128,  // an integrated GPU (shares the CPU's memory)
  kFeatureInt64 = 256,       // shaderInt64 (64-bit address arithmetic, integer pointers: M56, M58)
  kFeatureShared38K = 2048,  // >= 38 KiB of shared memory (gemmcm.slang's large tile, convcm.slang: M207)
};

inline bool has_feature(Feature f) {
  static DeviceLocal<uint32_t> caps;  // (of the current device)
  return (caps.get([] { return vkt_capabilities(); }) & f) != 0;
}

// Per-allocation context stored in each DataPtr: data() is `host + offset`
// for views, so a tensor's GPU address is `address + (data - host)`.
struct AllocCtx {
  void* handle;
  uint8_t* host;
  uint64_t address;
  uint64_t size;
  bool mapped;
  int device;
};

// Whether the host maps the memory of vk tensor data pointer `data` (vk
// tensors past what the driver maps live in unmapped device memory, whose
// data pointers are keys, not addresses: docs/log/M55).
bool host_mapped(const void* data);

// Copies `n` bytes of the vk memory at data pointer `data` to `dst`, after
// the queued work; and the other way.
void read_device(const void* data, void* dst, size_t n);
void write_device(void* data, const void* src, size_t n);

// A CPU tensor with vk tensor `t`'s values, sizes and strides, after the
// queued work: a view of the mapping where the host maps it, else a copy
// of the memory its elements span. Read only.
at::Tensor host_readable(const at::Tensor& t);

// GPU address of the first element of `t` (0 for empty storage).
uint64_t gpu_address(const at::TensorBase& t);
uint64_t gpu_address(const at::TensorBase& t, const void* data);
// The same for a tensor a kernel writes: materializes copy-on-write storage
// first, so the write doesn't reach the tensors sharing it.
uint64_t gpu_address_out(const at::TensorBase& t);

c10::Allocator* allocator();

// Kernel name suffix for a dtype with compute kernels ("f32", "f64", "i32",
// "i64", "b8", "c64", "c128"), or nullptr.
const char* dtype_label(at::ScalarType t);

// Kernel name suffix for a dtype that cast kernels can read and write: the
// dtype_label types plus "u8", "i8", "i16", "f16", "bf16" where the device
// supports them; nullptr otherwise.
const char* storage_label(at::ScalarType t);

// Whether 16-bit kernels may take four contiguous values per access where
// their operands allow (TORCH_VK_VEC16; on by default on Intel, M243).
bool vector16_enabled();
// float32 likewise (TORCH_VK_VEC32; on by default on Intel, M264).
bool vector32_enabled();

// Whether float16 matrix products and convolutions may multiply and add in
// float16 (TORCH_VK_FP16_ARITHMETIC=1, torch_vulkan.set_fp16_arithmetic):
// off by default, results then matching the CPU's float32 sums rounded once.
bool fp16_arithmetic();

// The dtype element-wise kernels compute `t` in: 8- and 16-bit integers in
// int32, float16 and bfloat16 in float32 (then cast back, which wraps
// integers and rounds to nearest even, as on the CPU); others unchanged.
at::ScalarType widened(at::ScalarType t);

// The data-movement kernel (shaders/move.slang) for elements of `itemsize`
// bytes, or "" if the device cannot address elements of that size.
std::string move_kernel(int64_t itemsize);

// Whether the CPU fallback is on (off by default: TORCH_VK_CPU_FALLBACK,
// torch_vulkan.set_cpu_fallback; backend.cpp).
bool cpu_fallback_enabled();
void set_cpu_fallback(bool on);

// Records that `op` ran on the CPU instead of the GPU (warns once per op);
// with the fallback off raises NotImplementedError instead.
void record_fallback(const std::string& op);

// Counts `op` in fallback_counts(), warning once per op if `warn`.
void count_fallback(const std::string& op, bool warn);

// With the fallback off: runs `op` on CPU copies of the stack's vk tensors and
// rethrows its error, or raises NotImplementedError if it computes.
void strict_probe(const c10::OperatorHandle& op, const torch::jit::Stack& stack, const std::string& key);

// Before running an op on the CPU for "vk" tensors, the device checks of
// PyTorch's own kernels (the fallback would otherwise compute on the CPU
// and succeed): out= tensors must be on "vk" when an input is, and "vk" and
// CPU tensors do not mix (except 0-dim CPU tensors, i.e. scalars, and the
// indices of indexing ops).
void check_out_devices(const c10::FunctionSchema& schema, const torch::jit::Stack& stack);

// out (vk) = result computed on the CPU by `compute`, recorded as a fallback.
template <typename F>
void cpu_out(const char* op, const at::Tensor& out, F&& compute) {
  record_fallback(op);
  at::Tensor result = compute();
  out.copy_(result);
}

// Strided element-wise launch (shaders/_strided.slang): `out` plus up to two
// inputs (nullptr = absent) broadcast to out's shape. Dims that are
// contiguous in every operand are merged; dims beyond 4 are looped over on
// the host, one dispatch per outer index. `params` fill the kernel's alpha,
// beta, gamma slots, converted to its element type T (a's dtype, else
// out's): int64 for integer/bool kernels, double for float64/complex128,
// float otherwise. launch.cpp.
void launch_strided(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                    const at::Tensor* b, c10::ArrayRef<c10::Scalar> params = {});

// Four-operand variant (shaders/_strided4.slang): out, a, b, c (any may be
// nullptr except out), up to 3 merged dims per dispatch, parameters alpha
// and beta converted to out's dtype. launch.cpp.
void launch_strided4(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                     const at::Tensor* b, const at::Tensor* c, c10::ArrayRef<c10::Scalar> params = {});

// The device's default random generator and fresh generators (Philox;
// random.cpp).
const at::Generator& default_generator();
at::Generator new_generator();
// (seed, offset) for one call of a Philox kernel on the default generator,
// advancing its offset (random.cpp).
std::pair<uint64_t, uint64_t> next_rng_call();

// Stable sort of each row of `x` (contiguous [rows, n], any real dtype with
// a storage_label): the int32 indices [rows, n] that order each row
// ascending (descending: largest first), ties in original order. With
// `values`, also the sorted values there, where the sort has them anyway
// (int32, int64, float32 and float64 rows long enough for the radix sort);
// otherwise *values
// is left undefined. sorting.cpp.
at::Tensor sort_rows(const at::Tensor& x, bool descending, at::Tensor* values = nullptr);

// Rows of vals [n, W] summed into [groups, W] by group [n] (int64, each
// source row's group), `order` [n] the source rows sorted (stably) by
// group: one launch (shaders/segreduce.slang), each group's rows added in
// source order, as the CPU's loops. indexing.cpp.
at::Tensor sum_rows_by_sorted_group(const at::Tensor& vals, const at::Tensor& group, const at::Tensor& order,
                                    int64_t groups);

// For x3 [K, O, L] contiguous, float32, float64 or 16-bit (normgrad.cpp):
// each slice's (over K and L) mean and biased variance, two-pass; and
// x3 * a[o] + c[o] (x3's dtype). a, c, and the moments, are float32 for a
// 16-bit x3.
std::pair<at::Tensor, at::Tensor> slice_moments(const at::Tensor& x3);
at::Tensor slice_affine(const at::Tensor& x3, const at::Tensor& a, const at::Tensor& c);

// A parameter slot for a kernel whose element type T is `t`: an int64 for
// integer and bool kernels, double bits for float64/complex128, float bits
// (in the low word) otherwise, so that only float64 kernels need a double
// (GPUs without shaderFloat64 run the rest). launch.cpp.
uint64_t pack_param(const c10::Scalar& s, at::ScalarType t);

// Matrix-vector products with 16-byte loads (shaders/gemv4.slang), for up to
// 8 vectors at once: out[j][r] = alpha * sum_k W[r, k] x[j][k] (+ beta *
// cin[j][r]) for r < rows, j < x.size(0), W's rows contiguous along k.
// `weights` "" for W in x's dtype, "q8" for int8 W with scales[r], "q4" for
// _weight_int4pack_mm's 4-bit W (two per byte, even k in the high nibble)
// with scales [k / group][rows][2] (scale, zero). linalg.cpp.
struct Gemv4 {
  const char* weights = "";
  uint64_t w = 0;         // W's address
  int64_t w_row = 0;      // W's row stride in bytes
  int64_t rows = 0, k = 0;
  at::Tensor x;           // [ncol, k], any strides, x's dtype float32, float16 or bfloat16
  at::Tensor out;         // [ncol, rows] view (any strides), x's dtype
  const at::Tensor* cin = nullptr;  // [ncol, rows] view, read where beta != 0
  double alpha = 1, beta = 0;
  const at::Tensor* scales = nullptr;
  int64_t group = 0;
};
// Whether products with `ncol` (one to eight) vectors and W of dtype t use it
// (TORCH_VK_GEMV; by default on every GPU, except for one float32 vector on
// NVIDIA and AMD GPUs).
bool use_gemv4(at::ScalarType t, int64_t ncol = 1);
// Whether float16 (bfloat16) matrix products run in that dtype on the
// device's cooperative matrices (shaders/gemmcm.slang), accumulating in
// float32. linalg.cpp.
bool coop_matmul16(at::ScalarType t);
// Whether bmm with A broadcast over the batch (stride 0: a 1 x 1
// convolution's weight) and n columns runs as a batched product, reading B
// and writing the result in place, rather than as one product of the
// batches side by side, which transposes B and the result (M244).
// TORCH_VK_BCAST_BMM: 0 never, 1 always; by default on Intel's GPUs for
// n >= 256. linalg.cpp.
bool broadcast_bmm_in_place(int64_t n);
// Lanes of shaders/gemmsg.slang's float32 products, 0 where gemm() does not
// use it (subgroup_lanes). linalg.cpp.
uint32_t gemmsg_lanes();
// gemmcm.slang's tile (its axis TILE label: l, m or s; BM and BN) for an
// m x n product over k, as gemm() would choose it; where gemm() would split
// k, the small tile if its tiles fill the GPU, else null (for kernels with
// gemmcm's tiles and no split k, such as convcm.slang). linalg.cpp.
const char* coop_tile(int64_t m, int64_t n, int64_t k, int64_t& bm, int64_t& bn);
// The last step of a split-k product (shaders/splitk.slang): c[b] [m, n]
// (any strides) = alpha sum_s ws[b S + s] (+ beta cin[b]), ws [batch S, m, n]
// of partial sums (float32 for 16-bit c), added in the order s = 0, 1, ...
// and rounded once. linalg.cpp.
void split_k_finish(const at::Tensor& ws, int64_t splits, const at::Tensor& c, const at::Tensor* cin = nullptr,
                    double alpha = 1.0, double beta = 1.0);
// c [m, n] = sum_i a[i] @ b[i] for 16-bit a [B, m, k], b [B, k, n], summed in
// float32 and rounded once; false where it does not run. linalg.cpp.
bool coop_bmm_sum(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c);
// The same on gemmsg.slang's 16-bit instances, with the bits of the float32
// route at::bmm(a, b).sum(0) on widened copies (linalg.cpp, M192).
bool gemmsg_bmm_sum(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c);
// y [N, m, L] = a [1, m, k] @ b [1, k, N L] (+ beta cin broadcast along
// the columns), the product's column n L + l stored at y[n, :, l]: at::bmm's
// launch and bits on gemmsg with the stores moved; false where that product
// would not be one float32 gemmsg launch (linalg.cpp, M273).
bool gemmsg_segmented(const at::Tensor& a, const at::Tensor& b, const at::Tensor& y, const at::Tensor* cin,
                      double beta);
// Runs it; false if it cannot (the caller then takes another path).
bool gemv4(const Gemv4& g);

// dst = src (same element size, src broadcast to dst's shape) in one
// dispatch of shaders/copy8.slang when the copy needs 5 to 8 dims after
// merging (the strided kernels take 4 and loop over the rest, one dispatch
// each); false otherwise. size_label: b1, b2, b4, b8 or b16. launch.cpp.
bool copy_many_dims(const at::Tensor& dst, const at::Tensor& src, const char* size_label);

// dst = src reversed along `dims` (same shape and element size; dims
// wrapped, each once): one strided copy that reads src from its last element
// along those dims with their strides negated, as a view with negative
// strides would. launch.cpp.
void copy_reversed(const at::Tensor& dst, const at::Tensor& src, const std::vector<int64_t>& dims);

// launch_strided with the parameter slots given as raw bits (e.g. a fill
// value's bytes).
void launch_strided_bits(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                         const at::Tensor* b, c10::ArrayRef<uint64_t> bits);
// The same for launch_strided4.
void launch_strided4_bits(const char* kernel, std::vector<uint32_t> spec, const at::Tensor& out, const at::Tensor* a,
                          const at::Tensor* b, const at::Tensor* c, c10::ArrayRef<uint64_t> bits);

// Runs binary op `code` (shaders/binary.slang) with PyTorch's type promotion;
// false if it cannot run on the GPU. ops.cpp.
bool binary_op_gpu(int64_t code, const at::Tensor& self, const at::Tensor* other, const at::Scalar* other_scalar,
                   const at::Tensor& out);

inline at::Tensor to_dtype(const at::Tensor& t, at::ScalarType dtype) {
  return t.scalar_type() == dtype ? t : t.to(dtype);
}

// Output layouts as PyTorch's own kernels give them: functional kernels here
// ask the op's meta kernel (shapes and strides only, no data) and lay their
// results out the same way, so strides agree with the CPU and with
// FakeTensor (e.g. column-major linalg outputs, FFT outputs that keep the
// input's dim order).

// A meta tensor with t's sizes, strides and dtype.
inline at::Tensor meta_of(const at::Tensor& t) {
  return at::empty_strided(t.sizes(), t.strides(), t.options().device(at::kMeta));
}

inline std::optional<at::Tensor> meta_of(const std::optional<at::Tensor>& t) {
  return t.has_value() && t->defined() ? std::optional<at::Tensor>(meta_of(*t)) : std::nullopt;
}

// An empty vk tensor shaped and strided like the meta tensor `layout`.
inline at::Tensor empty_like_meta(const at::Tensor& layout, const at::TensorOptions& vk_options) {
  return at::empty_strided(layout.sizes(), layout.strides(), vk_options.dtype(layout.scalar_type()));
}

// `result` laid out like the meta tensor `layout` (result itself if it already is).
inline at::Tensor laid_out_like(const at::Tensor& result, const at::Tensor& layout) {
  if (result.sizes() != layout.sizes() || result.strides() == layout.strides()) {
    return result;
  }
  at::Tensor out = empty_like_meta(layout, result.options());
  out.copy_(result);
  return out;
}

// Resizes an element-wise op's output as PyTorch's TensorIterator does: an
// output that must be resized (e.g. a fresh empty one) takes the dim order
// of `like` (an input of the output's shape, if any), contiguous in that
// order, so ops on transposed or channels-last inputs keep their layout.
// The CPU's (TensorIterator's) aliasing checks for an op writing out from
// inputs: no element of out written twice, no input partly overlapping it
// (an input identical to out is fine).
inline void check_overlap(const at::Tensor& out, std::initializer_list<const at::Tensor*> inputs = {}) {
  at::assert_no_internal_overlap(out);
  for (const at::Tensor* input : inputs) {
    if (input != nullptr && input->defined()) {
      at::assert_no_partial_overlap(out, *input);
    }
  }
}

// An output that is also an input (in place) cannot grow to the broadcast
// shape, as in PyTorch's TensorIterator.
inline void check_inplace_shape(const at::Tensor& out, at::IntArrayRef shape,
                                std::initializer_list<const at::Tensor*> inputs) {
  if (out.sizes() == shape) return;
  for (const at::Tensor* input : inputs) {
    TORCH_CHECK(input == nullptr || !input->defined() || !out.is_same(*input), "output with shape ", out.sizes(),
                " doesn't match the broadcast shape ", shape);
  }
}

inline void resize_elementwise_output(const at::Tensor& out, at::IntArrayRef shape, const at::Tensor* like,
                                      bool check_aliasing = true) {
  if (check_aliasing) {
    check_overlap(out, {like});
  }
  if (out.sizes() == shape) {
    return;
  }
  at::native::resize_output(out, shape);
  if (like == nullptr || like->sizes() != shape || like->is_contiguous() || shape.size() < 2) {
    return;
  }
  int64_t n = static_cast<int64_t>(shape.size());
  std::vector<int64_t> order(n);  // dims from outermost (largest stride) to innermost
  for (int64_t d = 0; d < n; ++d) order[d] = d;
  std::stable_sort(order.begin(), order.end(),
                   [&](int64_t a, int64_t b) { return like->stride(a) > like->stride(b); });
  std::vector<int64_t> strides(n);
  int64_t step = 1;
  for (int64_t i = n - 1; i >= 0; --i) {
    strides[order[i]] = step;
    step *= std::max<int64_t>(shape[order[i]], 1);
  }
  out.as_strided_(shape, strides);
}

// "vk" rejects the dtypes PyTorch's CPU kernel of an op rejects (with the
// CPU's kind of message), so code behaves the same on both devices.
inline void reject_dtype(const char* op, at::ScalarType t, bool rejected) {
  TORCH_CHECK(!rejected, "\"", op, "\" not implemented for '", c10::toString(t), "'");
}

inline bool is_half(at::ScalarType t) {
  return t == at::kHalf || t == at::kBFloat16;
}

inline bool is_integral_or_bool(at::ScalarType t) {
  return at::isIntegralType(t, /*includeBool=*/true);
}

// uint16, uint32 and uint64: no arithmetic kernels of their own (they are
// computed as a wider or reordered signed type and converted back).
inline bool wide_unsigned(at::ScalarType t) {
  return t == at::kUInt16 || t == at::kUInt32 || t == at::kUInt64;
}

// The dtype of a functional result: floats keep theirs, integers and bools
// become the default float dtype.
inline at::ScalarType float_result(at::ScalarType t) {
  return at::isFloatingType(t) ? t : c10::typeMetaToScalarType(c10::get_default_dtype());
}

// The dtype float kernels compute `t` in: float32 for float32, float16 and
// bfloat16, float64 for float64 where the device has it; nullopt otherwise.
inline std::optional<at::ScalarType> float_compute_type(at::ScalarType t) {
  if (t == at::kFloat || t == at::kHalf || t == at::kBFloat16) return at::kFloat;
  if (t == at::kDouble && vkt_has_float64()) return at::kDouble;
  return std::nullopt;
}

// PyTorch's rule for out= arguments: the result dtype must cast safely to
// out's (no float -> integer, complex -> real, ...).
inline void check_out_cast(at::ScalarType result, const at::Tensor& out) {
  TORCH_CHECK(at::canCast(result, out.scalar_type()), "result type ", result,
              " can't be cast to the desired output type ", out.scalar_type());
}

// An out= tensor must be on "vk" when the result is (copy_ would quietly
// write it anywhere): PyTorch's own kernels check the device.
inline void check_out_device(const at::Tensor& result, const at::Tensor& out) {
  TORCH_CHECK(result.device().type() != kDevice || out.device().type() == kDevice,
              "Expected all tensors to be on the same device, but found at least two devices, ", result.device(),
              " and ", out.device(), "!");
}

// Runs `body(target)` writing into `out` directly when its dtype is `dtype`,
// otherwise into a temporary that is then cast into `out`.
template <typename F>
void with_output(const at::Tensor& out, at::ScalarType dtype, F&& body) {
  if (out.scalar_type() == dtype) {
    body(out);
  } else {
    at::Tensor tmp = at::empty(out.sizes(), out.options().dtype(dtype));
    body(tmp);
    out.copy_(tmp);
  }
}

inline bool is_vk(const at::Tensor& t) {
  return t.device().type() == kDevice;
}

// Runs `op` on `stack` where "vk" has no kernel for it: float16/bfloat16 vk
// tensors in float32 on the GPU when that applies (half_via_float in
// backend.cpp), otherwise on the CPU (vk tensors copied over, mutated/out
// arguments copied back), recorded as a fallback.
void run_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack, bool error_on_views);

// Runs aten op `name.overload` without a Vulkan kernel (see run_fallback) with
// these arguments. Returns the stack.
template <typename... Args>
torch::jit::Stack on_cpu(const char* name, const char* overload, const Args&... args) {
  auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
  torch::jit::Stack stack;
  (stack.emplace_back(args), ...);
  run_fallback(op, &stack, /*error_on_views=*/false);
  return stack;
}

// Queues `kernel` with a push-constant struct (at most 128 bytes) over a
// gx x gy x gz grid of workgroups.
//
// The stream orders a dispatch only after the earlier commands that touched
// memory it touches (docs/log/M37). It finds that memory itself: every
// 8-byte word of `params` that is an address inside a live allocation counts
// as reading and writing all of that allocation. So kernels must get every
// address they use from their push constants, as uint64 fields (8-byte
// aligned), never from memory or from another allocation's address.
// While one lives (on its thread), matrix products take no route that a
// single matrix takes and a batch does not (gemm's gemv4, for products of at
// most 8 rows or columns), so that the linear algebra that sets one (eigh,
// svd, lstsq) gives a matrix the same result alone as in any batch (M203).
class BatchInvariantProducts {
 public:
  BatchInvariantProducts();
  ~BatchInvariantProducts();
  BatchInvariantProducts(const BatchInvariantProducts&) = delete;
  BatchInvariantProducts& operator=(const BatchInvariantProducts&) = delete;

 private:
  bool prev_;
};
bool batch_invariant_products();

template <typename P>
void dispatch(const std::string& kernel, const std::vector<uint32_t>& spec, const P& params, uint32_t gx,
              uint32_t gy = 1, uint32_t gz = 1) {
  static_assert(sizeof(P) <= 128, "push constants are limited to 128 bytes");
  check(vkt_dispatch(kernel.c_str(), spec.data(), spec.size(), reinterpret_cast<const uint8_t*>(&params), sizeof(P), gx,
                     gy, gz));
}

// dispatch with narrower declarations for some of the addresses in `params`:
// for each, the bytes the kernel reads, or reads and writes, through it
// (ranges that do not hold their address are ignored). A kernel that touches
// memory beyond its declarations races with the commands around it:
// TORCH_VK_BARRIERS=check verifies the writes.
template <typename P>
void dispatch_declared(const std::string& kernel, const std::vector<uint32_t>& spec, const P& params,
                       const std::vector<VktRange>& ranges, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
  static_assert(sizeof(P) <= 128, "push constants are limited to 128 bytes");
  check(vkt_dispatch_declared(kernel.c_str(), spec.data(), spec.size(), reinterpret_cast<const uint8_t*>(&params),
                              sizeof(P), gx, gy, gz, ranges.data(), ranges.size()));
}

}  // namespace vk
