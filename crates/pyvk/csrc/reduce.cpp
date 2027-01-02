// Reductions and scans for device "vk": sum, mean, prod, amax/amin, max/min
// (full and along a dim, with indices), argmax/argmin, var/std, vector
// norms (ord 1, 2, +-inf), any/all, cumsum/cumprod.
//
// Kernels: shaders/reduce.slang (tree reduction in chunks, partials reduced
// again by further passes), argreduce.slang ((value, index) pairs) and
// scan.slang (chunked scan + recursive scan of chunk totals). Integer and
// bool inputs accumulate in int64, as PyTorch's sums do.

#include "vk.h"
#include <algorithm>

#include "opcodes.h"
#include "strided.h"

#include <ATen/WrapDimUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/native/Resize.h>
#include <torch/library.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace vk {
namespace {

// Op codes; must match shaders/reduce.slang.
// Shorthands for the generated codes (shaders/opcodes.txt).
enum ROp : uint32_t {
  kSum = op::REDUCE_SUM, kProd = op::REDUCE_PROD, kMax = op::REDUCE_MAX, kMin = op::REDUCE_MIN,
  kSumAbs = op::REDUCE_SUMABS, kSumSq = op::REDUCE_SUMSQ, kMaxAbs = op::REDUCE_MAXABS, kMinAbs = op::REDUCE_MINABS,
  kSqDev = op::REDUCE_SQDEV, kAny = op::REDUCE_ANY, kAll = op::REDUCE_ALL,
};
enum Final : uint32_t { kNone = op::FINAL_NONE, kScale = op::FINAL_SCALE, kSqrtScale = op::FINAL_SQRT_SCALE };

struct ReduceParams {
  uint64_t in, out, mean;
  uint32_t ond, rnd;
  uint64_t alpha;  // a pack_param slot
  uint32_t n_out, n_red, chunk, nchunks, ngroups, pad;
  uint32_t osz[4];
  int32_t ost[4];
  uint32_t rsz[4];
  int32_t rst[4];
};
static_assert(sizeof(ReduceParams) == 128 && offsetof(ReduceParams, alpha) == 32 && offsetof(ReduceParams, osz) == 64);

struct ArgParams {
  uint64_t in, out, out_idx, in_idx;
  uint32_t ond, rnd, n_out, n_red, chunk, nchunks, ngroups, pad;
  uint32_t osz[4];
  int32_t ost[4];
  uint32_t rsz[4];
  int32_t rst[4];
};
static_assert(sizeof(ArgParams) == 128 && offsetof(ArgParams, osz) == 64);

struct ScanParams {
  uint64_t in, out, totals;
  uint32_t ond;
  int32_t dstride;
  uint32_t rows, n, nchunks, ngroups;
  uint64_t fin;
  uint32_t pad[2];
  uint32_t osz[4];
  int32_t ost[4];
  uint32_t pad2[8];
};
static_assert(sizeof(ScanParams) == 128 && offsetof(ScanParams, rows) == 32 && offsetof(ScanParams, fin) == 48 &&
              offsetof(ScanParams, osz) == 64);

struct ColScanParams {
  uint64_t in, out, totals, fin;
  uint32_t outer, n, inner, nchunks, tiles, ngroups, total, pad;
};
static_assert(sizeof(ColScanParams) == 64, "must match shaders/colscan.slang");

// Up to 4 dims, innermost first.
struct Dims {
  uint32_t n = 0;
  std::array<uint32_t, 4> size = {1, 1, 1, 1};
  std::array<int32_t, 4> stride = {0, 0, 0, 0};
};

// Merges dims given outermost-first into innermost-first Dims (strided.h);
// false if more than 4 remain.
bool coalesce_dims(const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides, Dims& out) {
  StridedDims<1> d = merge_dims<1>(sizes, {strides});
  if (d.ndim() > 4) {
    return false;
  }
  out = Dims{};
  out.n = static_cast<uint32_t>(d.ndim());
  for (size_t i = 0; i < d.ndim(); ++i) {
    out.size[i] = static_cast<uint32_t>(d.size[i]);
    out.stride[i] = static_cast<int32_t>(d.stride[i][0]);
  }
  return true;
}

Dims single_dim(int64_t size, int64_t stride) {
  Dims d;
  d.n = 1;
  d.size[0] = static_cast<uint32_t>(size);
  d.stride[0] = static_cast<int32_t>(stride);
  return d;
}

at::ScalarType accumulator(at::ScalarType t) {
  if (t == at::kHalf || t == at::kBFloat16) return at::kFloat;  // (16-bit inputs: reduce.slang's f16/bf16)
  return at::isFloatingType(t) ? t : at::kLong;
}

// reduce.slang's variant for input dtype t: its dtype_label, or for float16
// and bfloat16 the 16-bit variant (read as float32, #134) where the device
// has the storage; nullptr if none.
const char* reduce_label(at::ScalarType t) {
  if (t == at::kHalf || t == at::kBFloat16) return storage_label(t);
  return dtype_label(t);
}

// Which input elements reduce into which output elements.
struct Plan {
  Dims outer, red;
  int64_t n_out = 1, n_red = 1;
  std::vector<int64_t> out_shape;
};

// Plans reducing `self` over `dims` (none/empty = all dims). False if the
// kernels cannot address it (more than 4 non-mergeable kept or reduced dims,
// or offsets beyond 32 bits).
// self in the reduction's dtype= (by _to_copy, not to: PyTorch's own kernels
// convert as they reduce, and its tests check that no aten::to runs).
at::Tensor as_dtype(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (!dtype.has_value() || !is_vk(self) || *dtype == self.scalar_type()) {
    return self;
  }
  return at::_to_copy(self, self.options().dtype(*dtype));
}

// self in dtype for reduce.slang, but a 16-bit self as it is for float32:
// the kernel reads it as float32 (the same values, without a float32 copy;
// autocast asks for float32 norms of 16-bit tensors).
at::Tensor as_reduce_dtype(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  if (dtype == at::kFloat && at::isReducedFloatingType(self.scalar_type()) && is_vk(self) &&
      reduce_label(self.scalar_type()) != nullptr) {
    return self;
  }
  return as_dtype(self, dtype);
}

bool plan_reduce(const at::Tensor& self, at::OptionalIntArrayRef dims, bool keepdim, Plan& plan,
                 bool memory_order = true) {
  int64_t ndim = self.dim();
  std::vector<bool> reduced(ndim, !dims.has_value() || dims->empty());
  if (dims.has_value()) {
    // Validates (as the CPU: repeated dims and more than 64 dims are errors);
    // a 0-dim tensor accepts dim 0 / -1.
    auto bits = at::dim_list_to_bitset(*dims, ndim);
    for (int64_t d = 0; d < ndim; ++d) {
      if (bits[d]) {
        reduced[d] = true;
      }
    }
  }
  std::vector<int64_t> kept_size, kept_stride, red_size, red_stride;
  plan = Plan{};
  int64_t span = 0;
  for (int64_t d = 0; d < ndim; ++d) {
    int64_t size = self.size(d), stride = self.stride(d);
    span += (size - 1) * stride;
    if (reduced[d]) {
      red_size.push_back(size);
      red_stride.push_back(stride);
      plan.n_red *= size;
      if (keepdim) {
        plan.out_shape.push_back(1);
      }
    } else {
      kept_size.push_back(size);
      kept_stride.push_back(stride);
      plan.n_out *= size;
      plan.out_shape.push_back(size);
    }
  }
  // (reduce.slang and argreduce.slang count and offset elements in 32 bits: docs/log/M56)
  if (span >= kKernelOffsets || plan.n_out * std::max<int64_t>(plan.n_red, 1) >= kKernelOffsets) {
    return false;
  }
  // The reduced dims in memory order (outermost first), as TensorIterator
  // orders them: a permuted tensor's (movedim, .mT) then coalesce as a
  // contiguous one's.
  std::vector<size_t> order(red_size.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  if (memory_order) {  // (not for argmax and friends: their index counts in the tensor's order)
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t x, size_t y) { return std::abs(red_stride[x]) > std::abs(red_stride[y]); });
  }
  std::vector<int64_t> rs, rt;
  for (size_t i : order) {
    rs.push_back(red_size[i]);
    rt.push_back(red_stride[i]);
  }
  return coalesce_dims(kept_size, kept_stride, plan.outer) && coalesce_dims(rs, rt, plan.red);
}

// The fewest adjacent outputs for which a strided reduction takes a thread
// per (output, chunk) rather than a workgroup per (output, chunk) (#293,
// M232): a workgroup per output reads a column of a channels-last tensor
// at a stride, 2-20x below bandwidth with 8 to 144 columns. Measured: 2 on
// Intel, 6 on AMD (with 2 to 4 columns a workgroup per output was a little
// faster there); elsewhere 256 as before, until measured.
// TORCH_VK_REDUCE_COLS overrides it.
int64_t min_columns() {
  static const int64_t forced = [] {
    const char* e = std::getenv("TORCH_VK_REDUCE_COLS");
    return e != nullptr ? std::max<int64_t>(1, std::atoll(e)) : int64_t(0);
  }();
  VK_PER_DEVICE(int64_t, measured, vkt_vendor_id() == 0x8086 ? 2 : vkt_vendor_id() == 0x1002 ? 6 : 256);
  return forced != 0 ? forced : measured;
}

// Workgroup chunks per output: enough work items to fill the GPU, each
// chunk at least ~2048 elements.
int64_t choose_chunks(int64_t n_out, int64_t n_red) {
  constexpr int64_t kTargetGroups = 1024;
  if (n_out >= kTargetGroups || n_red <= 4096) {
    return 1;
  }
  return std::max<int64_t>(1, std::min((kTargetGroups + n_out - 1) / n_out, (n_red + 2047) / 2048));
}

template <typename P>
void set_dims(P& p, const Dims& outer, const Dims& red) {
  p.ond = outer.n;
  p.rnd = red.n;
  for (int i = 0; i < 4; ++i) {
    p.osz[i] = outer.size[i];
    p.ost[i] = outer.stride[i];
    p.rsz[i] = red.size[i];
    p.rst[i] = red.stride[i];
  }
}

// Reduces `self` per `plan`; returns a contiguous [n_out] tensor of the
// accumulator dtype: `into` where it is given (direct_out), else a new one.
// `mean` (OP kSqDev) holds one mean per output.
// With out16, `into` has self's 16-bit dtype: the last pass writes it as
// such (reduce.slang's OUT16), a multi-pass reduction's on self's 16-bit
// kernel reading the float32 partials (M172).
at::Tensor run_reduce(const at::Tensor& self, const Plan& plan, ROp op, Final final, double alpha,
                      const at::Tensor* mean = nullptr, const at::Tensor& into = at::Tensor(), bool out16 = false) {
  at::ScalarType acc = accumulator(self.scalar_type());
  at::Tensor in = self;
  Dims outer = plan.outer, red = plan.red;
  int64_t n_red = plan.n_red;
  bool level0 = true;
  while (true) {
    // One thread per (output, chunk) for strided reduced dims with adjacent
    // outputs, at least min_columns() of them (e.g. column sums, or a
    // channels-last tensor's per-channel sums: neighbouring threads read
    // neighbouring addresses), and for many outputs of a few elements each
    // (e.g. a sum over a last dim of 3, where a workgroup per output would
    // leave all but 3 of its 256 lanes idle: 0.45 s for 1M outputs on
    // lavapipe). Otherwise one workgroup per (output, chunk).
    bool columns = red.n > 0 && red.stride[0] != 1 && outer.n > 0 && outer.stride[0] == 1;
    // (Fewer than 256 columns of at most 4096 elements stay a workgroup per
    // column: one launch, where a thread per chunk would take two.)
    bool per_thread = level0 && red.n > 0 &&
                      ((columns && plan.n_out >= min_columns() && (plan.n_out >= 256 || n_red > 4096)) ||
                       (plan.n_out >= 256 && n_red <= 32));
    // (chunks of at least 64 elements, or 16 for fewer than 32 columns,
    // which would otherwise leave AMD GPUs with too few threads: per-channel
    // sums of 8 to 16 channels, up to 1.4x faster there, as fast on Intel)
    int64_t least = plan.n_out >= 32 ? 64 : 16;
    int64_t nchunks = per_thread ? std::max<int64_t>(1, std::min((int64_t(1) << 16) / plan.n_out, n_red / least))
                                 : choose_chunks(plan.n_out, n_red);
    int64_t chunk = (n_red + nchunks - 1) / nchunks;
    // A few threads per output for many outputs of up to ~1000 elements
    // (reduce.slang's ROW_LANES, M117): about 4 elements a thread, rounded
    // up to a power of 2 lanes; 256 or more keeps a workgroup per output.
    uint32_t lanes = 0;
    if (!per_thread && nchunks == 1 && red.n > 0 && plan.n_out >= 2) {
      int64_t want = (n_red + 3) / 4;
      lanes = 1;
      while (lanes < want) lanes <<= 1;
      if (lanes >= 256) lanes = 0;
    }
    bool write16 = out16 && nchunks == 1 && into.defined();
    at::Tensor dst = nchunks == 1 && into.defined() && (!out16 || write16)
                         ? into.view({plan.n_out})
                         : at::empty({plan.n_out * nchunks}, self.options().dtype(acc));
    ReduceParams p{};
    p.in = gpu_address(in);
    p.out = gpu_address_out(dst);
    p.mean = (mean != nullptr && level0) ? gpu_address(*mean) : 0;
    p.alpha = pack_param(alpha, in.scalar_type());
    p.n_out = static_cast<uint32_t>(plan.n_out);
    p.n_red = static_cast<uint32_t>(n_red);
    p.chunk = static_cast<uint32_t>(chunk);
    p.nchunks = static_cast<uint32_t>(nchunks);
    int64_t work = plan.n_out * nchunks;
    int64_t per_group = per_thread ? 256 : lanes ? 256 / lanes : 1;
    uint32_t groups = static_cast<uint32_t>(std::min<int64_t>((work + per_group - 1) / per_group, kMaxGroups));
    p.ngroups = groups;
    set_dims(p, outer, red);
    // (a later pass that writes 16-bit: self's 16-bit kernel, LEVEL0 = 0)
    std::string kernel = std::string("reduce_") + reduce_label(write16 ? self.scalar_type() : in.scalar_type());
    dispatch(kernel,
             {op, level0 ? 1u : 0u, nchunks == 1 ? static_cast<uint32_t>(final) : 0u, per_thread ? 1u : 0u, lanes,
              write16 ? 1u : 0u},
             p, groups);
    if (nchunks == 1) {
      if (out16 && into.defined() && !write16) {
        into.view({plan.n_out}).copy_(dst);
      }
      return dst;
    }
    // Reduce the partials [n_out, nchunks] in another pass.
    in = dst;
    outer = single_dim(plan.n_out, nchunks);
    red = single_dim(nchunks, 1);
    n_red = nchunks;
    level0 = false;
  }
}

// (values in self's dtype, int64 indices), each contiguous [n_out]: the
// last pass's in values_into and indices_into where those are given
// (direct_out); OP 0 max, 1 min.
std::pair<at::Tensor, at::Tensor> run_argreduce(const at::Tensor& self, const Plan& plan, uint32_t op,
                                                const at::Tensor& values_into = at::Tensor(),
                                                const at::Tensor& indices_into = at::Tensor()) {
  at::Tensor in = self, in_idx;
  Dims outer = plan.outer, red = plan.red;
  int64_t n_red = plan.n_red;
  bool level0 = true;
  // (16-bit floats: argreduce.slang's f16 and bf16, which read them as they are)
  std::string kernel = std::string("argreduce_") + (at::isReducedFloatingType(self.scalar_type())
                                                          ? storage_label(self.scalar_type())
                                                          : dtype_label(self.scalar_type()));
  while (true) {
    // (one thread per (output, chunk) for strided reduced dims with many
    // adjacent outputs, and for many outputs of a few elements: see run_reduce)
    bool per_thread = level0 && red.n > 0 && plan.n_out >= 256 &&
                      ((red.stride[0] != 1 && outer.n > 0 && outer.stride[0] == 1) || n_red <= 32);
    int64_t nchunks = per_thread ? std::max<int64_t>(1, std::min((int64_t(1) << 16) / plan.n_out, n_red / 64))
                                 : choose_chunks(plan.n_out, n_red);
    int64_t chunk = (n_red + nchunks - 1) / nchunks;
    bool last = nchunks == 1;
    at::Tensor values = last && values_into.defined() ? values_into.view({plan.n_out})
                                                      : at::empty({plan.n_out * nchunks}, self.options());
    at::Tensor indices = last && indices_into.defined()
                             ? indices_into.view({plan.n_out})
                             : at::empty({plan.n_out * nchunks}, self.options().dtype(at::kLong));
    ArgParams p{};
    p.in = gpu_address(in);
    p.out = gpu_address_out(values);
    p.out_idx = gpu_address_out(indices);
    p.in_idx = level0 ? 0 : gpu_address(in_idx);
    p.n_out = static_cast<uint32_t>(plan.n_out);
    p.n_red = static_cast<uint32_t>(n_red);
    p.chunk = static_cast<uint32_t>(chunk);
    p.nchunks = static_cast<uint32_t>(nchunks);
    int64_t work = plan.n_out * nchunks;
    uint32_t groups = static_cast<uint32_t>(std::min<int64_t>(per_thread ? (work + 255) / 256 : work, kMaxGroups));
    p.ngroups = groups;
    set_dims(p, outer, red);
    dispatch(kernel, {op, level0 ? 1u : 0u, per_thread ? 1u : 0u}, p, groups);
    if (nchunks == 1) {
      return {values, indices};
    }
    in = values;
    in_idx = indices;
    outer = single_dim(plan.n_out, nchunks);
    red = single_dim(nchunks, 1);
    n_red = nchunks;
    level0 = false;
  }
}

// float16 / bfloat16 inputs widened to float32 on the GPU, for vector norms
// of orders other than 1, 2 and +-inf, which compute |x|^p element-wise.
// reduce.slang, argreduce.slang and scan.slang read 16-bit inputs as they
// are (reduce_label), accumulating in float32 as the CPU does.
at::Tensor widen_half(const at::Tensor& t) {
  at::ScalarType st = t.scalar_type();
  if (!is_vk(t) || (st != at::kHalf && st != at::kBFloat16) || storage_label(st) == nullptr) {
    return t;
  }
  return at::_to_copy(t, t.options().dtype(at::kFloat));
}

bool reducible(const at::Tensor& self, bool allow_bool = true) {
  const char* label = reduce_label(self.scalar_type());
  return is_vk(self) && label != nullptr && !at::isComplexType(self.scalar_type()) &&
         (allow_bool || self.scalar_type() != at::kBool);
}

// (TensorIterator ops skip the common-device check; their out check says this)
void check_iterator_out_device(const at::Tensor& self, const at::Tensor& out) {
  TORCH_CHECK(out.device() == self.device(), "Expected out tensor to have device ", self.device(), ", but got ",
              out.device(), " instead");
}

void store(const at::Tensor& out, const at::Tensor& flat, const std::vector<int64_t>& shape) {
  check_iterator_out_device(flat, out);
  if (out.scalar_type() != at::kBool) {  // logical results (any, all, ...) accumulate in other dtypes
    check_out_cast(flat.scalar_type(), out);
  }
  at::native::resize_output(out, shape);
  out.copy_(flat.view(shape));
}

// `out`, resized to `shape`, where a reduction can write its contiguous
// result of dtype t there itself (out on vk, of dtype t, dense in its
// shape's order, not overlapping self); else undefined, and the caller
// stores a copy. Saves the copy's launch, for small reductions about half of
// the op's time.
at::Tensor direct_out(const at::Tensor& out, const at::Tensor& self, at::ScalarType t,
                      const std::vector<int64_t>& shape) {
  if (!is_vk(out) || out.scalar_type() != t) {
    return at::Tensor();
  }
  check_iterator_out_device(self, out);
  at::native::resize_output(out, shape);
  if (!out.is_contiguous() || at::get_overlap_status(out, self) != at::MemOverlapStatus::No) {
    return at::Tensor();
  }
  return out;
}

// store(out, run_reduce(...), plan.out_shape), the reduction written into
// out where it can be (direct_out).
void reduce_into(const at::Tensor& out, const at::Tensor& input, const Plan& plan, ROp op, Final final, double alpha,
                 const at::Tensor* mean = nullptr) {
  at::ScalarType st = input.scalar_type();
  at::Tensor into = direct_out(out, input, accumulator(st), plan.out_shape);
  bool out16 = false;
  if (!into.defined() && (st == at::kHalf || st == at::kBFloat16) && storage_label(st) != nullptr) {
    // (a 16-bit result of a 16-bit input: written as 16-bit by the reduction itself, M117)
    into = direct_out(out, input, st, plan.out_shape);
    out16 = into.defined();
  }
  at::Tensor r = run_reduce(input, plan, op, final, alpha, mean, into, out16);
  if (!into.defined()) {
    store(out, r, plan.out_shape);
  }
}

// ---------------------------------------------------------------- complex inputs

// Complex reductions from real ones: sum and mean act on the real view (parts
// as a last dim); products are log-depth trees of complex multiplications.

bool complex_vk(const at::Tensor& t) {
  return is_vk(t) && at::isComplexType(t.scalar_type()) && dtype_label(t.scalar_type()) != nullptr;
}

std::vector<int64_t> reduce_dims_of(const at::Tensor& self, at::OptionalIntArrayRef dim) {
  std::vector<int64_t> dims;
  if (!dim.has_value() || dim->empty()) {
    for (int64_t d = 0; d < self.dim(); ++d) dims.push_back(d);
  } else {
    for (int64_t d : *dim) dims.push_back(at::maybe_wrap_dim(d, std::max<int64_t>(self.dim(), 1)));
  }
  return dims;
}

// sum or mean of complex `self` over dims, through its real view.
at::Tensor complex_sum(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim, bool mean) {
  at::Tensor real = at::view_as_real(self.resolve_conj());
  std::vector<int64_t> dims = self.dim() == 0 ? std::vector<int64_t>{} : reduce_dims_of(self, dim);
  at::Tensor r = dims.empty() ? real.clone() : real.sum(dims, keepdim);
  if (mean && !dims.empty()) {
    // As the CPU: the sum times 1/n as a complex product, (re + i im)(1/n + 0i),
    // so an infinite part makes the other part NaN (inf 0).
    int64_t n = 1;
    for (int64_t d : dims) n *= self.size(d);
    double s = 1.0 / static_cast<double>(n);
    at::Tensor re = r.select(-1, 0), im = r.select(-1, 1);
    r = at::stack({re * s - im * 0, re * 0 + im * s}, -1);
  }
  return at::view_as_complex(r.contiguous());
}

// Product along the last dim of x [..., n] by pairwise multiplication.
at::Tensor complex_prod_last(at::Tensor x) {
  if (x.size(-1) == 0) {
    return at::ones(x.sizes().slice(0, x.dim() - 1), x.options());
  }
  while (x.size(-1) > 1) {
    int64_t n = x.size(-1);
    if (n % 2 == 1) {
      std::vector<int64_t> shape = x.sizes().vec();
      shape.back() = 1;
      x = at::cat({x, at::ones(shape, x.options())}, -1);
      n += 1;
    }
    x = at::mul(x.slice(-1, 0, n, 2), x.slice(-1, 1, n, 2));
  }
  return x.squeeze(-1);
}

// Inclusive scan with complex multiplication along the last dim (Hillis-Steele).
at::Tensor complex_cumprod_last(at::Tensor x) {
  int64_t n = x.size(-1);
  for (int64_t offset = 1; offset < n; offset *= 2) {
    at::Tensor next = x.clone();
    next.narrow(-1, offset, n - offset).copy_(at::mul(x.narrow(-1, offset, n - offset), x.narrow(-1, 0, n - offset)));
    x = next;
  }
  return x;
}

// ---------------------------------------------------------------- sum / mean / prod / any / all

at::Tensor& sum_out(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                    std::optional<at::ScalarType> dtype, at::Tensor& out) {
  check_iterator_out_device(self, out);
  at::Tensor input = as_reduce_dtype(self, dtype);  // (16-bit: read as float32 by reduce.slang)
  if (complex_vk(input) && is_vk(out)) {
    at::Tensor r = complex_sum(input, dim, keepdim, false);
    store(out, r, r.sizes().vec());
    return out;
  }
  Plan plan;
  if (!reducible(input) || !is_vk(out) || !plan_reduce(input, dim, keepdim, plan)) {
    on_cpu("aten::sum", "IntList_out", self, dim, keepdim, dtype, out);
    return out;
  }
  reduce_into(out, input, plan, kSum, kNone, 0.0);
  return out;
}

at::Tensor& mean_out(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim,
                     std::optional<at::ScalarType> dtype, at::Tensor& out) {
  check_iterator_out_device(self, out);
  at::Tensor input = as_reduce_dtype(self, dtype);
  if (complex_vk(input) && is_vk(out)) {
    at::Tensor r = complex_sum(input, dim, keepdim, true);
    store(out, r, r.sizes().vec());
    return out;
  }
  Plan plan;
  if (!reducible(input) || !at::isFloatingType(input.scalar_type()) || !is_vk(out) ||
      !plan_reduce(input, dim, keepdim, plan)) {
    on_cpu("aten::mean", "out", self, dim, keepdim, dtype, out);
    return out;
  }
  double alpha = 1.0 / static_cast<double>(plan.n_red);  // inf for empty: mean of nothing is NaN
  reduce_into(out, input, plan, kSum, kScale, alpha);
  return out;
}

at::Tensor& prod_out(const at::Tensor& self, int64_t dim, bool keepdim, std::optional<at::ScalarType> dtype,
                     at::Tensor& out) {
  check_iterator_out_device(self, out);
  at::Tensor input = as_dtype(self, dtype);
  if (complex_vk(input) && is_vk(out)) {
    int64_t d = at::maybe_wrap_dim(dim, std::max<int64_t>(input.dim(), 1));
    at::Tensor r = input.dim() == 0 ? input.clone() : complex_prod_last(input.movedim(d, -1).resolve_conj());
    if (keepdim && input.dim() > 0) r = r.unsqueeze(d);
    store(out, r, r.sizes().vec());
    return out;
  }
  Plan plan;
  int64_t dims[] = {dim};
  if (!reducible(input) || !is_vk(out) || !plan_reduce(input, dims, keepdim, plan)) {
    on_cpu("aten::prod", "int_out", self, dim, keepdim, dtype, out);
    return out;
  }
  reduce_into(out, input, plan, kProd, kNone, 0.0);
  return out;
}

at::Tensor prod(const at::Tensor& self, std::optional<at::ScalarType> dtype) {
  at::Tensor input = dtype.has_value() ? self.to(*dtype) : self;
  if (complex_vk(input)) {
    return complex_prod_last(input.resolve_conj().reshape({-1}));
  }
  // (the result in dtype if given, else int64 for integers and bools, as the CPU's)
  at::ScalarType result = dtype.has_value()                                   ? *dtype
                          : at::isIntegralType(input.scalar_type(), true) ? at::kLong
                                                                          : input.scalar_type();
  // 16-bit floats read as float32 (reduce.slang); integers without a kernel
  // in int64, whose product truncated is their wrapped product
  at::Tensor wide = input;
  if (at::isIntegralType(wide.scalar_type(), true) && !reducible(wide)) wide = wide.to(at::kLong);
  Plan plan;
  if (!reducible(wide) || !plan_reduce(wide, std::nullopt, false, plan)) {
    return on_cpu("aten::prod", "", self, dtype)[0].toTensor();
  }
  return run_reduce(wide, plan, kProd, kNone, 0.0).view(at::IntArrayRef{}).to(result);
}

template <ROp Op>
at::Tensor& any_all_dims_out(const at::Tensor& self, at::OptionalIntArrayRef dim, bool keepdim, at::Tensor& out) {
  check_iterator_out_device(self, out);
  TORCH_CHECK(out.scalar_type() == at::kBool || out.scalar_type() == at::kByte, Op == kAny ? "any" : "all",
              " only supports bool tensor for result, got: ", out.scalar_type());
  if ((complex_vk(self) || at::isFloat8Type(self.scalar_type()) ||
       (self.scalar_type() == at::kByte && out.scalar_type() == at::kByte)) &&
      is_vk(self) && is_vk(out)) {
    // (complex and float8 as != 0; uint8, whose result the CPU gives as
    // uint8, likewise)
    return any_all_dims_out<Op>(at::ne(self, 0), dim, keepdim, out);
  }
  if (dim.has_value() && dim->empty() && is_vk(out)) {  // dim=[]: no dims reduced, as the CPU
    at::Tensor r = at::ne(self, 0);
    at::native::resize_output(out, self.sizes());
    out.copy_(r);
    return out;
  }
  if (self.numel() == 0 && is_vk(self) && is_vk(out)) {
    // (nothing to reduce: all true, any false; the shape from the meta op)
    at::Tensor m = at::empty(self.sizes(), self.options().device(at::kMeta));
    at::Tensor r = Op == kAny ? at::any(m, dim, keepdim) : at::all(m, dim, keepdim);
    at::native::resize_output(out, r.sizes());
    out.fill_(Op == kAll);
    return out;
  }
  Plan plan;
  if (!reducible(self) || !is_vk(out) || !plan_reduce(self, dim, keepdim, plan)) {
    on_cpu(Op == kAny ? "aten::any" : "aten::all", "dims_out", self, dim, keepdim, out);
    return out;
  }
  reduce_into(out, self, plan, Op, kNone, 0.0);
  return out;
}

template <ROp Op>
at::Tensor& any_all_out(const at::Tensor& self, at::Tensor& out) {
  check_iterator_out_device(self, out);
  return any_all_dims_out<Op>(self, std::nullopt, false, out);
}

template <ROp Op>
at::Tensor& any_all_dim_out(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& out) {
  check_iterator_out_device(self, out);
  int64_t dims[] = {dim};
  return any_all_dims_out<Op>(self, dims, keepdim, out);
}

// ---------------------------------------------------------------- max / min / argmax / argmin

template <ROp Op>
at::Tensor& amax_amin_out(const at::Tensor& self, at::IntArrayRef dim, bool keepdim, at::Tensor& out) {
  check_iterator_out_device(self, out);
  TORCH_CHECK(self.scalar_type() == out.scalar_type(), "Expected the dtype for input and out to match, but got ",
              self.scalar_type(), " for input's dtype and ", out.scalar_type(), " for out's dtype.");
  at::Tensor src = self;
  Plan plan;
  if (!reducible(src) || !is_vk(out) || !plan_reduce(src, dim, keepdim, plan)) {
    on_cpu(Op == kMax ? "aten::amax" : "aten::amin", "out", self, dim, keepdim, out);
    return out;
  }
  TORCH_CHECK(plan.n_red > 0 || self.numel() > 0 || plan.n_out == 0,
              Op == kMax ? "amax" : "amin", "(): Expected reduction dim to have non-zero size.");
  reduce_into(out, src, plan, Op, kNone, 0.0);
  return out;
}

template <ROp Op>
at::Tensor full_max_min(const at::Tensor& self) {
  TORCH_CHECK(self.numel() > 0 || !is_vk(self), Op == kMax ? "max" : "min",
              "(): Expected reduction dim to be specified for input.numel() == 0. Specify the reduction dim with the "
              "'dim' argument.");  // (first, as the CPU's)
  at::Tensor src = self;
  Plan plan;
  if (!reducible(src) || !plan_reduce(src, std::nullopt, false, plan)) {
    return on_cpu(Op == kMax ? "aten::max" : "aten::min", "", self)[0].toTensor();
  }
  TORCH_CHECK(self.numel() > 0, Op == kMax ? "max" : "min",
              "(): Expected reduction dim to be specified for input.numel() == 0. Specify the reduction dim with the "
              "'dim' argument.");
  return run_reduce(src, plan, Op, kNone, 0.0).view(at::IntArrayRef{}).to(self.scalar_type());
}

template <ROp Op>
at::Tensor& full_max_min_out(const at::Tensor& self, at::Tensor& out) {
  at::Tensor r = full_max_min<Op>(self);
  check_out_device(r, out);
  TORCH_CHECK(out.scalar_type() == r.scalar_type(), "Expected out tensor to have dtype ", r.scalar_type(), ", but got ",
              out.scalar_type(), " instead");
  at::native::resize_output(out, {});
  out.copy_(r);
  return out;
}

// (16-bit floats where the device has their storage: argreduce.slang's
// 16-bit variants)
bool arg_reducible(const at::Tensor& self) {
  return reducible(self, /*allow_bool=*/false) &&
         (!at::isReducedFloatingType(self.scalar_type()) || storage_label(self.scalar_type()) != nullptr);
}

// The max (Op 0) or min of a 1-D tensor too long for one reduction (2^31
// elements or more): rows of 65,536 reduced first, then their results; the
// first index of the extreme value, as the CPU's.
std::optional<std::pair<at::Tensor, at::Tensor>> long_arg_extreme(const at::Tensor& self, uint32_t op) {
  constexpr int64_t kRow = 65536;
  if (self.dim() != 1 || self.numel() < (int64_t(1) << 31) || self.numel() % kRow != 0 || !is_vk(self)) {
    return std::nullopt;
  }
  at::Tensor rows = self.reshape({self.numel() / kRow, kRow});
  // (the rows 2^26 elements at a time: each a reduction of its own, its
  // small-int input widened to int32 within one buffer)
  std::vector<at::Tensor> vs, is;
  constexpr int64_t kRows = (int64_t(1) << 26) / kRow;
  for (int64_t s = 0; s < rows.size(0); s += kRows) {
    at::Tensor part = rows.narrow(0, s, std::min(kRows, rows.size(0) - s));
    auto [pv, pi] = op == 0 ? at::max(part, 1) : at::min(part, 1);
    vs.push_back(pv);
    is.push_back(pi);
  }
  at::Tensor v = at::cat(vs), i = at::cat(is);
  auto [vv, j] = op == 0 ? at::max(v, 0) : at::min(v, 0);
  at::Tensor index = j * kRow + i.index_select(0, j.reshape({1})).reshape({});
  return std::make_pair(vv, index);
}

template <uint32_t Op>  // 0 max, 1 min
std::tuple<at::Tensor&, at::Tensor&> max_min_dim_out(const at::Tensor& self, int64_t dim, bool keepdim,
                                                     at::Tensor& values, at::Tensor& indices) {
  TORCH_CHECK(values.scalar_type() == self.scalar_type(), "Expected out tensor to have dtype ", self.scalar_type(),
              ", but got ", values.scalar_type(), " instead");
  TORCH_CHECK(indices.scalar_type() == at::kLong, "Expected out tensor to have dtype long int, but got ",
              indices.scalar_type(), " instead");
  Plan plan;
  int64_t dims[] = {dim};
  if (self.dim() == 0 && is_vk(self) && is_vk(values) && is_vk(indices)) {
    at::maybe_wrap_dim(dim, 1);  // checks the dim
    at::native::resize_output(values, {});
    at::native::resize_output(indices, {});
    values.copy_(self);
    indices.zero_();
    return {values, indices};
  }
  if (self.scalar_type() == at::kBool && is_vk(self) && is_vk(values) && is_vk(indices)) {
    // max is "any", min is "all"; through int32.
    at::Tensor wide = at::empty({0}, values.options().dtype(at::kInt));
    max_min_dim_out<Op>(self.to(at::kInt), dim, keepdim, wide, indices);
    at::native::resize_output(values, wide.sizes());
    values.copy_(wide);
    return {values, indices};
  }
  if (auto r = long_arg_extreme(self, Op); r.has_value() && is_vk(values) && is_vk(indices)) {
    at::maybe_wrap_dim(dim, 1);
    std::vector<int64_t> shape = keepdim ? std::vector<int64_t>{1} : std::vector<int64_t>{};
    at::native::resize_output(values, shape);
    at::native::resize_output(indices, shape);
    values.copy_(r->first.view(shape));
    indices.copy_(r->second.view(shape));
    return {values, indices};
  }
  const at::Tensor& src = self;
  if (!arg_reducible(src) || !is_vk(values) || !is_vk(indices) || self.dim() == 0 ||
      !plan_reduce(src, dims, keepdim, plan, /*memory_order=*/false)) {
    on_cpu(Op == 0 ? "aten::max" : "aten::min", Op == 0 ? "dim_max" : "dim_min", self, dim, keepdim, values, indices);
    return {values, indices};
  }
  TORCH_CHECK(plan.n_red > 0, Op == 0 ? "max" : "min", "(): Expected reduction dim ", dim, " to have non-zero size.");
  at::Tensor vi = direct_out(values, src, src.scalar_type(), plan.out_shape);
  at::Tensor ii = direct_out(indices, src, at::kLong, plan.out_shape);
  if (vi.defined() && ii.defined() && at::get_overlap_status(vi, ii) != at::MemOverlapStatus::No) {
    ii = at::Tensor();
  }
  auto [v, i] = run_argreduce(src, plan, Op, vi, ii);
  if (!vi.defined()) store(values, v, plan.out_shape);
  if (!ii.defined()) store(indices, i, plan.out_shape);
  return {values, indices};
}

template <uint32_t Op>
at::Tensor& argmax_argmin_out(const at::Tensor& self, std::optional<int64_t> dim, bool keepdim, at::Tensor& out) {
  check_iterator_out_device(self, out);
  Plan plan;
  std::vector<int64_t> dims;
  if (dim.has_value()) {
    dims.push_back(*dim);
  }
  if (auto r = long_arg_extreme(self, Op); r.has_value() && is_vk(out)) {
    std::vector<int64_t> shape = keepdim ? std::vector<int64_t>{1} : std::vector<int64_t>{};
    at::native::resize_output(out, shape);
    out.copy_(r->second.view(shape));
    return out;
  }
  const at::Tensor& src = self;
  bool ok = arg_reducible(src) && is_vk(out) &&
            plan_reduce(src, dim.has_value() ? at::OptionalIntArrayRef(dims) : std::nullopt, keepdim, plan,
                        /*memory_order=*/false);
  if (ok && !dim.has_value() && keepdim && self.numel() > 0) {
    // (no dim, keepdim: the flat index, in a tensor of self's dims, all 1)
    at::Tensor flat = Op == 0 ? at::argmax(self.reshape({-1}), 0) : at::argmin(self.reshape({-1}), 0);
    std::vector<int64_t> ones(self.dim(), 1);
    at::native::resize_output(out, ones);
    out.copy_(flat.view(ones));
    return out;
  }
  if (!ok || (!dim.has_value() && keepdim)) {
    on_cpu(Op == 0 ? "aten::argmax" : "aten::argmin", "out", self, dim, keepdim, out);
    return out;
  }
  TORCH_CHECK(plan.n_red > 0, Op == 0 ? "argmax" : "argmin", "(): Expected reduction dim to have non-zero size.");
  at::Tensor into = direct_out(out, src, at::kLong, plan.out_shape);
  at::Tensor r = run_argreduce(src, plan, Op, at::Tensor(), into).second;
  if (!into.defined()) store(out, r, plan.out_shape);
  return out;
}

// ---------------------------------------------------------------- var / std / norms

template <bool Std>
at::Tensor& var_std_out(const at::Tensor& self, at::OptionalIntArrayRef dim, const std::optional<at::Scalar>& correction,
                        bool keepdim, at::Tensor& out) {
  check_iterator_out_device(self, out);
  if (complex_vk(self) && is_vk(out)) {
    // var(z) = var(Re z) + var(Im z)
    at::Tensor real = at::view_as_real(self.resolve_conj());
    at::Tensor v = at::var(real.select(-1, 0), dim, correction, keepdim) +
                   at::var(real.select(-1, 1), dim, correction, keepdim);
    at::Tensor r = Std ? v.sqrt() : v;
    store(out, r, r.sizes().vec());
    return out;
  }
  at::Tensor src = self;
  Plan plan;
  if (!reducible(src) || !at::isFloatingType(src.scalar_type()) || !is_vk(out) ||
      !plan_reduce(src, dim, keepdim, plan)) {
    on_cpu(Std ? "aten::std" : "aten::var", "correction_out", self, dim, correction, keepdim, out);
    return out;
  }
  double n = static_cast<double>(plan.n_red);
  double ddof = correction.has_value() ? correction->toDouble() : 1.0;
  if (n - ddof <= 0) {  // (the CPU's warning)
    TORCH_WARN(Std ? "std" : "var", "(): degrees of freedom is <= 0. Correction should be strictly less than the ",
               "reduction factor (input numel divided by output numel).");
  }
  at::Tensor mean = run_reduce(src, plan, kSum, kScale, 1.0 / n);
  double alpha = 1.0 / std::max(n - ddof, 0.0);  // inf -> nan/inf results, as on the CPU
  reduce_into(out, src, plan, kSqDev, Std ? kSqrtScale : kScale, alpha, &mean);
  return out;
}

template <bool Std>
at::Tensor var_std(const at::Tensor& self, at::OptionalIntArrayRef dim, const std::optional<at::Scalar>& correction,
                   bool keepdim) {
  // var/std of complex input are real.
  at::Tensor out = at::empty({0}, self.options().dtype(c10::toRealValueType(self.scalar_type())));
  return var_std_out<Std>(self, dim, correction, keepdim, out);
}

at::Tensor& vector_norm_out(const at::Tensor& self, const at::Scalar& ord, at::OptionalIntArrayRef dim, bool keepdim,
                            std::optional<at::ScalarType> dtype, at::Tensor& out) {
  check_iterator_out_device(self, out);
  if (self.scalar_type() == at::kComplexHalf && is_vk(self) && is_vk(out) && !dtype.has_value()) {
    // (complex32: |z| from complex64, the norm in float32, rounded to out's float16)
    at::Tensor r = at::linalg_vector_norm(self.to(at::kComplexFloat), ord, dim, keepdim);
    at::native::resize_output(out, r.sizes());
    out.copy_(r);
    return out;
  }
  double p = ord.toDouble();
  // (orders 1, 2 and +-inf reduce 16-bit inputs as they are, in float32 in
  // reduce.slang; other orders compute |x|^p with element-wise ops, in
  // float32 as it overflows 16 bits)
  bool direct = p == 1.0 || p == 2.0 || std::isinf(p);
  at::Tensor input = direct ? as_reduce_dtype(self, dtype) : widen_half(as_dtype(self, dtype));
  if (complex_vk(input) && is_vk(out)) {  // the norm of |z|
    at::Tensor r = at::linalg_vector_norm(at::abs(input), ord, dim, keepdim);
    store(out, r, r.sizes().vec());
    return out;
  }
  if (input.numel() == 0 && p >= 0 && std::isfinite(p) && at::isFloatingType(input.scalar_type()) && is_vk(input) &&
      is_vk(out)) {
    // (an empty sum: 0 for every finite order >= 0; the CPU raises for the
    // infinite ones, which have no identity)
    at::Tensor r = at::zeros_like(input).sum(reduce_dims_of(input, dim), keepdim);
    store(out, r, r.sizes().vec());
    return out;
  }
  ROp op = kSum;
  Final final = kNone;
  if (p == 2.0) {
    op = kSumSq;
    final = kSqrtScale;
  } else if (p == 1.0) {
    op = kSumAbs;
  } else if (p == std::numeric_limits<double>::infinity()) {
    op = kMaxAbs;
  } else if (p == -std::numeric_limits<double>::infinity()) {
    op = kMinAbs;
  }
  if (op == kSum && at::isFloatingType(input.scalar_type()) && is_vk(input) && is_vk(out)) {
    // Other orders: (sum |x|^p)^(1/p); p = 0 counts the nonzeros.
    std::vector<int64_t> dims = reduce_dims_of(input, dim);
    at::Tensor a = at::abs(input);
    at::Tensor r = p == 0.0 ? at::ne(a, 0).to(input.scalar_type()).sum(dims, keepdim)
                            : at::pow(at::pow(a, p).sum(dims, keepdim), 1.0 / p);
    store(out, r, r.sizes().vec());
    return out;
  }
  Plan plan;
  if (op == kSum || !reducible(input) || !at::isFloatingType(input.scalar_type()) || !is_vk(out) ||
      !plan_reduce(input, dim, keepdim, plan) || plan.n_red == 0) {
    on_cpu("aten::linalg_vector_norm", "out", self, ord, dim, keepdim, dtype, out);
    return out;
  }
  reduce_into(out, input, plan, op, final, 1.0);
  return out;
}

// ---------------------------------------------------------------- cumsum / cumprod

// Scans `in` along its dim (`rows` x `n`, row dims `rowdims`, `dstride`
// between elements) into contiguous `out` [rows, n] of the accumulator dtype
// `acc`; where `fin` is given, into it instead (contiguous [rows, n], the
// output dtype: scan.slang's FINAL, M268), `out` then only a buffer (and
// not needed for a single chunk).
void run_scan(const at::Tensor& in, const Dims& rowdims, int64_t rows, int64_t n, int64_t dstride, uint32_t op,
              at::Tensor out, at::ScalarType acc, const at::Tensor& fin = at::Tensor()) {
  constexpr int64_t kChunk = 1024;  // 256 threads x 4 items (scan.slang)
  int64_t nchunks = (n + kChunk - 1) / kChunk;
  bool final = fin.defined();
  if (!out.defined() && (!final || nchunks > 1)) {
    out = at::empty({rows * n}, in.options().dtype(acc));
  }
  at::Tensor totals = at::empty({rows * nchunks}, in.options().dtype(acc));
  ScanParams p{};
  p.in = gpu_address(in);
  p.out = out.defined() ? gpu_address_out(out) : 0;
  p.fin = final ? gpu_address_out(fin) : 0;
  p.totals = gpu_address(totals);
  p.ond = rowdims.n;
  p.dstride = static_cast<int32_t>(dstride);
  p.rows = static_cast<uint32_t>(rows);
  p.n = static_cast<uint32_t>(n);
  p.nchunks = static_cast<uint32_t>(nchunks);
  uint32_t groups = static_cast<uint32_t>(std::min<int64_t>(rows * nchunks, kMaxGroups));
  p.ngroups = groups;
  for (int i = 0; i < 4; ++i) {
    p.osz[i] = rowdims.size[i];
    p.ost[i] = rowdims.stride[i];
  }
  std::string kernel = std::string("scan_") + reduce_label(in.scalar_type());  // (16-bit: read as it is)
  dispatch(kernel, {op, 0, final && nchunks == 1 ? 1u : 0u}, p, groups);
  if (nchunks == 1) {
    return;
  }
  // Scan the chunk totals of every row, then add them to the later chunks.
  at::Tensor scanned = at::empty({rows * nchunks}, totals.options());
  run_scan(totals, single_dim(rows, nchunks), rows, nchunks, 1, op, scanned, acc);
  p.totals = gpu_address(scanned);
  dispatch(final ? kernel : std::string("scan_") + dtype_label(acc), {op, 1, final ? 1u : 0u}, p, groups);
}

// Scans contiguous `in` [outer, n, inner] (inner > 1) along n into `fin` of
// the output dtype, in the same layout: colscan.slang, scan.slang's results
// with contiguous accesses (M268).
void run_colscan(const at::Tensor& in, int64_t outer, int64_t n, int64_t inner, uint32_t op, at::ScalarType acc,
                 const at::Tensor& fin) {
  constexpr int64_t kChunk = 1024;
  int64_t nchunks = (n + kChunk - 1) / kChunk, cols = outer * inner;
  int64_t per_tile = acc == at::kFloat ? 16 : 8;  // COLS in colscan.slang
  int64_t tiles = ceil_div(inner, per_tile);
  ColScanParams p{};
  p.in = gpu_address(in);
  p.fin = gpu_address_out(fin);
  p.outer = static_cast<uint32_t>(outer);
  p.n = static_cast<uint32_t>(n);
  p.inner = static_cast<uint32_t>(inner);
  p.nchunks = static_cast<uint32_t>(nchunks);
  p.tiles = static_cast<uint32_t>(tiles);
  p.total = static_cast<uint32_t>(in.numel());
  uint32_t groups = static_cast<uint32_t>(std::min<int64_t>(outer * tiles * nchunks, kMaxGroups));
  p.ngroups = groups;
  std::string kernel = std::string("colscan_") + reduce_label(in.scalar_type());
  at::Tensor scanned;
  if (nchunks > 1) {
    // The chunk totals, scanned as scan.slang's own (then read by PHASE 1).
    at::Tensor totals = at::empty({cols * nchunks}, in.options().dtype(acc));
    p.totals = gpu_address_out(totals);
    dispatch(kernel, {op, 0}, p, groups);
    scanned = at::empty({cols * nchunks}, totals.options());
    run_scan(totals, single_dim(cols, nchunks), cols, nchunks, 1, op, scanned, acc);
    p.totals = gpu_address(scanned);
  }
  dispatch(kernel, {op, 1}, p, groups);
}

// Whether cumsum and cumprod write their output directly (M268): a scan
// along the innermost dim by scan.slang's FINAL, along another dim of a
// contiguous tensor by colscan.slang; else into a buffer of the accumulator
// dtype and copied. The same values either way. TORCH_VK_SCAN_DIRECT=0: the
// buffer always.
bool scan_direct() {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_SCAN_DIRECT");
    return e == nullptr || std::string(e) != "0";
  }();
  return on;
}

template <uint32_t Op>  // 0 sum, 1 prod
at::Tensor& cumulative_out(const at::Tensor& self, int64_t dim, std::optional<at::ScalarType> dtype, at::Tensor& out) {
  const char* name = Op == 0 ? "aten::cumsum" : "aten::cumprod";
  reject_dtype(name + 6, out.scalar_type(), out.scalar_type() == at::kBool);
  at::Tensor input = as_dtype(self, dtype);
  if (complex_vk(input) && is_vk(out) && input.dim() > 0) {
    int64_t d = at::maybe_wrap_dim(dim, input.dim());
    at::Tensor r = Op == 0 ? at::view_as_complex(at::view_as_real(input.resolve_conj()).cumsum(d).contiguous())
                           : complex_cumprod_last(input.movedim(d, -1).resolve_conj().contiguous()).movedim(-1, d);
    at::native::resize_output(out, input.sizes());
    out.copy_(r);
    return out;
  }
  if (at::isReducedFloatingType(input.scalar_type()) && storage_label(input.scalar_type()) == nullptr &&
      is_vk(input) && is_vk(out) && out.scalar_type() == input.scalar_type()) {
    // (16-bit floats without 16-bit storage: widened first. With it,
    // scan.slang reads them as they are, below. Either way accumulated in
    // float32, each result rounded once, as the CPU)
    at::Tensor wide = input.to(at::kFloat);
    at::Tensor r = Op == 0 ? at::cumsum(wide, dim) : at::cumprod(wide, dim);
    at::native::resize_output(out, input.sizes());
    out.copy_(r);
    return out;
  }
  if (input.dim() == 0 && is_vk(input) && is_vk(out)) {
    at::maybe_wrap_dim(dim, 1);
    at::native::resize_output(out, {});
    out.copy_(input);
    return out;
  }
  // (16-bit floats: scan.slang's and colscan.slang's f16 and bf16, which
  // accumulate in float32 and round each result once into out, M268)
  if (!reducible(input) || reduce_label(input.scalar_type()) == nullptr || !is_vk(out) || input.dim() == 0) {
    on_cpu(name, "out", self, dim, dtype, out);
    return out;
  }
  dim = at::maybe_wrap_dim(dim, input.dim());
  int64_t n = input.size(dim);
  std::vector<int64_t> row_size, row_stride, moved_shape;
  int64_t rows = 1, span = 0;
  for (int64_t d = 0; d < input.dim(); ++d) {
    span += (input.size(d) - 1) * input.stride(d);
    if (d != dim) {
      row_size.push_back(input.size(d));
      row_stride.push_back(input.stride(d));
      moved_shape.push_back(input.size(d));
      rows *= input.size(d);
    }
  }
  moved_shape.push_back(n);
  Dims rowdims;
  if (!coalesce_dims(row_size, row_stride, rowdims) || span >= (int64_t(1) << 31) || rows * n >= (int64_t(1) << 32)) {
    on_cpu(name, "out", self, dim, dtype, out);
    return out;
  }
  at::native::resize_output(out, input.sizes());
  if (input.numel() == 0) {
    return out;
  }
  at::ScalarType acc = accumulator(input.scalar_type());
  int64_t inner = 1;
  for (int64_t d = dim + 1; d < input.dim(); ++d) {
    inner *= input.size(d);
  }
  // (directly into out: of the dtype the copy would give, contiguous, not
  // overlapping the input; below 2^31 elements for colscan.slang's loops)
  bool direct = scan_direct() && out.is_contiguous() && input.numel() < (int64_t(1) << 31) &&
                out.scalar_type() == (at::isFloatingType(input.scalar_type()) ? input.scalar_type() : at::kLong) &&
                at::get_overlap_status(out, input) == at::MemOverlapStatus::No;
  if (direct && inner == 1) {
    run_scan(input, rowdims, rows, n, input.stride(dim), Op, at::Tensor(), acc, out);
    return out;
  }
  if (direct && input.is_contiguous()) {
    run_colscan(input, rows / inner, n, inner, Op, acc, out);
    return out;
  }
  at::Tensor flat = at::empty({rows * n}, input.options().dtype(acc));
  run_scan(input, rowdims, rows, n, input.stride(dim), Op, flat, acc);
  out.copy_(flat.view(moved_shape).movedim(-1, dim));
  return out;
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  using namespace vk;
  m.impl("sum.IntList_out", &sum_out);
  m.impl("mean.out", &mean_out);
  m.impl("prod.int_out", &prod_out);
  m.impl("prod", &prod);
  m.impl("any.dims_out", &any_all_dims_out<kAny>);
  m.impl("all.dims_out", &any_all_dims_out<kAll>);
  m.impl("any.all_out", &any_all_out<kAny>);
  m.impl("all.all_out", &any_all_out<kAll>);
  m.impl("any.out", &any_all_dim_out<kAny>);
  m.impl("all.out", &any_all_dim_out<kAll>);
  m.impl("amax.out", &amax_amin_out<kMax>);
  m.impl("amin.out", &amax_amin_out<kMin>);
  m.impl("max", &full_max_min<kMax>);
  m.impl("min", &full_max_min<kMin>);
  m.impl("max.unary_out", &full_max_min_out<kMax>);
  m.impl("min.unary_out", &full_max_min_out<kMin>);
  m.impl("max.dim_max", &max_min_dim_out<0>);
  m.impl("min.dim_min", &max_min_dim_out<1>);
  m.impl("argmax.out", &argmax_argmin_out<0>);
  m.impl("argmin.out", &argmax_argmin_out<1>);
  m.impl("var.correction_out", &var_std_out<false>);
  m.impl("std.correction_out", &var_std_out<true>);
  m.impl("var.correction", &var_std<false>);
  m.impl("std.correction", &var_std<true>);
  m.impl("linalg_vector_norm.out", &vector_norm_out);
  m.impl("cumsum.out", &cumulative_out<0>);
  m.impl("cumprod.out", &cumulative_out<1>);
}
