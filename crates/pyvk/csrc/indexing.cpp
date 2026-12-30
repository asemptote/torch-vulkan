// Data movement and indexing aten kernels for device "vk" (M9): gather and
// scatter-style indexing (index, index_put_, index_select, gather, scatter,
// index_copy, index_fill_, take, put_, masked_select, masked_scatter_),
// nonzero, cat, flip, roll, padding, and index sequences (arange, linspace,
// logspace, eye).
//
// Every indexing op reduces to the same two steps:
//  1. element offsets (int64, the result's shape) = sum over index tensors of
//     wrap(index) * stride, computed by shaders/index.slang, which also
//     checks bounds (an out-of-range index sets the device error word, raised
//     as IndexError at the next synchronize, like CUDA's device asserts);
//  2. shaders/move.slang copies elements by size (any dtype): GATHER reads
//     the source restrided to the result's shape (indexed dims at stride 0)
//     at those offsets, SCATTER writes the destination likewise.
// Ops that accumulate (index_put_ with accumulate=True, put_ with accumulate,
// scatter with a reduction) need sorting or atomics and run on the CPU until
// M10.

#include "opcodes.h"
#include "vk.h"

#include <ATen/ExpandUtils.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/native/IndexingUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TypeProperties.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace vk {

namespace {

// Size and element stride of dim `d`, treating a 0-dim tensor as one element.
int64_t size_at(const at::Tensor& t, int64_t d) {
  return t.dim() == 0 ? 1 : t.size(d);
}

int64_t stride_at(const at::Tensor& t, int64_t d) {
  return t.dim() == 0 ? 0 : t.stride(d);
}

// One index tensor's contribution to element offsets: wrap(index) * stride,
// with index broadcast to the result's shape and checked against `size`.
struct IndexTerm {
  at::Tensor index;
  int64_t size;
  int64_t stride;
};

bool index_dtype_ok(const at::Tensor& index) {
  return index.scalar_type() == at::kLong || index.scalar_type() == at::kInt;
}

// Element offsets (int64 vk tensor of `shape`) = sum of the terms. With
// `wrap`, negative indices count from the end (index, take, put_,
// index_fill_); without it they are out of range (gather, index_select,
// scatter, index_copy), as on the CPU.
at::Tensor index_offsets(at::IntArrayRef shape, const std::vector<IndexTerm>& terms, const at::TensorOptions& opts,
                         bool wrap = true) {
  at::Tensor offsets = at::empty(shape, opts.dtype(at::kLong));
  if (offsets.numel() == 0) {
    return offsets;
  }
  if (terms.empty()) {
    return offsets.zero_();
  }
  int64_t error = static_cast<int64_t>(device_error_address());
  for (size_t k = 0; k < terms.size(); ++k) {
    const IndexTerm& t = terms[k];
    TORCH_CHECK_INDEX(t.size > 0, "index is out of bounds for dimension with size 0");
    at::Tensor index = index_dtype_ok(t.index) ? t.index : t.index.to(at::kLong);
    std::string kernel = index.scalar_type() == at::kLong ? "index_i64" : "index_i32";
    // (the kernel bounds indices in int32: a dim beyond that, which only an
    // expanded tensor has, is bounded at int32's top, so the indices it can
    // address are in range rather than its size wrapping)
    int64_t size = std::min<int64_t>(t.size, std::numeric_limits<int32_t>::max());
    launch_strided(kernel.c_str(), {k == 0 ? 0u : 1u, wrap ? 1u : 0u}, offsets, k == 0 ? nullptr : &offsets, &index,
                   {t.stride, size, error});
  }
  return offsets;
}

// Whether kernels can address `view`'s storage from its first element (the
// view's own strides plus offsets of indices into the tensor it was made
// from) with 32-bit offsets: fewer than 2^31 elements from there to the
// storage's end (docs/log/M56).
bool storage_fits(const at::Tensor& view) {
  int64_t total = static_cast<int64_t>(view.storage().nbytes()) / static_cast<int64_t>(view.element_size());
  return total - view.storage_offset() <= kKernelOffsets;
}

void check_storage_fits(const at::Tensor& view) {
  TORCH_CHECK(storage_fits(view), "torch_vulkan: indexing a tensor of ",
              static_cast<int64_t>(view.storage().nbytes()) / static_cast<int64_t>(view.element_size()),
              " elements: more than the kernels' 32-bit offsets address (2^31)");
}

// out = src_view[offsets], src_view being the source restrided to out's shape.
void gather(const at::Tensor& out, const at::Tensor& src_view, const at::Tensor& offsets) {
  check_storage_fits(src_view);
  std::string kernel = move_kernel(out.itemsize());
  launch_strided(kernel.c_str(), {op::MOVE_GATHER, 0}, out, &src_view, &offsets);
}

// Element offsets (from its storage offset) of every element of view `v`, int64, in v's shape.
at::Tensor view_offsets(const at::Tensor& v) {
  at::Tensor off = at::zeros({}, v.options().dtype(at::kLong));
  for (int64_t d = 0; d < v.dim(); ++d) {
    std::vector<int64_t> shape(v.dim(), 1);
    shape[d] = v.size(d);
    off = off + (at::arange(v.size(d), off.options()) * v.stride(d)).view(shape);
  }
  return off.expand(v.sizes());
}

// dst_view[offsets] = values (broadcast to dst_view's shape). In deterministic
// mode, of several writes to one element the last (in index order) wins, as
// on the CPU (index_put_, index_copy_ with repeated indices); otherwise
// which one lands is unspecified.
void scatter(const at::Tensor& dst_view, const at::Tensor& values, const at::Tensor& offsets) {
  check_storage_fits(dst_view);
  std::string kernel = move_kernel(dst_view.itemsize());
  if (at::globalContext().deterministicAlgorithms() && dst_view.numel() > 1) {
    at::Tensor addr = (view_offsets(dst_view) + offsets.to(at::kLong).expand(dst_view.sizes())).reshape({-1});
    at::Tensor v = values.expand(dst_view.sizes()).reshape({-1});
    auto [sorted, perm] = at::sort(addr, /*stable=*/true, 0, false);
    int64_t n = sorted.size(0);
    at::Tensor last = at::cat({at::ne(sorted.narrow(0, 1, n - 1), sorted.narrow(0, 0, n - 1)),
                               at::ones({1}, sorted.options().dtype(at::kBool))});
    at::Tensor keep = at::masked_select(perm, last);
    at::Tensor flat = dst_view.as_strided({keep.numel()}, {0}, dst_view.storage_offset());
    at::Tensor kv = at::index_select(v, 0, keep), ka = at::index_select(addr, 0, keep);
    launch_strided(kernel.c_str(), {op::MOVE_SCATTER, 0}, flat, &kv, &ka);
    return;
  }
  launch_strided(kernel.c_str(), {op::MOVE_SCATTER, 0}, dst_view, &values, &offsets);
}

// dst_view[offsets] = value.
void scatter_fill(const at::Tensor& dst_view, const at::Scalar& value, const at::Tensor& offsets) {
  check_storage_fits(dst_view);
  std::string kernel = move_kernel(dst_view.itemsize());
  std::array<uint64_t, 2> bits = fill_bits(value, dst_view.scalar_type());
  launch_strided_bits(kernel.c_str(), {op::MOVE_SCATTER, 1}, dst_view, nullptr, &offsets, bits);
}

// `t` restrided to `shape` (same rank) with dim `dim` at stride 0.
at::Tensor restride_without(const at::Tensor& t, at::IntArrayRef shape, int64_t dim) {
  if (t.dim() == 0) {
    return t.as_strided(shape, std::vector<int64_t>(shape.size(), 0), t.storage_offset());
  }
  std::vector<int64_t> strides = t.strides().vec();
  strides[dim] = 0;
  return t.as_strided(shape, strides, t.storage_offset());
}

// A 1-D (or 0-D) index viewed along dim `dim` of a rank-`ndim` shape.
at::Tensor index_along(const at::Tensor& index, int64_t dim, int64_t ndim) {
  std::vector<int64_t> shape(std::max<int64_t>(ndim, 1), 1);
  shape[ndim == 0 ? 0 : dim] = index.numel();
  at::Tensor flat = index.reshape({-1});
  return ndim == 0 ? flat.reshape({}) : flat.reshape(shape);
}

bool movable(const at::Tensor& t) {
  return is_vk(t) && !move_kernel(t.itemsize()).empty();
}

// Linear (row-major) indices into `t`, already wrapped and checked, to
// element offsets in t's layout.
at::Tensor linear_to_offsets(const at::Tensor& linear, const at::Tensor& t) {
  if (t.is_contiguous()) {
    return linear;
  }
  at::Tensor offsets = at::zeros_like(linear);
  at::Tensor rem = linear;
  for (int64_t d = t.dim() - 1; d >= 0; --d) {
    at::Tensor coord = at::remainder(rem, t.size(d));
    offsets.add_(coord, t.stride(d));
    rem = at::div(rem, t.size(d), "floor");
  }
  return offsets;
}

// ---------------------------------------------------------------- index_select, gather, take

at::Tensor& index_select_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, at::Tensor& out) {
  at::assert_no_internal_overlap(out);  // (as the CPU)
  at::assert_no_overlap(out, self);
  at::assert_no_overlap(out, index);
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  TORCH_CHECK_INDEX(index.dim() <= 1, "index_select(): Index is supposed to be a vector");
  std::vector<int64_t> shape = self.sizes().vec();
  if (self.dim() > 0) {
    shape[dim] = index.numel();
  }
  at::native::resize_output(out, shape);
  if (!movable(self) || !is_vk(index) || !is_vk(out) || out.scalar_type() != self.scalar_type() ||
      !index_dtype_ok(index)) {
    on_cpu("aten::index_select", "out", self, dim, index, out);
    return out;
  }
  at::Tensor src_view = restride_without(self, shape, dim);
  at::Tensor offsets = index_offsets(
      shape, {{index_along(index, dim, self.dim()), size_at(self, dim), stride_at(self, dim)}}, self.options(),
      /*wrap=*/false);
  gather(out, src_view, offsets);
  return out;
}

at::Tensor index_select(const at::Tensor& self, int64_t dim, const at::Tensor& index) {
  at::Tensor out = at::empty({0}, self.options());
  return index_select_out(self, dim, index, out);
}

at::Tensor& gather_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, bool sparse_grad,
                       at::Tensor& out) {
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  // (the CPU's gather checks: structured out, index dtype, gather_shape_check)
  TORCH_CHECK(out.scalar_type() == self.scalar_type(), "Expected out tensor to have dtype ", self.dtype(),
              ", but got ", out.dtype(), " instead");
  if (index.numel() > 0) {
    TORCH_CHECK(index_dtype_ok(index), "gather(): Expected dtype int32/int64 for index");
    int64_t dims = std::max<int64_t>(self.dim(), 1);
    TORCH_CHECK(dims == std::max<int64_t>(index.dim(), 1),
                "Index tensor must have the same number of dimensions as input tensor");
    for (int64_t d = 0; d < dims; ++d) {
      TORCH_CHECK(d == dim || size_at(index, d) <= size_at(self, d), "Size does not match at dimension ", d,
                  " expected index ", index.sizes(), " to be no larger than self ", self.sizes(),
                  " apart from dimension ", dim);
    }
  }
  at::native::resize_output(out, index.sizes());
  at::assert_no_internal_overlap(out);  // (as the CPU: after resizing out)
  at::assert_no_overlap(out, self);
  at::assert_no_partial_overlap(out, index);
  if (index.numel() == 0 && is_vk(index) && is_vk(out)) {  // (unchecked dims and dtype, as the CPU)
    return out;
  }
  if (!movable(self) || !is_vk(index) || !is_vk(out) || !index_dtype_ok(index) ||
      std::max<int64_t>(index.dim(), 1) != std::max<int64_t>(self.dim(), 1)) {
    on_cpu("aten::gather", "out", self, dim, index, sparse_grad, out);
    return out;
  }
  // (0-dim tensors as 1-element vectors)
  at::Tensor src = self.dim() == 0 ? self.view({1}) : self;
  at::Tensor idx = index.dim() == 0 ? index.view({1}) : index;
  at::Tensor src_view = restride_without(src, idx.sizes(), dim);
  at::Tensor offsets =
      index_offsets(idx.sizes(), {{idx, size_at(src, dim), stride_at(src, dim)}}, src.options(), /*wrap=*/false);
  gather(index.dim() == 0 ? out.view({1}) : out, src_view, offsets);
  return out;
}

// Wrapped, checked linear indices of `index` into a tensor of `numel` elements.
at::Tensor checked_linear(const at::Tensor& index, int64_t numel) {
  return index_offsets(index.sizes(), {{index, numel, 1}}, index.options());
}

at::Tensor& take_out(const at::Tensor& self, const at::Tensor& index, at::Tensor& out) {
  at::assert_no_internal_overlap(out);  // (as the CPU)
  at::assert_no_overlap(out, self);
  at::assert_no_overlap(out, index);
  at::native::resize_output(out, index.sizes());
  if (!movable(self) || !is_vk(index) || !is_vk(out) || out.scalar_type() != self.scalar_type() ||
      index.scalar_type() != at::kLong) {
    on_cpu("aten::take", "out", self, index, out);
    return out;
  }
  if (index.numel() == 0) {
    return out;
  }
  at::Tensor offsets = linear_to_offsets(checked_linear(index, self.numel()), self);
  at::Tensor src_view = self.as_strided(index.sizes(), std::vector<int64_t>(index.dim(), 0), self.storage_offset());
  gather(out, src_view, offsets);
  return out;
}

at::Tensor take(const at::Tensor& self, const at::Tensor& index) {
  at::Tensor out = at::empty({0}, self.options());
  return take_out(self, index, out);
}

// ---------------------------------------------------------------- advanced indexing

// What at::native::make_info computes (its AdvancedIndex constructor is not
// exported): `src` restrided to the result's shape with the indexed dims
// replaced by the broadcast index shape at stride 0, and one offset term per
// index tensor.
struct Advanced {
  at::Tensor src;
  std::vector<IndexTerm> terms;
};

Advanced make_advanced(at::Tensor self, const c10::List<std::optional<at::Tensor>>& orig) {
  at::native::checkIndexTensorTypes(orig, /*allow_int=*/true);
  std::vector<at::Tensor> indices = at::native::expandTensors(self, orig, /*ensure_same_device=*/true);
  try {
    indices = at::expand_outplace(indices);
  } catch (std::exception&) {
    TORCH_CHECK_INDEX(false, "shape mismatch: indexing tensors could not be broadcast together");
  }
  while (indices.size() < static_cast<size_t>(self.dim())) {
    indices.emplace_back();
  }
  if (!at::native::hasContiguousSubspace(indices)) {
    std::tie(self, indices) = at::native::transposeToFront(self, indices);
  }
  int64_t before = 0, after = 0, indexed = 0;
  at::IntArrayRef replacement;
  std::vector<int64_t> sizes, strides;
  for (size_t d = 0; d < indices.size(); ++d) {
    if (!indices[d].defined()) {
      (indexed == 0 ? before : after)++;
    } else {
      indexed++;
      replacement = indices[d].sizes();
      sizes.push_back(self.size(d));
      strides.push_back(self.stride(d));
    }
  }
  std::vector<int64_t> shape, src_strides;
  for (int64_t d = 0; d < before; ++d) {
    shape.push_back(self.size(d));
    src_strides.push_back(self.stride(d));
  }
  for (int64_t s : replacement) {
    shape.push_back(s);
    src_strides.push_back(0);
  }
  for (int64_t d = before + indexed; d < self.dim(); ++d) {
    shape.push_back(self.size(d));
    src_strides.push_back(self.stride(d));
  }
  // (as the CPU: an indexed dim of size 0 has no valid index)
  bool empty_dim = std::find(sizes.begin(), sizes.end(), 0) != sizes.end();
  TORCH_CHECK_INDEX(!empty_dim || std::find(replacement.begin(), replacement.end(), 0) != replacement.end(),
                    "index is out of bounds for dimension with size 0");
  Advanced info;
  info.src = self.as_strided(shape, src_strides, self.storage_offset());
  size_t k = 0;
  for (const at::Tensor& index : indices) {
    if (!index.defined()) {
      continue;
    }
    std::vector<int64_t> view(before, 1);
    view.insert(view.end(), index.sizes().begin(), index.sizes().end());
    view.insert(view.end(), after, 1);
    info.terms.push_back({index.reshape(view), sizes[k], strides[k]});
    ++k;
  }
  return info;
}

// (the CPU's check, for a CPU tensor indexed with "vk" indices)
void check_index_devices(const at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices) {
  for (const std::optional<at::Tensor>& t : indices) {
    if (t.has_value() && t->defined()) {
      TORCH_CHECK(t->device() == self.device() || t->is_cpu(), "indices should be either on ", at::kCPU,
                  " or on the same device as the indexed tensor (", self.device(), ")");
    }
  }
}

bool indices_on_vk(const c10::List<std::optional<at::Tensor>>& indices) {
  for (const std::optional<at::Tensor>& t : indices) {
    if (t.has_value() && t->defined() && !is_vk(*t) && !(t->dim() == 0 && t->device().is_cpu())) {
      return false;
    }
  }
  return true;
}

// CPU index tensors (allowed, as on CUDA) moved to the vk tensor's device.
c10::List<std::optional<at::Tensor>> indices_to(const c10::List<std::optional<at::Tensor>>& indices,
                                                const at::Tensor& self) {
  if (!is_vk(self)) return indices;
  c10::List<std::optional<at::Tensor>> moved;
  for (const std::optional<at::Tensor>& t : indices) {
    bool cpu = t.has_value() && t->defined() && t->device().is_cpu() && t->dim() > 0;
    moved.push_back(cpu ? std::optional<at::Tensor>(t->to(self.device())) : t);
  }
  return moved;
}

at::Tensor& index_out(const at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices_in,
                      at::Tensor& out) {
  TORCH_CHECK_INDEX(!indices_in.empty(), "at least one index must be provided");
  check_index_devices(self, indices_in);
  c10::List<std::optional<at::Tensor>> indices = indices_to(indices_in, self);
  if (!movable(self) || !is_vk(out) || out.scalar_type() != self.scalar_type() || !indices_on_vk(indices)) {
    on_cpu("aten::index", "Tensor_out", self, indices, out);
    return out;
  }
  Advanced info = make_advanced(self, indices);
  at::native::resize_output(out, info.src.sizes());
  gather(out, info.src, index_offsets(info.src.sizes(), info.terms, self.options()));
  return out;
}

at::Tensor index(const at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices) {
  at::Tensor out = at::empty({0}, self.options());
  return index_out(self, indices, out);
}

// Defined with the accumulating ops below.
bool accum_supported(at::ScalarType t, bool sum_only);
void accumulate_into(const at::Tensor& dst_view, const at::Tensor& offsets, const at::Tensor& values);

at::Tensor& index_put_impl(at::Tensor& self, const c10::List<std::optional<at::Tensor>>& indices_in,
                           const at::Tensor& values, bool accumulate, bool unsafe) {
  check_index_devices(self, indices_in);
  c10::List<std::optional<at::Tensor>> indices = indices_to(indices_in, self);
  if (at::has_internal_overlap(self) == at::MemOverlap::Yes) {  // (as the CPU)
    TORCH_WARN("Use of index_put_ on expanded tensors is deprecated. Please clone() the tensor before performing "
               "this operation. This also applies to advanced indexing e.g. tensor[indices] = tensor");
  }
  at::assert_no_overlap(self, values);
  for (const std::optional<at::Tensor>& index : indices) {
    if (index.has_value() && index->defined()) {
      at::assert_no_overlap(self, *index);
    }
  }
  bool values_ok = is_vk(values) || (values.dim() == 0 && values.device().is_cpu());
  if (!movable(self) || !values_ok || !indices_on_vk(indices) ||
      (accumulate && !accum_supported(self.scalar_type(), true))) {
    on_cpu("aten::_index_put_impl_", "", self, indices, values, accumulate, unsafe);
    return self;
  }
  Advanced info = make_advanced(self, indices);
  if (!at::is_expandable_to(values.sizes(), info.src.sizes())) {
    if (accumulate || at::globalContext().deterministicAlgorithms()) {
      values.expand(info.src.sizes());  // (as other accelerators' sorting path: "... must match ...")
    }
    TORCH_CHECK(false, "shape mismatch: value tensor of shape ", values.sizes(),
                " cannot be broadcast to indexing result of shape ", info.src.sizes());
  }
  // (as the CPU, except where it takes masked_fill_: one bool mask, a 0-dim value)
  int64_t defined = 0;
  bool bool_mask = false;
  for (const std::optional<at::Tensor>& index : indices) {
    if (index.has_value() && index->defined()) {
      ++defined;
      bool_mask = index->scalar_type() == at::kBool;
    }
  }
  bool masked_fill = !accumulate && values.dim() == 0 && defined == 1 && bool_mask;
  TORCH_CHECK(masked_fill || values.scalar_type() == self.scalar_type(), "Index put requires the source and "
              "destination dtypes match, got ", self.scalar_type(), " for the destination and ", values.scalar_type(),
              " for the source.");
  if (info.src.numel() == 0) {
    return self;
  }
  at::Tensor v = values.to(self.device(), self.scalar_type());
  at::Tensor offsets = index_offsets(info.src.sizes(), info.terms, self.options());
  if (accumulate) {
    accumulate_into(info.src, offsets, v);
  } else {
    scatter(info.src, v, offsets);
  }
  return self;
}

// ---------------------------------------------------------------- scatter, index_copy, index_fill_, put_


// The destination restrided to the index's shape (index sizes may be
// smaller than the destination's in every dim but `dim`).
bool scatter_ok(const at::Tensor& self, const at::Tensor& index, int64_t dim) {
  return movable(self) && is_vk(index) && index_dtype_ok(index) &&
         std::max<int64_t>(index.dim(), 1) == std::max<int64_t>(self.dim(), 1);
}

void scatter_into(const at::Tensor& out, int64_t dim, const at::Tensor& index, const at::Tensor* src,
                  const at::Scalar* value) {
  if (index.numel() == 0) {
    return;
  }
  at::Tensor dst_view = restride_without(out, index.sizes(), dim);
  at::Tensor offsets =
      index_offsets(index.sizes(), {{index, size_at(out, dim), stride_at(out, dim)}}, out.options(), /*wrap=*/false);
  if (src != nullptr) {
    at::Tensor values = src->dim() == 0 ? *src : src->as_strided(index.sizes(), src->strides(), src->storage_offset());
    scatter(dst_view, values.to(out.scalar_type()), offsets);
  } else {
    scatter_fill(dst_view, *value, offsets);
  }
}

at::Tensor& scatter_src_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                            at::Tensor& out) {
  check_out_cast(self.scalar_type(), out);
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  if (index.numel() == 0 && is_vk(self) && is_vk(out) && is_vk(index)) {
    // (no index: self, as the CPU, whose shape checks skip an empty index)
    if (!out.is_same(self)) {
      at::native::resize_output(out, self.sizes());
      out.copy_(self);
    }
    return out;
  }
  if (!scatter_ok(self, index, dim) || !is_vk(src) || !is_vk(out)) {
    on_cpu("aten::scatter", "src_out", self, dim, index, src, out);
    return out;
  }
  if (!out.is_same(self)) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self);
  }
  scatter_into(out, dim, index, &src, nullptr);
  return out;
}

at::Tensor& scatter_value_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value,
                              at::Tensor& out) {
  check_out_cast(self.scalar_type(), out);
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  if (!scatter_ok(self, index, dim) || !is_vk(out)) {
    on_cpu("aten::scatter", "value_out", self, dim, index, value, out);
    return out;
  }
  if (!out.is_same(self)) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self);
  }
  scatter_into(out, dim, index, nullptr, &value);
  return out;
}

at::Tensor& index_copy_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
                           at::Tensor& out) {
  check_out_cast(self.scalar_type(), out);
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  if (!movable(self) || !is_vk(index) || !is_vk(source) || !is_vk(out) || index.scalar_type() != at::kLong ||
      index.dim() > 1) {
    on_cpu("aten::index_copy", "out", self, dim, index, source, out);
    return out;
  }
  if (!out.is_same(self)) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self);
  }
  if (source.numel() == 0) {
    return out;
  }
  // (a 0-dim source into a one-element slice of out, as the CPU allows)
  at::Tensor src = source.dim() == 0 && out.dim() > 0 ? source.reshape(std::vector<int64_t>(out.dim(), 1)) : source;
  at::Tensor dst_view = restride_without(out, src.sizes(), dim);
  at::Tensor offsets = index_offsets(
      src.sizes(), {{index_along(index, dim, src.dim()), size_at(out, dim), stride_at(out, dim)}}, out.options(),
      /*wrap=*/false);
  scatter(dst_view, src.to(out.scalar_type()), offsets);
  return out;
}

at::Tensor& index_fill_scalar(at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Scalar& value) {
  if (at::has_internal_overlap(self) == at::MemOverlap::Yes) {  // (as the CPU)
    TORCH_WARN("Use of index_fill_ on expanded tensors is deprecated. Please clone() the tensor before performing "
               "this operation. This also applies to advanced indexing e.g. tensor[mask] = scalar");
  }
  at::assert_no_overlap(self, index);
  TORCH_CHECK(!value.isComplex() || self.is_complex(),
              "index_fill_(): Converting complex Scalar to non-complex type is not supported");
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  if (index.is_cpu() && is_vk(self) && index.scalar_type() == at::kLong) {
    return index_fill_scalar(self, dim, index.to(self.device()), value);  // (a CPU index: moved to the device)
  }
  if (!movable(self) || !is_vk(index) || index.scalar_type() != at::kLong || index.dim() > 1) {
    on_cpu("aten::index_fill_", "int_Scalar", self, dim, index, value);
    return self;
  }
  std::vector<int64_t> shape = self.sizes().vec();
  if (self.dim() > 0) {
    shape[dim] = index.numel();
  }
  at::Tensor dst_view = restride_without(self, shape, dim);
  if (dst_view.numel() == 0) {
    return self;
  }
  at::Tensor offsets =
      index_offsets(shape, {{index_along(index, dim, self.dim()), size_at(self, dim), stride_at(self, dim)}}, self.options());
  scatter_fill(dst_view, value, offsets);
  return self;
}

at::Tensor& index_fill_tensor(at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& value) {
  TORCH_CHECK(value.dim() == 0, "index_fill_ only supports a 0-dimensional value tensor, but got tensor with ",
              value.dim(), " dimension(s).");
  return index_fill_scalar(self, dim, index, value.item());
}

at::Tensor& put_(at::Tensor& self, const at::Tensor& index, const at::Tensor& source, bool accumulate) {
  if (!accumulate) {  // (as the CPU: repeated indices write in no defined order)
    at::globalContext().alertNotDeterministic("put_");
  }
  at::assert_no_internal_overlap(self);  // (as the CPU)
  at::assert_no_overlap(self, index);
  at::assert_no_overlap(self, source);
  if (!movable(self) || !is_vk(index) || !is_vk(source) || index.scalar_type() != at::kLong ||
      (accumulate && !accum_supported(self.scalar_type(), true))) {
    on_cpu("aten::put_", "", self, index, source, accumulate);
    return self;
  }
  TORCH_CHECK(index.numel() == source.numel(), "put_(): Expected source and index to have the same number of elements");
  if (index.numel() == 0) {
    return self;
  }
  at::Tensor offsets = linear_to_offsets(checked_linear(index, self.numel()), self);
  at::Tensor dst_view = self.as_strided(index.sizes(), std::vector<int64_t>(index.dim(), 0), self.storage_offset());
  at::Tensor values = source.reshape(index.sizes()).to(self.scalar_type());
  if (accumulate) {
    accumulate_into(dst_view, offsets, values);
  } else {
    scatter(dst_view, values, offsets);
  }
  return self;
}

// ---------------------------------------------------------------- accumulation into repeated indices

// No atomics: the source elements are sorted (stably) by destination
// offset, and shaders/segreduce.slang folds each run of equal offsets in
// source order, like the CPU's sequential loop (so float sums agree).

struct SegReduceParams {
  uint64_t dst, offs, vals, order;
  uint32_t n, stride;
  uint32_t width, scale_by_count;  // (rows: see shaders/segreduce.slang)
};
static_assert(sizeof(SegReduceParams) == 48, "must match shaders/segreduce.slang");

const char* accum_label(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "f32";
    case at::kDouble: return has_feature(kFeatureFloat64) ? "f64" : nullptr;
    case at::kInt: return "i32";
    case at::kLong: return "i64";
    default: return nullptr;
  }
}

// segreduce's instance for dst and vals of type t: accum_label's, or for
// float16 and bfloat16 the 16-bit instances, which fold in float32 and round
// once, as the float32 kernel on widened copies did (M170).
const char* seg_label(at::ScalarType t) {
  if (t == at::kHalf || t == at::kBFloat16) return storage_label(t);
  return accum_label(t);
}

// Also bool, the small types (through their widened type) and, for sums,
// complex (through the real and imaginary parts).
bool accum_supported(at::ScalarType t, bool sum_only) {
  if (accum_label(t) != nullptr) return true;
  if (t == at::kBool || widened(t) != t) return accum_label(t == at::kBool ? at::kInt : widened(t)) != nullptr;
  if (t == at::kComplexFloat) return sum_only;
  if (t == at::kComplexDouble) return sum_only && has_feature(kFeatureFloat64);
  return false;
}

bool sum_like(uint32_t op) {
  return op == op::SEGREDUCE_SUM || op == op::SEGREDUCE_MEAN;
}

uint32_t reduce_code(c10::string_view reduce) {
  if (reduce == "sum" || reduce == "add") return op::SEGREDUCE_SUM;
  if (reduce == "prod" || reduce == "multiply") return op::SEGREDUCE_PROD;
  if (reduce == "amax") return op::SEGREDUCE_MAX;
  if (reduce == "amin") return op::SEGREDUCE_MIN;
  if (reduce == "mean") return op::SEGREDUCE_MEAN;
  TORCH_CHECK(false, "reduce argument must be either sum, prod, mean, amax or amin, got ", reduce);
}

// Element offsets of every position of `view` (its own strides; stride-0
// dims contribute nothing), as an int64 tensor of its shape.
at::Tensor view_positions(const at::Tensor& view) {
  std::vector<IndexTerm> terms;
  for (int64_t d = 0; d < view.dim(); ++d) {
    if (view.stride(d) != 0 && view.size(d) > 1) {
      at::Tensor i = at::arange(view.size(d), view.options().dtype(at::kLong));
      terms.push_back({index_along(i, d, view.dim()), view.size(d), view.stride(d)});
    }
  }
  return index_offsets(view.sizes(), terms, view.options());
}

// dst_view[offsets] = op(dst_view[offsets] (if include_self), values...),
// values broadcast to the offsets' shape. As for MOVE_SCATTER, offsets are
// added to each element's own position in dst_view.
void accumulate(const at::Tensor& dst_view, const at::Tensor& offsets, const at::Tensor& values, uint32_t op,
                bool include_self) {
  int64_t n = offsets.numel();
  if (n == 0) {
    return;
  }
  at::ScalarType t = dst_view.scalar_type();
  if (seg_label(t) == nullptr) {
    // The whole storage as a flat tensor, so that dst_view's strides and
    // offset (and the offsets) carry over to a widened or real copy.
    int64_t itemsize = static_cast<int64_t>(dst_view.element_size());
    int64_t total = static_cast<int64_t>(dst_view.storage().nbytes()) / itemsize;
    at::Tensor flat = at::empty({0}, dst_view.options()).set_(dst_view.storage(), 0, {total}, {1});
    if (at::isComplexType(t)) {
      // Sums of complex values are sums of their parts.
      at::Tensor parts = at::view_as_real(flat);  // [total, 2]
      at::Tensor vals = values.to(t).expand(offsets.sizes());
      std::vector<int64_t> strides;
      for (int64_t st : dst_view.strides()) strides.push_back(2 * st);
      for (int64_t k = 0; k < 2; ++k) {
        at::Tensor part = parts.as_strided(dst_view.sizes(), strides, 2 * dst_view.storage_offset() + k);
        at::Tensor v = k == 0 ? at::real(vals) : at::imag(vals);
        accumulate(part, offsets * 2, v, op, include_self);
      }
      return;
    }
    // bool (as int32: sums become "or", products "and") and the small types.
    at::ScalarType wide = t == at::kBool ? at::kInt : widened(t);
    at::Tensor wflat = flat.to(wide);
    accumulate(wflat.as_strided(dst_view.sizes(), dst_view.strides(), dst_view.storage_offset()), offsets,
               values.to(wide), op, include_self);
    flat.copy_(wflat);
    return;
  }
  TORCH_CHECK(n < (int64_t(1) << 31), "torch_vulkan: accumulation of more than 2^31 elements");
  check_storage_fits(dst_view);
  at::Tensor offs = (offsets + view_positions(dst_view)).reshape({1, n}).contiguous();
  at::Tensor vals = values.to(dst_view.scalar_type()).expand(offsets.sizes()).contiguous();
  at::Tensor order = sort_rows(offs, false);
  SegReduceParams p{};
  p.dst = gpu_address_out(dst_view);
  p.offs = gpu_address(offs);
  p.vals = gpu_address(vals);
  p.order = gpu_address(order);
  p.n = static_cast<uint32_t>(n);
  uint32_t groups = 0;
  check(vkt_grid_1d(p.n, &groups, &p.stride));
  dispatch(std::string("segreduce_") + seg_label(dst_view.scalar_type()), {op, include_self ? 1u : 0u}, p, groups);
}

// result[k] = sum of vals' rows i with keys[i] == k, in i order (as the
// CPU's sequential loops): keys [T] int64 (outside [0, num_rows): skipped),
// vals [T, W] float contiguous (16-bit: folded in float32, rounded once);
// result [num_rows, W] of vals' dtype. One sort of the T keys, then
// segreduce over rows of W; scale_by_count scales each row
// by 1 / (its key's count). (embedding's backward; grid_sampler's backward
// through the torch_vulkan::sum_rows_by_key op)
at::Tensor sum_rows_by_key(const at::Tensor& keys, const at::Tensor& vals, int64_t num_rows, bool scale_by_count) {
  TORCH_CHECK(keys.dim() == 1 && vals.dim() == 2 && vals.size(0) == keys.size(0) && num_rows >= 0 &&
                  (keys.scalar_type() == at::kLong) && seg_label(vals.scalar_type()) != nullptr &&
                  at::isFloatingType(vals.scalar_type()) && is_vk(keys) && is_vk(vals),
              "sum_rows_by_key: expected int64 keys [T] and float vals [T, W] on vk, got ", keys.sizes(), " ",
              keys.scalar_type(), " and ", vals.sizes(), " ", vals.scalar_type());
  int64_t n = keys.numel(), width = vals.size(1);
  TORCH_CHECK(n * width < kKernelOffsets && (num_rows + 1024) * width < kKernelOffsets,
              "sum_rows_by_key: more elements than 32-bit offsets address");
  at::Tensor v = vals.contiguous();
  // (kSpare rows more, where skipped keys go, spread by position: in one row
  // they would make one run, which one thread folds, serially; grid_sampler's
  // backward with zero padding skips most corners, and a run of millions
  // outlasted Intel's GPU hang check)
  constexpr int64_t kSpare = 1024;
  at::Tensor result = at::zeros({num_rows + kSpare, width}, v.options());
  if (n > 0 && width > 0) {
    at::Tensor keep = at::logical_and(at::ge(keys, 0), at::lt(keys, num_rows));
    at::Tensor spare = at::remainder(at::arange(n, keys.options()), kSpare) + num_rows;
    at::Tensor offs = at::mul(at::where(keep, keys, spare), width).reshape({1, n}).contiguous();
    at::Tensor order = sort_rows(offs, false);
    SegReduceParams p{};
    p.dst = gpu_address_out(result);
    p.offs = gpu_address(offs);
    p.vals = gpu_address(v);
    p.order = gpu_address(order);
    p.n = static_cast<uint32_t>(n);
    p.width = static_cast<uint32_t>(width);
    p.scale_by_count = scale_by_count ? 1u : 0u;
    uint32_t groups = 0;
    check(vkt_grid_1d(static_cast<uint64_t>(n * width), &groups, &p.stride));
    dispatch(std::string("segreduce_") + seg_label(v.scalar_type()), {op::SEGREDUCE_SUM, 0u}, p, groups);
  }
  return result.narrow(0, 0, num_rows);
}

at::Tensor sum_rows_by_key_op(const at::Tensor& keys, const at::Tensor& vals, int64_t num_rows) {
  return sum_rows_by_key(keys, vals, num_rows, false);
}

// Gradient of embedding's weight [num_weights, D]: grad_output's rows (its
// last dim D) summed by index, in index order as on the CPU, without
// padding_idx (or indices out of range); scale_grad_by_freq scales each row
// by 1 / (its index's count). One sort of the indices (not of every
// element's offset, as index_put_ with accumulate would), then segreduce
// over rows. PyTorch's decomposition took ~70 kernels. 16-bit grad_output:
// read as it is and the result rounded once (M170), not widened copies.
at::Tensor embedding_dense_backward(const at::Tensor& grad_output, const at::Tensor& indices, int64_t num_weights,
                                    int64_t padding_idx, bool scale_grad_by_freq) {
  at::TensorArg indices_arg(indices, "indices", 2);
  at::checkScalarTypes("embedding_backward", indices_arg, {at::kLong, at::kInt});
  at::ScalarType t = grad_output.scalar_type();
  int64_t n = indices.numel(), width = grad_output.dim() > 0 ? grad_output.size(-1) : 1;
  bool kernel = is_vk(grad_output) && is_vk(indices) &&
                (t == at::kFloat || (t == at::kDouble && vkt_has_float64()) ||
                 (at::isReducedFloatingType(t) && seg_label(t) != nullptr)) &&
                grad_output.dim() > 0 && n * width < kKernelOffsets && num_weights >= 0 &&
                (num_weights + 1024) * width < kKernelOffsets;  // (sum_rows_by_key's offsets)
  if (!kernel) {
    return on_cpu("aten::embedding_dense_backward", "", grad_output, indices, num_weights, padding_idx,
                  scale_grad_by_freq)[0]
        .toTensor();
  }
  at::Tensor grad = grad_output.contiguous().view({n, width});  // (as the CPU kernel)
  at::Tensor idx = indices.reshape({n}).to(at::kLong);
  // (padding_idx's rows skipped, as keys out of range)
  at::Tensor keys = at::where(at::ne(idx, padding_idx), idx, at::full({}, -1, idx.options()));
  return sum_rows_by_key(keys, grad, num_weights, scale_grad_by_freq);
}

// dst's rows (contiguous [m, width]) op= vals' rows ([n, width]) at row
// offsets[i] (in elements, from index_offsets): one sort of the n row offsets
// and segreduce over rows, without an offset per element. Complex: false.
bool accumulate_rows(const at::Tensor& dst, const at::Tensor& offsets, const at::Tensor& vals, int64_t width,
                     uint32_t op, bool include_self) {
  at::ScalarType t = dst.scalar_type();
  int64_t n = offsets.numel();
  if (at::isComplexType(t) || n * width >= kKernelOffsets || !offsets_fit(dst)) return false;
  if (seg_label(t) == nullptr) {
    // (bool as int32, the small types widened, as accumulate)
    at::ScalarType wide = t == at::kBool ? at::kInt : widened(t);
    if (accum_label(wide) == nullptr) return false;
    at::Tensor w = dst.to(wide);
    if (!accumulate_rows(w, offsets, vals.to(wide), width, op, include_self)) return false;
    dst.copy_(w);
    return true;
  }
  at::Tensor offs = offsets.reshape({1, n}).contiguous();
  at::Tensor v = vals.to(t).contiguous();
  at::Tensor order = sort_rows(offs, false);
  SegReduceParams p{};
  p.dst = gpu_address_out(dst);
  p.offs = gpu_address(offs);
  p.vals = gpu_address(v);
  p.order = gpu_address(order);
  p.n = static_cast<uint32_t>(n);
  p.width = static_cast<uint32_t>(width);
  uint32_t groups = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(n * width), &groups, &p.stride));
  dispatch(std::string("segreduce_") + seg_label(t), {op, include_self ? 1u : 0u}, p, groups);
  return true;
}

// scatter_accumulate's part for an index expanded (stride 0) along other
// dims than `dim`, as [N, 1, K].expand(N, C, K) in grid_sampler's double
// backward (#113): the index's distinct rows are sorted once and the
// expanded dims become the width of the rows accumulate_rows adds (out
// copied with those dims last, and back), instead of a sort key per element
// (C times as many). The order of accumulation is the generic path's.
// False (nothing done) where it does not apply.
bool scatter_expanded(const at::Tensor& out, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                      uint32_t op, bool include_self) {
  if (at::isComplexType(out.scalar_type()) || out.dim() == 0 || index.dim() != out.dim() ||
      src.dim() != index.dim()) {
    return false;
  }
  std::vector<int64_t> kept, wide, perm;
  for (int64_t d = 0; d < index.dim(); ++d) {
    (d != dim && index.stride(d) == 0 && index.size(d) > 1 ? wide : kept).push_back(d);
  }
  if (wide.empty()) {
    return false;
  }
  perm = kept;
  perm.insert(perm.end(), wide.begin(), wide.end());
  // out and src over the index's extent (out's whole extent along dim)
  at::Tensor o = out;
  for (int64_t d = 0; d < out.dim(); ++d) {
    if (d != dim) o = o.narrow(d, 0, index.size(d));
  }
  at::Tensor s = src.as_strided(index.sizes(), src.strides(), src.storage_offset());
  int64_t width = 1;
  for (int64_t d : wide) width *= index.size(d);
  at::Tensor ot = o.permute(perm).contiguous();  // [kept..., wide...]
  std::vector<int64_t> kept_sizes, idx_sizes;
  for (int64_t d : kept) {
    kept_sizes.push_back(o.size(d));
    idx_sizes.push_back(index.size(d));
  }
  std::vector<int64_t> row_shape = kept_sizes;
  row_shape.push_back(width);
  at::Tensor rows = ot.view(row_shape).select(-1, 0);  // (each row's first element: strides in rows)
  int64_t pd = std::find(kept.begin(), kept.end(), dim) - kept.begin();
  at::Tensor idx = index;
  for (int64_t d : wide) idx = idx.narrow(d, 0, 1);
  idx = idx.permute(perm).reshape(idx_sizes);
  at::Tensor dst_view = restride_without(rows, idx_sizes, pd);
  at::Tensor offsets = index_offsets(idx_sizes, {{idx, size_at(rows, pd), stride_at(rows, pd)}}, out.options(),
                                     /*wrap=*/false) +
                       view_positions(dst_view);
  at::Tensor vals = s.permute(perm).reshape({-1, width});
  if (!accumulate_rows(ot.view({-1, width}), offsets.reshape({-1}), vals, width, op, include_self)) {
    return false;
  }
  std::vector<int64_t> inverse(perm.size());
  for (size_t i = 0; i < perm.size(); ++i) inverse[perm[i]] = static_cast<int64_t>(i);
  o.copy_(ot.permute(inverse));
  return true;
}

// out = self, then out[index along dim] op= src (scatter_add, scatter_reduce, scatter(reduce=...)).
bool scatter_accumulate(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                        uint32_t op, bool include_self, at::Tensor& out) {
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  if (!scatter_ok(self, index, dim) || !is_vk(src) || !is_vk(out) ||
      !accum_supported(self.scalar_type(), sum_like(op)) || out.scalar_type() != self.scalar_type()) {
    return false;
  }
  if (!out.is_same(self)) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self);
  }
  if (index.numel() == 0) {
    return true;
  }
  // Whole rows (dim 0, an index expanded along every other dim, as
  // index.unsqueeze(1).expand(n, k)): one offset per row, as CUDA's
  // vectorised path, instead of an offset (and a sort key) per element.
  bool rows = dim == 0 && out.dim() >= 2 && out.is_contiguous() && src.dim() == out.dim() &&
              src.size(0) >= index.size(0) && !at::isComplexType(out.scalar_type());
  for (int64_t d = 1; rows && d < out.dim(); ++d) {
    rows = index.stride(d) == 0 && index.size(d) == out.size(d) && src.size(d) == out.size(d);
  }
  if (rows) {
    int64_t n = index.size(0), width = out.numel() / std::max<int64_t>(out.size(0), 1);
    at::Tensor keys = index.as_strided({n}, {index.stride(0)}, index.storage_offset());
    at::Tensor offsets = index_offsets({n}, {{keys, out.size(0), width}}, out.options(), /*wrap=*/false);
    at::Tensor vals = src.narrow(0, 0, n).reshape({n, width});
    if (accumulate_rows(out, offsets, vals, width, op, include_self)) return true;
  }
  if (scatter_expanded(out, dim, index, src, op, include_self)) {
    return true;
  }
  // A large index in slices along its longest other dim: an int64 offset and
  // a sort key per element would pass the 4 GiB a buffer may hold (the
  // slices' destinations are disjoint, so the order of accumulation stays
  // the index's).
  constexpr int64_t kSlice = int64_t(1) << 26;
  int64_t along = -1;
  for (int64_t d = 0; d < index.dim(); ++d) {
    if (d != dim && (along < 0 || index.size(d) > index.size(along))) along = d;
  }
  if (index.numel() > kSlice && along >= 0 && index.size(along) > 1 && src.dim() == index.dim()) {
    int64_t total = index.size(along), per = std::max<int64_t>(1, total * kSlice / index.numel());
    for (int64_t s = 0; s < total; s += per) {
      int64_t len = std::min(per, total - s);
      at::Tensor o = out.narrow(along, s, len);
      if (!scatter_accumulate(o, dim, index.narrow(along, s, len), src.narrow(along, s, len), op, include_self, o)) {
        TORCH_CHECK(false, "torch_vulkan: scatter of a slice declined after others ran");
      }
    }
    return true;
  }
  at::Tensor dst_view = restride_without(out, index.sizes(), dim);
  at::Tensor offsets =
      index_offsets(index.sizes(), {{index, size_at(out, dim), stride_at(out, dim)}}, out.options(), /*wrap=*/false);
  at::Tensor values = src.dim() == 0 ? src : src.as_strided(index.sizes(), src.strides(), src.storage_offset());
  accumulate(dst_view, offsets, values, op, include_self);
  return true;
}

// index_accumulate's rows: out[index[i]] op= source[i] when each is a
// contiguous row (dim the first of a contiguous out, as embedding_bag's sums
// and embedding's backward). Sorts the index's k entries, not every element's
// offset: for k rows of width w, accumulate sorted k * w offsets, and a
// 100k x 64 index_add took 270 ms, nearly all of it that sort (#167).
bool accumulate_rows(const at::Tensor& out, int64_t dim, const at::Tensor& index, const at::Tensor& source,
                     uint32_t op, bool include_self) {
  if (out.dim() == 0 || !out.is_contiguous() || seg_label(out.scalar_type()) == nullptr ||
      source.dim() != out.dim() || !storage_fits(out)) {
    return false;
  }
  for (int64_t d = 0; d < dim; ++d) {
    if (out.size(d) != 1 || source.size(d) != 1) return false;
  }
  int64_t k = index.numel();
  int64_t width = 1;
  for (int64_t d = dim + 1; d < out.dim(); ++d) {
    if (source.size(d) != out.size(d)) return false;
    width *= out.size(d);
  }
  if (k != source.size(dim) || k * width >= kKernelOffsets || width <= 1) {
    return false;
  }
  at::Tensor offs = index_offsets({k}, {{index.reshape({k}), out.size(dim), width}}, out.options(), /*wrap=*/false)
                        .reshape({1, k})
                        .contiguous();
  at::Tensor vals = source.to(out.scalar_type()).contiguous();
  at::Tensor order = sort_rows(offs, false);
  SegReduceParams p{};
  p.dst = gpu_address_out(out);
  p.offs = gpu_address(offs);
  p.vals = gpu_address(vals);
  p.order = gpu_address(order);
  p.n = static_cast<uint32_t>(k);
  p.width = static_cast<uint32_t>(width);
  uint32_t groups = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(k * width), &groups, &p.stride));
  dispatch(std::string("segreduce_") + seg_label(out.scalar_type()), {op, include_self ? 1u : 0u}, p, groups);
  return true;
}

// out = self, then out[index[i] along dim] op= source[i along dim] (index_add, index_reduce).
bool index_accumulate(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
                      uint32_t op, bool include_self, at::Tensor& out) {
  dim = at::maybe_wrap_dim(dim, std::max<int64_t>(self.dim(), 1));
  if (!movable(self) || !is_vk(index) || !is_vk(source) || !is_vk(out) || index.dim() > 1 ||
      !index_dtype_ok(index) || !accum_supported(self.scalar_type(), sum_like(op)) ||
      out.scalar_type() != self.scalar_type()) {
    return false;
  }
  if (!out.is_same(self)) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self);
  }
  if (source.numel() == 0) {
    return true;
  }
  if (accumulate_rows(out, dim, index, source, op, include_self)) {
    return true;
  }
  at::Tensor dst_view = restride_without(out, source.sizes(), dim);
  at::Tensor offsets = index_offsets(
      source.sizes(), {{index_along(index, dim, source.dim()), size_at(out, dim), stride_at(out, dim)}}, out.options(),
      /*wrap=*/false);
  accumulate(dst_view, offsets, source, op, include_self);
  return true;
}

void accumulate_into(const at::Tensor& dst_view, const at::Tensor& offsets, const at::Tensor& values) {
  accumulate(dst_view, offsets, values, op::SEGREDUCE_SUM, true);
}

// No index (scatter's, or index_reduce's source empty): out is self, as the
// CPU's, whose shape checks skip an empty index.
bool copy_self_if_no_index(const at::Tensor& self, const at::Tensor& index, at::Tensor& out) {
  if (index.numel() != 0 || !is_vk(self) || !is_vk(out) || !is_vk(index)) return false;
  if (!out.is_same(self)) {
    at::native::resize_output(out, self.sizes());
    out.copy_(self);
  }
  return true;
}

// out = self, then out[index along dim] *= src for complex tensors (no atomic
// complex multiply on the GPU): the index's targets ranked by occurrence (a
// stable sort, so the products go in index order, as the CPU's), and one
// gather-multiply-scatter pass per rank, whose targets are all distinct.
bool complex_scatter_prod(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                          bool include_self, at::Tensor& out) {
  if (self.dim() == 0 && index.dim() == 0 && src.dim() == 0 && at::isComplexType(self.scalar_type()) &&
      is_vk(self) && is_vk(out)) {
    // (0-d: as 1-element tensors)
    at::maybe_wrap_dim(dim, 1);
    at::Tensor r = at::empty({1}, self.options());
    if (!complex_scatter_prod(self.reshape({1}), 0, index.reshape({1}), src.reshape({1}), include_self, r)) return false;
    at::native::resize_output(out, {});
    out.copy_(r.reshape({}));
    return true;
  }
  if (!at::isComplexType(self.scalar_type()) || self.dim() == 0 || !is_vk(self) || !is_vk(index) || !is_vk(src) ||
      !is_vk(out) || out.scalar_type() != self.scalar_type() || index.scalar_type() != at::kLong ||
      index.dim() != self.dim() || (src.dim() != 0 && src.dim() != self.dim())) {
    return false;
  }
  dim = at::maybe_wrap_dim(dim, self.dim());
  for (int64_t d = 0; d < self.dim(); ++d) {
    TORCH_CHECK(index.size(d) <= (src.dim() == 0 ? index.size(d) : src.size(d)),
                "Expected index ", index.sizes(), " to be smaller than src ", src.sizes(), " apart from dimension ", dim);
    TORCH_CHECK(d == dim || index.size(d) <= self.size(d), "Expected index ", index.sizes(), " to be smaller than self ",
                self.sizes(), " apart from dimension ", dim);
  }
  at::Tensor work = self.contiguous().clone();
  if (index.numel() > 0) {
    int64_t bound = self.size(dim);
    auto [lo, hi] = at::aminmax(index);
    TORCH_CHECK(lo.item<int64_t>() >= -bound && hi.item<int64_t>() < bound, "index out of range in self");
    at::Tensor idx = at::where(at::lt(index, 0), index + bound, index);
    at::Tensor lin = at::zeros(idx.sizes(), idx.options());
    for (int64_t d = 0; d < idx.dim(); ++d) {
      at::Tensor c = idx;
      if (d != dim) {
        std::vector<int64_t> shape(idx.dim(), 1);
        shape[d] = idx.size(d);
        c = at::arange(idx.size(d), idx.options()).view(shape);
      }
      lin = lin + c * work.stride(d);
    }
    lin = lin.reshape({-1});
    at::Tensor vals = src.dim() == 0 ? src.expand(idx.sizes())
                                     : src.as_strided(idx.sizes(), src.strides(), src.storage_offset());
    vals = vals.to(self.scalar_type()).reshape({-1});
    at::Tensor flat = work.view({-1});
    if (!include_self) flat.index_fill_(0, lin, 1);
    auto [sorted, order] = at::sort(lin, /*stable=*/true, 0, false);
    at::Tensor v = vals.index_select(0, order);
    int64_t n = sorted.numel();
    at::Tensor pos = at::arange(n, sorted.options());
    at::Tensor start = at::ones({n}, sorted.options().dtype(at::kBool));
    if (n > 1) start.slice(0, 1).copy_(at::ne(sorted.slice(0, 1), sorted.slice(0, 0, n - 1)));
    at::Tensor first = std::get<0>(at::cummax(at::where(start, pos, at::zeros_like(pos)), 0));
    at::Tensor rank = pos - first;
    int64_t passes = rank.max().item<int64_t>() + 1;
    for (int64_t r = 0; r < passes; ++r) {
      at::Tensor m = at::eq(rank, r);
      at::Tensor t = sorted.masked_select(m);
      flat.index_copy_(0, t, flat.index_select(0, t) * v.masked_select(m));
    }
  }
  at::native::resize_output(out, self.sizes());
  out.copy_(work);
  return true;
}

at::Tensor& scatter_add_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                            at::Tensor& out) {
  if (copy_self_if_no_index(self, index, out)) return out;
  if (!scatter_accumulate(self, dim, index, src, op::SEGREDUCE_SUM, true, out)) {
    on_cpu("aten::scatter_add", "out", self, dim, index, src, out);
  }
  return out;
}

at::Tensor& scatter_reduce_two_out(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                                   const at::Tensor& src, c10::string_view reduce, bool include_self,
                                   at::Tensor& out) {
  reject_dtype("scatter_reduce", self.scalar_type(), self.scalar_type() == at::kBool && reduce == "mean");
  if (copy_self_if_no_index(self, index, out)) return out;
  if (reduce == "prod" && complex_scatter_prod(self, dim, index, src, include_self, out)) return out;
  if (!scatter_accumulate(self, dim, index, src, reduce_code(reduce), include_self, out)) {
    on_cpu("aten::scatter_reduce", "two_out", self, dim, index, src, reduce, include_self, out);
  }
  return out;
}

at::Tensor& scatter_reduce_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& src,
                               c10::string_view reduce, at::Tensor& out) {
  if (copy_self_if_no_index(self, index, out)) return out;
  if (reduce == "multiply" && complex_scatter_prod(self, dim, index, src, true, out)) return out;
  if (!scatter_accumulate(self, dim, index, src, reduce_code(reduce), true, out)) {
    on_cpu("aten::scatter", "reduce_out", self, dim, index, src, reduce, out);
  }
  return out;
}

at::Tensor& scatter_value_reduce_out(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                                     const at::Scalar& value, c10::string_view reduce, at::Tensor& out) {
  at::Tensor src = at::scalar_tensor(value, self.options());
  if (copy_self_if_no_index(self, index, out)) return out;
  if (reduce == "multiply" && complex_scatter_prod(self, dim, index, src, true, out)) return out;
  if (!scatter_accumulate(self, dim, index, src, reduce_code(reduce), true, out)) {
    on_cpu("aten::scatter", "value_reduce_out", self, dim, index, value, reduce, out);
  }
  return out;
}

at::Tensor& index_add_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
                          const at::Scalar& alpha, at::Tensor& out) {
  bool unit = alpha.equal(1) || (source.scalar_type() == at::kBool && alpha.toBool());
  at::Tensor scaled = unit ? source : source.scalar_type() == at::kBool ? at::zeros_like(source) : source * alpha;
  if (!index_accumulate(self, dim, index, scaled, op::SEGREDUCE_SUM, true, out)) {
    on_cpu("aten::index_add", "out", self, dim, index, source, alpha, out);
  }
  return out;
}

at::Tensor& index_reduce_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, const at::Tensor& source,
                             c10::string_view reduce, bool include_self, at::Tensor& out) {
  TORCH_CHECK(reduce == "prod" || reduce == "mean" || reduce == "amax" || reduce == "amin",
              "index_reduce(): Expected reduce to be one of prod, mean, amax or amin but got ", reduce, ".");
  reject_dtype("index_reduce", self.scalar_type(), self.scalar_type() == at::kBool);
  if (copy_self_if_no_index(self, source, out)) return out;
  if (reduce == "prod" && at::isComplexType(self.scalar_type()) && self.dim() == 0 && is_vk(self)) {
    // (0-d complex: the CPU's kernels raise, its exclude-self initialisation first)
    TORCH_CHECK_NOT_IMPLEMENTED(include_self, "\"index_reduce_func_exclude_input_init\" not implemented for '",
                                self.scalar_type(), "'");
    TORCH_CHECK_NOT_IMPLEMENTED(false, "\"index_func_\" not implemented for '", self.scalar_type(), "'");
  }
  if (reduce == "prod" && at::isComplexType(self.scalar_type()) && index.dim() <= 1 && source.dim() == self.dim() &&
      source.dim() > 0 && is_vk(index)) {
    // (as a scatter: index along dim, expanded to source's shape; the CPU's
    // exclude-self initialisation has no complex kernel)
    TORCH_CHECK_NOT_IMPLEMENTED(include_self, "\"index_reduce_func_exclude_input_init\" not implemented for '",
                                self.scalar_type(), "'");
    int64_t d = at::maybe_wrap_dim(dim, self.dim());
    at::Tensor full = index_along(index.to(at::kLong).reshape({-1}), d, source.dim()).expand(source.sizes());
    if (complex_scatter_prod(self, d, full, source, include_self, out)) return out;
  }
  if (!index_accumulate(self, dim, index, source, reduce_code(reduce), include_self, out)) {
    on_cpu("aten::index_reduce", "out", self, dim, index, source, reduce, include_self, out);
  }
  return out;
}

struct BincountParams {
  uint64_t x, partial, counts;
  uint32_t n, bins, groups, pad;
};
static_assert(sizeof(BincountParams) == 40, "must match shaders/bincount.slang");
constexpr int64_t kCountBinsMax = 4096;  // MAX_BINS in shaders/bincount.slang

// The counts [bins] (int32) of the values of v (int32 or int64) in [0, bins),
// bins <= kCountBinsMax, by shaders/bincount.slang (M132); values outside
// are not counted.
at::Tensor count_bins(const at::Tensor& v_in, int64_t bins) {
  at::Tensor v = v_in.scalar_type() == at::kInt || v_in.scalar_type() == at::kLong ? v_in.reshape({-1}).contiguous()
                                                                                   : v_in.reshape({-1}).to(at::kInt);
  int64_t n = v.numel();
  at::Tensor counts = at::empty({bins}, v.options().dtype(at::kInt));
  // a workgroup per 16384 values, at most 256 (the second dispatch sums
  // the workgroups' counts per bin)
  uint32_t groups = static_cast<uint32_t>(std::clamp<int64_t>((n + 16383) / 16384, 1, 256));
  at::Tensor partial = at::empty({groups, bins}, v.options().dtype(at::kInt));
  BincountParams p{};
  p.x = gpu_address(v);
  p.partial = gpu_address(partial);
  p.counts = gpu_address(counts);
  p.n = static_cast<uint32_t>(n);
  p.bins = static_cast<uint32_t>(bins);
  p.groups = groups;
  std::string kernel = v.scalar_type() == at::kLong ? "bincount_i64" : "bincount_i32";
  dispatch(kernel, {0u}, p, groups);
  dispatch(kernel, {1u}, p, static_cast<uint32_t>((bins + 255) / 256));
  return counts;
}

at::Tensor bincount(const at::Tensor& self, const std::optional<at::Tensor>& weights, int64_t minlength) {
  TORCH_CHECK(minlength >= 0, "minlength should be >= 0");
  reject_dtype("bincount", self.scalar_type(), at::isFloatingType(self.scalar_type()) || self.scalar_type() == at::kBool);
  TORCH_CHECK(self.dim() == 1, "bincount only supports 1-d non-negative integral inputs.");
  bool has_w = weights.has_value() && weights->defined();
  at::ScalarType dtype = !has_w ? at::kLong : at::isFloatingType(weights->scalar_type()) ? weights->scalar_type()
                                                                                         : at::kDouble;
  if (!is_vk(self) || (has_w && !is_vk(*weights)) || accum_label(dtype) == nullptr) {
    return on_cpu("aten::bincount", "", self, weights, minlength)[0].toTensor();
  }
  TORCH_CHECK(!has_w || weights->sizes() == self.sizes(), "weights should be 1-d and have the same length as input");
  if (self.numel() == 0) {
    return at::zeros({minlength}, self.options().dtype(dtype));
  }
  at::Tensor bounds = at::stack({self.min(), self.max()}).to(at::kLong).cpu();
  TORCH_CHECK(bounds[0].item<int64_t>() >= 0, "bincount only supports 1-d non-negative integral inputs.");
  int64_t size = std::max(bounds[1].item<int64_t>() + 1, minlength);
  if (!has_w && size <= kCountBinsMax && self.numel() < (int64_t(1) << 31)) {
    return count_bins(self, size).to(at::kLong);
  }
  at::Tensor out = at::zeros({size}, self.options().dtype(dtype));
  at::Tensor values = has_w ? *weights : at::ones({self.numel()}, self.options().dtype(dtype));
  at::Tensor dst_view = out.as_strided({self.numel()}, {0});
  accumulate(dst_view, self.to(at::kLong), values, op::SEGREDUCE_SUM, true);
  return out;
}

at::Tensor& histc_out(const at::Tensor& self, int64_t bins, const at::Scalar& min, const at::Scalar& max,
                      at::Tensor& out) {
  TORCH_CHECK(bins > 0, "torch.histogram(): bins must be > 0, but got ", bins, " for dimension 0");  // (the CPU's message)
  TORCH_CHECK(self.dtype() == out.dtype(), "torch.histogram: input tensor and hist tensor should have the same dtype, "
              "but got input ", self.dtype(), " and hist ", out.dtype());  // (as the CPU)
  at::ScalarType t = self.scalar_type();
  if (is_vk(self) && !at::isFloatingType(t)) {
    // (the CPU's range checks, then its dtype error: it bins floating types only;
    // vk follows it, though CUDA bins integers too)
    double lo = min.toDouble(), hi = max.toDouble();
    TORCH_CHECK(std::isfinite(lo) && std::isfinite(hi), "torch.histc: range of [", lo, ", ", hi, "] is not finite");
    TORCH_CHECK(lo <= hi, "torch.histc: max must be larger than min");
    TORCH_CHECK_NOT_IMPLEMENTED(false, "\"histogram_cpu\" not implemented for '", t, "'");
  }
  if (!is_vk(self) || !is_vk(out) || !at::isFloatingType(t) || accum_label(t) == nullptr) {
    on_cpu("aten::histc", "out", self, bins, min, max, out);
    return out;
  }
  double lo = min.toDouble(), hi = max.toDouble();
  if (lo == hi && self.numel() > 0) {
    at::Tensor bounds = at::stack({self.min(), self.max()}).cpu().to(at::kDouble);
    lo = bounds[0].item<double>();
    hi = bounds[1].item<double>();
  }
  if (lo == hi) {
    lo -= 1;
    hi += 1;
  }
  TORCH_CHECK(std::isfinite(lo) && std::isfinite(hi), "torch.histc: range of [", lo, ", ", hi, "] is not finite");
  TORCH_CHECK(lo < hi, "torch.histc: max must be larger than min");
  at::native::resize_output(out, {bins});
  out.zero_();
  if (self.numel() == 0) {
    return out;
  }
  // The CPU's bin (its histc kernel's linear interpolation): x in
  // [lo, hi] goes in bin trunc((x - lo) * bins / (hi - lo)), in x's dtype
  // and in that order (elementwise ops round as the CPU's: M132), and
  // x == hi in the last.
  at::Tensor x = self.reshape({-1});
  at::Tensor first = at::scalar_tensor(lo, self.options()), last = at::scalar_tensor(hi, self.options());
  at::Tensor bucket = at::div(at::mul(at::sub(x, first), static_cast<double>(bins)), at::sub(last, first)).to(at::kLong);
  bucket = at::clamp_max(bucket, bins - 1);
  at::Tensor keep = at::logical_and(at::ge(x, first), at::le(x, last));
  // counted without a sort where the counts are exact in out's dtype (the
  // CPU adds ones in it)
  int64_t exact = t == at::kDouble ? (int64_t(1) << 53) : t == at::kFloat ? (int64_t(1) << 24) : 0;
  if (bins <= kCountBinsMax && x.numel() <= exact) {
    out.copy_(count_bins(at::where(keep, bucket, at::full_like(bucket, -1)), bins));
    return out;
  }
  at::Tensor offsets = at::masked_select(bucket, keep) * out.stride(0);  // (elements apart in out)
  at::Tensor dst_view = out.as_strided({offsets.numel()}, {0});
  accumulate(dst_view, offsets, at::ones({offsets.numel()}, out.options()), op::SEGREDUCE_SUM, true);
  return out;
}

at::Tensor histc(const at::Tensor& self, int64_t bins, const at::Scalar& min, const at::Scalar& max) {
  at::Tensor out = at::empty({0}, self.options());
  return histc_out(self, bins, min, max, out);
}


// ---------------------------------------------------------------- nonzero, masked_select, masked_scatter_

struct CompactParams {
  uint64_t mask, counts, out;
  uint32_t n, ndim, tiles, groups;
  uint32_t size[8];
};
static_assert(sizeof(CompactParams) == 72, "must match shaders/compact.slang");

at::Tensor& nonzero_out(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(self.device() == out.device(), "Expected all tensors to be on the same device, but found at least two "
              "devices, ", self.device(), " and ", out.device(), "!");
  TORCH_CHECK(out.scalar_type() == at::kLong, "nonzero: Expected out tensor to have scalar type Long but got scalar type",
              out.scalar_type());  // (sic: the CPU's message)
  if (!is_vk(self) || !is_vk(out)) {
    on_cpu("aten::nonzero", "out", self, out);
    return out;
  }
  if (self.dim() > 8) {
    // (more dims than the kernel takes: the flat positions, unravelled)
    at::Tensor lin = at::nonzero(self.reshape({-1})).select(1, 0);
    std::vector<at::Tensor> coords(self.dim());
    for (int64_t d = self.dim() - 1; d >= 0; --d) {
      coords[d] = at::remainder(lin, self.size(d));
      lin = at::div(lin, self.size(d), "floor");
    }
    at::Tensor r = at::stack(coords, 1);
    at::native::resize_output(out, r.sizes());
    out.copy_(r);
    return out;
  }
  int64_t ndim = self.dim();
  // (a cast to bool is x != 0, for every dtype: uint8 masks too)
  at::Tensor mask = self.to(at::kBool).contiguous().reshape({-1});
  TORCH_CHECK(mask.numel() < kKernelOffsets, "torch_vulkan: nonzero of more than 2^31 elements");
  if (mask.numel() == 0) {
    at::native::resize_output(out, {0, ndim});
    return out;
  }
  // Each tile's count, their prefix and total, then each tile writes its
  // elements' coordinates in order (shaders/compact.slang, M136).
  constexpr int64_t kTile = 4096;  // TILE in shaders/compact.slang
  int64_t tiles = (mask.numel() + kTile - 1) / kTile;
  at::Tensor counts = at::empty({tiles + 1}, mask.options().dtype(at::kInt));
  CompactParams p{};
  p.mask = gpu_address(mask);
  p.counts = gpu_address(counts);
  p.n = static_cast<uint32_t>(mask.numel());
  p.ndim = static_cast<uint32_t>(ndim);
  p.tiles = static_cast<uint32_t>(tiles);
  p.groups = static_cast<uint32_t>(std::min<int64_t>(tiles, 65535));
  for (int64_t d = 0; d < ndim; ++d) {
    p.size[d] = static_cast<uint32_t>(self.size(d));
  }
  dispatch("compact", {0u}, p, p.groups);
  dispatch("compact", {1u}, p, 1u);
  int64_t count = static_cast<uint32_t>(counts[tiles].item<int32_t>());
  at::native::resize_output(out, {count, ndim});
  if (count == 0 || ndim == 0) {
    return out;
  }
  TORCH_CHECK(count * ndim < kKernelOffsets, "torch_vulkan: nonzero of 2^31 coordinates or more");
  // The kernel writes rows contiguously; use a temporary if out is strided.
  at::Tensor target = out.is_contiguous() ? out : at::empty({count, ndim}, out.options());
  p.out = gpu_address_out(target);
  dispatch("compact", {2u}, p, p.groups);
  if (!target.is_same(out)) {
    out.copy_(target);
  }
  return out;
}

at::Tensor nonzero_vk(const at::Tensor& self) {
  at::Tensor out = at::empty({0}, self.options().dtype(at::kLong));
  return nonzero_out(self, out);
}

at::Tensor nonzero_static(const at::Tensor& self, int64_t size, int64_t fill_value) {
  TORCH_CHECK(size >= 0, "nonzero_static: 'size' must be an non-negative integer");
  at::Tensor all = nonzero_vk(self);
  // Column-major, as PyTorch's meta kernel says for devices other than the CPU.
  at::Tensor out = at::full({self.dim(), size}, fill_value, self.options().dtype(at::kLong)).t();
  int64_t n = std::min(size, all.size(0));
  if (n > 0) {
    out.narrow(0, 0, n).copy_(all.narrow(0, 0, n));
  }
  return out;
}

at::Tensor& nonzero_static_out(const at::Tensor& self, int64_t size, int64_t fill_value, at::Tensor& out) {
  TORCH_CHECK(size >= 0, "nonzero_static: 'size' must be an non-negative integer");
  TORCH_CHECK(out.scalar_type() == at::kLong,
              "nonzero_static: Expected out tensor to have scalar type Long but got scalar type", out.scalar_type());
  TORCH_CHECK(self.device() == out.device(), "Expected all tensors to be on the same device, but found at least two "
              "devices, ", self.device(), " and ", out.device(), "!");
  at::Tensor r = vk::nonzero_static(self, size, fill_value);
  at::native::resize_output(out, r.sizes());
  out.copy_(r);
  return out;
}

at::Tensor count_nonzero(const at::Tensor& self, at::IntArrayRef dims) {
  return at::sum(at::ne(self, 0), dims, false, at::kLong);
}

at::Tensor& masked_select_out(const at::Tensor& self, const at::Tensor& mask, at::Tensor& out) {
  at::assert_no_internal_overlap(out);  // (as the CPU)
  at::assert_no_overlap(out, self);
  at::assert_no_overlap(out, mask);
  TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_select: expected BoolTensor for mask");
  bool ok = movable(self) && is_vk(mask) && is_vk(out) && out.scalar_type() == self.scalar_type() &&
            (mask.scalar_type() == at::kBool || mask.scalar_type() == at::kByte);
  if (!ok) {
    on_cpu("aten::masked_select", "out", self, mask, out);
    return out;
  }
  std::vector<int64_t> shape = at::infer_size(self.sizes(), mask.sizes());
  at::Tensor positions = nonzero_vk(mask.expand(shape).reshape({-1})).reshape({-1});
  return index_select_out(self.expand(shape).reshape({-1}), 0, positions, out);
}

at::Tensor masked_select(const at::Tensor& self, const at::Tensor& mask) {
  at::Tensor out = at::empty({0}, self.options());
  return masked_select_out(self, mask, out);
}

at::Tensor& masked_scatter_(at::Tensor& self, const at::Tensor& mask, const at::Tensor& source) {
  at::assert_no_internal_overlap(self);
  TORCH_CHECK(self.scalar_type() == source.scalar_type(), "masked_scatter: expected self and source to have same dtypes but got",
              self.scalar_type(), " and ", source.scalar_type());  // (sic: the CPU's message)
  TORCH_CHECK(mask.scalar_type() == at::kBool, "masked_scatter_ only supports boolean masks, but got mask with dtype ",
              mask.scalar_type());
  bool ok = movable(self) && is_vk(mask) && is_vk(source) && mask.scalar_type() == at::kBool &&
            source.scalar_type() == self.scalar_type();
  if (!ok) {
    on_cpu("aten::masked_scatter_", "", self, mask, source);
    return self;
  }
  at::Tensor positions = nonzero_vk(mask.expand(self.sizes()).reshape({-1})).reshape({-1});
  int64_t count = positions.numel();
  TORCH_CHECK(source.numel() >= count, "masked_scatter: expected source to have at least ", count,
              " elements, but it has ", source.numel());
  if (count == 0) {
    return self;
  }
  at::Tensor offsets = linear_to_offsets(positions, self);
  at::Tensor dst_view = self.as_strided({count}, {0}, self.storage_offset());
  scatter(dst_view, source.reshape({-1}).narrow(0, 0, count), offsets);
  return self;
}

// ---------------------------------------------------------------- cat, flip, roll, padding

at::Tensor& cat_out(const at::ITensorListRef& tensors, int64_t dim, at::Tensor& out) {
  std::vector<at::Tensor> all(tensors.begin(), tensors.end());
  at::assert_no_internal_overlap(out);  // (as the CPU)
  for (const at::Tensor& t : all) {
    at::assert_no_overlap(out, t);
  }
  if (!all.empty()) {
    // (a TypeError, as on the CPU)
    TORCH_CHECK_TYPE(at::canCast(at::native::result_type(all), out.scalar_type()),
                     "torch.cat(): input types can't be cast to the desired output type ", out.scalar_type());
  }
  std::vector<at::Tensor> inputs;
  for (const at::Tensor& t : tensors) {
    if (!(t.dim() == 1 && t.size(0) == 0)) {  // legacy: 1-D empty tensors are skipped
      inputs.push_back(t);
    }
  }
  bool ok = is_vk(out);
  for (const at::Tensor& t : inputs) {
    ok = ok && is_vk(t);
  }
  if (!ok) {
    std::vector<at::Tensor> all(tensors.begin(), tensors.end());
    on_cpu("aten::cat", "out", all, dim, out);
    return out;
  }
  if (inputs.empty()) {
    at::native::resize_output(out, {0});
    return out;
  }
  dim = at::maybe_wrap_dim(dim, inputs[0].dim());
  std::vector<int64_t> shape = inputs[0].sizes().vec();
  int64_t total = 0;
  for (const at::Tensor& t : inputs) {
    TORCH_CHECK(t.dim() == inputs[0].dim(), "Tensors must have same number of dimensions");
    for (int64_t d = 0; d < t.dim(); ++d) {
      TORCH_CHECK(d == dim || t.size(d) == shape[d], "Sizes of tensors must match except in dimension ", dim);
    }
    total += t.size(dim);
  }
  shape[dim] = total;
  // (as the CPU: a resized out takes the inputs' memory format when they share
  // one, else the contiguous one; an out of the right shape keeps its own)
  at::MemoryFormat format = inputs[0].suggest_memory_format();
  for (const at::Tensor& t : inputs) {
    if (t.suggest_memory_format() != format) format = at::MemoryFormat::Contiguous;
  }
  bool resized = out.sizes() != at::IntArrayRef(shape);
  at::native::resize_output(out, shape);
  if (resized && format != at::MemoryFormat::Contiguous) {
    out.resize_(shape, format);
  }
  int64_t offset = 0;
  for (const at::Tensor& t : inputs) {
    if (t.numel() > 0) {
      out.narrow(dim, offset, t.size(dim)).copy_(t);
    }
    offset += t.size(dim);
  }
  return out;
}

// Indices 0..n-1 (int64, on the device of `like`).
at::Tensor iota(int64_t n, const at::Tensor& like) {
  return at::arange(n, like.options().dtype(at::kLong));
}

// out = self gathered with index tensors along `dims` (each 1-D, the size of
// that dim, viewed along it).
at::Tensor gather_dims(const at::Tensor& self, at::IntArrayRef out_shape, const std::vector<int64_t>& dims,
                       const std::vector<at::Tensor>& indices) {
  at::Tensor out = at::empty(out_shape, self.options());
  std::vector<int64_t> strides = self.strides().vec();
  std::vector<IndexTerm> terms;
  for (size_t k = 0; k < dims.size(); ++k) {
    strides[dims[k]] = 0;
    terms.push_back({index_along(indices[k], dims[k], self.dim()), self.size(dims[k]), self.stride(dims[k])});
  }
  at::Tensor src_view = self.as_strided(out_shape, strides, self.storage_offset());
  gather(out, src_view, index_offsets(out_shape, terms, self.options()));
  return out;
}

// One strided copy reading self backwards along the flipped dims
// (copy_reversed: a direct index computation, no table of offsets), into a
// result laid out as self (the CPU's empty_like with the preserved format).
at::Tensor flip(const at::Tensor& self, at::IntArrayRef dims) {
  if (!movable(self)) {
    return on_cpu("aten::flip", "", self, dims)[0].toTensor();
  }
  at::dim_list_to_bitset(dims, std::max<int64_t>(self.dim(), 1));  // (rejects repeated and out-of-range dims)
  at::Tensor out = at::empty_like(self, at::MemoryFormat::Preserve);
  std::vector<int64_t> flipped;
  for (int64_t d : dims) {
    int64_t w = at::maybe_wrap_dim(d, std::max<int64_t>(self.dim(), 1));
    if (self.dim() > 0 && self.size(w) > 1 && self.stride(w) != 0) {
      flipped.push_back(w);
    }
  }
  copy_reversed(out, self, flipped);
  return out;
}

at::Tensor roll_vk(const at::Tensor& self, at::IntArrayRef shifts, at::IntArrayRef dims) {
  TORCH_CHECK(!shifts.empty(), "`shifts` required");
  if (!movable(self)) {
    return on_cpu("aten::roll", "", self, shifts, dims)[0].toTensor();
  }
  if (dims.empty()) {
    TORCH_CHECK(shifts.size() == 1, "`shifts` required");
    return roll_vk(self.reshape({-1}), shifts, {0}).view(self.sizes());
  }
  TORCH_CHECK(shifts.size() == dims.size(), "shifts and dimensions must align. shifts: ", shifts.size(),
              ", dims:", dims.size());
  if (self.numel() == 0) {
    return self.clone(at::MemoryFormat::Contiguous);
  }
  // Repeated dims compose: accumulate each dim's total shift.
  std::vector<int64_t> rolled, amount;
  for (size_t k = 0; k < dims.size(); ++k) {
    int64_t w = at::maybe_wrap_dim(dims[k], self.dim());
    auto it = std::find(rolled.begin(), rolled.end(), w);
    if (it == rolled.end()) {
      rolled.push_back(w);
      amount.push_back(shifts[k]);
    } else {
      amount[it - rolled.begin()] += shifts[k];
    }
  }
  std::vector<at::Tensor> indices;
  for (size_t k = 0; k < rolled.size(); ++k) {
    int64_t n = self.size(rolled[k]);
    int64_t s = ((amount[k] % n) + n) % n;
    // out[i] = self[(i - s) mod n] = self[(i + n - s) mod n]
    indices.push_back(at::remainder(at::arange(n - s, 2 * n - s, self.options().dtype(at::kLong)), n));
  }
  return gather_dims(self, self.sizes(), rolled, indices);
}

// Padding of the last pad.size() / 2 dims (pad pairs start at the last dim)
// by reflection or replication, as one gather.
// (PyTorch 2.15's shared padding checks, Padding.h's pad_shape_check, with
// its messages)
void pad_shape_check(const at::Tensor& self, at::IntArrayRef pad, int64_t k, bool reflect) {
  TORCH_CHECK(static_cast<int64_t>(pad.size()) == 2 * k, "padding size is expected to be ", 2 * k, ", but got: ",
              pad.size());
  bool batch = self.dim() == k + 2, valid = batch || self.dim() == k + 1;
  for (int64_t d = batch ? 1 : 0; valid && d < self.dim(); ++d) {  // (only a batch can be empty)
    valid = self.size(d) != 0;
  }
  TORCH_CHECK(valid, "Expected ", k + 1, "D or ", k + 2, "D (batch mode) tensor with possibly 0 batch size and other "
              "non-zero dimensions for input, but got: ", self.sizes());
  int64_t ndim = self.dim();
  if (reflect) {
    for (int64_t j = 0; j < k; ++j) {
      int64_t d = ndim - 1 - j;
      TORCH_CHECK(pad[2 * j] < self.size(d) && pad[2 * j + 1] < self.size(d), "Argument #", 4 + 2 * j,
                  ": Padding size should be less than the corresponding input dimension, but got: padding (",
                  pad[2 * j], ", ", pad[2 * j + 1], ") at dimension ", d, " of input ", self.sizes());
    }
  }
  std::vector<int64_t> in(k), out(k);
  bool ok = true;
  for (int64_t j = 0; j < k; ++j) {
    int64_t d = ndim - 1 - j;
    in[k - 1 - j] = self.size(d);
    out[k - 1 - j] = self.size(d) + pad[2 * j] + pad[2 * j + 1];
    ok = ok && out[k - 1 - j] >= 1;
  }
  if (k == 1) {
    TORCH_CHECK(ok, "input (W: ", in[0], ") is too small. Calculated output W: ", out[0]);
  } else if (k == 2) {
    TORCH_CHECK(ok, "Calculated output H: ", out[0], " W: ", out[1], " must be >= 1 in every dimension (input H: ",
                in[0], ", W: ", in[1], ")");
  } else {
    TORCH_CHECK(ok, "Calculated output D: ", out[0], " H: ", out[1], " W: ", out[2],
                " must be >= 1 in every dimension (input D: ", in[0], ", H: ", in[1], ", W: ", in[2], ")");
  }
}

at::Tensor& pad_out(const at::Tensor& self, at::IntArrayRef pad, bool reflect, const char* name, at::Tensor& out) {
  int64_t k = static_cast<int64_t>(pad.size()) / 2;
  pad_shape_check(self, pad, k, reflect);
  std::vector<int64_t> shape = self.sizes().vec();
  std::vector<int64_t> dims;
  std::vector<at::Tensor> indices;
  for (int64_t j = 0; j < k; ++j) {
    int64_t d = self.dim() - 1 - j;
    int64_t left = pad[2 * j], right = pad[2 * j + 1], n = self.size(d);
    int64_t len = n + left + right;
    at::Tensor i = at::arange(-left, n + right, self.options().dtype(at::kLong));
    if (reflect) {
      i = (n - 1) - at::abs((n - 1) - at::abs(i));  // reflect at both ends (pad < n)
    } else {
      i = at::clamp(i, 0, n - 1);
    }
    shape[d] = len;
    dims.push_back(d);
    indices.push_back(i);
  }
  at::Tensor result = gather_dims(self, shape, dims, indices);
  // (as the CPU's: the output takes the input's memory format)
  at::native::resize_output(out, shape);
  if (self.suggest_memory_format() != at::MemoryFormat::Contiguous) {
    out.resize_(shape, self.suggest_memory_format());
  }
  out.copy_(result);
  return out;
}

template <size_t K, bool Reflect>
at::Tensor& pad_kernel_out(const at::Tensor& self, at::IntArrayRef pad, at::Tensor& out) {
  static const std::string names[] = {"reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
                                      "replication_pad1d", "replication_pad2d", "replication_pad3d"};
  const std::string& name = names[(Reflect ? 0 : 3) + K - 1];
  TORCH_CHECK(pad.size() == 2 * K, "padding size is expected to be ", 2 * K, ", but got: ", pad.size());
  reject_dtype(name.c_str(), self.scalar_type(), self.scalar_type() == at::kBool);
  if (!movable(self) || !is_vk(out) || out.scalar_type() != self.scalar_type()) {
    on_cpu(("aten::" + name).c_str(), "out", self, pad, out);
    return out;
  }
  return pad_out(self, pad, Reflect, name.c_str(), out);
}

// reflection_pad2d is not structured, so its functional form needs a kernel too.
at::Tensor reflection_pad2d(const at::Tensor& self, at::IntArrayRef pad) {
  at::Tensor out = at::empty({0}, self.options());
  return pad_kernel_out<2, true>(self, pad, out);
}

at::Tensor channel_shuffle(const at::Tensor& self, int64_t groups) {
  TORCH_CHECK(self.dim() > 2 && groups > 0 && self.size(1) % groups == 0,
              "channel_shuffle expects input with > 2 dims and channels divisible by groups");
  std::vector<int64_t> shape = self.sizes().vec();
  std::vector<int64_t> split = {shape[0], groups, shape[1] / groups};
  split.insert(split.end(), shape.begin() + 2, shape.end());
  return self.reshape(split).transpose(1, 2).contiguous().reshape(shape);
}

// ---------------------------------------------------------------- arange, linspace, logspace, eye

// The dtype the iota kernel computes `dtype` in (small types go through a cast).
at::ScalarType iota_dtype(at::ScalarType dtype) {
  if (dtype == at::kHalf && has_feature(kFeatureFloat16)) {
    return at::kHalf;
  }
  if (dtype == at::kFloat || dtype == at::kDouble || dtype == at::kInt || dtype == at::kLong) {
    return dtype == at::kDouble && !has_feature(kFeatureFloat64) ? at::kFloat : dtype;
  }
  return at::isFloatingType(dtype) ? at::kFloat : at::kLong;
}

at::Tensor& arange_out(const at::Scalar& start, const at::Scalar& end, const at::Scalar& step, at::Tensor& out) {
  at::ScalarType dtype = out.scalar_type();
  bool floating = at::isFloatingType(dtype);
  if (!is_vk(out) || at::isComplexType(dtype) || dtype == at::kBool) {
    on_cpu("aten::arange", "start_out", start, end, step, out);
    return out;
  }
  double xstart = start.toDouble(), xend = end.toDouble(), xstep = step.toDouble();
  TORCH_CHECK(xstep != 0, "step must be nonzero");
  TORCH_CHECK(std::isfinite(xstart) && std::isfinite(xend), "unsupported range: ", xstart, " -> ", xend);
  TORCH_CHECK((xstep > 0 && xend >= xstart) || (xstep < 0 && xend <= xstart),
              "upper bound and lower bound inconsistent with step sign");
  // Integer arguments count in integers; any float argument makes the CPU
  // count in double (arange(3.1, dtype=int64) has 4 elements), while the
  // elements themselves are trunc(start) + i * trunc(step).
  bool integral_args = !start.isFloatingPoint() && !end.isFloatingPoint() && !step.isFloatingPoint();
  double size_d;
  if (floating || !integral_args) {
    size_d = std::ceil((xend - xstart) / xstep);
  } else {
    // In int64, as the CPU: in double, (end - start) / step can round up past an integer.
    int64_t a = start.toLong(), b = end.toLong(), d = step.toLong();
    size_d = static_cast<double>((b - a + d - (d > 0 ? 1 : -1)) / d);
  }
  TORCH_CHECK(size_d >= 0 && size_d <= static_cast<double>(std::numeric_limits<int64_t>::max()),
              "invalid size, possible overflow?");
  int64_t size = static_cast<int64_t>(size_d);
  if (out.numel() != size) {  // (the CPU's warning and resize)
    if (out.numel() > 0) {
      TORCH_WARN("The number of elements in the out tensor of shape ", out.sizes(), " is ", out.numel(),
                 " which does not match the computed number of elements ", size, ". Note that this may occur as a "
                 "result of rounding error. The out tensor will be resized to a tensor of shape (", size, ",).");
    }
    out.resize_({size});
  }
  at::ScalarType compute = iota_dtype(dtype);
  std::string kernel = std::string("iota_") + storage_label(compute);
  with_output(out, compute, [&](const at::Tensor& target) {
    launch_strided(kernel.c_str(), {op::IOTA_ARANGE}, target, nullptr, nullptr, {start, step});
  });
  return out;
}

// torch.range (deprecated; end inclusive), with the CPU's checks.
at::Tensor& range_out(const at::Scalar& start, const at::Scalar& end, const at::Scalar& step, at::Tensor& out) {
  at::ScalarType dtype = out.scalar_type();
  if (!is_vk(out) || at::isComplexType(dtype) || dtype == at::kBool) {
    on_cpu("aten::range", "out", start, end, step, out);
    return out;
  }
  double xstart = start.toDouble(), xend = end.toDouble(), xstep = step.toDouble();
  TORCH_CHECK(xstep > 0 || xstep < 0, "step must be nonzero");
  TORCH_CHECK(std::isfinite(xstart) && std::isfinite(xend), "unsupported range: ", xstart, " -> ", xend);
  TORCH_CHECK((xstep > 0 && xend >= xstart) || (xstep < 0 && xend <= xstart),
              "upper bound and larger bound inconsistent with step sign");
  int64_t size = static_cast<int64_t>((xend - xstart) / xstep + 1);
  if (out.numel() != size) {
    out.resize_({size});
  }
  at::ScalarType compute = iota_dtype(dtype);
  std::string kernel = std::string("iota_") + storage_label(compute);
  with_output(out, compute, [&](const at::Tensor& target) {
    launch_strided(kernel.c_str(), {op::IOTA_ARANGE}, target, nullptr, nullptr, {start, step});
  });
  return out;
}

at::Tensor& linspace_out(const at::Scalar& start, const at::Scalar& end, int64_t steps, at::Tensor& out) {
  at::assert_no_internal_overlap(out);
  TORCH_CHECK(steps >= 0, "number of steps must be non-negative");
  at::ScalarType dtype = out.scalar_type();
  if (dtype == at::kBool && is_vk(out)) {
    // (the CPU: no bool kernel, but 0 or 1 steps need none)
    TORCH_CHECK_NOT_IMPLEMENTED(steps <= 1, "\"linspace_cpu\" not implemented for 'Bool'");
    if (out.numel() != steps) at::native::resize_output(out, {steps});
    if (steps == 1) out.fill_(start.toDouble() != 0);
    return out;
  }
  if (is_vk(out) && at::isComplexType(dtype) && storage_label(c10::toRealValueType(dtype)) != nullptr) {
    // (the real and imaginary parts each a linspace: the CPU's complex
    // step and halfway formula are componentwise)
    if (out.numel() != steps) at::native::resize_output(out, {steps});
    if (steps == 0) return out;
    at::Tensor parts = at::view_as_real(out);
    at::Tensor re = parts.select(-1, 0), im = parts.select(-1, 1);
    c10::complex<double> s = start.toComplexDouble(), e = end.toComplexDouble();
    linspace_out(s.real(), e.real(), steps, re);
    linspace_out(s.imag(), e.imag(), steps, im);
    return out;
  }
  if (!is_vk(out) || at::isComplexType(dtype) || dtype == at::kBool) {
    on_cpu("aten::linspace", "out", start, end, steps, out);
    return out;
  }
  if (out.numel() != steps) {
    at::native::resize_output(out, {steps});
  }
  if (steps == 0) {
    return out;
  }
  if (steps == 1) {
    out.fill_(start);
    return out;
  }
  // Floating types compute in their own precision, integers in double, as on the CPU.
  at::ScalarType compute = at::isFloatingType(dtype) ? iota_dtype(dtype) : iota_dtype(at::kDouble);
  double s = start.toDouble(), e = end.toDouble(), step;
  if (!at::isFloatingType(dtype)) {
    // Integer types convert the endpoints first (uint8: -3 -> 253), as on the CPU.
    s = at::scalar_tensor(start, at::TensorOptions().dtype(dtype)).item<double>();
    e = at::scalar_tensor(end, at::TensorOptions().dtype(dtype)).item<double>();
  }
  if (dtype == at::kHalf || dtype == at::kBFloat16) {
    // As PyTorch's CPU kernel (2.15 on): the endpoints rounded to the dtype,
    // the step and each element in float32, rounded to the dtype once.
    auto round = [&](double x) {
      return dtype == at::kHalf ? static_cast<float>(c10::Half(static_cast<float>(x)))
                                : static_cast<float>(c10::BFloat16(static_cast<float>(x)));
    };
    float fs = round(s), fe = round(e);
    s = fs;
    e = fe;
    step = (fe - fs) / static_cast<float>(steps - 1);
  } else if (compute == at::kFloat) {
    float fs = static_cast<float>(s), fe = static_cast<float>(e);
    step = (fe - fs) / static_cast<float>(steps - 1);
  } else {
    step = (e - s) / static_cast<double>(steps - 1);
  }
  std::string kernel = std::string("iota_") + storage_label(compute);
  with_output(out, compute, [&](const at::Tensor& target) {
    launch_strided(kernel.c_str(), {op::IOTA_LINSPACE}, target, nullptr, nullptr, {s, e, step});
  });
  return out;
}

at::Tensor& logspace_out(const at::Scalar& start, const at::Scalar& end, int64_t steps, double base, at::Tensor& out) {
  at::assert_no_internal_overlap(out);
  at::ScalarType dtype = out.scalar_type();
  if (dtype == at::kBool && is_vk(out)) {
    TORCH_CHECK_NOT_IMPLEMENTED(steps <= 1, "\"logspace_cpu\" not implemented for 'Bool'");
    if (out.numel() != steps) at::native::resize_output(out, {steps});
    if (steps == 1) out.fill_(std::pow(base, start.toDouble()) != 0);
    return out;
  }
  bool complex = at::isComplexType(dtype) && dtype_label(dtype) != nullptr;  // (complex32 stays the CPU's)
  if (!is_vk(out) || (at::isComplexType(dtype) && !complex) || dtype == at::kBool) {
    on_cpu("aten::logspace", "out", start, end, steps, base, out);
    return out;
  }
  // Exponents in float32 for the 16-bit types (pow has no 16-bit kernel);
  // complex ones from the complex linspace, base^z as the CPU's std::pow.
  at::ScalarType compute = complex ? dtype
                           : at::isFloatingType(dtype) && at::elementSize(dtype) > 2 ? iota_dtype(dtype)
                           : at::isFloatingType(dtype)                         ? at::kFloat
                                                                               : iota_dtype(at::kDouble);
  at::Tensor exponents = at::empty({0}, out.options().dtype(compute));
  if (at::isIntegralType(dtype, false)) {
    // As the CPU: start and end truncated to integers, exponents between them in double.
    linspace_out(start.toLong(), end.toLong(), steps, exponents);
  } else {
    linspace_out(start, end, steps, exponents);
  }
  if (out.numel() != steps) {  // (as the CPU: an out= with steps elements keeps its shape)
    at::native::resize_output(out, {steps});
  }
  out.copy_(at::pow(base, exponents).view(out.sizes()));
  return out;
}

at::Tensor& eye_m_out(int64_t n, int64_t m, at::Tensor& out) {
  TORCH_CHECK(n >= 0, "n must be greater or equal to 0, got ", n);
  TORCH_CHECK(m >= 0, "m must be greater or equal to 0, got ", m);
  if (!movable(out)) {
    on_cpu("aten::eye", "m_out", n, m, out);
    return out;
  }
  at::native::resize_output(out, {n, m});
  out.zero_();
  if (std::min(n, m) > 0) {
    out.diagonal().fill_(1);
  }
  return out;
}

at::Tensor& eye_out(int64_t n, at::Tensor& out) {
  return eye_m_out(n, n, out);
}

// ---------------------------------------------------------------- equal, isin

bool equal(const at::Tensor& self, const at::Tensor& other) {
  at::ScalarType t = self.scalar_type();
  if (is_vk(self) && is_vk(other) && t == other.scalar_type() &&
      (t == at::kUInt16 || t == at::kUInt32 || t == at::kUInt64)) {
    // (equal integers have equal bits: compared as the signed type of their width)
    at::ScalarType s = t == at::kUInt16 ? at::kShort : t == at::kUInt32 ? at::kInt : at::kLong;
    return vk::equal(self.view(s), other.view(s));
  }
  bool small_int = t == at::kChar || t == at::kByte || t == at::kShort;
  if (is_vk(self) && is_vk(other) && (at::isReducedFloatingType(t) || small_int) && t == other.scalar_type() &&
      storage_label(t) != nullptr) {
    // (16-bit floats compared as float32, small integers as int32: widening keeps them exact)
    at::ScalarType wide = small_int ? at::kInt : at::kFloat;
    return vk::equal(self.to(wide), other.to(wide));
  }
  if (!is_vk(self) || !is_vk(other) || dtype_label(self.scalar_type()) == nullptr ||
      dtype_label(other.scalar_type()) == nullptr) {
    return on_cpu("aten::equal", "", self, other)[0].toBool();
  }
  if (self.sizes() != other.sizes()) {
    return false;
  }
  return self.numel() == 0 || at::eq(self, other).all().item<bool>();
}

at::Tensor& isin_out(const at::Tensor& elements, const at::Tensor& test, bool assume_unique, bool invert,
                     at::Tensor& out) {
  TORCH_CHECK(elements.device() == test.device(), "Expected all tensors to be on the same device, but found at "
              "least two devices, ", elements.device(), " and ", test.device(), "!");
  // Broadcast comparison: fine for moderate sizes (a sort-based method comes with M10).
  at::ScalarType common = at::result_type(elements, test);
  if (is_vk(elements) && is_vk(test) && (elements.scalar_type() != common || test.scalar_type() != common)) {
    return isin_out(elements.to(common), test.to(common), assume_unique, invert, out);
  }
  bool small = elements.numel() * std::max<int64_t>(test.numel(), 1) <= (int64_t(1) << 24);
  if (!is_vk(elements) || !is_vk(test) || !is_vk(out) || !small || dtype_label(elements.scalar_type()) == nullptr ||
      dtype_label(test.scalar_type()) == nullptr) {
    on_cpu("aten::isin", "Tensor_Tensor_out", elements, test, assume_unique, invert, out);
    return out;
  }
  at::native::resize_output(out, elements.sizes());
  at::Tensor hit = at::eq(elements.unsqueeze(-1), test.reshape({-1})).any(-1);
  out.copy_(invert ? at::logical_not(hit) : hit);
  return out;
}

}  // namespace

at::Tensor sum_rows_by_sorted_group(const at::Tensor& vals, const at::Tensor& group, const at::Tensor& order,
                                    int64_t groups) {
  int64_t n = vals.size(0), width = vals.size(1);
  if (accum_label(vals.scalar_type()) == nullptr || !is_vk(vals) || n * width >= kKernelOffsets ||
      groups * width >= kKernelOffsets || width == 0) {
    return at::zeros({groups, width}, vals.options()).index_add_(0, group.index_select(0, order.to(at::kLong)),
                                                                 vals.index_select(0, order.to(at::kLong)));
  }
  at::Tensor result = at::zeros({groups, width}, vals.options());
  if (n == 0) return result;
  at::Tensor v = vals.contiguous();
  at::Tensor offs = at::mul(group, width).reshape({1, n}).contiguous();
  at::Tensor ord = order.to(at::kInt).contiguous();
  SegReduceParams p{};
  p.dst = gpu_address_out(result);
  p.offs = gpu_address(offs);
  p.vals = gpu_address(v);
  p.order = gpu_address(ord);
  p.n = static_cast<uint32_t>(n);
  p.width = static_cast<uint32_t>(width);
  uint32_t grid = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(n * width), &grid, &p.stride));
  dispatch(std::string("segreduce_") + accum_label(v.scalar_type()), {op::SEGREDUCE_SUM, 0u}, p, grid);
  return result;
}

}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  using namespace vk;
  m.impl("index_select", &vk::index_select);
  m.impl("embedding_dense_backward", &vk::embedding_dense_backward);
  m.impl("index_select.out", &index_select_out);
  m.impl("gather.out", &gather_out);
  m.impl("take", &vk::take);
  m.impl("take.out", &take_out);
  m.impl("index.Tensor", &vk::index);
  m.impl("index.Tensor_out", &index_out);
  m.impl("_index_put_impl_", &index_put_impl);
  m.impl("scatter.src_out", &scatter_src_out);
  m.impl("scatter.value_out", &scatter_value_out);
  m.impl("index_copy.out", &index_copy_out);
  m.impl("index_fill_.int_Scalar", &index_fill_scalar);
  m.impl("index_fill_.int_Tensor", &index_fill_tensor);
  m.impl("put_", &vk::put_);
  m.impl("scatter_add.out", &scatter_add_out);
  m.impl("scatter_reduce.two_out", &scatter_reduce_two_out);
  m.impl("scatter.reduce_out", &scatter_reduce_out);
  m.impl("scatter.value_reduce_out", &scatter_value_reduce_out);
  m.impl("index_add.out", &index_add_out);
  m.impl("index_reduce.out", &index_reduce_out);
  m.impl("bincount", &vk::bincount);
  m.impl("range.out", &range_out);
  m.impl("histc", &vk::histc);
  m.impl("histc.out", &histc_out);
  m.impl("nonzero", &vk::nonzero_vk);
  m.impl("nonzero.out", &nonzero_out);
  m.impl("nonzero_static", &vk::nonzero_static);
  m.impl("nonzero_static.out", &nonzero_static_out);
  m.impl("count_nonzero.dim_IntList", &vk::count_nonzero);
  m.impl("masked_select", &vk::masked_select);
  m.impl("masked_select.out", &masked_select_out);
  m.impl("masked_scatter_", &vk::masked_scatter_);
  m.impl("cat.out", &cat_out);
  m.impl("flip", &vk::flip);
  m.impl("roll", &vk::roll_vk);
  m.impl("reflection_pad1d.out", &pad_kernel_out<1, true>);
  m.impl("reflection_pad2d.out", &pad_kernel_out<2, true>);
  m.impl("reflection_pad2d", &vk::reflection_pad2d);
  m.impl("reflection_pad3d.out", &pad_kernel_out<3, true>);
  m.impl("replication_pad1d.out", &pad_kernel_out<1, false>);
  m.impl("replication_pad2d.out", &pad_kernel_out<2, false>);
  m.impl("replication_pad3d.out", &pad_kernel_out<3, false>);
  m.impl("channel_shuffle", &vk::channel_shuffle);
  m.impl("native_channel_shuffle", &vk::channel_shuffle);
  m.impl("arange.start_out", &arange_out);
  m.impl("linspace.out", &linspace_out);
  m.impl("logspace.out", &logspace_out);
  m.impl("eye.m_out", &eye_m_out);
  m.impl("eye.out", &eye_out);
  m.impl("equal", &vk::equal);
  m.impl("isin.Tensor_Tensor_out", &isin_out);
}

TORCH_LIBRARY_IMPL(torch_vulkan, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("sum_rows_by_key", &vk::sum_rows_by_key_op);
}
