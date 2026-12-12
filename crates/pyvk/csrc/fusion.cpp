// Element-wise ops fused into one kernel launch as the custom ops
// torch_vulkan::fused_elementwise (shaders/fused.slang),
// torch_vulkan::fused_reduce (shaders/fused_reduce.slang: with a reduction
// over the innermost elements) and torch_vulkan::fused_norm
// (shaders/fused_norm.slang: a reduction, then ops that use it), which
// torch.compile's backend "vk" puts in place of runs of element-wise ops
// (python/torch_vulkan/_fusion.py; docs/log/M151-M153).

#include "vk.h"

#include <torch/library.h>

#include <cstddef>
#include <map>
#include <mutex>

namespace vk {
namespace {

constexpr int64_t kMaxInputs = 8;
constexpr int64_t kMaxOutputs = 4;
constexpr int64_t kMaxOps = 32;
constexpr int64_t kRegs = 16;
// (shaders/_fused.slang's program words: counts, output registers, input
// modes, inners and lens, then 9 per op)
constexpr int64_t kModes = 7, kLens = 23, kOpWords = 32;

struct FusedParams {
  uint64_t out[kMaxOutputs];
  uint64_t in[kMaxInputs];
  uint64_t prog;
  uint64_t red;
  uint32_t n, stride, len, red_spec;
};
static_assert(sizeof(FusedParams) == 128 && offsetof(FusedParams, in) == 32 && offsetof(FusedParams, prog) == 96 &&
                  offsetof(FusedParams, n) == 112,
              "must match shaders/_fused.slang");

// The program's words as an int32 tensor on `device`, uploaded once.
const at::Tensor& uploaded(at::IntArrayRef program, const c10::Device& device) {
  static std::mutex mutex;
  static std::map<std::pair<int, std::vector<int64_t>>, at::Tensor> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto key = std::make_pair(static_cast<int>(device.index()), program.vec());
  auto it = cache.find(key);
  if (it == cache.end()) {
    at::Tensor words = at::empty({static_cast<int64_t>(program.size())}, at::kInt);
    int32_t* w = words.data_ptr<int32_t>();
    for (size_t k = 0; k < program.size(); ++k) w[k] = static_cast<int32_t>(static_cast<uint32_t>(program[k]));
    it = cache.emplace(key, words.to(device)).first;
  }
  return it->second;
}

// The parts of a launch the ops share: checks, outputs (nout tensors of
// `sizes`, or `reduced_sizes` for rows' values, dtype, plus one of
// `reduced_sizes` if `reduce`), the inputs as the kernel reads them, and the
// push constants; then `launch(kernel name, params)`.
template <typename F>
std::vector<at::Tensor> run_fused(const char* op, const char* kernel, at::TensorList inputs, at::IntArrayRef program,
                                  at::IntArrayRef sizes, int64_t nout, at::ScalarType dtype,
                                  at::IntArrayRef reduced_sizes, bool reduce, F&& launch) {
  int64_t ninputs = static_cast<int64_t>(inputs.size());
  TORCH_CHECK(static_cast<int64_t>(program.size()) >= kOpWords && program[0] == ninputs && program[2] == nout &&
                  program[1] >= 0 && program[1] <= kMaxOps &&
                  static_cast<int64_t>(program.size()) == kOpWords + 9 * program[1],
              op, ": the program does not match its inputs and outputs");
  TORCH_CHECK(ninputs >= 1 && ninputs <= kMaxInputs, op, ": 1 to ", kMaxInputs, " inputs, not ", ninputs);
  TORCH_CHECK(nout >= (reduce ? 0 : 1) && nout <= kMaxOutputs, op, ": up to ", kMaxOutputs, " outputs, not ", nout);
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16, op,
              ": float32, float16 or bfloat16, not ", dtype);
  TORCH_CHECK(is_vk(inputs[0]), op, ": the inputs are vk tensors");
  auto options = inputs[0].options().dtype(dtype);
  std::vector<at::Tensor> outs;
  for (int64_t k = 0; k < nout; ++k) {
    int64_t where = program[3 + k] >> 8;  // (0, 1: elements; 2: rows' values)
    TORCH_CHECK(where >= 0 && where <= 2 && (program[3 + k] & 255) < kRegs, op, ": output ", k, "'s word");
    outs.push_back(at::empty(where == 2 ? reduced_sizes : sizes, options));
  }
  if (reduce) outs.push_back(at::empty(reduced_sizes, options));
  int64_t n = c10::multiply_integers(sizes);
  TORCH_CHECK(n < kKernelOffsets, op, ": ", n, " elements are more than a kernel addresses");
  if (n == 0) return outs;

  // Without 16-bit storage the float32 kernel runs on widened copies.
  const char* label = dtype == at::kFloat ? "f32" : storage_label(dtype);
  at::ScalarType kernel_dtype = label != nullptr ? dtype : at::kFloat;
  if (label == nullptr) label = "f32";

  std::vector<at::Tensor> ins;  // (kept alive until the launch is queued)
  FusedParams p{};
  for (int64_t k = 0; k < ninputs; ++k) {
    const at::Tensor& x = inputs[k];
    TORCH_CHECK(is_vk(x) && x.device() == inputs[0].device(), op, ": input ", k, " is not on input 0's device");
    TORCH_CHECK(x.scalar_type() == dtype, op, ": input ", k, " is ", x.scalar_type(), ", not ", dtype);
    int64_t mode = program[kModes + k] & 255, len = program[kLens + k];  // (| 256, 512: phases skipping it)
    int64_t want = mode == 0 ? n : (mode == 1 ? 1 : len);
    TORCH_CHECK(mode >= 0 && mode <= 2 && x.numel() == want, op, ": input ", k, " has ", x.numel(),
                " elements, its mode ", mode, " reads ", want);
    ins.push_back(to_dtype(x, kernel_dtype).contiguous());
    p.in[k] = gpu_address(ins.back());
  }
  std::vector<at::Tensor> kernel_outs = outs;
  if (kernel_dtype != dtype) {
    for (auto& o : kernel_outs) o = at::empty(o.sizes(), options.dtype(kernel_dtype));
  }
  for (int64_t k = 0; k < nout; ++k) p.out[k] = gpu_address_out(kernel_outs[k]);
  if (reduce) p.red = gpu_address_out(kernel_outs.back());
  const at::Tensor& words = uploaded(program, inputs[0].device());
  p.prog = gpu_address(words);
  p.n = static_cast<uint32_t>(n);
  launch(std::string(kernel) + label, p);
  if (kernel_dtype != dtype) {
    for (size_t k = 0; k < outs.size(); ++k) outs[k].copy_(kernel_outs[k]);
  }
  return outs;
}

// outputs (nout tensors of `sizes`, dtype) = fused program `program`
// (shaders/_fused.slang's words) over `inputs`.
std::vector<at::Tensor> fused_elementwise(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes,
                                          int64_t nout, at::ScalarType dtype) {
  return run_fused("fused_elementwise", "fused_", inputs, program, sizes, nout, dtype, {}, false,
                   [&](const std::string& kernel, FusedParams& p) {
                     uint32_t groups = 0;
                     check(vkt_grid_1d(p.n, &groups, &p.stride));
                     dispatch(kernel, {}, p, groups);
                   });
}

// The same, plus (last) register `reg` of each element reduced over rows of
// `len` innermost elements (kind 0 sum, 1 mean, 2 maximum), as a tensor of
// `reduced_sizes`.
std::vector<at::Tensor> fused_reduce(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes,
                                     int64_t nout, at::ScalarType dtype, int64_t reg, int64_t kind,
                                     at::IntArrayRef reduced_sizes, int64_t len) {
  int64_t n = c10::multiply_integers(sizes);
  TORCH_CHECK(len >= 1 && n % len == 0 && c10::multiply_integers(reduced_sizes) == n / len,
              "fused_reduce: rows of ", len, " do not divide ", sizes, " into ", reduced_sizes);
  TORCH_CHECK(reg >= 0 && reg < kRegs && kind >= 0 && kind <= 2, "fused_reduce: register ", reg, ", kind ", kind);
  return run_fused("fused_reduce", "fused_reduce_", inputs, program, sizes, nout, dtype, reduced_sizes, true,
                   [&](const std::string& kernel, FusedParams& p) {
                     uint32_t groups = static_cast<uint32_t>(std::clamp<int64_t>(n / len, 1, kMaxGroups));
                     p.stride = groups;
                     p.len = static_cast<uint32_t>(len);
                     p.red_spec = static_cast<uint32_t>(reg | (kind << 8));
                     dispatch(kernel, {}, p, groups);
                   });
}

// outputs = the program run over rows of `len` innermost elements in two
// passes (shaders/fused_norm.slang): ops `tail_end` to `first_end` on each
// element, register `reg` reduced over the row (kind 0 sum, 1 mean, 2
// maximum) into register `result`, the constants' ops to `tail_end` once (on
// the row's values), then the ops from `second` on each element. Outputs
// whose word has 512 are rows' values, of `row_sizes`.
std::vector<at::Tensor> fused_norm(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes,
                                   int64_t nout, at::ScalarType dtype, int64_t reg, int64_t kind, int64_t result,
                                   int64_t tail_end, int64_t first_end, int64_t second, at::IntArrayRef row_sizes,
                                   int64_t len) {
  int64_t n = c10::multiply_integers(sizes);
  TORCH_CHECK(len >= 1 && n % len == 0 && c10::multiply_integers(row_sizes) == n / len, "fused_norm: rows of ", len,
              " do not divide ", sizes, " into ", row_sizes);
  TORCH_CHECK(reg >= 0 && reg < kRegs && result >= 0 && result < kRegs && kind >= 0 && kind <= 2 &&
                  static_cast<int64_t>(program.size()) >= kOpWords && tail_end >= program[31] && tail_end <= first_end && first_end <= program[1] &&
                  second >= tail_end && second <= program[1] && program[1] < 64,
              "fused_norm: register ", reg, ", result ", result, ", kind ", kind, ", ops split at ", tail_end, ", ",
              first_end, ", ", second);
  return run_fused("fused_norm", "fused_norm_", inputs, program, sizes, nout, dtype, row_sizes, false,
                   [&](const std::string& kernel, FusedParams& p) {
                     uint32_t groups = static_cast<uint32_t>(std::clamp<int64_t>(n / len, 1, kMaxGroups));
                     p.stride = groups;
                     p.len = static_cast<uint32_t>(len);
                     p.red_spec =
                         static_cast<uint32_t>(reg | (kind << 5) | (result << 7) | (tail_end << 12) |
                                               (first_end << 18) | (second << 24));
                     dispatch(kernel, {}, p, groups);
                   });
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_FRAGMENT(torch_vulkan, m) {
  m.def("fused_elementwise(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype) -> Tensor[]");
  m.def("fused_reduce(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype, int reg, int kind, "
        "int[] reduced_sizes, int len) -> Tensor[]");
  m.def("fused_norm(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype, int reg, int kind, "
        "int result, int tail_end, int first_end, int second, int[] row_sizes, int len) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(torch_vulkan, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("fused_elementwise", &vk::fused_elementwise);
  m.impl("fused_reduce", &vk::fused_reduce);
  m.impl("fused_norm", &vk::fused_norm);
}
