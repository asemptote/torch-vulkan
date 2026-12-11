// Element-wise ops fused into one kernel launch (shaders/fused.slang) as the
// custom op torch_vulkan::fused_elementwise, which torch.compile's backend
// "vk" puts in place of runs of element-wise ops (python/torch_vulkan/
// _fusion.py; docs/log/M151).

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
// (shaders/fused.slang's program words: counts, output registers, input
// modes, inners and lens, then 9 per op)
constexpr int64_t kModes = 7, kLens = 23, kOpWords = 32;

struct FusedParams {
  uint64_t out[kMaxOutputs];
  uint64_t in[kMaxInputs];
  uint64_t prog;
  uint32_t n, stride;
};
static_assert(sizeof(FusedParams) == 112 && offsetof(FusedParams, in) == 32 && offsetof(FusedParams, prog) == 96,
              "must match shaders/fused.slang");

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

// outputs (nout tensors of `sizes`, dtype) = fused program `program`
// (shaders/fused.slang's words) over `inputs`.
std::vector<at::Tensor> fused_elementwise(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes,
                                          int64_t nout, at::ScalarType dtype) {
  int64_t ninputs = static_cast<int64_t>(inputs.size());
  TORCH_CHECK(static_cast<int64_t>(program.size()) >= kOpWords && program[0] == ninputs && program[2] == nout &&
                  program[1] >= 0 && program[1] <= kMaxOps &&
                  static_cast<int64_t>(program.size()) == kOpWords + 9 * program[1],
              "fused_elementwise: the program does not match its inputs and outputs");
  TORCH_CHECK(ninputs >= 1 && ninputs <= kMaxInputs, "fused_elementwise: 1 to ", kMaxInputs, " inputs, not ", ninputs);
  TORCH_CHECK(nout >= 1 && nout <= kMaxOutputs, "fused_elementwise: 1 to ", kMaxOutputs, " outputs, not ", nout);
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
              "fused_elementwise: float32, float16 or bfloat16, not ", dtype);
  TORCH_CHECK(is_vk(inputs[0]), "fused_elementwise: the inputs are vk tensors");
  auto options = inputs[0].options().dtype(dtype);
  std::vector<at::Tensor> outs;
  for (int64_t k = 0; k < nout; ++k) outs.push_back(at::empty(sizes, options));
  int64_t n = outs[0].numel();
  TORCH_CHECK(n < kKernelOffsets, "fused_elementwise: ", n, " elements are more than a kernel addresses");
  if (n == 0) return outs;

  // Without 16-bit storage the float32 kernel runs on widened copies.
  const char* label = dtype == at::kFloat ? "f32" : storage_label(dtype);
  at::ScalarType kernel_dtype = label != nullptr ? dtype : at::kFloat;
  if (label == nullptr) label = "f32";

  std::vector<at::Tensor> ins;  // (kept alive until the launch is queued)
  FusedParams p{};
  for (int64_t k = 0; k < ninputs; ++k) {
    const at::Tensor& x = inputs[k];
    TORCH_CHECK(is_vk(x) && x.device() == inputs[0].device(), "fused_elementwise: input ", k,
                " is not on input 0's device");
    TORCH_CHECK(x.scalar_type() == dtype, "fused_elementwise: input ", k, " is ", x.scalar_type(), ", not ", dtype);
    int64_t mode = program[kModes + k], len = program[kLens + k];
    int64_t want = mode == 0 ? n : (mode == 1 ? 1 : len);
    TORCH_CHECK(mode >= 0 && mode <= 2 && x.numel() == want, "fused_elementwise: input ", k, " has ", x.numel(),
                " elements, its mode ", mode, " reads ", want);
    ins.push_back(to_dtype(x, kernel_dtype).contiguous());
    p.in[k] = gpu_address(ins.back());
  }
  std::vector<at::Tensor> kernel_outs = outs;
  if (kernel_dtype != dtype) {
    for (auto& o : kernel_outs) o = at::empty(sizes, options.dtype(kernel_dtype));
  }
  for (int64_t k = 0; k < nout; ++k) p.out[k] = gpu_address_out(kernel_outs[k]);
  const at::Tensor& words = uploaded(program, inputs[0].device());
  p.prog = gpu_address(words);
  p.n = static_cast<uint32_t>(n);
  uint32_t groups = 0;
  check(vkt_grid_1d(static_cast<uint64_t>(n), &groups, &p.stride));
  dispatch(std::string("fused_") + label, {}, p, groups);
  if (kernel_dtype != dtype) {
    for (int64_t k = 0; k < nout; ++k) outs[k].copy_(kernel_outs[k]);
  }
  return outs;
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_FRAGMENT(torch_vulkan, m) {
  m.def("fused_elementwise(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(torch_vulkan, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("fused_elementwise", &vk::fused_elementwise);
}
