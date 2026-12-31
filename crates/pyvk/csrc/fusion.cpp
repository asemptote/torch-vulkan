// Element-wise ops fused into one kernel launch as the custom ops
// torch_vulkan::fused_elementwise (shaders/fused.slang) and
// torch_vulkan::fused_reduce (shaders/fused_reduce.slang: with a reduction
// over the innermost elements) and torch_vulkan::fused_row
// (shaders/fused_row.slang: a reduction with element-wise ops on both
// sides), which torch.compile's backend "vk" puts in place of runs of
// element-wise ops (python/torch_vulkan/_fusion.py; docs/log/M151, M152,
// M251).

#include "vk.h"

#include <torch/library.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>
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

// The specialisation constants that leave only the program's own unary and
// binary ops in the kernel (shaders/_fused.slang's U_OPS0..2, B_OPS0..2:
// bit c of words 0..2 for unary code c, of words 3..5 for binary code c;
// docs/log/M199). Op k's KIND and CODE are words 32 + 9 k and 33 + 9 k.
std::vector<uint32_t> op_set(at::IntArrayRef program) {
  std::vector<uint32_t> spec(6, 0);
  for (int64_t k = 0; k < program[1]; ++k) {
    int64_t kind = program[kOpWords + 9 * k], code = program[kOpWords + 9 * k + 1];
    if (kind != 0 && kind != 1) continue;
    TORCH_CHECK(code >= 0 && code < 96, "fused program: op code ", code, " out of range");
    spec[3 * kind + code / 32] |= 1u << (code % 32);
  }
  return spec;
}

// Which fused kernel runs a program: 1 interprets it (PROG=interp), 2 the
// kernel specialised to it by the driver (PROG=spec, docs/log/M208), 3 the
// kernel unrolled into slots and specialised to it by vkcore before the
// driver sees it (PROG=slots, M250); 0 chooses. TORCH_VK_FUSED_SPEC=0, 1
// or 2 chooses 1, 2 or 3 everywhere; otherwise PROG=slots on AMD and Intel
// GPUs, where it was measured (an AMD iGPU and the HD 530: M250), the
// interpreter elsewhere (NVIDIA, Mali and lavapipe have not been timed).
int64_t fused_kernel(int64_t kernel) {
  TORCH_CHECK(kernel >= 0 && kernel <= 3, "fused kernels: kernel ", kernel, " is not 0, 1, 2 or 3");
  if (kernel != 0) return kernel;
  static const int64_t env = [] {
    const char* e = std::getenv("TORCH_VK_FUSED_SPEC");
    if (e == nullptr || *e == 0) return int64_t{0};
    if (std::strcmp(e, "0") == 0) return int64_t{1};
    if (std::strcmp(e, "2") == 0) return int64_t{3};
    return int64_t{2};
  }();
  if (env != 0) return env;
  VK_PER_DEVICE(bool, measured, vkt_vendor_id() == 0x1002 || vkt_vendor_id() == 0x8086);
  return measured ? 3 : 1;
}

// The specialisation constants of shaders/_fused.slang's PROG=spec and slots: op_set's
// six words, then the header (6), the inputs' modes (7), the outputs'
// registers (8), the reduced register (9), and from 16 one word per op.
std::vector<uint32_t> program_spec(at::IntArrayRef program, int64_t red_reg) {
  std::vector<uint32_t> spec = op_set(program);
  spec.resize(16 + kMaxOps, 0);
  int64_t nin = program[0], nops = program[1], nout = program[2], nconst = program[31];
  spec[6] = static_cast<uint32_t>(nin | (nops << 4) | (nout << 10) | (nconst << 13));
  for (int64_t k = 0; k < nin; ++k) spec[7] |= static_cast<uint32_t>(program[kModes + k] & 3) << (2 * k);
  for (int64_t k = 0; k < nout; ++k) spec[8] |= static_cast<uint32_t>(program[3 + k] & 15) << (4 * k);
  spec[9] = static_cast<uint32_t>(red_reg);
  for (int64_t o = 0; o < nops; ++o) {
    const int64_t* w = program.data() + kOpWords + 9 * o;
    TORCH_CHECK(w[0] >= 0 && w[0] < 8 && w[1] >= 0 && w[1] < 128 && w[2] >= 0 && w[2] < kRegs && w[3] >= 0 &&
                    w[3] < kRegs && w[4] >= 0 && w[4] < kRegs && w[5] >= 0 && w[5] < kRegs,
                "fused program: op ", o, " out of range");
    spec[16 + o] = static_cast<uint32_t>(w[0] | (w[1] << 3) | (w[2] << 10) | (w[3] << 14) | (w[4] << 18) | (w[5] << 22));
  }
  return spec;
}

// The parts of a launch the ops share: checks, outputs (nout tensors of
// `sizes`, dtype, plus one of `reduced_sizes` if `reduce`; for fused_row,
// output k has `reduced_sizes` where `where[k]` is 2), the inputs as the
// kernel reads them, and the push constants; then `launch(kernel name,
// specialisation constants, params)`. (fused_row has only the slots kernel.)
template <typename F>
std::vector<at::Tensor> run_fused(const char* op, const char* kernel, at::TensorList inputs, at::IntArrayRef program,
                                  at::IntArrayRef sizes, int64_t nout, at::ScalarType dtype,
                                  at::IntArrayRef reduced_sizes, bool reduce, int64_t red_reg, int64_t kernel_choice,
                                  F&& launch, at::IntArrayRef where = {}) {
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
    bool row = k < static_cast<int64_t>(where.size()) && where[k] == 2;
    outs.push_back(at::empty(row ? reduced_sizes : sizes, options));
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
    int64_t mode = program[kModes + k], len = program[kLens + k];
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
  switch (where.empty() ? fused_kernel(kernel_choice) : 3) {
    case 1: launch(std::string(kernel) + label + "_interp", op_set(program), p); break;
    case 2: launch(std::string(kernel) + label + "_spec", program_spec(program, red_reg), p); break;
    default: launch(std::string(kernel) + label + "_slots", program_spec(program, red_reg), p); break;
  }
  if (kernel_dtype != dtype) {
    for (size_t k = 0; k < outs.size(); ++k) outs[k].copy_(kernel_outs[k]);
  }
  return outs;
}

// outputs (nout tensors of `sizes`, dtype) = fused program `program`
// (shaders/_fused.slang's words) over `inputs`.
std::vector<at::Tensor> fused_elementwise(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes,
                                          int64_t nout, at::ScalarType dtype, int64_t kernel) {
  return run_fused("fused_elementwise", "fused_", inputs, program, sizes, nout, dtype, {}, false, 0, kernel,
                   [&](const std::string& kernel, const std::vector<uint32_t>& spec, FusedParams& p) {
                     uint32_t groups = 0;
                     check(vkt_grid_1d(p.n, &groups, &p.stride));
                     dispatch(kernel, spec, p, groups);
                   });
}

// The same, plus (last) register `reg` of each element reduced over rows of
// `len` innermost elements (kind 0 sum, 1 mean, 2 maximum), as a tensor of
// `reduced_sizes`.
std::vector<at::Tensor> fused_reduce(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes,
                                     int64_t nout, at::ScalarType dtype, int64_t reg, int64_t kind,
                                     at::IntArrayRef reduced_sizes, int64_t len, int64_t kernel) {
  int64_t n = c10::multiply_integers(sizes);
  TORCH_CHECK(len >= 1 && n % len == 0 && c10::multiply_integers(reduced_sizes) == n / len,
              "fused_reduce: rows of ", len, " do not divide ", sizes, " into ", reduced_sizes);
  TORCH_CHECK(reg >= 0 && reg < kRegs && kind >= 0 && kind <= 2, "fused_reduce: register ", reg, ", kind ", kind);
  return run_fused("fused_reduce", "fused_reduce_", inputs, program, sizes, nout, dtype, reduced_sizes, true, reg,
                   kernel,
                   [&](const std::string& kernel, const std::vector<uint32_t>& spec, FusedParams& p) {
                     uint32_t groups = static_cast<uint32_t>(std::clamp<int64_t>(n / len, 1, kMaxGroups));
                     p.stride = groups;
                     p.len = static_cast<uint32_t>(len);
                     p.red_spec = static_cast<uint32_t>(reg | (kind << 8));
                     dispatch(kernel, spec, p, groups);
                   });
}

// A row program (shaders/fused_row.slang): `row` is (red_reg, kind,
// red_dst, p_end, s_end, in_p, in_s, in_e, round_mask, len): register red_reg
// of the prologue (ops nconst .. p_end) reduced over rows of `len`
// innermost elements (kind 0 sum, 1 mean, 2 maximum) into register
// red_dst; ops p_end .. s_end once per row, then the registers in
// round_mask rounded to the dtype; the epilogue (ops s_end ..) per element,
// after reading back the prologue's outputs in round_mask >> 16 (bit k:
// output k, into its register).
// in_p, in_s and in_e: the inputs each phase reads (bit k: input k; the
// scalar phase reads element `row` of each of its inputs, one per row).
// Output k is made where `where[k]` says: 0 the epilogue, 1 the prologue
// (both of `sizes`), 2 the row (of `row_sizes`).
std::vector<at::Tensor> fused_row(at::TensorList inputs, at::IntArrayRef program, at::IntArrayRef sizes, int64_t nout,
                                  at::ScalarType dtype, at::IntArrayRef row, at::IntArrayRef where,
                                  at::IntArrayRef row_sizes) {
  TORCH_CHECK(row.size() == 10,
              "fused_row: row is (red_reg, kind, red_dst, p_end, s_end, in_p, in_s, in_e, round, len)");
  int64_t red_reg = row[0], kind = row[1], red_dst = row[2], p_end = row[3], s_end = row[4], in_p = row[5],
          in_s = row[6], in_e = row[7], round = row[8], len = row[9];
  int64_t n = c10::multiply_integers(sizes);
  TORCH_CHECK(len >= 1 && n % len == 0 && c10::multiply_integers(row_sizes) == n / len, "fused_row: rows of ", len,
              " do not divide ", sizes, " into ", row_sizes);
  TORCH_CHECK(red_reg >= 0 && red_reg < kRegs && red_dst >= 0 && red_dst < kRegs && kind >= 0 && kind <= 2,
              "fused_row: register ", red_reg, " into ", red_dst, ", kind ", kind);
  TORCH_CHECK(static_cast<int64_t>(program.size()) >= kOpWords && program[31] <= p_end && p_end <= s_end &&
                  s_end <= program[1],
              "fused_row: phases ", p_end, ", ", s_end, " do not fit the program");
  TORCH_CHECK(in_p >= 0 && in_p < 256 && in_s >= 0 && in_s < 256 && in_e >= 0 && in_e < 256 && round >= 0 &&
                  round < (1 << (kRegs + kMaxOutputs)),
              "fused_row: input or register masks out of range");
  TORCH_CHECK(static_cast<int64_t>(where.size()) == nout, "fused_row: ", nout, " outputs, ", where.size(),
              " places");
  uint32_t places = 0;
  for (int64_t k = 0; k < nout; ++k) {
    TORCH_CHECK(where[k] >= 0 && where[k] <= 2, "fused_row: output ", k, " made in phase ", where[k]);
    places |= static_cast<uint32_t>(where[k]) << (2 * k);
  }
  for (int64_t k = 0; k < kMaxOutputs; ++k)
    TORCH_CHECK(!((round >> (kRegs + k)) & 1) || (k < nout && where[k] == 1), "fused_row: output ", k,
                " read back is not one the prologue makes");
  return run_fused(
      "fused_row", "fused_row_", inputs, program, sizes, nout, dtype, row_sizes, false, red_reg, 3,
      [&](const std::string& kernel, const std::vector<uint32_t>& base, FusedParams& p) {
        std::vector<uint32_t> spec = base;
        spec[10] = static_cast<uint32_t>(p_end | (s_end << 6) | (red_dst << 12) | (kind << 16) | (in_s << 20));
        spec[11] = static_cast<uint32_t>(in_p | (in_e << 8)) | places << 16;
        spec[12] = static_cast<uint32_t>(round);
        uint32_t groups = static_cast<uint32_t>(std::clamp<int64_t>(n / len, 1, kMaxGroups));
        p.stride = groups;
        p.len = static_cast<uint32_t>(len);
        dispatch(kernel, spec, p, groups);
      },
      where);
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_FRAGMENT(torch_vulkan, m) {
  // (kernel: 0 chooses, 1 the interpreter, 2 the kernel the driver
  // specialises to the program, 3 the one vkcore does; docs/log/M208, M250)
  m.def("fused_elementwise(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype, int kernel=0) "
        "-> Tensor[]");
  m.def("fused_reduce(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype, int reg, int kind, "
        "int[] reduced_sizes, int len, int kernel=0) -> Tensor[]");
  m.def("fused_row(Tensor[] inputs, int[] program, int[] sizes, int nout, ScalarType dtype, int[] row, int[] where, "
        "int[] row_sizes) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(torch_vulkan, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("fused_elementwise", &vk::fused_elementwise);
  m.impl("fused_reduce", &vk::fused_reduce);
  m.impl("fused_row", &vk::fused_row);
}
