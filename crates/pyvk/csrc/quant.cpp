// Quantised matrix products for device "vk", computed as the CPU computes
// them, on the GPU:
//
//   _weight_int8pack_mm       float @ (int8 weights * per-channel scales).T
//                             (shaders/qmm8.slang: dequantised as staged;
//                             up to 8 rows: gemv4.slang, TORCH_VK_GEMV)
//   _convert_weight_to_int4pack, _weight_int4pack_mm
//                             float @ (4-bit weights, scale and zero per
//                             group).T (gemv4.slang up to 8 rows, else
//                             dequantised to float32 and a GEMM)
//   _dyn_quant_pack_4bit_weight, _dyn_quant_matmul_4bit
//                             int4 weights against activations quantised
//                             per row to int8 (shaders/qmm4.slang, bit for
//                             bit as the CPU's reference kernels)
//   _scaled_mm (and .out)     float8 operands, tensor-wise or row-wise
//                             scales, as the CPU's emulated path: upcast to
//                             float32, scale, float32 product, bias, cast
//
// Arguments are checked as the CPU's kernels check them, with their messages.

#include "vk.h"

#include <ATen/native/Resize.h>
#include <torch/library.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace vk {
namespace {

struct Q8Params {
  uint64_t a, b, scales, c;
  uint32_t m, n, k;
  int32_t a_sm, a_sk;
  uint32_t pad;
};
static_assert(sizeof(Q8Params) == 56, "must match shaders/qmm8.slang");

struct Q4Params {
  uint64_t inp, q, rows, packed, out;
  uint32_t m, n, k, bs, has_bias, pad;
};
static_assert(sizeof(Q4Params) == 64, "must match shaders/qmm4.slang");

// Kernel suffix for the float dtypes these kernels take, or nullptr where
// the device cannot store them.
const char* float_label(at::ScalarType t) {
  if (t == at::kFloat) return "f32";
  if (t == at::kHalf || t == at::kBFloat16) return storage_label(t);
  return nullptr;
}

bool all_vk(std::initializer_list<const at::Tensor*> ts) {
  return std::all_of(ts.begin(), ts.end(), [](const at::Tensor* t) { return t == nullptr || is_vk(*t); });
}

// ------------------------------------------------------------ int8 weights

at::Tensor weight_int8pack_mm(const at::Tensor& A, const at::Tensor& B, const at::Tensor& scales) {
  // (ATen/native/LinearAlgebra.cpp _weight_int8pack_mm_cpu)
  static constexpr const char* func = "_weight_int8pack_mm_cpu";
  auto M = A.size(0);
  auto N = B.size(0);
  auto K = A.size(1);
  TORCH_CHECK(A.dtype() == at::kBFloat16 || A.dtype() == at::kHalf || A.dtype() == at::kFloat, func,
              " : expect A to be either 32-bit or 16-bit float tensor.");
  TORCH_CHECK(A.dim() == 2, func, " : expect A to be 2D tensor.");
  TORCH_CHECK(A.stride(1) == 1, func, " : A must be contiguous on the last dimension.");
  TORCH_CHECK(B.dtype() == at::kChar, func, " : expect B to be int8 tensor.");
  TORCH_CHECK(B.is_contiguous(), func, " : expect B to be contiguous.");
  TORCH_CHECK(B.size(1) == K, func, " : expect B.size(1) == ", K);
  TORCH_CHECK(scales.dim() == 1 && scales.size(0) == N, func, " : expect scales to be 1d tensor with size ", N);

  const char* label = float_label(A.scalar_type());
  if (!all_vk({&A, &B, &scales}) || label == nullptr || storage_label(at::kChar) == nullptr ||
      A.stride(0) >= (int64_t(1) << 31) || B.numel() >= (int64_t(1) << 31) || M * N >= (int64_t(1) << 31) ||
      // (qmm8.slang's rows of A at 32-bit offsets, in one dispatch for M <= 8: docs/log/M56)
      (M <= 8 && (M - 1) * A.stride(0) + K >= kKernelOffsets)) {
    return on_cpu("aten::_weight_int8pack_mm", "", A, B, scales)[0].toTensor();
  }
  at::Tensor C = at::empty({M, N}, A.options());
  if (C.numel() == 0) {
    return C;
  }
  // (the CPU reads the scales as A's dtype)
  at::Tensor s = scales.to(A.scalar_type()).contiguous();
  int64_t item = A.element_size();
  if (M <= 8 && use_gemv4(at::kChar)) {
    // (gemv4.slang: 16-byte loads of the weights)
    Gemv4 g;
    g.weights = "q8";
    g.w = gpu_address(B);
    g.w_row = K;
    g.rows = N;
    g.k = K;
    g.x = A;
    g.out = C;
    g.scales = &s;
    if (gemv4(g)) {
      return C;
    }
  }
  if (M <= 8) {
    // (qmm8.slang ROWS: matrix-vector products, 8 output columns per workgroup)
    Q8Params p{};
    p.a = gpu_address(A);
    p.b = gpu_address(B);
    p.scales = gpu_address(s);
    p.c = gpu_address_out(C);
    p.m = static_cast<uint32_t>(M);
    p.n = static_cast<uint32_t>(N);
    p.k = static_cast<uint32_t>(K);
    p.a_sm = static_cast<int32_t>(A.stride(0));
    p.a_sk = static_cast<int32_t>(A.stride(1));
    auto [gx, gy] = folded_groups((N + 7) / 8);
    dispatch(std::string("qmm8_") + label, {static_cast<uint32_t>(M)}, p, gx, gy);
    return C;
  }
  auto [gx, gz] = folded_groups((N + 63) / 64);  // (column blocks past kMaxGroups: folded into z)
  // (rows in chunks of the grid's limit, and of A's 32-bit offsets: docs/log/M56)
  int64_t step = std::clamp<int64_t>((kKernelOffsets - K) / std::max<int64_t>(A.stride(0), 1), 1, kMaxGroups * 64);
  for (int64_t r0 = 0; r0 < M; r0 += step) {
    int64_t rows = std::min<int64_t>(M - r0, step);
    Q8Params p{};
    p.a = gpu_address(A) + static_cast<uint64_t>(r0 * A.stride(0) * item);
    p.b = gpu_address(B);
    p.scales = gpu_address(s);
    p.c = gpu_address_out(C) + static_cast<uint64_t>(r0 * N * item);
    p.m = static_cast<uint32_t>(rows);
    p.n = static_cast<uint32_t>(N);
    p.k = static_cast<uint32_t>(K);
    p.a_sm = static_cast<int32_t>(A.stride(0));
    p.a_sk = static_cast<int32_t>(A.stride(1));
    dispatch(std::string("qmm8_") + label, {}, p, gx, static_cast<uint32_t>((rows + 63) / 64), gz);
  }
  return C;
}

// ------------------------------------------------------------ int4 weights, float activations

// aten::_convert_weight_to_int4pack: the 4-bit weights [N, K / 2] (uint8,
// two per byte, the even k in the high nibble, as the tests and torchao pack
// them for non-CPU devices) in the int32 shape [N / 8, K / (16 innerKTiles),
// 32, innerKTiles / 2] PyTorch's meta kernel gives every device. vk keeps the
// bytes in their order (rows of K / 2 bytes): its kernels read them as they
// are, so the "packing" is a copy.
at::Tensor convert_weight_to_int4pack(const at::Tensor& in, int64_t innerKTiles) {
  // (the checks of _convert_weight_to_int4pack_cuda / _mps)
  TORCH_CHECK(in.dim() == 2, "_convert_weight_to_int4pack : expect weight to be 2D tensor.");
  TORCH_CHECK(in.dtype() == at::kByte, "_convert_weight_to_int4pack : expect weight to be kByte.");
  TORCH_CHECK(innerKTiles == 2 || innerKTiles == 4 || innerKTiles == 8, "_convert_weight_to_int4pack",
              " : innerKTiles need to be 2, 4, or 8, got ", innerKTiles);
  int64_t N = in.size(0), K = in.size(1) * 2;
  TORCH_CHECK(N % 8 == 0, "_convert_weight_to_int4pack", " : expect N to be dividable by 8, got ", N);
  TORCH_CHECK(K % (innerKTiles * 16) == 0, "_convert_weight_to_int4pack", " : expect K to be dividable by ", innerKTiles * 16, ", got ",
              K);
  at::Tensor packed = at::empty({N / 8, K / (16 * innerKTiles), 32, innerKTiles / 2}, in.options().dtype(at::kInt));
  if (packed.numel() > 0) {
    packed.view(at::kByte).view({N, K / 2}).copy_(in);
  }
  return packed;
}

// aten::_weight_int4pack_mm: C = A @ W.T for A [M, K] (float32, float16 or
// bfloat16) and W [N, K] dequantised as the CPU's kernel does it,
// float(q - 8) * scale + zero with a scale and a zero per output channel and
// group of qGroupSize k (qScaleAndZeros [K / qGroupSize, N, 2], A's dtype),
// products summed in float32 and rounded once. Up to 8 rows of A (decoding
// steps) run gemv4.slang, reading the 4-bit weights as they are; more rows
// dequantise W into float32 first and take the float32 GEMM.
at::Tensor weight_int4pack_mm(const at::Tensor& A, const at::Tensor& B, int64_t qGroupSize,
                              const at::Tensor& qScaleAndZeros) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  static constexpr const char* func = "_weight_int4pack_mm";
  // (the checks of _weight_int4pack_mm_mps)
  TORCH_CHECK(A.dtype() == at::kBFloat16 || A.dtype() == at::kHalf || A.dtype() == at::kFloat, func,
              " : expect A to be either 32-bit or 16-bit float tensor.");
  TORCH_CHECK(A.is_contiguous(), func, " : expect A to be contiguous.");
  TORCH_CHECK(A.dim() == 2, func, " : expect A to be 2D tensor.");
  TORCH_CHECK(B.dtype() == at::kInt, func, " : expect B to be int32 tensor.");
  TORCH_CHECK(B.is_contiguous(), func, " : expect B to be contiguous.");
  TORCH_CHECK(B.dim() == 4, func, " : expect B to 4d tensor.");
  TORCH_CHECK(qGroupSize == 32 || qGroupSize == 64 || qGroupSize == 128 || qGroupSize == 256, func,
              ": expect qGroupSize to be 32, 64, 128 or 256, got ", qGroupSize);
  int64_t M = A.size(0), K = A.size(1), N = B.size(0) * 8;
  TORCH_CHECK(B.size(1) * B.size(3) * 32 == K && B.size(2) == 32, func, ": expect B to hold N x K / 2 bytes for K = ",
              K, ", got B of sizes ", B.sizes());
  TORCH_CHECK(K % qGroupSize == 0, func, ": expect K to be divisible by qGroupSize, got K:", K,
              ", qGroupSize:", qGroupSize);
  TORCH_CHECK(qScaleAndZeros.dim() == 3 && qScaleAndZeros.size(0) == K / qGroupSize && qScaleAndZeros.size(1) == N &&
                  qScaleAndZeros.size(2) == 2,
              func, ": expect qScaleAndZeros to be 3d tensor with sizes [", K / qGroupSize, ", ", N, ", 2]");
  TORCH_CHECK(all_vk({&A, &B, &qScaleAndZeros}), func, ": expect all tensors on the same device");
  at::Tensor C = at::empty({M, N}, A.options());
  if (C.numel() == 0) {
    return C;
  }
  at::Tensor sz = qScaleAndZeros.to(A.scalar_type()).contiguous();
  if (M <= 8) {
    Gemv4 g;
    g.weights = "q4";
    g.w = gpu_address(B);
    g.w_row = K / 2;
    g.rows = N;
    g.k = K;
    g.x = A;
    g.out = C;
    g.scales = &sz;
    g.group = qGroupSize;
    if (gemv4(g)) {
      return C;
    }
  }
  // W [N, K] in float32: nibbles (high first), then q * scale + zero per group
  at::Tensor bytes = B.view(at::kByte).view({N, K / 2}).to(at::kInt);
  at::Tensor q = at::stack({at::bitwise_right_shift(bytes, 4), at::bitwise_and(bytes, 15)}, 2).view({N, K});
  at::Tensor szf = sz.to(at::kFloat);
  at::Tensor scale = szf.select(2, 0).t().repeat_interleave(qGroupSize, 1);  // [N, K]
  at::Tensor zero = szf.select(2, 1).t().repeat_interleave(qGroupSize, 1);
  at::Tensor W = at::add(at::mul(at::sub(q, 8).to(at::kFloat), scale), zero);
  C.copy_(at::mm(A.to(at::kFloat), W.t()));
  return C;
}

// ------------------------------------------------------------ int4 weights, int8 activations

// The CPU's reference layout (ATen/native/cpu/int4mm_kernel.cpp
// dyn_quant_pack_4bit_weight_kernel without KleidiAI): a float32 vector of
// the weights' bytes, the scales and the bias, so that the CPU's packing
// works with this matmul and the other way round.
at::Tensor dyn_quant_pack_4bit_weight(const at::Tensor& weights, const at::Tensor& scales_zeros,
                                      const std::optional<at::Tensor>& bias, int64_t block_size,
                                      int64_t in_features, int64_t out_features) {
  TORCH_CHECK(weights.dtype() == at::kByte, "_dyn_quant_pack_4bit_weight_cpu", " : expect weight to be kByte.");
  TORCH_CHECK(block_size == in_features || (!(block_size % 32) && !(in_features % block_size)),
              "_dyn_quant_pack_4bit_weight_cpu", ": Group size should be multiple of 32, in_features [", in_features,
              "]. Provided ", block_size);
  if (!all_vk({&weights, &scales_zeros, bias.has_value() ? &*bias : nullptr})) {
    return on_cpu("aten::_dyn_quant_pack_4bit_weight", "", weights, scales_zeros, bias, block_size, in_features,
                  out_features)[0]
        .toTensor();
  }
  std::vector<at::Tensor> parts = {weights.reshape({-1}).to(at::kFloat), scales_zeros.reshape({-1}).to(at::kFloat)};
  if (bias.has_value()) {
    parts.push_back(bias->view({-1}).to(at::kFloat));
  }
  return at::cat(parts, 0);
}

// KleidiAI's layout of packed 4-bit weights: what the CPU's
// _dyn_quant_pack_4bit_weight makes on Arm CPUs with dot products, where
// PyTorch is built with KleidiAI (64-bit Termux's is; #104). A uint8 tensor,
// where the reference layout is float32. KleidiAI f68e4fe (PyTorch 2.15's):
// kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0 for channelwise weights (float32
// scales) and kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0 for groupwise ones
// (bfloat16 scales), both with nr = 8, kr = 16, sr = 2 (the ukernels
// kai_kernels.cpp packs for): blocks of 8 output rows, each the rows' 4-bit
// values interleaved, then per-row sums, scales and the bias (zeros
// without one).
int64_t kleidi_packed_bytes(int64_t n, int64_t k, int64_t bl) {
  int64_t blocks = (n + 7) / 8;
  if (bl == k) {
    int64_t k32 = (k + 31) / 32 * 32;
    return blocks * 8 * (k32 / 2 + 12);
  }
  return blocks * 8 * ((bl / 2 + 2) * (k / bl) + 8);
}

// The reference layout (float32: the weights' bytes, the scales, the bias)
// of KleidiAI-packed weights, rearranged on the GPU: each 4-bit value's
// byte and nibble in KleidiAI's layout is a function of its (row, k), the
// inverse of the packing routines' loops. Read through the bytes as int32
// words, so that no 8-bit storage is needed. The bias is always present
// (KleidiAI stores zeros where there was none): adding it changes nothing
// but a -0.0 to 0.0.
at::Tensor kleidi_to_reference(const at::Tensor& packed, int64_t n, int64_t k, int64_t bl) {
  auto opts = packed.options().dtype(at::kInt);
  at::Tensor words = packed.contiguous().view(at::kInt);  // (sizes are multiples of 4 bytes)
  at::Tensor row = at::arange(n, opts).view({n, 1});
  at::Tensor col = at::arange(k, opts).view({1, k});
  at::Tensor blk = at::floor_divide(row, 8), lane = at::remainder(row, 8);
  // The byte at offsets `off` (int32), as int32 values 0..255.
  auto bytes_at = [&](const at::Tensor& off) {
    at::Tensor w = words.index_select(0, at::floor_divide(off, 4).reshape({-1})).view(off.sizes());
    at::Tensor shift = at::mul(at::remainder(off, 4), 8);
    return at::bitwise_and(at::bitwise_right_shift(w, shift), 255);
  };
  // The int32 word at 4-aligned offsets `off`, as float32.
  auto float_at = [&](const at::Tensor& off) {
    return words.index_select(0, at::floor_divide(off, 4).reshape({-1})).view(off.sizes()).view(at::kFloat);
  };
  at::Tensor nib, scales, bias;
  if (bl == k) {
    int64_t k32 = (k + 31) / 32 * 32, stride = 8 * (k32 / 2 + 12);
    // byte (k0, k0 + 16) at ((t / 8) * 8 + lane) * 8 + t % 8 of the row's
    // block, t = 16 (k / 32) + k % 16; the low nibble for k % 32 < 16
    at::Tensor r = at::remainder(col, 32);
    at::Tensor t = at::add(at::mul(at::floor_divide(col, 32), 16), at::remainder(r, 16));
    at::Tensor off = at::add(at::mul(blk, stride),
                             at::add(at::mul(at::add(at::mul(at::floor_divide(t, 8), 8), lane), 8), at::remainder(t, 8)));
    at::Tensor b = bytes_at(off);
    // (stored as the signed value: the unsigned one ^ 8)
    nib = at::bitwise_xor(at::bitwise_and(at::where(at::ge(r, 16), at::bitwise_right_shift(b, 4), b), 15), 8);
    at::Tensor base = at::add(at::mul(blk, stride), 4 * k32 + 32).view({n});
    scales = at::mul(float_at(at::add(base, at::mul(lane.view({n}), 4))), 16.0f);  // (stored as scale / 16)
    bias = float_at(at::add(at::add(base, 32), at::mul(lane.view({n}), 4)));
  } else {
    int64_t nb = k / bl, per_block = 8 * (bl / 2) + 16, stride = nb * per_block + 64;
    // a uint16 per (32-value chunk c, segment s of 8 values, lane, pair w):
    // nibbles (k0, k0 + 16, k0 + 1, k0 + 17) from the lowest bits
    at::Tensor qb = at::floor_divide(col, bl), kk = at::remainder(col, bl);
    at::Tensor r = at::remainder(kk, 32), u = at::remainder(r, 16);
    at::Tensor in_block = at::add(at::add(at::mul(at::floor_divide(kk, 32), 128), at::mul(at::floor_divide(u, 8), 64)),
                                  at::add(at::mul(lane, 8), at::add(at::mul(at::floor_divide(at::remainder(u, 8), 2), 2),
                                                                    at::remainder(u, 2))));
    at::Tensor off = at::add(at::add(at::mul(blk, stride), at::mul(qb, per_block)), in_block);
    at::Tensor b = bytes_at(off);
    nib = at::bitwise_xor(at::bitwise_and(at::where(at::ge(r, 16), at::bitwise_right_shift(b, 4), b), 15), 8);
    // bfloat16 scales after each block's values: (lane, block) -> float32 bits
    at::Tensor qcol = at::arange(nb, opts).view({1, nb});
    at::Tensor soff = at::add(at::add(at::mul(blk, stride), at::mul(qcol, per_block)), at::add(at::mul(lane, 2), 8 * (bl / 2)));
    at::Tensor bits = at::bitwise_or(bytes_at(soff), at::bitwise_left_shift(bytes_at(at::add(soff, 1)), 8));
    scales = at::bitwise_left_shift(bits, 16).view(at::kFloat);
    bias = float_at(at::add(at::add(at::mul(blk, stride), nb * per_block + 32), at::mul(lane, 4)).view({n}));
  }
  // the reference bytes: k even in the low nibble
  at::Tensor pairs = nib.view({n, k / 2, 2});
  at::Tensor wbytes = at::bitwise_or(pairs.select(2, 0), at::bitwise_left_shift(pairs.select(2, 1), 4));
  return at::cat({wbytes.reshape({-1}).to(at::kFloat), scales.reshape({-1}), bias.reshape({-1})}, 0);
}

at::Tensor dyn_quant_matmul_4bit(const at::Tensor& inp, const at::Tensor& packed_in, int64_t block_size,
                                 int64_t in_features, int64_t out_features) {
  // KleidiAI's layout (uint8; the reference layout is float32): rearranged
  // into the reference layout first
  at::Tensor packed_weights = packed_in;
  if (packed_in.scalar_type() == at::kByte && is_vk(packed_in) && is_vk(inp) && in_features % 2 == 0 &&
      (block_size == in_features || (!(block_size % 32) && !(in_features % block_size)))) {
    TORCH_CHECK(packed_in.numel() == kleidi_packed_bytes(out_features, in_features, block_size),
                "_dyn_quant_matmul_4bit: uint8 packed weights (KleidiAI's layout) of ", packed_in.numel(),
                " bytes, expected ", kleidi_packed_bytes(out_features, in_features, block_size), " for ",
                out_features, " x ", in_features, " in blocks of ", block_size);
    packed_weights = kleidi_to_reference(packed_in, out_features, in_features, block_size);
  }
  // (ATen/native/LinearAlgebra.cpp _dyn_quant_matmul_4bit_cpu)
  auto M = inp.size(0);
  TORCH_CHECK(inp.dtype() == at::kFloat || (inp.dtype() == at::kBFloat16 && block_size == in_features),
              "_dyn_quant_matmul_4bit_cpu", " : expect input to be float32 or bfloat16 tensor.");
  TORCH_CHECK(block_size == in_features || (!(block_size % 32) && !(in_features % block_size)),
              "_dyn_quant_matmul_4bit_cpu", ": Group size should be multiple of 32, in_features [", in_features,
              "]. Provided ", block_size);
  // (The CPU reads the input as contiguous rows of in_features values.)
  TORCH_CHECK(inp.dim() == 2 && inp.size(1) == in_features, "_dyn_quant_matmul_4bit: expected input of shape [M, ",
              in_features, "], got ", inp.sizes());
  const char* label = inp.scalar_type() == at::kFloat ? "f32" : storage_label(at::kBFloat16);
  if (!all_vk({&inp, &packed_weights}) || label == nullptr ||
      M * std::max<int64_t>(in_features, out_features) >= (int64_t(1) << 31) ||
      packed_weights.numel() >= (int64_t(1) << 31)) {
    return on_cpu("aten::_dyn_quant_matmul_4bit", "", inp, packed_weights, block_size, in_features, out_features)[0]
        .toTensor();
  }
  int64_t N = out_features, K = in_features;
  at::Tensor output = at::empty({M, N}, inp.options());
  // (int4mm_kernel.cpp dyn_quant_matmul_4bit_kernel's checks)
  const int64_t weights_elements = N * K / 2;
  const int64_t scale_elements = N * (K / block_size);
  TORCH_CHECK(packed_weights.numel() >= (weights_elements + scale_elements), "Invalid packed weight tensor size");
  int64_t bias_elements = packed_weights.numel() - (weights_elements + scale_elements);
  if (bias_elements) {
    TORCH_CHECK(bias_elements == N, "Expected bias length to match output dimension");
  }
  if (output.numel() == 0) {
    return output;
  }
  at::Tensor x = inp.contiguous();
  at::Tensor packed = packed_weights.to(at::kFloat).contiguous();
  at::Tensor q = at::empty({M, K}, inp.options().dtype(at::kInt));
  at::Tensor rows = at::empty({M, 2}, inp.options().dtype(at::kFloat));
  uint32_t groupwise = block_size != K ? 1u : 0u;
  std::string kernel = std::string("qmm4_") + label;
  auto [gx, gz] = folded_groups((N + 31) / 32);  // (column blocks past kMaxGroups: folded into z)
  int64_t item = x.element_size();
  for (int64_t r0 = 0; r0 < M; r0 += kMaxGroups) {  // (rows in chunks of the grid's limit)
    int64_t rows_here = std::min<int64_t>(M - r0, kMaxGroups);
    Q4Params p{};
    p.inp = gpu_address(x) + static_cast<uint64_t>(r0 * K * item);
    p.q = gpu_address(q) + static_cast<uint64_t>(r0 * K * 4);
    p.rows = gpu_address(rows) + static_cast<uint64_t>(r0 * 2 * 4);
    p.packed = gpu_address(packed);
    p.out = gpu_address_out(output) + static_cast<uint64_t>(r0 * N * item);
    p.m = static_cast<uint32_t>(rows_here);
    p.n = static_cast<uint32_t>(N);
    p.k = static_cast<uint32_t>(K);
    p.bs = static_cast<uint32_t>(block_size);
    p.has_bias = bias_elements != 0 ? 1u : 0u;
    dispatch(kernel, {0u, groupwise}, p, static_cast<uint32_t>(rows_here));
    dispatch(kernel, {1u, groupwise}, p, gx, static_cast<uint32_t>((rows_here + 7) / 8), gz);
  }
  return output;
}

// ------------------------------------------------------------ float8 (_scaled_mm)

// (ATen/native/ScaledBlas.cpp: invalid_scaling_config, get_joint_scaling)
[[noreturn]] void invalid_scaling_config(const at::Tensor& mat_a, const at::Tensor& mat_b, const at::Tensor& scale_a,
                                         const at::Tensor& scale_b) {
  std::stringstream ss;
  ss << "Invalid scaling configuration.\n";
  ss << "- For TensorWise scaling, a and b should be float8, scales should be float and singletons.\n";
  ss << "- For RowWise scaling, a and b should be float8, scales should be float, scale_a should be (";
  ss << mat_a.size(0) << ", 1) and scale_b should be (1, " << mat_b.size(1) << "), and both should be contiguous.\n";
  ss << "Got mat_a.dtype()=" << mat_a.scalar_type();
  ss << ", scale_a.dtype()=" << scale_a.scalar_type() << ", scale_a.size()=" << scale_a.sizes()
     << ", scale_a.stride()=" << scale_a.strides();
  ss << ", mat_b.dtype()=" << mat_b.scalar_type();
  ss << ", scale_b.dtype()=" << scale_b.scalar_type() << ", scale_b.size()=" << scale_b.sizes()
     << " and scale_b.stride()=" << scale_b.strides();
  TORCH_CHECK_VALUE(false, ss.str());
}

bool is_tensorwise(const at::Tensor& t, const at::Tensor& scale) {
  return at::isFloat8Type(t.scalar_type()) && scale.scalar_type() == at::kFloat && scale.numel() == 1;
}

bool is_rowwise(const at::Tensor& t, const at::Tensor& scale) {
  return at::isFloat8Type(t.scalar_type()) && scale.scalar_type() == at::kFloat && scale.dim() == 2 &&
         scale.size(0) == t.size(0) && scale.size(1) == 1 && scale.is_contiguous();
}

at::Tensor& scaled_mm_out(const at::Tensor& mat1, const at::Tensor& mat2, const at::Tensor& scale_a,
                          const at::Tensor& scale_b, const std::optional<at::Tensor>& bias,
                          const std::optional<at::Tensor>& scale_result, std::optional<c10::ScalarType> out_dtype,
                          bool use_fast_accum, at::Tensor& out) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  if (!all_vk({&mat1, &mat2, &out})) {
    on_cpu("aten::_scaled_mm", "out", mat1, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out);
    return out;
  }
  // (ScaledBlas.cpp _scaled_mm_out_cpu, without its oneDNN path for AMX CPUs)
  TORCH_CHECK_VALUE(!out_dtype || *out_dtype == out.scalar_type(), "out_dtype must match output matrix type");
  bool tensorwise = false;
  if (is_tensorwise(mat1, scale_a) && is_tensorwise(mat2.t(), scale_b.t())) {
    tensorwise = true;
  } else if (!(is_rowwise(mat1, scale_a) && is_rowwise(mat2.t(), scale_b.t()))) {
    invalid_scaling_config(mat1, mat2, scale_a, scale_b);
  }
  // (_scaled_mm_out_cpu_emulated)
  TORCH_CHECK(mat1.dim() == 2, "mat1 must be a matrix");
  TORCH_CHECK(mat2.dim() == 2, "mat2 must be a matrix");
  TORCH_CHECK(mat1.sizes()[1] == mat2.sizes()[0], "mat_a and mat_b shapes cannot be multiplied (", mat1.sizes()[0],
              "x", mat1.sizes()[1], " and ", mat2.sizes()[0], "x", mat2.sizes()[1], ")");
  if (tensorwise) {
    TORCH_CHECK_VALUE(at::isFloat8Type(mat1.scalar_type()) && at::isFloat8Type(mat2.scalar_type()),
                      "mat1 and mat2 must be fp8 types, got: ", mat1.scalar_type(), mat2.scalar_type());
    TORCH_CHECK_VALUE(scale_a.numel() == 1 && scale_a.scalar_type() == at::kFloat, "scale_a must have 1 Float element");
    TORCH_CHECK_VALUE(scale_b.numel() == 1 && scale_b.scalar_type() == at::kFloat, "scale_b must have 1 Float element");
  } else {
    TORCH_CHECK_VALUE(at::isFloat8Type(mat1.scalar_type()) && at::isFloat8Type(mat2.scalar_type()),
                      "mat1 and mat_b must be fp8 types, got: ", mat1.scalar_type(), mat2.scalar_type());
    TORCH_CHECK_VALUE(scale_a.size(0) == mat1.size(0) && scale_a.size(1) == 1, "scale_a must have shape [",
                      mat1.size(0), ", 1], got [", scale_a.sizes(), "]");
    TORCH_CHECK_VALUE(scale_a.numel() == mat1.size(0) && scale_a.scalar_type() == at::kFloat, "scale_a must have ",
                      mat1.size(0), " Float elements, got ", scale_a.numel());
    TORCH_CHECK_VALUE(scale_b.numel() == mat2.size(1) && scale_b.scalar_type() == at::kFloat, "scale_b must have ",
                      mat2.size(1), " Float elements, got ", scale_b.numel());
    TORCH_CHECK_VALUE(scale_a.stride(1) == 1, "expected scale_a.stride(1) to be 1, but got ", scale_a.stride(1));
    TORCH_CHECK_VALUE(scale_b.stride(1) == 1, "expected scale_b.stride(1) to be 1, but got ", scale_b.stride(1));
  }
  TORCH_CHECK(!scale_result || (scale_result->numel() == 1 && scale_result->scalar_type() == at::kFloat),
              "scale_result must be a float scalar");
  TORCH_CHECK(!bias || bias->numel() == mat2.sizes()[1], "Bias must be size ", mat2.sizes()[1], " but got ",
              bias->numel());
  TORCH_CHECK(at::isFloat8Type(mat1.scalar_type()), "Expected mat1 to be Float8 matrix got ", mat1.scalar_type());
  TORCH_CHECK(at::isFloat8Type(mat2.scalar_type()), "Expected mat2 to be Float8 matrix got ", mat2.scalar_type());

  at::native::resize_output(out, {mat1.size(0), mat2.size(1)});
  const auto out_dtype_ = out_dtype.value_or(c10::ScalarType::BFloat16);
  // Upcasts are exact; scale factors multiply in float32 as the CPU's
  // at::mul(t, scale.item<float>()) does (a 0-dim tensor: no host read).
  at::Tensor a = mat1.to(at::kFloat), b = mat2.to(at::kFloat);
  if (tensorwise) {
    a = at::mul(a, scale_a.reshape({}));
    b = at::mul(b, scale_b.reshape({}));
  } else {
    a = at::mul(a, scale_a);
    b = at::mul(b, scale_b);
  }
  at::Tensor out_tmp = at::matmul(a, b);
  if (bias) {
    out_tmp.add_(*bias);
  }
  if (out_dtype_ == at::ScalarType::Float8_e4m3fn || out_dtype_ == at::ScalarType::Float8_e5m2) {
    float output_scale = scale_result.has_value() ? scale_result->item<float>() : 1.0f;
    out_tmp = at::mul(out_tmp, 1 / output_scale);
  }
  out.copy_(out_tmp.to(out.scalar_type()));
  return out;
}

at::Tensor scaled_mm(const at::Tensor& mat_a, const at::Tensor& mat_b, const at::Tensor& scale_a,
                     const at::Tensor& scale_b, const std::optional<at::Tensor>& bias,
                     const std::optional<at::Tensor>& scale_result, std::optional<c10::ScalarType> out_dtype,
                     bool use_fast_accum) {
  const auto out_dtype_ = out_dtype.value_or(mat_a.scalar_type());
  at::Tensor out = at::empty({0}, mat_a.options().dtype(out_dtype_));
  return scaled_mm_out(mat_a, mat_b, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out);
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  using namespace vk;
  m.impl("_weight_int8pack_mm", &weight_int8pack_mm);
  m.impl("_convert_weight_to_int4pack", &convert_weight_to_int4pack);
  m.impl("_weight_int4pack_mm", &weight_int4pack_mm);
  m.impl("_dyn_quant_pack_4bit_weight", &dyn_quant_pack_4bit_weight);
  m.impl("_dyn_quant_matmul_4bit", &dyn_quant_matmul_4bit);
  m.impl("_scaled_mm", &scaled_mm);
  m.impl("_scaled_mm.out", &scaled_mm_out);
}
