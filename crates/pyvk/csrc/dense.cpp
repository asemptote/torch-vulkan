// Dense linear algebra for device "vk", entirely on the GPU (M13): LU
// (lu_factor, lu, solve, inv, det, slogdet, lu_solve, lu_unpack), Cholesky
// (cholesky, cholesky_solve, cholesky_inverse), triangular solves, QR
// (geqrf, householder_product, ormqr, qr), symmetric eigendecomposition
// (eigh), SVD, least squares, tril/triu.
//
// Blocked algorithms over batches of matrices ([B, rows, cols], row-major):
// the steps LAPACK would do column by column (LU and QR panels, Cholesky
// diagonal blocks, inverses of small triangular blocks, row interchanges)
// run in shaders/factor.slang with one workgroup per matrix; the O(n^3)
// trailing updates are batched GEMMs (csrc/linalg.cpp). eigh reduces to a
// tridiagonal matrix and solves it by divide and conquer
// (shaders/stedc.slang; implicit QL, shaders/tridiag.slang, below 64), as
// LAPACK does; the SVD bidiagonalises from 32 columns. Small SVDs (and eigh
// of 2 x 2 and 3 x 3 matrices) use Jacobi methods (rotations of disjoint
// index pairs in parallel, round-robin ordering). All are accurate to
// working precision. docs/kernel-routes.md lists the routes and their
// thresholds. TORCH_VK_LINALG=cpu sends these ops to LAPACK on the CPU
// instead, as a reference for testing.
//
// Complex matrices (M14) run through the same code: factor.slang has complex
// variants following LAPACK's z* routines, and transposes that stand for
// adjoints here are conjugate transposes (adj()).

#include "vk.h"

#include "opcodes.h"

#include <ATen/native/Resize.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace vk {
namespace {

constexpr int64_t kBlock = 64;
// eigh: tridiagonal reduction from this n up, Jacobi below. On the UHD 620 the
// reduction is faster from n = 4 at any batch (64 matrices of 8 x 8: 14 ms
// against Jacobi's 43, float64); Jacobi only for 10^4 matrices of 2 x 2 or
// 3 x 3 (18 ms against 94 for 2 x 2).
constexpr int64_t kTridiagMin = 4;
constexpr int64_t kMaxBatch = 65535;  // workgroups per dispatch dimension

struct FactorParams {
  uint64_t a, piv, aux, aux2, info, pairs;
  uint32_t rows, cols, ld, k, b, sa, saux, saux2, npairs, spiv;
  float tol, pad;    // (SVD_ROUND)
  uint64_t smalls;  // (SVD_ROUND, SVD_SMALL: each matrix's negligible squared column norm, float32)
};
static_assert(sizeof(FactorParams) == 104, "must match shaders/factor.slang");

struct TriangleParams {
  uint64_t in, out;
  uint32_t batch, rows, cols;
  int32_t diag;
  int32_t in_sb, in_sr, in_sc, out_sb, out_sr, out_sc;
  uint32_t ngroups, pad;
};
static_assert(sizeof(TriangleParams) == 64, "must match shaders/triangle.slang");

// TORCH_VK_LINALG=cpu sends these ops to LAPACK on the CPU.
bool linalg_on_cpu() {
  static const bool cpu = [] {
    const char* v = std::getenv("TORCH_VK_LINALG");
    return v != nullptr && std::string(v) == "cpu";
  }();
  return cpu;
}

// Developer switches that force one route for every size, read once:
// TORCH_VK_EIGH_QL (eigh by QL, not divide and conquer) and
// TORCH_VK_SVD_JACOBI (svd by Jacobi, not bidiagonalisation); on for any
// value but empty and 0, as docs/api.md says of flags.
bool env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != 0 && std::string(v) != "0";
}
bool force_eigh_ql() {
  static const bool on = env_flag("TORCH_VK_EIGH_QL");
  return on;
}
bool force_svd_jacobi() {
  static const bool on = env_flag("TORCH_VK_SVD_JACOBI");
  return on;
}

bool float_dtype(at::ScalarType s) {
  bool f64 = has_feature(kFeatureFloat64);
  return s == at::kFloat || s == at::kComplexFloat || (f64 && (s == at::kDouble || s == at::kComplexDouble));
}

// Conjugate transpose of the last two dims (a plain transpose for real t),
// materialized for complex t: the kernels here read raw memory, which a lazy
// conjugate view would not change.
at::Tensor adj(const at::Tensor& t) {
  return t.is_complex() ? t.transpose(-2, -1).conj().resolve_conj() : t.transpose(-2, -1);
}

// |t|^2 element-wise, real.
at::Tensor abs2(const at::Tensor& t) {
  return t.is_complex() ? at::view_as_real(t.resolve_conj()).square().sum(-1) : t.square();
}

// The most elements of the matrices one launch of this file's kernels
// takes: they offset matrices and their workspaces (up to twice as large)
// in 32 bits (docs/log/M56).
constexpr int64_t kDenseElements = int64_t(1) << 30;

// kDenseElements, or fewer with TORCH_VK_DENSE_ELEMENTS=n (for tests: the
// pieces of M200 and M202 at small sizes; never more).
int64_t dense_elements() {
  static const int64_t n = [] {
    const char* env = std::getenv("TORCH_VK_DENSE_ELEMENTS");
    int64_t v = env != nullptr && *env != '\0' ? std::atoll(env) : 0;
    return v > 0 ? std::min(v, kDenseElements) : kDenseElements;
  }();
  return n;
}

// Matrices per launch for matrices of `per` elements.
int64_t chunk_matrices(int64_t per) {
  return std::clamp<int64_t>(dense_elements() / std::max<int64_t>(per, 1), 1, kMaxBatch);
}

// A batch of matrices this file handles: vk, float32/64 (or complex), at
// least 2-D, and as many matrices as one launch takes (at most kMaxBatch,
// and dense_elements() in all).
bool gpu_matrices(const at::Tensor& t) {
  if (linalg_on_cpu() || !is_vk(t) || t.dim() < 2 || !float_dtype(t.scalar_type())) {
    return false;
  }
  int64_t batch = 1, per = t.size(-2) * t.size(-1);
  for (int64_t d = 0; d + 2 < t.dim(); ++d) batch *= t.size(d);
  return per <= dense_elements() && batch <= chunk_matrices(per);
}

// As gpu_matrices, any number of matrices: for the ops that take them in
// pieces of one launch's (lu_factor, lu_solve: the LU family).
bool gpu_matrices_any(const at::Tensor& t) {
  if (linalg_on_cpu() || !is_vk(t) || t.dim() < 2 || !float_dtype(t.scalar_type())) {
    return false;
  }
  return t.size(-2) * t.size(-1) <= dense_elements();
}

// More matrices than one launch takes, otherwise as gpu_matrices: done in
// chunks of chunk_matrices (by the callers below).
bool gpu_matrices_chunked(const at::Tensor& t) {
  if (linalg_on_cpu() || !is_vk(t) || t.dim() < 3 || !float_dtype(t.scalar_type())) return false;
  int64_t batch = 1, per = t.size(-2) * t.size(-1);
  for (int64_t d = 0; d + 2 < t.dim(); ++d) batch *= t.size(d);
  return per <= dense_elements() && batch > chunk_matrices(per);
}

// [B, rows, cols] view (or copy) of t's matrices; B explicit so empty
// batches work. Lazy conjugate / negative views are materialized: the
// kernels read raw memory (and .contiguous() keeps a contiguous view lazy).
at::Tensor flat3(const at::Tensor& t) {
  int64_t batch = 1;
  for (int64_t d = 0; d + 2 < t.dim(); ++d) batch *= t.size(d);
  return t.resolve_conj().resolve_neg().reshape({batch, t.size(-2), t.size(-1)});
}

// [B, k] of a batch of vectors t [..., k].
at::Tensor flat2(const at::Tensor& t) {
  int64_t batch = 1;
  for (int64_t d = 0; d + 1 < t.dim(); ++d) batch *= t.size(d);
  return t.resolve_conj().resolve_neg().reshape({batch, t.size(-1)});
}

// [B, rows, cols] contiguous copy of t's matrices.
at::Tensor batched(const at::Tensor& t) {
  return flat3(t).clone(at::MemoryFormat::Contiguous);
}

std::vector<int64_t> batch_shape(const at::Tensor& t) {
  return std::vector<int64_t>(t.sizes().begin(), t.sizes().end() - 2);
}

std::vector<int64_t> with_tail(std::vector<int64_t> shape, std::initializer_list<int64_t> tail) {
  shape.insert(shape.end(), tail.begin(), tail.end());
  return shape;
}

// Dispatches factor.slang's `op` with one workgroup per matrix (or per pair
// and matrix when pairs != 0).
void factor(uint32_t op, FactorParams p, int64_t batch, at::ScalarType dtype, bool upper = false, bool unit = false,
            uint32_t pairs = 0) {
  if (batch == 0) {
    return;
  }
  std::string kernel = std::string("factor_") + dtype_label(dtype);
  if (pairs == 0) {
    dispatch(kernel, {op, upper ? 1u : 0u, unit ? 1u : 0u}, p, static_cast<uint32_t>(batch));
  } else {
    dispatch(kernel, {op, upper ? 1u : 0u, unit ? 1u : 0u}, p, pairs, static_cast<uint32_t>(batch));
  }
}

FactorParams params_for(const at::Tensor& a3) {
  FactorParams p{};
  p.a = gpu_address(a3);
  p.rows = static_cast<uint32_t>(a3.size(1));
  p.cols = static_cast<uint32_t>(a3.size(2));
  p.ld = static_cast<uint32_t>(a3.stride(1));
  p.sa = static_cast<uint32_t>(a3.stride(0));
  return p;
}

// An empty tensor of `sizes` whose matrices (last two dims) are column-major.
at::Tensor empty_column_major(at::IntArrayRef sizes, const at::TensorOptions& opts) {
  std::vector<int64_t> strides(sizes.size());
  int64_t step = 1;
  int64_t n = static_cast<int64_t>(sizes.size());
  for (int64_t d : {n - 2, n - 1}) {
    if (d >= 0) {
      strides[d] = step;
      step *= std::max<int64_t>(sizes[d], 1);
    }
  }
  for (int64_t d = n - 3; d >= 0; --d) {
    strides[d] = step;
    step *= std::max<int64_t>(sizes[d], 1);
  }
  return at::empty_strided(sizes, strides, opts);
}

// ---------------------------------------------------------------- triangular solves

struct TrinvParams {
  uint64_t a, inv;
  uint32_t ld, sa, k, b, batch, bp;
};
static_assert(sizeof(TrinvParams) == 40, "must match shaders/trinv.slang");

// shaders/trinv.slang (M195) forms the inverses with their columns in shared
// memory, several small blocks to a workgroup: the same arithmetic as
// factor.slang's TRI_INV, which goes through global memory. Its shared memory
// is the workgroup's blocks' lower triangles, xs entries (rounded up to 128
// so that few variants are built): at most 16 KiB, which every device has,
// except for 64 x 64 blocks in float64 and complex64 and blocks of more than
// 44 rows in complex128 (up to 32 KiB; complex128 64 x 64 takes TRI_INV).
// Blocks of up to 32 rows everywhere; larger ones on AMD GPUs only: on the
// HD 530 they were as fast at 48 rows and slower at 64 (up to 1.8x), a
// workgroup's 64 threads on one block, where TRI_INV's 256 had more
// in flight; not yet measured elsewhere. TORCH_VK_TRI_INV_SHARED=0 takes
// TRI_INV always.
constexpr int64_t kTrinvWG = 64;  // WG in shaders/trinv.slang
bool trinv_shared(at::ScalarType t, int64_t b, int64_t xs) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_TRI_INV_SHARED");
    return e == nullptr || std::string(e) != "0";
  }();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  int64_t bytes = xs * static_cast<int64_t>(c10::elementSize(t));
  return on && (b <= 32 || amd) && (bytes <= 16384 || (bytes <= 32768 && has_feature(kFeatureShared32K)));
}

// Inverses [B, b, b] of the b x b triangular blocks at (k, k) of a3.
at::Tensor block_inverse(const at::Tensor& a3, int64_t k, int64_t b, bool upper, bool unit) {
  at::Tensor inv = at::empty({a3.size(0), b, b}, a3.options());
  int64_t batch = a3.size(0), bp = 1;
  while (bp < b) bp *= 2;
  int64_t bpw = kTrinvWG / std::min(bp, kTrinvWG);  // blocks per workgroup
  int64_t xs = (bpw * (b * (b + 1) / 2) + 127) / 128 * 128;
  bool shared = b >= 1 && b <= kBlock && trinv_shared(a3.scalar_type(), b, xs);
  // (in dispatches of at most kMaxBatch workgroups: a matrix broadcast
  // against more right-hand sides than that, M184)
  int64_t per = shared ? bpw * kMaxBatch : kMaxBatch;
  for (int64_t z0 = 0; z0 < batch; z0 += per) {
    int64_t nb = std::min(per, batch - z0);
    at::Tensor a = a3.narrow(0, z0, nb), out = inv.narrow(0, z0, nb);
    if (shared) {
      TrinvParams p{};
      p.a = gpu_address(a);
      p.inv = gpu_address(out);
      p.ld = static_cast<uint32_t>(a.stride(1));
      p.sa = static_cast<uint32_t>(a.stride(0));
      p.k = static_cast<uint32_t>(k);
      p.b = static_cast<uint32_t>(b);
      p.batch = static_cast<uint32_t>(nb);
      p.bp = static_cast<uint32_t>(bp);
      dispatch(std::string("trinv_") + dtype_label(a.scalar_type()),
               {upper ? 1u : 0u, unit ? 1u : 0u, static_cast<uint32_t>(xs)}, p,
               static_cast<uint32_t>((nb + bpw - 1) / bpw));
    } else {
      FactorParams p = params_for(a);
      p.aux = gpu_address(out);
      p.saux = static_cast<uint32_t>(b * b);
      p.k = static_cast<uint32_t>(k);
      p.b = static_cast<uint32_t>(b);
      factor(op::FACTOR_TRI_INV, p, nb, a.scalar_type(), upper, unit);
    }
  }
  return inv;
}

struct TrsvParams {
  uint64_t a, y, x, inv;
  uint32_t n, k, ld, sa, s, b, nblocks, row0, rows, ib;
};
static_assert(sizeof(TrsvParams) == 72, "must match shaders/trsv.slang");

// Matrices of more than one block with right-hand sides up to this many go
// through shaders/trsv.slang (a dispatch per diagonal block; M131), others
// through block inverses and products (batched products are faster for one
// block, and for many columns): 128 on AMD, 64 elsewhere (M188: the HD 530's
// products are as fast from 64 columns, the L40S's from 64, M131).
// TORCH_VK_TRSV_COLS=n sets it (0: products always).
int64_t trsv_max_cols() {
  static const char* env = std::getenv("TORCH_VK_TRSV_COLS");
  if (env != nullptr) return std::atoll(env);
  VK_PER_DEVICE(int64_t, n, vkt_vendor_id() == 0x1002 ? 128 : 64);
  return n;
}

// The inverses [B, nblocks, ib, ib] (ib = min(kBlock, n)) of every kBlock x
// kBlock diagonal block of the triangular t3 [B, n, n] (row- or column-major),
// in one dispatch of shaders/trsv.slang (its OP 0: factor.slang's TRI_INV
// inverses). Needs float32 or 32 KiB of shared memory.
at::Tensor all_block_inverses(const at::Tensor& t3, bool upper, bool unit) {
  int64_t B = t3.size(0), n = t3.size(1);
  int64_t nblocks = (n + kBlock - 1) / kBlock, ib = std::min(kBlock, n);
  at::Tensor inv = at::empty({B, nblocks, ib, ib}, t3.options());
  TrsvParams p{};
  p.a = gpu_address(t3);
  p.inv = gpu_address(inv);
  p.n = static_cast<uint32_t>(n);
  bool trans = t3.stride(2) != 1;
  p.ld = static_cast<uint32_t>(trans ? t3.stride(2) : t3.stride(1));
  p.sa = static_cast<uint32_t>(t3.stride(0));
  p.nblocks = static_cast<uint32_t>(nblocks);
  p.ib = static_cast<uint32_t>(ib);
  p.rows = static_cast<uint32_t>(B);  // (OP 0: the matrices)
  std::string kernel = std::string("trsv_") + dtype_label(t3.scalar_type());
  dispatch(kernel, {0u, upper ? 1u : 0u, unit ? 1u : 0u, 1u, trans ? 1u : 0u}, p,
           static_cast<uint32_t>((B * nblocks + 3) / 4));
  return inv;
}

// Y <- T^{-1} Y as triangular_solve_inplace, in shaders/trsv.slang.
void trsv(const at::Tensor& t3, const at::Tensor& y, bool upper, bool unit) {
  int64_t B = t3.size(0), n = t3.size(1), k = y.size(2);
  int64_t nblocks = (n + kBlock - 1) / kBlock;
  int64_t ib = std::min(kBlock, n);
  at::Tensor inv = at::empty({B, nblocks, ib, ib}, t3.options());
  at::Tensor x = at::empty_like(y);
  TrsvParams p{};
  p.a = gpu_address(t3);
  p.y = gpu_address(y);
  p.x = gpu_address(x);
  p.inv = gpu_address(inv);
  p.n = static_cast<uint32_t>(n);
  p.k = static_cast<uint32_t>(k);
  bool trans = t3.stride(2) != 1;  // (column-major: stride(1) is 1)
  p.ld = static_cast<uint32_t>(trans ? t3.stride(2) : t3.stride(1));
  p.sa = static_cast<uint32_t>(t3.stride(0));
  p.nblocks = static_cast<uint32_t>(nblocks);
  p.ib = static_cast<uint32_t>(ib);
  std::string kernel = std::string("trsv_") + dtype_label(t3.scalar_type());
  uint32_t up = upper ? 1u : 0u, un = unit ? 1u : 0u, tr = trans ? 1u : 0u, bz = static_cast<uint32_t>(B);
  p.rows = static_cast<uint32_t>(B);  // (OP 0: the matrices)
  dispatch(kernel, {0u, up, un, 1u, tr}, p, static_cast<uint32_t>((B * nblocks + 3) / 4));
  uint32_t cols = k <= 1 ? 1u : k <= 2 ? 2u : k <= 4 ? 4u : 8u;
  int64_t rpg = 64;  // (RW)
  uint32_t gy = static_cast<uint32_t>((k + cols - 1) / cols);
  for (int64_t bi = 0; bi < nblocks; ++bi) {
    // Lower: top-down (forward substitution); upper: bottom-up.
    int64_t blk = upper ? nblocks - 1 - bi : bi;
    int64_t s = blk * kBlock, b = std::min(kBlock, n - s);
    int64_t row0 = upper ? 0 : s + b, rows = upper ? s : n - s - b;
    p.s = static_cast<uint32_t>(s);
    p.b = static_cast<uint32_t>(b);
    p.row0 = static_cast<uint32_t>(row0);
    p.rows = static_cast<uint32_t>(rows);
    uint32_t gx = static_cast<uint32_t>(std::max<int64_t>(1, (rows + rpg - 1) / rpg));
    dispatch(kernel, {1u, up, un, cols, tr}, p, gx, gy, bz);
  }
  y.copy_(x);
}

// TORCH_VK_TRSM_FUSED=0: the general route's inverse and copy per block,
// as before M188.
bool trsm_fused() {
  static const bool on = [] {
    const char* env = std::getenv("TORCH_VK_TRSM_FUSED");
    return env == nullptr || std::atoi(env) != 0;
  }();
  return on;
}

// Y <- T^{-1} Y for square triangular T [B, n, n] (row- or column-major
// matrices) and Y [B, n, k] (contiguous).
void triangular_solve_inplace(const at::Tensor& t3_, const at::Tensor& y, bool upper, bool unit) {
  int64_t n = t3_.size(1), cols = y.size(2);
  if (cols > 0 && cols <= trsv_max_cols() && n > kBlock && n <= kMaxBatch * 64 && t3_.size(0) <= kMaxBatch &&
      t3_.size(0) * ((n + kBlock - 1) / kBlock) <= 4 * kMaxBatch &&
      y.is_contiguous() && (t3_.stride(2) == 1 || t3_.stride(1) == 1) &&
      (t3_.scalar_type() == at::kFloat || has_feature(kFeatureShared32K))) {  // (25 KiB of shared memory)
    trsv(t3_, y, upper, unit);
    return;
  }
  at::Tensor t3 = t3_.contiguous();
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  // Every block's inverse in one dispatch where trsv.slang runs (the same
  // inverses as block_inverse's), and each block's solution written to x
  // (one product, not a product and a copy into y), copied to y at the end:
  // two launches per block instead of four, and the same results (M188).
  int64_t B = t3.size(0), nblocks = (n + kBlock - 1) / kBlock;
  bool fused = trsm_fused() && nblocks > 1 && B * nblocks <= 4 * 65535 &&
               (t3.scalar_type() == at::kFloat || has_feature(kFeatureShared32K));
  at::Tensor invs = fused ? all_block_inverses(t3, upper, unit) : at::Tensor();
  at::Tensor x = fused ? at::empty_like(y) : y;
  for (int64_t bi = 0; bi < nblocks; ++bi) {
    // Lower: top-down (forward substitution); upper: bottom-up.
    int64_t blk = upper ? nblocks - 1 - bi : bi;
    int64_t k = blk * kBlock, b = std::min(kBlock, n - k);
    at::Tensor xk = x.narrow(1, k, b);
    if (fused) {
      // (a short last block's inverse with its own rows: the products then
      // take block_inverse's route, and give its results, for every shape)
      at::Tensor inv = invs.select(1, blk);
      if (b < inv.size(1)) inv = inv.narrow(1, 0, b).narrow(2, 0, b).contiguous();
      at::bmm_out(xk, inv, y.narrow(1, k, b));
    } else {
      xk.copy_(at::bmm(block_inverse(t3, k, b, upper, unit), xk));
    }
    if (upper && k > 0) {
      y.narrow(1, 0, k).baddbmm_(t3.narrow(1, 0, k).narrow(2, k, b), xk, 1.0, -1.0);
    } else if (!upper && k + b < n) {
      y.narrow(1, k + b, n - k - b).baddbmm_(t3.narrow(1, k + b, n - k - b).narrow(2, k, b), xk, 1.0, -1.0);
    }
  }
  if (fused) y.copy_(x);
}

// Matrices per launch of the batched LU routes, by an estimate of the
// largest single dispatch's work: SMALL, getrf_small and PANEL take a matrix
// (or a panel of at most 64 columns) in one dispatch, m min(n, 64)
// min(m, n, 64) multiply-adds per matrix; the solve (LU_SOLVE, or a block
// inverse and its products) n min(n, 64) (min(n, 64) + min(k, 64)). At most
// launch_work(t) such units (of 4-byte elements: twice for float64 and
// complex64, four times for complex128) a launch: on the HD 530 PANEL took
// 0.6 to 1 ns a unit (40 x 40), so 2^28 units a dispatch stays under 0.3 s
// there, well under Windows' 2 s TDR (M201); faster GPUs take more
// (work_scale). At least 8 matrices, so in_pieces leaves 4 or more in each
// piece, the routes of the whole batch. TORCH_VK_LU_WORK=n sets the units
// on every device (0: no limit but the launch's).
int64_t lu_launch_work() {
  static const int64_t n = [] {
    const char* env = std::getenv("TORCH_VK_LU_WORK");
    return env != nullptr && *env != '\0' ? std::atoll(env) : int64_t(-1);
  }();
  return n;
}

// The device's float32 lanes over 96: the HD 530's 192 at about half the
// clock of the GPUs counted here (compute units of 64 lanes on AMD, SMs and
// Xe cores of 128 on NVIDIA and Intel), at least 1, so the HD 530, Mali and
// devices of unknown size keep 2^28 units. 8 on a 12-CU AMD iGPU, which runs
// qr, ldl_factor and the one-kernel eigh and svd 4 to 10 times as fast as
// the HD 530 (M206).
int64_t work_scale() {
  uint32_t vendor = vkt_vendor_id();
  int64_t lanes = vendor == 0x1002 ? 64 : vendor == 0x10DE || vendor == 0x8086 ? 128 : 0;
  return std::max<int64_t>(static_cast<int64_t>(vkt_compute_units()) * lanes / 96, 1);
}

// The units a launch: TORCH_VK_LU_WORK, or 2^28 times the device's scale,
// at most 8 for float64 and complex128 (which GPUs other than the HD 530's
// kind run at 1/16 to 1/64 of float32's rate; 8 is what AMD's iGPU needs to
// take 4096 matrices of 64 x 64 in one piece, as main does) and 64 for the
// others (an L40S's count would give 189: not yet measured against the
// 0.5 s a dispatch, M206).
int64_t launch_work(at::ScalarType t) {
  if (int64_t env = lu_launch_work(); env >= 0) {
    return env;
  }
  VK_PER_DEVICE(int64_t, scale, work_scale());
  bool f64 = t == at::kDouble || t == at::kComplexDouble;
  return (int64_t(1) << 28) * std::min<int64_t>(scale, f64 ? 8 : 64);
}
int64_t work_matrices(int64_t work, at::ScalarType t) {
  int64_t w = std::max<int64_t>(static_cast<int64_t>(c10::elementSize(t)) / 4, 1), budget = launch_work(t);
  if (budget <= 0) return std::numeric_limits<int64_t>::max();
  return std::max<int64_t>(budget / std::max<int64_t>(work * w, 1), 8);
}

// [i, i + len) pieces of a batch of B, of at most `step` matrices, as equal
// as can be (their sizes differ by at most one, so none is below half of
// `step`: the routes chosen by batch size are those of the whole).
template <class F>
void in_pieces(int64_t B, int64_t step, F f) {
  int64_t pieces = (B + step - 1) / step, len = B / pieces, longer = B % pieces;
  for (int64_t p = 0, i = 0; p < pieces; ++p) {
    int64_t l = len + (p < longer ? 1 : 0);
    f(i, l);
    i += l;
  }
}

// The matrices of a piece for a factorisation of t's matrices whose largest
// dispatch does `work` units a matrix (M201's bound, as for LU: eigh, svd
// and LDL take a matrix in one kernel, QR a panel), where t's are more than
// one launch takes or the bound allows; 0 where one launch takes them all.
// Pieces have at least 4 matrices (in_pieces), the routes of the whole
// batch (M206).
int64_t piece_matrices(const at::Tensor& t, int64_t work) {
  int64_t B = 1;
  for (int64_t d = 0; d + 2 < t.dim(); ++d) B *= t.size(d);
  int64_t step = std::min(chunk_matrices(t.size(-2) * t.size(-1)), work_matrices(work, t.scalar_type()));
  return B > step ? step : 0;
}

// An output of a factorisation in pieces: the tensor, its shape past the
// batch dimensions, and its dtype.
struct PieceOut {
  at::Tensor* t;
  std::vector<int64_t> tail;
  at::ScalarType dtype;
};

// Runs f(i, len, outs) for each piece of a batch `bs` of B matrices, outs
// narrowed to the piece's matrices, where every output, resized to the
// whole batch, is contiguous and of its dtype: the pieces then write their
// results in place (gathering them cost 6 to 19% of qr and ldl_factor at
// 4096 x 64 x 64, M206). False, with nothing run, where one is not.
template <class F>
bool pieces_into(const std::vector<int64_t>& bs, int64_t B, int64_t step, std::vector<PieceOut> outs, F f) {
  for (auto& o : outs) {
    std::vector<int64_t> shape = bs;
    shape.insert(shape.end(), o.tail.begin(), o.tail.end());
    at::native::resize_output(*o.t, shape);
    if (!o.t->is_contiguous() || o.t->scalar_type() != o.dtype) {
      return false;
    }
  }
  in_pieces(B, step, [&](int64_t i, int64_t len) {
    std::vector<at::Tensor> v;
    for (auto& o : outs) {
      std::vector<int64_t> shape{B};
      shape.insert(shape.end(), o.tail.begin(), o.tail.end());
      v.push_back(o.t->view(shape).narrow(0, i, len));
    }
    f(i, len, v);
  });
  return true;
}

// QR's work a matrix (its panels, as LU's: M201) for piece_matrices.
int64_t qr_work(const at::Tensor& t) {
  int64_t m = t.size(-2), n = t.size(-1);
  return m * std::min<int64_t>(n, kBlock) * std::min<int64_t>({m, n, kBlock});
}

// t's matrices as [B, rows, cols] (a view where it can be).
at::Tensor matrices3(const at::Tensor& t) {
  return t.reshape({-1, t.size(-2), t.size(-1)});
}

// Runs f(i, y) to solve, in place, the pieces y of x3 [B, n, k] (contiguous;
// matrices of order n, in `dtype`): where one matrix's k columns are more
// than a launch takes (dense_elements() / n), slabs of at most that many,
// as equal as can be, each copied to a contiguous tensor and back; in each
// slab, pieces of at most one launch's matrices and M201's work bound
// (in_pieces, as for LU). i: the piece's first matrix. A slab of more than
// 256 columns takes the route all k would (trsv only up to 128, M188), and
// each column is solved on its own, so each result is a smaller batch's
// (M202). (No slabs for the work bound: products of many columns are fast,
// and LDL_SOLVE's dispatches take as long with fewer columns, M202.)
template <class F>
void solve_in_pieces(const at::Tensor& x3, int64_t n, at::ScalarType dtype, F f) {
  int64_t B = x3.size(0), k = x3.size(2);
  if (B == 0 || k == 0) {
    return;
  }
  int64_t c = std::min<int64_t>(n, kBlock);
  int64_t w = std::min(k, std::max<int64_t>(dense_elements() / std::max<int64_t>(n, 1), 1)), slabs = (k + w - 1) / w;
  int64_t step = std::min({chunk_matrices(n * n), chunk_matrices(n * w),
                           work_matrices(n * c * (c + std::min<int64_t>(w, kBlock)), dtype)});
  in_pieces(k, w, [&](int64_t j, int64_t wl) {
    in_pieces(B, step, [&](int64_t i, int64_t len) {
      at::Tensor y = x3.narrow(0, i, len);
      if (slabs == 1) {
        f(i, y);
        return;
      }
      y = y.narrow(2, j, wl);
      at::Tensor s = y.contiguous();
      f(i, s);
      y.copy_(s);
    });
  });
}

// Solves op(A) X = B (left) or X op(A) = B (right) for triangular A [B, n, n]
// and B [B, n, k] / [B, k, n]; returns X [B, ...] (new tensor).
at::Tensor tri_solve(const at::Tensor& a3, const at::Tensor& b3, bool upper, bool left, bool unit) {
  // (any number of matrices and right-hand sides, in pieces: solve_in_pieces)
  int64_t n = a3.size(1);
  if (left) {
    at::Tensor y = b3.clone(at::MemoryFormat::Contiguous);
    solve_in_pieces(y, n, y.scalar_type(), [&](int64_t i, const at::Tensor& yp) {
      triangular_solve_inplace(a3.narrow(0, i, yp.size(0)), yp, upper, unit);
    });
    return y;
  }
  // X A = B  <=>  A^T X^T = B^T, with A^T triangular the other way.
  at::Tensor at3 = a3.transpose(1, 2);
  // (a copy: contiguous() would return B itself when its transpose is contiguous)
  at::Tensor y = b3.transpose(1, 2).clone(at::MemoryFormat::Contiguous);
  solve_in_pieces(y, n, y.scalar_type(), [&](int64_t i, const at::Tensor& yp) {
    triangular_solve_inplace(at3.narrow(0, i, yp.size(0)), yp, !upper, unit);
  });
  return y.transpose(1, 2);
}

// ---------------------------------------------------------------- LU

struct GetrfParams {
  uint64_t a, piv, info, pval, pidx, pos;
  uint32_t rows, cols, ld, sa, k, b, j, spiv, groups, chunks;
  uint64_t x;
};
static_assert(sizeof(GetrfParams) == 96, "must match shaders/getrf.slang");
constexpr int64_t kGetrfRows = 32;  // RW in shaders/getrf.slang
constexpr int64_t kGetrfPanelRows = 256;  // PANEL_ROWS in shaders/getrf.slang

// START and STEP run on at most this many workgroups per matrix, each taking
// as many chunks of kGetrfRows rows as that needs (M137): every workgroup of
// a STEP reduces every workgroup's candidate, and a workgroup per 32 rows
// cost far more than a few workgroups on the HD 530 (best at about 8 in all,
// across the batch) and, for one matrix or two, on the AMD iGPU (best at
// 8 to 16; batches of 4 or more were fastest with no limit). So: with the
// device's compute units known, max(units, 16) for fewer than 4 matrices and
// no limit for more; unknown (the HD 530 reports none), 8 shared by the
// batch. TORCH_VK_LU_GROUPS=n sets n per matrix.
// (also the QR panel's, M180)
int64_t default_panel_groups(int64_t batch) {
  int64_t units = vkt_compute_units();
  if (units > 0) {
    return batch >= 4 ? std::numeric_limits<int32_t>::max() : std::max<int64_t>(units, 16);
  }
  return std::max<int64_t>(8 / batch, 1);
}

int64_t env_groups(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && *e != '\0' ? std::max<int64_t>(std::atoll(e), 1) : 0;
}

int64_t lu_groups(int64_t batch) {
  static const int64_t env = env_groups("TORCH_VK_LU_GROUPS");
  return env > 0 ? env : default_panel_groups(batch);
}

// Panels of at most this many rows run on one workgroup per matrix
// (getrf.slang's PANEL: one dispatch instead of 66; M133), up to 128 rows
// for fewer than 4 matrices, where the column-per-dispatch STEPs' many
// workgroups win on the taller panels. TORCH_VK_LU_PANEL_ROWS=n sets it
// (0: a dispatch per column always), up to 256.
int64_t lu_panel_rows() {
  static const int64_t n = [] {
    const char* env = std::getenv("TORCH_VK_LU_PANEL_ROWS");
    return std::min<int64_t>(env != nullptr ? std::atoll(env) : kGetrfPanelRows, kGetrfPanelRows);
  }();
  return n;
}

// Matrices of at most 16 rows and columns, and of at most 64 when there
// are fewer than 4 or on AMD GPUs, factor in one dispatch, several to a
// workgroup with their rows in registers (getrf.slang's SMALL; M185, M196):
// for 4 or more larger ones PANEL was faster on the HD 530 (up to 2.2x at
// 64 x 64), SMALL on the AMD iGPU at every size measured. TORCH_VK_LU_SMALL=0
// takes the panel route below.
bool lu_small(int64_t batch, int64_t m, int64_t n) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_LU_SMALL");
    return e == nullptr || std::string(e) != "0";
  }();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  return on && m <= kBlock && n <= kBlock && ((m <= 16 && n <= 16) || batch < 4 || amd);
}

// Matrices of 33 to 64 rows and at most as many columns in one dispatch,
// 64 lanes a matrix and four a workgroup (getrf.slang's LANES; M291), for
// batches of at least 2^12 columns in all, except on AMD GPUs: PANEL and
// SWAP's factors and pivots, the route it replaces there, in 0.45 of its
// time on the HD 530 for 1024 of 64 x 64 in float32 and 0.43 in float64
// (PANEL's one workgroup a matrix against LANES's four; 64 float32
// matrices of 33 or 48 rows were no faster, of 64 twice as fast). Not for
// wider matrices, whose columns past the rows PANEL's route updates by
// products, rounding differently from LANES's elimination of the whole
// width. Not on AMD GPUs, where getrf_small was faster in 34 of 36 cases on
// the 680M (1024 of 64 x 64: 5.7 ms against 20 in float32, 12 against 48
// in float64). TORCH_VK_LU_LANES=0 never; =1 for every matrix of at most 64 rows
// and columns, on any GPU.
int lu_lanes_env() {
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_LU_LANES");
    return e == nullptr || *e == '\0' ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  return env;
}

bool lu_lanes(int64_t batch, int64_t m, int64_t n) {
  int env = lu_lanes_env();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  if (env == 0 || m > kBlock || n > kBlock) {
    return false;
  }
  return env == 1 || (!amd && m > 32 && n <= m && batch * n >= 4096);
}

struct GetrfSmallParams {
  uint64_t a, piv, info;
  uint32_t rows, cols, ld, sa, spiv, batch;
};
static_assert(sizeof(GetrfSmallParams) == 48, "must match shaders/getrf_small.slang");

// SMALL with each step's pivot found by subgroup reductions (shaders/
// getrf_small.slang; #52, M197): SMALL's results, two barriers a column in
// place of SMALL's 3 + log2(rows). By default on Intel GPUs for 4 or more
// matrices of 17 to 32 rows and at most as many columns, which took PANEL
// (not wider ones, whose results would change: PANEL's route updates the
// columns right of its panel by products, which round differently from
// SMALL's elimination of the whole width, getf2's): lu_factor of 4096 32 x 32
// matrices on the HD 530 in 0.34 of PANEL's time in float32, 0.52 in
// float64, 0.49 in complex64 and 0.47 in complex128 (SMALL as it is: 0.54
// and 0.75 in float32 and float64). On AMD GPUs, where SMALL takes every
// matrix of at most 64 rows and columns (M196), for those with more than 32
// rows or columns (any batch, any shape: SMALL's results): 4096 of 48 x 48
// on the AMD iGPU in 0.75 of SMALL's time in float32 and 0.76 in float64,
// of 64 x 64 in 0.84 and 0.76 (no faster than SMALL at 32 and below).
// Elsewhere unmeasured. It needs subgroups of a size the pipeline can
// require, with votes and arithmetic (kernels.rs). TORCH_VK_LU_SMALL_SG=0
// turns it off; =1 takes it wherever it can run, for matrices of at most 64
// rows and columns (more than 32: 16 columns a thread, which spill on the
// HD 530); =tree as =1 with each pivot from SMALL's tree (tests).
int lu_small_sg_env() {
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_LU_SMALL_SG");
    if (e == nullptr || *e == '\0') return -1;
    return std::string(e) == "tree" ? 2 : std::atoi(e) != 0 ? 1 : 0;
  }();
  return env;
}

bool lu_small_sg(at::ScalarType t, int64_t batch, int64_t m, int64_t n) {
  int env = lu_small_sg_env();
  VK_PER_DEVICE(bool, intel, vkt_vendor_id() == 0x8086);
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  if (env == 0 || m > kBlock || n > kBlock) {
    return false;
  }
  if (env < 0 && !(intel && m <= 32 && n <= m && m > 16 && batch >= 4) && !(amd && std::max(m, n) > 32)) {
    return false;
  }
  std::string name = std::string("getrf_small_") + dtype_label(t);
  return vkt_kernel_subgroup_size(name.c_str()) > 0;
}

struct GetrfTallParams {
  uint64_t a, piv, info;
  uint32_t rows, ld, sa, k, b, spiv;
};
static_assert(sizeof(GetrfTallParams) == 48, "must match shaders/getrf_tall.slang");
constexpr int64_t kTallRows = 1024;  // WG x the largest ROWQ in shaders/getrf_tall.slang

// Panels taller than PANEL's, of up to kTallRows rows, on one workgroup per
// matrix with a strip of the panel in registers (shaders/getrf_tall.slang;
// #52, M187): one dispatch instead of START and a STEP per column. By
// default on AMD GPUs only: faster there (lu_factor at n = 1024 in 0.67x
// the time on an AMD iGPU), slower on the HD 530 (one workgroup on one of
// its three subslices, against STEP's several), not yet measured elsewhere.
// It needs subgroups of a size the pipeline can require (kernels.rs).
// TORCH_VK_LU_TALL=0 takes START and the STEPs always, =1 this wherever it
// can run.
bool lu_tall(at::ScalarType t) {
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_LU_TALL");
    return e == nullptr || *e == '\0' ? -1 : std::atoi(e);
  }();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  if (env == 0 || (env < 0 && !amd)) {
    return false;
  }
  std::string name = std::string("getrf_tall_") + dtype_label(t);
  return vkt_kernel_subgroup_size(name.c_str()) > 0;
}

// The tallest panel getrf_tall takes: kTallRows, or TORCH_VK_LU_TALL_ROWS=n
// (at most kTallRows).
int64_t lu_tall_rows() {
  static const int64_t n = [] {
    const char* e = std::getenv("TORCH_VK_LU_TALL_ROWS");
    return std::min<int64_t>(e != nullptr && *e != '\0' ? std::atoll(e) : kTallRows, kTallRows);
  }();
  return n;
}

struct Lu {
  at::Tensor lu;     // [B, m, n]
  at::Tensor piv;    // [B, min(m, n)] int32, 1-based
  at::Tensor info;   // [B] int32
};

// The factors of r.lu's matrices in place (r.lu [B, m, n] contiguous; r.piv
// [B, min(m, n)], r.info [B] zeros): as many as one launch takes
// (chunk_matrices), lu_factor's pieces.
void lu_factor_into(const Lu& r, bool pivot, const at::Tensor* rhs = nullptr) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  const at::Tensor& a = r.lu;  // (its dtype and options)
  int64_t B = r.lu.size(0), m = r.lu.size(1), n = r.lu.size(2), kmax = std::min(m, n);
  if (B == 0 || kmax == 0) {
    return;
  }
  std::string kernel = std::string("getrf_") + dtype_label(a.scalar_type());
  uint32_t unit = pivot ? 0u : 1u, bz = static_cast<uint32_t>(B);
  if (rhs != nullptr || lu_lanes(B, m, n)) {  // (with rhs: the whole batch's choice, lu_fused)
    GetrfParams g{};
    g.a = gpu_address(r.lu);
    g.piv = gpu_address(r.piv);
    g.info = gpu_address(r.info);
    g.rows = static_cast<uint32_t>(m);
    g.cols = static_cast<uint32_t>(n);
    g.ld = static_cast<uint32_t>(r.lu.stride(1));
    g.sa = static_cast<uint32_t>(r.lu.stride(0));
    g.spiv = static_cast<uint32_t>(kmax);
    g.chunks = bz;  // (LANES: the batch)
    if (rhs != nullptr) {
      g.x = gpu_address(*rhs);
      g.k = static_cast<uint32_t>(rhs->size(2));
    }
    dispatch(kernel, {op::GETRF_LANES, unit}, g, static_cast<uint32_t>((B + 3) / 4), 1u);
    return;
  }
  if (lu_small_sg(a.scalar_type(), B, m, n)) {
    GetrfSmallParams g{gpu_address(r.lu), gpu_address(r.piv), gpu_address(r.info),
                       static_cast<uint32_t>(m), static_cast<uint32_t>(n),
                       static_cast<uint32_t>(r.lu.stride(1)), static_cast<uint32_t>(r.lu.stride(0)),
                       static_cast<uint32_t>(kmax), bz};
    int64_t np = 1, nc = 1;
    while (np < m) np <<= 1;
    while (nc < n) nc <<= 1;
    // C columns per thread: 8 for float32, 4 for wider types (on the HD 530
    // 8 and 16 took SMALL to SIMD8 in float64, half the threads in flight);
    // C <= np as SMALL's
    int64_t want = c10::elementSize(a.scalar_type()) == 4 ? 8 : 4;
    int64_t cols = std::max(np * nc / 256, std::min<int64_t>({want, nc, np}));
    int64_t per = 256 / (np * (nc / cols));  // matrices per workgroup
    uint32_t tree = lu_small_sg_env() == 2 ? 1u : 0u;
    dispatch(std::string("getrf_small_") + dtype_label(a.scalar_type()), {unit, static_cast<uint32_t>(cols), tree}, g,
             static_cast<uint32_t>((B + per - 1) / per), 1u);
    return;
  }
  if (lu_small(B, m, n)) {
    GetrfParams g{};
    g.a = gpu_address(r.lu);
    g.piv = gpu_address(r.piv);
    g.info = gpu_address(r.info);
    g.rows = static_cast<uint32_t>(m);
    g.cols = static_cast<uint32_t>(n);
    g.ld = static_cast<uint32_t>(r.lu.stride(1));
    g.sa = static_cast<uint32_t>(r.lu.stride(0));
    g.spiv = static_cast<uint32_t>(kmax);
    g.chunks = bz;  // (SMALL: the batch)
    int64_t np = 1, nc = 1;
    while (np < m) np <<= 1;
    while (nc < n) nc <<= 1;
    // C columns per thread (up to 8, more only where 256 threads need it:
    // fewer threads per matrix and more matrices per workgroup were faster
    // on both GPUs, M185), nc / C threads per row, np nc / C per matrix;
    // C <= np keeps the workgroup's pivot rows (per x n) within 256
    int64_t cols = std::max(np * nc / 256, std::min<int64_t>({8, nc, np}));
    int64_t per = 256 / (np * (nc / cols));  // matrices per workgroup
    dispatch(kernel, {op::GETRF_SMALL, unit, static_cast<uint32_t>(cols)}, g,
             static_cast<uint32_t>((B + per - 1) / per), 1u);
    return;
  }
  // the panels on many workgroups (shaders/getrf.slang), a column per dispatch
  int64_t groups = std::min((m + kGetrfRows - 1) / kGetrfRows, lu_groups(B));
  at::Tensor pval = at::empty({B, 2, groups}, a.options().dtype(c10::toRealValueType(a.scalar_type())));
  at::Tensor pidx = at::empty({B, 2, groups, 2}, a.options().dtype(at::kInt));
  at::Tensor pos = at::empty({B, 2, m}, a.options().dtype(at::kInt));
  GetrfParams g{};
  g.a = gpu_address(r.lu);
  g.piv = gpu_address(r.piv);
  g.info = gpu_address(r.info);
  g.pval = gpu_address(pval);
  g.pidx = gpu_address(pidx);
  g.pos = gpu_address(pos);
  g.rows = static_cast<uint32_t>(m);
  g.cols = static_cast<uint32_t>(n);
  g.ld = static_cast<uint32_t>(r.lu.stride(1));
  g.sa = static_cast<uint32_t>(r.lu.stride(0));
  g.spiv = static_cast<uint32_t>(kmax);
  g.groups = static_cast<uint32_t>(groups);
  for (int64_t k = 0; k < kmax; k += kBlock) {
    int64_t b = std::min(kBlock, kmax - k);
    g.k = static_cast<uint32_t>(k);
    g.b = static_cast<uint32_t>(b);
    int64_t chunks = ((m - k + kGetrfRows - 1) / kGetrfRows + groups - 1) / groups;
    g.chunks = static_cast<uint32_t>(chunks);
    uint32_t gx = static_cast<uint32_t>((m - k + kGetrfRows * chunks - 1) / (kGetrfRows * chunks));
    if (m - k <= std::min<int64_t>(lu_panel_rows(), B >= 4 ? 256 : 128)) {
      dispatch(kernel, {op::GETRF_PANEL, unit}, g, 1u, bz);
    } else if (m - k <= lu_tall_rows() && lu_tall(a.scalar_type())) {
      GetrfTallParams tp{g.a, g.piv, g.info, g.rows, g.ld, g.sa, g.k, g.b, g.spiv};
      uint32_t rowq = m - k <= 256 ? 1u : m - k <= 512 ? 2u : 4u;
      dispatch(std::string("getrf_tall_") + dtype_label(a.scalar_type()), {unit, rowq}, tp, 1u, bz);
    } else {
      dispatch(kernel, {op::GETRF_START, unit}, g, gx, bz);
      for (int64_t j = k; j < k + b; ++j) {
        g.j = static_cast<uint32_t>(j);
        dispatch(kernel, {op::GETRF_STEP, unit}, g, gx, bz);
      }
    }
    dispatch(kernel, {op::GETRF_SWAP, unit}, g, static_cast<uint32_t>((n + 255) / 256), bz);
    if (k + b < n) {
      // U12 = L11^{-1} A12;  A22 -= L21 U12.
      at::Tensor inv = block_inverse(r.lu, k, b, /*upper=*/false, /*unit=*/true);
      at::Tensor a12 = r.lu.narrow(1, k, b).narrow(2, k + b, n - k - b);
      a12.copy_(at::bmm(inv, a12));
      if (k + b < m) {
        r.lu.narrow(1, k + b, m - k - b).narrow(2, k + b, n - k - b)
            .baddbmm_(r.lu.narrow(1, k + b, m - k - b).narrow(2, k, b), a12, 1.0, -1.0);
      }
    }
  }
}

// LAPACK's getrf on each of a's matrices ([..., m, n]), any number of them:
// in pieces of at most one launch's (chunk_matrices: kMaxBatch workgroups a
// grid dimension, kDenseElements a launch), each matrix's factors those of
// a batch of one launch.
Lu lu_factor(const at::Tensor& a, bool pivot = true) {
  Lu r;
  r.lu = batched(a);
  int64_t B = r.lu.size(0), m = r.lu.size(1), n = r.lu.size(2), kmax = std::min(m, n);
  r.piv = at::empty({B, kmax}, a.options().dtype(at::kInt));
  r.info = at::zeros({B}, a.options().dtype(at::kInt));
  if (B == 0 || kmax == 0) {
    return r;
  }
  int64_t c = std::min<int64_t>(kmax, kBlock);
  int64_t step = std::min(chunk_matrices(m * n), work_matrices(m * std::min<int64_t>(n, kBlock) * c, a.scalar_type()));
  in_pieces(B, step, [&](int64_t i, int64_t len) {
    lu_factor_into(Lu{r.lu.narrow(0, i, len), r.piv.narrow(0, i, len), r.info.narrow(0, i, len)}, pivot);
  });
  return r;
}

// A X = B in one dispatch, the factors and the solve (getrf.slang's LANES
// with right-hand sides; M291), where lu_factor takes LANES and B has at
// most 8 columns: LU_SOLVE's results, a dispatch and the factors' second
// reading saved. a [..., n, n], b3 [B, n, k] (B = a's batch: no broadcasting).
// TORCH_VK_LU_FUSED=0 factors and solves apart.
bool lu_fused(int64_t B, int64_t n, int64_t k) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_LU_FUSED");
    return e == nullptr || std::string(e) != "0";
  }();
  return on && k >= 1 && k <= 8 && lu_lanes(B, n, n);
}

std::pair<Lu, at::Tensor> lu_factor_solve(const at::Tensor& a, const at::Tensor& b3) {
  Lu r;
  r.lu = batched(a);
  int64_t B = r.lu.size(0), n = r.lu.size(1);
  r.piv = at::empty({B, n}, a.options().dtype(at::kInt));
  r.info = at::zeros({B}, a.options().dtype(at::kInt));
  at::Tensor x = b3.clone(at::MemoryFormat::Contiguous);
  int64_t c = std::min<int64_t>(n, kBlock);
  int64_t step = std::min(chunk_matrices(n * n), work_matrices(n * c * c, a.scalar_type()));
  in_pieces(B, step, [&](int64_t i, int64_t len) {
    at::Tensor xp = x.narrow(0, i, len);
    lu_factor_into(Lu{r.lu.narrow(0, i, len), r.piv.narrow(0, i, len), r.info.narrow(0, i, len)}, true, &xp);
  });
  return {r, x};
}

// Applies LAPACK row interchanges piv [B, np] to x3 [B, rows, cols] (in place;
// reverse order undoes them).
void apply_pivots(const at::Tensor& x3, const at::Tensor& piv, bool reverse) {
  if (x3.numel() == 0 || piv.size(1) == 0) {
    return;
  }
  // (in dispatches of at most one launch's matrices: right-hand sides
  // broadcast against one matrix can be more, M184, as can lu_unpack's)
  int64_t batch = x3.size(0), step = chunk_matrices(x3.size(1) * x3.size(2));
  for (int64_t z0 = 0; z0 < batch; z0 += step) {
    int64_t nb = std::min(step, batch - z0);
    at::Tensor x = x3.narrow(0, z0, nb);
    at::Tensor pv = piv.size(0) == batch ? piv.narrow(0, z0, nb) : piv;
    FactorParams p = params_for(x);
    p.piv = gpu_address(pv);
    p.spiv = static_cast<uint32_t>(pv.stride(0));
    p.b = static_cast<uint32_t>(pv.size(1));
    factor(op::FACTOR_LASWP, p, nb, x.scalar_type(), /*upper=*/reverse);
  }
}

// X = A^{-1} B (or A^{-T} B with adjoint) from LU factors; b3 [B, n, k].
// LU solves of at most 64 rows (and, below, few right-hand sides) in one
// dispatch (factor.slang's LU_SOLVE; M184); TORCH_VK_LU_SOLVE_SMALL=0 takes
// the interchanges, then each triangle's block inverse and product. Not for
// one right-hand side and at most 16 rows except on AMD GPUs: on the HD 530
// the block inverses (M195) were as fast there in float32 and faster in
// float64 (4096 of 16 x 16: 17 against 23 ms).
bool lu_solve_small(int64_t n, int64_t k) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_LU_SOLVE_SMALL");
    return e == nullptr || std::string(e) != "0";
  }();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  return on && n >= 1 && n <= kBlock && (n > 16 || k > 1 || amd);
}

// The adjoint solve (A^H X = B) by LU_SOLVE's adjoint mode where the
// plain one takes LU_SOLVE (M231): one dispatch in place of the two block
// inverses, their products and the interchanges, the route of solve's
// backward. TORCH_VK_LU_SOLVE_ADJOINT=0 takes that route.
bool lu_solve_adjoint_small() {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_LU_SOLVE_ADJOINT");
    return e == nullptr || std::string(e) != "0";
  }();
  return on;
}

// lu_solve's pieces: x [B, n, k] (contiguous) in place, from B to X.
void lu_solve_into(const at::Tensor& lu3, const at::Tensor& piv, const at::Tensor& x, bool adjoint) {
  int64_t B = lu3.size(0), n = lu3.size(1), k = x.size(2);
  int64_t np = 1;
  while (np < n) np <<= 1;
  int64_t tiles = (k + 256 / np - 1) / (256 / np);
  // (up to two workgroups per matrix: each reads all of L and U, and for
  // more columns the block inverses' products were faster: inv of 1024
  // matrices on the HD 530 took 2 to 2.2 times as long with up to 16 in
  // float32 from 24 to 64 rows, 1.2 to 1.9 in float64, M231; B, a workgroup
  // row each, can exceed A's batch when A broadcasts against B)
  if ((!adjoint || lu_solve_adjoint_small()) && lu_solve_small(n, k) && B > 0 && B <= kMaxBatch && k > 0 &&
      tiles <= 2) {
    at::Tensor lu = lu3.contiguous();
    at::Tensor pv = piv.contiguous();
    FactorParams p = params_for(lu);
    p.piv = gpu_address(pv);
    p.spiv = static_cast<uint32_t>(pv.stride(0));
    p.aux = gpu_address(x);
    p.saux = static_cast<uint32_t>(n * k);
    p.cols = static_cast<uint32_t>(k);
    p.b = static_cast<uint32_t>(np);
    factor(op::FACTOR_LU_SOLVE, p, B, x.scalar_type(), /*upper=*/adjoint, false, static_cast<uint32_t>(tiles));
    return;
  }
  if (!adjoint) {
    apply_pivots(x, piv, false);  // P^T B
    triangular_solve_inplace(lu3, x, /*upper=*/false, /*unit=*/true);
    triangular_solve_inplace(lu3, x, /*upper=*/true, /*unit=*/false);
  } else {
    // A^H = U^H L^H P^T:  X = P L^{-H} U^{-H} B.
    at::Tensor lut = adj(lu3);
    triangular_solve_inplace(lut, x, /*upper=*/false, /*unit=*/false);
    triangular_solve_inplace(lut, x, /*upper=*/true, /*unit=*/true);
    apply_pivots(x, piv, true);
  }
}

// A X = B (or A^H X = B) from A's LU factors: lu3 [B, n, n], piv [B, n],
// b3 [B, n, k], any number of them, in pieces of at most one launch's.
at::Tensor lu_solve(const at::Tensor& lu3, const at::Tensor& piv, const at::Tensor& b3, bool adjoint) {
  at::Tensor x = b3.clone(at::MemoryFormat::Contiguous);
  solve_in_pieces(x, lu3.size(1), x.scalar_type(), [&](int64_t i, const at::Tensor& xp) {
    int64_t len = xp.size(0);
    lu_solve_into(lu3.narrow(0, i, len), piv.narrow(0, i, len), xp, adjoint);
  });
  return x;
}

// Sign of the row permutation of each matrix's pivots: [B] in a's dtype.
at::Tensor pivot_sign(const at::Tensor& piv, const at::TensorOptions& opts) {
  at::Tensor ids = at::arange(1, piv.size(1) + 1, piv.options());
  at::Tensor swaps = at::ne(piv, ids).sum(1);
  return (1 - 2 * at::remainder(swaps, 2)).to(opts.dtype());
}

void check_errors(const at::Tensor& info, const char* api, bool is_matrix) {
  at::_linalg_check_errors(info, api, is_matrix);
}

// out = value. Linear algebra's out= tensors must have the result's dtype
// exactly (PyTorch's structured kernels), unless `castable` (the few ops
// whose CPU kernels accept a safe cast check that themselves).
template <typename T>
void assign(at::Tensor& out, const T& value, bool castable = false) {
  check_out_device(value, out);
  if (castable) {
    check_out_cast(value.scalar_type(), out);
  } else {
    TORCH_CHECK(out.scalar_type() == value.scalar_type(), "Expected out tensor to have dtype ",
                c10::scalarTypeToTypeMeta(value.scalar_type()).name(), ", but got ",
                c10::scalarTypeToTypeMeta(out.scalar_type()).name(), " instead");
  }
  at::native::resize_output(out, value.sizes());
  out.copy_(value);
}

// ---------------------------------------------------------------- QR (Householder)

// Unit lower-trapezoidal V of the panel at column k (width b), rows k.., of
// reflectors stored below the diagonal of a3.
at::Tensor reflectors(const at::Tensor& a3, int64_t k, int64_t b) {
  int64_t m = a3.size(1);
  at::Tensor v = a3.narrow(1, k, m - k).narrow(2, k, b).tril(-1);
  v.diagonal(0, 1, 2).fill_(1);
  return v;
}

// T [B, b, b] of a panel's block reflector I - V T V^H, for its reflectors v
// [B, rows, b] (unit lower trapezoidal, from reflectors()) and tau: T^-1 =
// diag(1 / tau) + the strict upper triangle of V^H V (the compact WY form's
// inverse), so T is one batched product and a small triangular inverse.
// (factor.slang's FACTOR_LARFT built T column by column on one workgroup per
// matrix: a second of eigh's back-transform at n = 4096 on an H100, against
// 36 ms for the products.) A reflector with tau = 0
// (H = I) gets a zero column in V and 1 on the diagonal for the inverse.
at::Tensor block_t_gemm(const at::Tensor& v_in, const at::Tensor& tau_panel) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  int64_t B = v_in.size(0), b = v_in.size(2);
  at::Tensor zero = tau_panel == 0;
  at::Tensor v = v_in * at::logical_not(zero).unsqueeze(1).to(v_in.scalar_type());
  at::Tensor diag = at::where(zero, at::ones_like(tau_panel), at::reciprocal(tau_panel));
  at::Tensor r = at::bmm(adj(v), v).triu(1) + at::diag_embed(diag);
  at::Tensor eye = at::eye(b, v_in.options()).expand({B, b, b});
  at::Tensor t = at::linalg_solve_triangular(r, eye, /*upper=*/true);
  // (T's row and column of such a reflector are then 0 but for the 1 on
  // the diagonal: 0 there too, as LAPACK's, since V keeps its column)
  return t - at::diag_embed(zero.to(t.scalar_type()));
}

struct GeqrfParams {
  uint64_t a, tau, part, refl;
  uint32_t rows, ld, sa, k, b, j, groups, ntau, chunks, pgroups;
  uint64_t pnorm, prow;
};
static_assert(sizeof(GeqrfParams) == 88, "must match shaders/geqrf.slang");

// The QR panel with a dispatch per column (START, then STEP; M181) rather
// than two (DOT and UPD). TORCH_VK_QR_STEP=0 takes the latter.
bool qr_one_dispatch() {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_QR_STEP");
    return e == nullptr || std::string(e) != "0";
  }();
  return on;
}
constexpr int64_t kGeqrfRows = 256;  // RW in shaders/geqrf.slang

// The QR panel's DOT and UPD on at most this many workgroups per matrix,
// each taking as many chunks of kGeqrfRows rows as that needs (M180): every
// workgroup forms the column's reflector from all of its rows and adds up
// every workgroup's partial sums, so on a workgroup per 256 rows a panel's
// time grew with the square of its rows. LU's limit (best at 8 on the HD
// 530, 16 on the AMD iGPU here too); TORCH_VK_QR_GROUPS=n sets n per matrix.
int64_t qr_groups(int64_t batch) {
  static const int64_t env = env_groups("TORCH_VK_QR_GROUPS");
  return env > 0 ? env : default_panel_groups(batch);
}

// The whole QR of matrices of at most 64 rows and 64 columns in one dispatch
// (geqrf.slang's SMALL: unblocked, as geqr2; 64 lanes a matrix, four
// matrices a workgroup), else panels over many workgroups and products
// (TORCH_VK_QR_SMALL=0: never; M228). On AMD GPUs, not for batches of
// matrices of 48 columns or more that give the panels at least 2^15
// columns in all: there the panels keep the GPU busy, and SMALL's one
// workgroup per four matrices was slower (the AMD iGPU, float32: 1024 of
// 64 x 64 47 ms against 41 by panels, 512 of them 24 against 22; float64
// 3 to 6% slower; fewer matrices, or fewer columns, faster or the same;
// M290). TORCH_VK_QR_SMALL=1 takes SMALL there too.
bool qr_small(int64_t m, int64_t n, int64_t batch) {
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_QR_SMALL");
    return e == nullptr || *e == '\0' ? -1 : std::string(e) != "0" ? 1 : 0;
  }();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  if (env == 0 || m > 64 || n > 64) {
    return false;
  }
  return env == 1 || !(amd && n >= 48 && batch * n >= (int64_t(1) << 15));
}

// In-place geqrf of a3 [B, m, n]; returns tau [B, min(m, n)]. Each panel is
// factored over many workgroups, two dispatches per column
// (shaders/geqrf.slang); the rest of the matrix is updated by block
// reflectors and GEMMs.
at::Tensor geqrf_inplace(const at::Tensor& a3) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  int64_t B = a3.size(0), m = a3.size(1), n = a3.size(2), kmax = std::min(m, n);
  at::Tensor tau = at::zeros({B, kmax}, a3.options());
  if (B == 0 || kmax == 0) {
    return tau;
  }
  std::string kernel = std::string("geqrf_") + dtype_label(a3.scalar_type());
  if (qr_small(m, n, B)) {
    // every column in one dispatch, 64 lanes a matrix, 4 matrices a
    // workgroup, at most about 2^26 / (m n^2) matrices a dispatch (256 of
    // 64 x 64; M228)
    GeqrfParams g{};
    g.rows = static_cast<uint32_t>(m);
    g.ld = static_cast<uint32_t>(a3.stride(1));
    g.sa = static_cast<uint32_t>(a3.stride(0));
    g.b = static_cast<uint32_t>(n);
    g.ntau = static_cast<uint32_t>(kmax);
    int64_t per = std::max<int64_t>(4, (int64_t(1) << 26) / (m * n * n)) / 4 * 4;
    size_t esize = c10::elementSize(a3.scalar_type());
    for (int64_t z0 = 0; z0 < B; z0 += per) {
      g.a = gpu_address(a3) + static_cast<uint64_t>(z0 * a3.stride(0) * esize);
      g.tau = gpu_address(tau) + static_cast<uint64_t>(z0 * kmax * esize);
      g.groups = static_cast<uint32_t>(std::min(per, B - z0));
      dispatch(kernel, {op::GEQRF_SMALL}, g, static_cast<uint32_t>((g.groups + 3) / 4));
    }
    return tau;
  }
  int64_t groups = std::min((m + kGeqrfRows - 1) / kGeqrfRows, qr_groups(B));
  at::Tensor part = at::empty({B, 2, groups, kBlock}, a3.options());
  at::Tensor pnorm = at::empty({B, 2, groups, 2}, a3.options().dtype(c10::toRealValueType(a3.scalar_type())));
  at::Tensor prow = at::empty({B, 2, kBlock}, a3.options());
  at::Tensor refl = at::empty({B, 4}, a3.options());
  GeqrfParams g{};
  g.a = gpu_address(a3);
  g.tau = gpu_address(tau);
  g.part = gpu_address(part);
  g.refl = gpu_address(refl);
  g.pnorm = gpu_address(pnorm);
  g.prow = gpu_address(prow);
  g.rows = static_cast<uint32_t>(m);
  g.ld = static_cast<uint32_t>(a3.stride(1));
  g.sa = static_cast<uint32_t>(a3.stride(0));
  g.groups = static_cast<uint32_t>(groups);
  g.ntau = static_cast<uint32_t>(kmax);
  uint32_t bz = static_cast<uint32_t>(B);
  for (int64_t k = 0; k < kmax; k += kBlock) {
    int64_t b = std::min(kBlock, kmax - k);
    g.k = static_cast<uint32_t>(k);
    g.b = static_cast<uint32_t>(b);
    // rows from j in chunks of kGeqrfRows, `chunks` per workgroup
    auto grid = [&](int64_t j) {
      int64_t chunks = ((m - j + kGeqrfRows - 1) / kGeqrfRows + groups - 1) / groups;
      g.chunks = static_cast<uint32_t>(chunks);
      return static_cast<uint32_t>((m - j + kGeqrfRows * chunks - 1) / (kGeqrfRows * chunks));
    };
    if (qr_one_dispatch()) {
      g.j = static_cast<uint32_t>(k);
      uint32_t gx = grid(k);
      dispatch(kernel, {op::GEQRF_START}, g, gx, bz);
      for (int64_t j = k; j < k + b; ++j) {
        g.j = static_cast<uint32_t>(j);
        g.pgroups = gx;
        gx = grid(j);
        dispatch(kernel, {op::GEQRF_STEP}, g, gx, bz);
      }
    } else {
      for (int64_t j = k; j < k + b; ++j) {
        g.j = static_cast<uint32_t>(j);
        uint32_t gx = grid(j);
        dispatch(kernel, {op::GEQRF_DOT}, g, gx, bz);
        dispatch(kernel, {op::GEQRF_UPD}, g, gx, bz);
      }
    }
    if (k + b < n) {
      // A2 <- H^H A2 = A2 - V T^H (V^H A2)
      at::Tensor v = reflectors(a3, k, b);
      at::Tensor t = block_t_gemm(v, tau.narrow(1, k, b));
      at::Tensor a2 = a3.narrow(1, k, m - k).narrow(2, k + b, n - k - b);
      at::Tensor w = at::bmm(adj(t), at::bmm(adj(v), a2));
      a2.baddbmm_(v, w, 1.0, -1.0);
    }
  }
  return tau;
}

// C <- op(Q) C (left) or C op(Q) (right) for Q = H_0 ... H_{k-1} from
// reflectors in a3 [B, m, k'] and tau [B, k]; c3 [B, ...] contiguous.
void apply_q(const at::Tensor& a3, const at::Tensor& tau, const at::Tensor& c3, bool left, bool transpose) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  // Panels of kApplyBlock reflectors (any blocking applies the same Q; wider
  // than geqrf's panels: half the panels' T, and products with more rows)
  constexpr int64_t kApplyBlock = 128;
  int64_t kmax = tau.size(1);
  std::vector<int64_t> starts;
  for (int64_t k = 0; k < kmax; k += kApplyBlock) starts.push_back(k);
  // Q C applies the last panel first; Q^H C the first; on the right the reverse.
  bool forward = left == transpose;
  if (!forward) std::reverse(starts.begin(), starts.end());
  int64_t m = a3.size(1);
  for (int64_t k : starts) {
    int64_t b = std::min(kApplyBlock, kmax - k);
    at::Tensor v = reflectors(a3, k, b);
    at::Tensor t = block_t_gemm(v, tau.narrow(1, k, b));
    at::Tensor tt = transpose ? adj(t) : t;
    if (left) {
      at::Tensor c = c3.narrow(1, k, m - k);
      c.baddbmm_(v, at::bmm(tt, at::bmm(adj(v), c)), 1.0, -1.0);
    } else {
      at::Tensor c = c3.narrow(2, k, m - k);
      c.baddbmm_(at::bmm(at::bmm(c, v), tt), adj(v), 1.0, -1.0);
    }
  }
}

// The first `cols` columns of Q (m x m) from reflectors a3 [B, m, ...], tau.
at::Tensor form_q(const at::Tensor& a3, const at::Tensor& tau, int64_t cols) {
  int64_t B = a3.size(0), m = a3.size(1);
  at::Tensor q = at::zeros({B, m, cols}, a3.options());
  q.diagonal(0, 1, 2).fill_(1);
  apply_q(a3, tau, q, /*left=*/true, /*transpose=*/false);
  return q;
}

// ---------------------------------------------------------------- Jacobi methods

// Round-robin pairings of `count` indices (padded to even with a dummy
// `count`): rounds x pairs, as int32 pairs on the device.
at::Tensor jacobi_pairs(int64_t count, const at::TensorOptions& opts, int64_t& rounds, int64_t& per_round) {
  int64_t n = count + (count % 2);
  rounds = std::max<int64_t>(n - 1, 1);
  per_round = n / 2;
  std::vector<int32_t> data;
  std::vector<int64_t> ring(n);
  for (int64_t i = 0; i < n; ++i) ring[i] = i;
  for (int64_t r = 0; r < rounds; ++r) {
    for (int64_t i = 0; i < per_round; ++i) {
      int64_t a = ring[i], b = ring[n - 1 - i];
      data.push_back(static_cast<int32_t>(std::min(a, b)));
      data.push_back(static_cast<int32_t>(std::max(a, b)));
    }
    // Rotate all but the first.
    int64_t last = ring[n - 1];
    for (int64_t i = n - 1; i > 1; --i) ring[i] = ring[i - 1];
    if (n > 1) ring[1] = last;
  }
  return at::tensor(data, at::kInt).to(opts.device()).view({rounds, per_round, 2});
}

double epsilon(at::ScalarType t) {
  return t == at::kDouble || t == at::kComplexDouble ? std::numeric_limits<double>::epsilon() : std::numeric_limits<float>::epsilon();
}

// Jacobi with the sweeps in the kernel (factor.slang's EIG_SMALL) for
// matrices of 3 x 3 to 32 x 32: eigh of 3 x 3, and the fallback should QL
// not converge (M183). From 8 x 8 up it was slower than the tridiagonal
// reduction and QL, and for large batches of 2 x 2 than a dispatch per half
// round. TORCH_VK_EIGH_SMALL=0 takes a dispatch per half round and a host
// read per sweep.
bool eigh_small(int64_t n) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_EIGH_SMALL");
    return e == nullptr || std::string(e) != "0";
  }();
  return on && n >= 3 && n <= 32;
}

// Symmetric (Hermitian) eigendecomposition of a3 [B, n, n] (overwritten):
// (eigenvalues ascending [B, n], real; eigenvectors [B, n, n]).
std::tuple<at::Tensor, at::Tensor> jacobi_eigh(const at::Tensor& a3, bool want_vectors) {
  int64_t B = a3.size(0), n = a3.size(2);
  at::Tensor v = at::zeros({B, n, n}, a3.options());
  v.diagonal(0, 1, 2).fill_(1);
  if (n > 1 && B > 0) {
    int64_t rounds = 0, per_round = 0;
    at::Tensor pairs = jacobi_pairs(n, a3.options(), rounds, per_round);
    at::Tensor rot = at::empty({B, per_round, 2}, a3.options());
    FactorParams p = params_for(a3);
    p.aux = gpu_address(v);
    p.saux = static_cast<uint32_t>(n * n);
    p.aux2 = gpu_address(rot);
    p.saux2 = static_cast<uint32_t>(per_round * 2);
    p.npairs = static_cast<uint32_t>(per_round);
    double tol = epsilon(a3.scalar_type());
    if (eigh_small(n)) {
      // A workgroup per matrix takes every round of up to kSweeps sweeps in
      // one dispatch (EIG_SMALL) and its own test for convergence (as
      // below, per matrix), and sets its status once done; dispatches of at
      // most about kWork entry updates, as jacobi_svd's SVD_SMALL.
      constexpr int64_t kSweeps = 8, kWork = int64_t(1) << 28;
      at::Tensor status = at::zeros({B}, a3.options());
      FactorParams q = p;
      q.pairs = gpu_address(pairs);
      q.k = static_cast<uint32_t>(rounds);
      q.saux2 = 1;
      q.tol = static_cast<float>(tol);
      // (B is at most kMaxBatch, gpu_matrices: so are the workgroups)
      int64_t per = std::max<int64_t>(1, kWork / (kSweeps * rounds * per_round * 6 * n));
      int64_t esize = static_cast<int64_t>(a3.element_size());
      for (int sweep = 0; sweep < 41; sweep += kSweeps) {
        q.b = static_cast<uint32_t>(std::min<int64_t>(kSweeps, 41 - sweep));
        for (int64_t z0 = 0; z0 < B; z0 += per) {
          q.a = p.a + static_cast<uint64_t>(z0 * a3.stride(0) * esize);
          q.aux = p.aux + static_cast<uint64_t>(z0 * n * n * esize);
          q.aux2 = gpu_address(status) + static_cast<uint64_t>(z0 * esize);
          factor(op::FACTOR_EIG_SMALL, q, std::min(per, B - z0), a3.scalar_type());
        }
        if (at::ge(at::real(status), 2).all().item<bool>()) {
          break;
        }
      }
      rounds = 0;  // (done: no sweeps below)
    }
    at::Tensor norm2 = rounds > 0 ? abs2(a3).sum({1, 2}) : at::Tensor();
    bool last = false;
    for (int sweep = 0; sweep < 40 && rounds > 0; ++sweep) {
      for (int64_t r = 0; r < rounds; ++r) {
        p.pairs = gpu_address(pairs) + static_cast<uint64_t>(r * per_round * 2 * sizeof(int32_t));
        factor(op::FACTOR_EIG_COLS, p, B, a3.scalar_type(), false, false, static_cast<uint32_t>(per_round));
        factor(op::FACTOR_EIG_ROWS, p, B, a3.scalar_type(), false, false, static_cast<uint32_t>(per_round));
      }
      // (Summed directly: "total minus diagonal" cancels and can stop early.)
      at::Tensor off2 = abs2(a3 - at::diag_embed(a3.diagonal(0, 1, 2))).sum({1, 2});
      // Converged when the off-diagonal part is negligible in every matrix;
      // then one more sweep (convergence is quadratic): the small
      // eigenvalues of a nearly singular matrix (e.g. matrix_rank's) need
      // the off-diagonal part well below eps |A|.
      if (last) {
        break;
      }
      last = at::le(off2, norm2 * (tol * tol)).all().item<bool>();
    }
  }
  at::Tensor diag = at::real(a3.diagonal(0, 1, 2)).contiguous();
  auto [values, order] = at::sort(diag, /*stable=*/true, 1, false);
  at::Tensor vectors = want_vectors ? at::gather(v, 2, order.unsqueeze(1).expand({B, n, n})) : at::Tensor();
  return {values, vectors};
}

// ---------------------------------------------------------------- tridiagonal eigh

struct TridiagParams {
  uint64_t w, d, e, zt, logi, logcs, state;
  uint32_t n, cap, groups, pad;
};
static_assert(sizeof(TridiagParams) == 72, "must match shaders/tridiag.slang");

void tridiag(uint32_t op, const TridiagParams& p, at::ScalarType dtype, uint32_t gx, uint32_t gy = 1,
             bool log = false, uint32_t gz = 1) {
  dispatch(std::string("tridiag_") + dtype_label(dtype), {op, log ? 1u : 0u}, p, gx, gy, gz);
}

// QL a lane a matrix (tridiag.slang's PACKED: min(256, QL_SHARED / n)
// matrices a workgroup, the same results) when at least two fit, else a
// workgroup a matrix, iterated by its thread 0 (TORCH_VK_EIGH_QL_PACKED=0:
// always; M227). QL_SHARED: 1024 float32 entries, 512 float64. Not on AMD
// GPUs by default: the AMD iGPU lost its device in the eigh tests with it
// (5 matrices of 17 rows, float32), under investigation (M227);
// TORCH_VK_EIGH_QL_PACKED=1 takes it there.
uint32_t ql_packed_lanes(int64_t n, at::ScalarType real_type) {
  static const int env = [] {
    const char* e = std::getenv("TORCH_VK_EIGH_QL_PACKED");
    return e == nullptr || *e == '\0' ? -1 : std::atoi(e) != 0 ? 1 : 0;
  }();
  VK_PER_DEVICE(bool, amd, vkt_vendor_id() == 0x1002);
  bool on = env == 1 || (env < 0 && !amd);
  int64_t shared = c10::elementSize(real_type) == 8 ? 512 : 1024;
  int64_t lanes = std::min<int64_t>(256, shared / std::max<int64_t>(n, 1));
  return on && lanes >= 2 ? static_cast<uint32_t>(lanes) : 0;
}

// Implicit QL (tqli) on B real tridiagonals d, e [B, n] (contiguous; d
// becomes the eigenvalues, unsorted), with the eigenvectors' transpose Z^T
// [B, n, n] (dtype `zt_type`: the plane rotations are real) when `zt` is
// given. False if QL did not converge.
bool ql_tridiagonal(at::Tensor& d, at::Tensor& e, int64_t B, int64_t n, at::Tensor* zt, at::ScalarType zt_type) {
  at::Tensor state = at::zeros({B, 8}, d.options().dtype(at::kInt));
  // (QL keeps its scale factor in w[0])
  at::Tensor w = at::zeros({B, n}, d.options().dtype(zt != nullptr ? zt_type : d.scalar_type()));
  TridiagParams p{};
  p.d = gpu_address(d);
  p.e = gpu_address(e);
  p.w = gpu_address(w);
  p.state = gpu_address(state);
  p.n = static_cast<uint32_t>(n);
  // A pass does at most kQlPassWork rotations' worth of QL iterations per
  // matrix (one thread each), then returns for the host to call it again:
  // about 0.75 n^2 rotations in all, so one pass below n ~ 200 and a few
  // dozen at n ~ 1000, each dispatch a fraction of a second even on Intel's
  // HD 530, whose driver resets the GPU after about 2 s (#118).
  constexpr int64_t kQlPassWork = int64_t(1) << 15;
  auto done = [&] { return state.select(1, 3).all().item<bool>(); };
  uint32_t lanes = ql_packed_lanes(n, d.scalar_type());
  p.pad = static_cast<uint32_t>(B);  // (PACKED's batch)
  auto ql = [&](at::ScalarType type, bool log) {
    if (lanes != 0) {
      tridiag(op::TRIDIAG_PACKED, p, type, static_cast<uint32_t>((B + lanes - 1) / lanes), 1, log);
    } else {
      tridiag(op::TRIDIAG_QL, p, type, static_cast<uint32_t>(B), 1, log);
    }
  };
  if (zt == nullptr) {
    p.cap = static_cast<uint32_t>(std::max<int64_t>(n, kQlPassWork));
    for (int64_t pass = 0;; ++pass) {
      ql(d.scalar_type(), false);
      if (done() || pass > 30 * n) {
        break;
      }
    }
  } else {
    // The rotations of QL passes go to a log, applied to Z^T (rows i, i + 1
    // of Z^T, coalesced) after each pass: at most kQlPassWork and 2^22
    // entries over the batch, and at least n per matrix (one iteration's
    // worth, so every pass makes progress).
    int64_t cap = std::max<int64_t>(
        n, std::min({n * n, kQlPassWork, (int64_t(1) << 22) / std::max<int64_t>(B, 1)}));
    at::Tensor logi = at::empty({B, cap}, d.options().dtype(at::kInt));
    at::Tensor logcs = at::empty({B, cap, 2}, d.options());
    *zt = at::zeros({B, n, n}, d.options().dtype(zt_type));
    zt->diagonal(0, 1, 2).fill_(1);
    p.zt = gpu_address(*zt);
    p.logi = gpu_address(logi);
    p.logcs = gpu_address(logcs);
    p.cap = static_cast<uint32_t>(cap);
    p.groups = groups_for(n);
    for (int64_t pass = 0;; ++pass) {
      ql(zt_type, /*log=*/true);
      tridiag(op::TRIDIAG_ROT, p, zt_type, p.groups, static_cast<uint32_t>(B));
      if (done() || pass > 30 * n) {
        break;
      }
    }
  }
  return !state.select(1, 4).any().item<bool>() && state.select(1, 3).all().item<bool>();
}

struct StedcParams {
  uint64_t d, e, q, u, rw, iw;
  uint32_t m, G;
};
static_assert(sizeof(StedcParams) == 56, "must match shaders/stedc.slang");

constexpr int64_t kStedcLeaf = 32;  // leaves of at most this size (LAPACK's SMLSIZ is 25)
constexpr int64_t kStedcMin = 64;   // divide and conquer from this size up (QL below)

// Divide and conquer (shaders/stedc.slang; LAPACK's dstedc) on B real
// tridiagonals d, e [B, n] (e[n - 1] = 0): eigenvalues ascending [B, n] and
// eigenvectors [B, n, n] (columns). The tridiagonal is padded to n' = L s
// (L a power of two, leaves of s <= kStedcLeaf) with diagonal entries above
// its spectrum, coupled by 0: they stay their own eigenpairs, sort last and
// are dropped. False if a leaf's QL did not converge.
bool stedc(const at::Tensor& d0, const at::Tensor& e0, int64_t B, int64_t n, at::Tensor& values, at::Tensor& vectors) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  at::ScalarType rt = d0.scalar_type();
  // scaled to largest entry 1, as dstedc: the deflation tolerances are
  // relative to the merged matrices' size, which counts the padding
  at::Tensor scale = at::maximum(d0.abs().amax(1), e0.abs().amax(1)).unsqueeze(1);
  scale.masked_fill_(scale == 0, 1);
  at::Tensor d = d0 / scale, e = e0 / scale;
  int64_t L = 1;
  while (L * kStedcLeaf < n) L *= 2;
  int64_t s = (n + L - 1) / L, np = L * s;
  // the padding: Gershgorin's bound on the spectrum, doubled, plus 1
  at::Tensor bound = (d.abs().amax(1) + 2 * e.abs().amax(1)) * 2 + 1;
  at::Tensor D = at::empty({B, np}, d.options());
  D.narrow(1, 0, n).copy_(d);
  if (np > n) D.narrow(1, n, np - n).copy_(bound.unsqueeze(1).expand({B, np - n}));
  at::Tensor E = at::zeros({B, np}, d.options());
  if (n > 1) E.narrow(1, 0, n - 1).copy_(e.narrow(1, 0, n - 1));
  // tear at every leaf boundary: d_p and d_{p+1} lose |e_p| (put back by the merges' rank-one terms)
  at::Tensor tears = E.view({B, L, s}).select(2, s - 1).narrow(1, 0, L - 1).abs();
  if (L > 1) {
    D.view({B, L, s}).select(2, s - 1).narrow(1, 0, L - 1).sub_(tears);
    D.view({B, L, s}).select(2, 0).narrow(1, 1, L - 1).sub_(tears);
  }
  // leaves: QL on the B L independent tridiagonals of size s
  at::Tensor dl = D.view({B * L, s}).clone(), el = E.view({B * L, s}).clone();
  el.select(1, s - 1).zero_();
  at::Tensor zt;
  if (!ql_tridiagonal(dl, el, B * L, s, &zt, rt)) {
    return false;
  }
  auto [lv, lorder] = at::sort(dl, /*stable=*/true, 1, false);
  at::Tensor Qb = at::gather(zt.transpose(1, 2), 2, lorder.unsqueeze(1).expand({B * L, s, s}));
  at::Tensor Dc = lv.reshape({B * np});
  // merges, level by level: G merges of m = 2h rows
  for (int64_t m = 2 * s; m <= np; m *= 2) {
    int64_t h = m / 2, G = B * np / m;
    at::Tensor QM = at::zeros({G, m, m}, d.options());
    at::Tensor kids = Qb.view({G, 2, h, h});
    QM.narrow(1, 0, h).narrow(2, 0, h).copy_(kids.select(1, 0));
    QM.narrow(1, h, h).narrow(2, h, h).copy_(kids.select(1, 1));
    at::Tensor U = at::zeros({G, m, m}, d.options());
    at::Tensor rw = at::empty({7 * G * m + G}, d.options());
    at::Tensor iw = at::empty({4 * G * m + 4 * G}, d.options().dtype(at::kInt));
    StedcParams p{};
    p.d = gpu_address(Dc);
    p.e = gpu_address(E);
    p.q = gpu_address(QM);
    p.u = gpu_address(U);
    p.rw = gpu_address(rw);
    p.iw = gpu_address(iw);
    p.m = static_cast<uint32_t>(m);
    p.G = static_cast<uint32_t>(G);
    std::string kernel = std::string("stedc_") + dtype_label(rt);
    uint32_t rows = static_cast<uint32_t>((m + 63) / 64), g = static_cast<uint32_t>(G);
    dispatch(kernel, {op::STEDC_PREP}, p, g);
    dispatch(kernel, {op::STEDC_ROT}, p, rows, g);
    // (stedc.slang: SEC_ROOTS = 2 roots per workgroup, 32 lanes each)
    dispatch(kernel, {op::STEDC_SECULAR}, p, static_cast<uint32_t>((m + 1) / 2), g);
    dispatch(kernel, {op::STEDC_ZHAT}, p, rows, g);
    dispatch(kernel, {op::STEDC_VEC}, p, static_cast<uint32_t>(m), g);
    at::Tensor vals = rw.narrow(0, 4 * G * m, G * m).view({G, m});
    auto [sv, order] = at::sort(vals, /*stable=*/true, 1, false);
    at::Tensor Us = at::gather(U, 2, order.unsqueeze(1).expand({G, m, m}));
    // QM is diag(Q1, Q2), and QM U two products of half the size, unless a
    // deflation rotation mixed the halves: then the whole product, for that
    // merge only (for every merge where one mixed them, before M203: a
    // matrix's vectors then hung on the others')
    at::Tensor cross = iw.narrow(0, 4 * G * m, 4 * G).view({G, 4}).select(1, 2).ne(0);
    Qb = at::empty({G, m, m}, d.options());
    at::Tensor top = Qb.narrow(1, 0, h), bottom = Qb.narrow(1, h, h);
    at::bmm_out(top, QM.narrow(1, 0, h).narrow(2, 0, h), Us.narrow(1, 0, h));
    at::bmm_out(bottom, QM.narrow(1, h, h).narrow(2, h, h), Us.narrow(1, h, h));
    at::Tensor mixed = cross.nonzero().squeeze(1);  // (a host read, as before)
    if (mixed.numel() > 0) {
      Qb.index_copy_(0, mixed, at::bmm(QM.index_select(0, mixed), Us.index_select(0, mixed)));
    }
    Dc = sv.reshape({B * np});
  }
  values = Dc.view({B, np}).narrow(1, 0, n) * scale;
  vectors = Qb.view({B, np, np}).narrow(1, 0, n).narrow(2, 0, n);
  return true;
}

struct LatrdParams {
  uint64_t a, tau, e, v, w, c, y, part;
  uint32_t n, ld, sa, k, i, groups;
};
static_assert(sizeof(LatrdParams) == 88, "must match shaders/latrd.slang");
constexpr int64_t kLatrdNb = 32;   // NB in shaders/latrd.slang
constexpr int64_t kLatrdRows = 8;  // ROWS (SYMV rows per workgroup)

// The whole reduction in one dispatch up to this many rows (latrd.slang's
// SMALL: unblocked, as zhetd2, 64 lanes a matrix), else a dispatch per step
// over many workgroups and the panels' trailing update by a product
// (TORCH_VK_EIGH_REDUCE_SMALL=0: never; M227).
bool latrd_small(int64_t n) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_EIGH_REDUCE_SMALL");
    return e == nullptr || std::string(e) != "0";
  }();
  return on && n <= 2 * kLatrdNb;
}

// Reduction of a3 [B, n, n] (n > 1; Hermitian, both triangles, row-major) to
// a real tridiagonal T = Q^H A Q, blocked as LAPACK's zhetrd (lower; panels
// by zlatrd, shaders/latrd.slang): T's diagonal on a3's, its off-diagonal
// into e [B, n], and Q's reflectors as a QR's in a3[1:, :n-1] with tau.
void latrd_reduce(const at::Tensor& a3, at::Tensor& tau, at::Tensor& e) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  int64_t B = a3.size(0), n = a3.size(2);
  at::ScalarType t = a3.scalar_type();
  int64_t groups = (n - 1 + kLatrdRows - 1) / kLatrdRows;
  at::Tensor v = at::empty({B, kLatrdNb, n}, a3.options());
  at::Tensor w = at::empty({B, kLatrdNb, n}, a3.options());
  at::Tensor c = a3.select(2, 0).contiguous();  // the column to reflect next
  at::Tensor y = at::empty({B, n}, a3.options());
  at::Tensor part = at::zeros({B, groups, 2 * kLatrdNb}, a3.options());
  LatrdParams p{};
  p.a = gpu_address(a3);
  p.tau = gpu_address(tau);
  p.e = gpu_address(e);
  p.v = gpu_address(v);
  p.w = gpu_address(w);
  p.c = gpu_address(c);
  p.y = gpu_address(y);
  p.part = gpu_address(part);
  p.n = static_cast<uint32_t>(n);
  p.ld = static_cast<uint32_t>(a3.stride(1));
  p.sa = static_cast<uint32_t>(a3.stride(0));
  p.groups = static_cast<uint32_t>(groups);
  std::string kernel = std::string("latrd_") + dtype_label(t);
  if (latrd_small(n)) {
    // every step in one dispatch, 64 lanes a matrix, 4 matrices a workgroup,
    // at most about 2^26 n^3 units of work a dispatch (256 matrices of 64
    // rows: about 45 ms on the HD 530; M227)
    int64_t per = std::max<int64_t>(4, (int64_t(1) << 26) / (n * n * n)) / 4 * 4;
    size_t esize = c10::elementSize(t), rsize = c10::elementSize(c10::toRealValueType(t));
    for (int64_t z0 = 0; z0 < B; z0 += per) {
      LatrdParams q = p;
      q.a = p.a + static_cast<uint64_t>(z0 * a3.stride(0) * esize);
      q.tau = p.tau + static_cast<uint64_t>(z0 * n * esize);
      q.e = p.e + static_cast<uint64_t>(z0 * n * rsize);
      q.k = static_cast<uint32_t>(std::min(per, B - z0));
      dispatch(kernel, {op::LATRD_SMALL}, q, static_cast<uint32_t>((q.k + 3) / 4));
    }
    return;
  }
  for (int64_t k0 = 0; k0 + 1 < n; k0 += kLatrdNb) {
    int64_t k1 = std::min(k0 + kLatrdNb, n - 1);
    for (int64_t k = k0; k < k1; ++k) {
      int64_t m = n - 1 - k;
      p.k = static_cast<uint32_t>(k);
      p.i = static_cast<uint32_t>(k - k0);
      dispatch(kernel, {op::LATRD_SYMV}, p, static_cast<uint32_t>((m + kLatrdRows - 1) / kLatrdRows),
               static_cast<uint32_t>(B));
      dispatch(kernel, {op::LATRD_FIN}, p, static_cast<uint32_t>((m + 255) / 256), static_cast<uint32_t>(B));
    }
    if (k1 - k0 == kLatrdNb) {
      // A22 -= V W^H + W V^H on the rows and columns after the panel (FIN
      // brought the panel's own columns up to date)
      int64_t m = n - k1;
      at::Tensor vt = v.narrow(2, k1, m).transpose(1, 2), wt = w.narrow(2, k1, m).transpose(1, 2);
      a3.narrow(1, k1, m).narrow(2, k1, m).baddbmm_(at::cat({vt, wt}, 2), adj(at::cat({wt, vt}, 2)), 1.0, -1.0);
      if (k1 + 1 < n) {
        c.narrow(1, k1, m).copy_(a3.narrow(1, k1, m).select(2, k1));
      }
    }
  }
}

// Symmetric (Hermitian) eigendecomposition of a3 [B, n, n] (contiguous, both
// triangles; overwritten) as LAPACK does it, on the GPU: reduction to a real
// tridiagonal T = Q^H A Q (latrd_reduce), T's eigenvectors Z by divide and
// conquer (stedc; implicit QL, tqli, below kStedcMin), then the eigenvectors
// Q Z (apply_q's blocked reflectors). Eigenvalues ascending. False if QL did
// not converge (LAPACK's info > 0; the caller then uses Jacobi).
bool tridiag_eigh(const at::Tensor& a3, bool want_vectors, at::Tensor& values, at::Tensor& vectors) {
  int64_t B = a3.size(0), n = a3.size(2);
  at::ScalarType t = a3.scalar_type();
  at::TensorOptions real = a3.options().dtype(c10::toRealValueType(t));
  at::Tensor tau = at::zeros({B, n}, a3.options());
  at::Tensor e = at::zeros({B, n}, real);  // (e[n - 1] stays 0)
  if (n > 1) {
    latrd_reduce(a3, tau, e);
  }

  at::Tensor d = at::real(a3.diagonal(0, 1, 2)).contiguous();
  at::Tensor z;  // the eigenvectors of T, columns in ascending order of the eigenvalues
  if (n >= kStedcMin && !force_eigh_ql()) {
    // divide and conquer (its vectors are part of the method)
    at::Tensor zr;
    if (!stedc(d, e, B, n, values, zr)) {
      return false;
    }
    if (want_vectors) {
      z = zr.to(t).contiguous();
    }
  } else {
    at::Tensor zt;
    if (!ql_tridiagonal(d, e, B, n, want_vectors ? &zt : nullptr, t)) {
      return false;
    }
    auto [sorted, order] = at::sort(d, /*stable=*/true, 1, false);
    values = sorted;
    if (want_vectors) {
      z = at::gather(zt.transpose(1, 2), 2, order.unsqueeze(1).expand({B, n, n})).contiguous();
    }
  }
  if (want_vectors) {
    if (n > 1) {
      // Q = H_0 ... H_{n-2} acts on rows 1.. : the reflectors are a QR's in
      // A[1:, :n-1] (v_0 = 1 on that view's diagonal).
      apply_q(a3.narrow(1, 1, n - 1).narrow(2, 0, n - 1), tau.narrow(1, 0, n - 1), z.narrow(1, 1, n - 1),
              /*left=*/true, /*transpose=*/false);
    }
    vectors = z;
  }
  return true;
}

// Eigenvalues (ascending) and eigenvectors (columns, real) of B real
// symmetric tridiagonals d, e [B, n] (e[n - 1] = 0; both overwritten):
// divide and conquer from kStedcMin up, QL below. False if QL did not converge.
bool tridiagonal_eigen(at::Tensor d, at::Tensor e, int64_t B, int64_t n, at::Tensor& values, at::Tensor& vectors) {
  if (n >= kStedcMin) {
    return stedc(d, e, B, n, values, vectors);
  }
  at::Tensor zt;
  if (!ql_tridiagonal(d, e, B, n, &zt, d.scalar_type())) {
    return false;
  }
  auto [sorted, order] = at::sort(d, /*stable=*/true, 1, false);
  values = sorted;
  vectors = at::gather(zt.transpose(1, 2), 2, order.unsqueeze(1).expand({B, n, n}));
  return true;
}

struct BidiagParams {
  uint64_t a, tau, beta;
  uint32_t sa, start, len, stride, k, ntau;
};
static_assert(sizeof(BidiagParams) == 48, "must match shaders/bidiag.slang");

// Q of a QR of q3 [B, n, n] (Householder), its columns' phases matched to q3's:
// q3's columns made orthonormal, in order, with an orthonormal completion
// where they are (numerically) dependent.
at::Tensor orthonormalize(const at::Tensor& q3) {
  int64_t n = q3.size(2);
  at::Tensor qr = q3.contiguous().clone();
  at::Tensor tau = geqrf_inplace(qr);
  at::Tensor q = form_q(qr, tau, n);
  at::Tensor r = qr.diagonal(0, 1, 2);  // [B, n]
  at::Tensor mag = at::abs(r);
  at::Tensor phase = at::where(mag > 0, r / mag.to(r.scalar_type()), at::ones_like(r));
  return q * phase.unsqueeze(1);
}

// x3 [B, n, n] (columns nearly orthonormal) made orthonormal with the least
// change: its polar factor, by Newton-Schulz iterations X <- X (3 I - X^H X) / 2
// (two GEMMs each; the error squares each time). Columns too far from
// orthonormal for that (|X^H X - I| > 1/2: dependent ones, where singular
// values at 0 leave them in any mix) take orthonormalize()'s QR instead.
at::Tensor polar_orthonormalize(const at::Tensor& x3) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  int64_t B = x3.size(0), n = x3.size(2);
  double eps = epsilon(x3.scalar_type());
  at::Tensor x = x3.contiguous();
  at::Tensor eye = at::eye(n, x.options());
  // Each matrix on its own (M203; the batch's largest |X^H X - I| decided
  // the steps and the QR for every matrix before): a matrix takes the QR
  // where it is too far, and otherwise steps until it is orthonormal to
  // 64 eps, then one step more (the error squares: to rounding).
  at::Tensor live = at::ones({B}, x.options().dtype(at::kBool)), far = at::zeros({B}, live.options());
  bool far_any = false;
  for (int it = 0; it < 8; ++it) {
    at::Tensor e = at::bmm(adj(x), x) - eye;
    at::Tensor d = at::abs(e).amax({1, 2});
    at::Tensor step = at::logical_and(live, at::le(d, 0.5));
    far = at::logical_or(far, at::logical_and(live, at::gt(d, 0.5)));
    live = at::logical_and(step, at::gt(d, 64 * eps));
    // (one read a step, as before: whether any matrix steps, still steps
    // after this one, or is too far)
    at::Tensor any = at::stack({step.any(), live.any(), far.any()}).cpu();
    const bool* a = any.data_ptr<bool>();
    far_any = a[2];
    if (!a[0]) {
      break;
    }
    x = at::where(step.view({B, 1, 1}), x - 0.5 * at::bmm(x, e), x);
    if (!a[1]) {
      break;
    }
  }
  if (far_any) {
    x = at::where(far.view({B, 1, 1}), orthonormalize(x3), x);
  }
  return x;
}

constexpr int64_t kSvdBidiagMin = 32;  // the bidiagonal route from this many columns up (Jacobi below)

// SVD of a3 [B, m, n], m >= n (overwritten) as LAPACK's gesdd does it, on the
// GPU: Householder reduction to a real upper bidiagonal B = Q^H A P (zgebd2:
// a column reflector, then a row reflector per step; each reflector by
// shaders/bidiag.slang, the updates as matrix-vector products and rank-one
// updates), B's SVD through the eigendecomposition of its Golub-Kahan
// tridiagonal (zero diagonal, off-diagonal d_1, e_1, d_2, ..., d_n; its
// eigenvalues are +-sigma, an eigenvector of sigma interleaves v and u:
// (v_1, u_1, v_2, u_2, ...) / sqrt 2) by divide and conquer (stedc), then U =
// Q U_B and V = P V_B (apply_q). U_B's and V_B's halves of the eigenvectors
// are made orthonormal by a QR, which also completes them where singular
// values near 0 leave the +-sigma pairs mixed. Returns (sigma descending
// [B, n], U [B, m, ucols], V [B, n, n]) (ucols = m with full matrices, n
// otherwise); false (with nothing returned) if the eigensolver failed.
bool bidiag_svd(const at::Tensor& a3, bool full, at::Tensor& sigma, at::Tensor& u, at::Tensor& v) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  int64_t B = a3.size(0), m = a3.size(1), n = a3.size(2);
  at::ScalarType t = a3.scalar_type();
  at::TensorOptions real = a3.options().dtype(c10::toRealValueType(t));
  bool complex = at::isComplexType(t);
  at::Tensor tauq = at::zeros({B, n}, a3.options()), taup = at::zeros({B, n}, a3.options());
  at::Tensor d = at::zeros({B, n}, real), e = at::zeros({B, n}, real);
  int64_t ld = a3.stride(1), sa = a3.stride(0);
  auto reflect = [&](const at::Tensor& tau, const at::Tensor& beta, int64_t start, int64_t len, int64_t stride,
                     int64_t k) {
    BidiagParams p{};
    p.a = gpu_address(a3);
    p.tau = gpu_address(tau);
    p.beta = gpu_address(beta);
    p.sa = static_cast<uint32_t>(sa);
    p.start = static_cast<uint32_t>(start);
    p.len = static_cast<uint32_t>(len);
    p.stride = static_cast<uint32_t>(stride);
    p.k = static_cast<uint32_t>(k);
    p.ntau = static_cast<uint32_t>(n);
    dispatch(std::string("bidiag_") + dtype_label(t), {}, p, static_cast<uint32_t>(B));
  };
  for (int64_t k = 0; k < n; ++k) {
    // H_k: column k from the diagonal down; A[k:, k+1:] <- H_k^H A[k:, k+1:]
    reflect(tauq, d, k * ld + k, m - k, ld, k);
    if (k + 1 < n) {
      at::Tensor v = a3.narrow(1, k, m - k).narrow(2, k, 1);
      at::Tensor c = a3.narrow(1, k, m - k).narrow(2, k + 1, n - k - 1);
      at::Tensor w = at::bmm(adj(c), v);  // C^H v
      at::Tensor tk = tauq.narrow(1, k, 1).unsqueeze(2);  // [B, 1, 1]
      c.baddbmm_(v, adj(w) * at::conj(tk), 1.0, -1.0);
      // G_k: row k right of the diagonal (conjugated, as zgebd2's zlacgv);
      // A[k+1:, k+1:] <- A[k+1:, k+1:] G_k
      at::Tensor row = a3.narrow(1, k, 1).narrow(2, k + 1, n - k - 1);
      if (complex) row.copy_(at::conj_physical(row));
      reflect(taup, e, k * ld + k + 1, n - k - 1, 1, k);
      if (k + 1 < m) {
        at::Tensor uk = row;  // [B, 1, n - k - 1]
        at::Tensor dmat = a3.narrow(1, k + 1, m - k - 1).narrow(2, k + 1, n - k - 1);
        at::Tensor wr = at::bmm(dmat, uk.transpose(1, 2));  // D u
        at::Tensor tp = taup.narrow(1, k, 1).unsqueeze(2);
        dmat.baddbmm_(wr * tp, at::conj(uk), 1.0, -1.0);
      }
      if (complex) row.copy_(at::conj_physical(row));
    }
  }
  // B's SVD from its Golub-Kahan tridiagonal (size 2n)
  at::Tensor tgk_d = at::zeros({B, 2 * n}, real), tgk_e = at::zeros({B, 2 * n}, real);
  tgk_e.view({B, n, 2}).select(2, 0).copy_(d);
  if (n > 1) tgk_e.view({B, n, 2}).select(2, 1).narrow(1, 0, n - 1).copy_(e.narrow(1, 0, n - 1));
  at::Tensor lam, z;
  if (!tridiagonal_eigen(tgk_d, tgk_e, B, 2 * n, lam, z)) {
    return false;
  }
  // the n largest eigenvalues, descending
  at::Tensor top = lam.narrow(1, n, n).flip({1});
  sigma = at::clamp_min(top, 0);
  at::Tensor x = z.narrow(2, n, n).flip({2});  // [B, 2n, n]
  at::Tensor xv = x.view({B, n, 2, n});
  // An eigenvector's halves are v / sqrt 2 and u / sqrt 2 while sigma is
  // clear of the other singular values' -sigma (mixing with its own -sigma
  // only rescales them). Small singular values close to others' negatives mix
  // the halves of several (by eps |B| / (sigma_i + sigma_j)), and at 0 they
  // are any mix of v's and u's directions: the halves' polar factor (or QR
  // for dependent ones) makes them orthonormal again, at the cost of a few
  // GEMMs (QR, a second at n = 1024 on an H100, only when needed).
  double r2 = std::sqrt(2.0);
  at::Tensor vb = polar_orthonormalize(xv.select(2, 0) * r2).to(t);
  at::Tensor ub = polar_orthonormalize(xv.select(2, 1) * r2).to(t);
  int64_t ucols = full ? m : n;
  u = at::zeros({B, m, ucols}, a3.options());
  u.narrow(1, 0, n).narrow(2, 0, n).copy_(ub);
  if (full && m > n) u.narrow(1, n, m - n).narrow(2, n, m - n).diagonal(0, 1, 2).fill_(1);
  apply_q(a3, tauq, u, /*left=*/true, /*transpose=*/false);
  v = vb.contiguous();
  if (n > 1) {
    // P = G_0 ... G_{n-2}: G_k's u is the conjugate of row k right of the
    // diagonal, a column of A^H below its first subdiagonal
    at::Tensor pr = adj(a3).narrow(1, 1, n - 1).narrow(2, 0, n - 1).contiguous();
    at::Tensor vrows = v.narrow(1, 1, n - 1);
    apply_q(pr, taup.narrow(1, 0, n - 1), vrows, /*left=*/true, /*transpose=*/false);
  }
  return true;
}

// One-sided Jacobi with the sweeps in the kernel (factor.slang's SVD_SMALL)
// for m x n matrices (m >= n) of 3 to 64 columns and at most 2^15 entries,
// which it takes from 32 columns up too, instead of bidiagonalisation (M182;
// with 2 columns, a single pair, large batches were faster by rounds);
// TORCH_VK_SVD_SMALL=0 takes a dispatch per round and a host read per sweep,
// and bidiagonalisation from 32 columns, for every size.
bool svd_small(int64_t m, int64_t n) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_SVD_SMALL");
    return e == nullptr || std::string(e) != "0";
  }();
  return on && n >= 3 && n <= 64 && m * n <= (int64_t(1) << 15);
}

// One-sided Jacobi SVD of a3 [B, m, n], m >= n (overwritten):
// (singular values descending [B, n], W = U S unnormalized [B, m, n], V [B, n, n]).
std::tuple<at::Tensor, at::Tensor, at::Tensor> jacobi_svd(const at::Tensor& a3_in) {
  int64_t B = a3_in.size(0), m = a3_in.size(1), n = a3_in.size(2);
  // W and V column-major: the rotations stream through each column's entries
  // instead of striding by a row (a cache miss per element on a CPU driver,
  // uncoalesced on a GPU). Rows of wc / vc are columns of W / V.
  at::Tensor wc = a3_in.transpose(1, 2).contiguous();  // [B, n, m]
  at::Tensor vc = at::zeros({B, n, n}, a3_in.options());
  vc.diagonal(0, 1, 2).fill_(1);
  at::Tensor a3 = wc.transpose(1, 2), v = vc.transpose(1, 2);  // [B, m, n], [B, n, n] views
  if (n > 1 && B > 0 && m > 0) {
    int64_t rounds = 0, per_round = 0;
    at::Tensor pairs = jacobi_pairs(n, a3.options(), rounds, per_round);
    at::Tensor off = at::empty({B, per_round}, a3.options());  // real parts used
    FactorParams p{};
    p.a = gpu_address(wc);
    p.rows = static_cast<uint32_t>(m);
    p.cols = static_cast<uint32_t>(n);
    p.ld = static_cast<uint32_t>(m);  // (column stride: SVD_ROUND reads column j at j * ld)
    p.sa = static_cast<uint32_t>(n * m);
    p.aux = gpu_address(vc);
    p.saux = static_cast<uint32_t>(n * n);
    p.aux2 = gpu_address(off);
    p.saux2 = static_cast<uint32_t>(per_round);
    p.npairs = static_cast<uint32_t>(per_round);
    double tol = epsilon(a3.scalar_type()) * std::sqrt(static_cast<double>(m));
    p.tol = static_cast<float>(tol);
    // A column of norm under eps |A|_F (|A|_F is unchanged by the rotations)
    // is negligible: rotating it only orthogonalizes rounding noise, which
    // takes many sweeps for a rank-deficient A. Each matrix's own |A|_F, by
    // a workgroup per matrix (SVD_SMALLS: the same sum in any batch; the
    // batch's smallest before M203, so that a matrix's result hung on the
    // others'.)
    double eps = epsilon(a3.scalar_type());
    at::Tensor smalls = at::empty({B}, a3.options().dtype(at::kFloat));
    p.smalls = gpu_address(smalls);
    p.tol = static_cast<float>(eps * eps);
    factor(op::FACTOR_SVD_SMALLS, p, B, a3.scalar_type());
    p.tol = static_cast<float>(tol);
    if (svd_small(m, n)) {
      // A workgroup per matrix takes every round of up to kSweeps sweeps in
      // one dispatch (SVD_SMALL), then sets its status once a sweep rotates
      // no pair (the same test as below, per matrix: the batch's other
      // matrices, already converged, rotate no pair either). Dispatches of
      // at most about kWork column-entry updates, a fraction of a second on
      // Intel's HD 530, whose driver resets the GPU after a few seconds.
      constexpr int64_t kSweeps = 8, kWork = int64_t(1) << 28;
      at::Tensor status = at::zeros({B}, a3.options());
      FactorParams q = p;
      q.pairs = gpu_address(pairs);
      q.k = static_cast<uint32_t>(rounds);
      q.saux2 = 1;
      int64_t per = std::max<int64_t>(1, kWork / (kSweeps * rounds * per_round * 2 * (m + n)));
      int64_t esize = static_cast<int64_t>(a3.element_size());
      for (int sweep = 0; sweep < 40; sweep += kSweeps) {
        q.b = static_cast<uint32_t>(std::min<int64_t>(kSweeps, 40 - sweep));
        for (int64_t z0 = 0; z0 < B; z0 += per) {
          q.a = p.a + static_cast<uint64_t>(z0 * n * m * esize);
          q.aux = p.aux + static_cast<uint64_t>(z0 * n * n * esize);
          q.aux2 = gpu_address(status) + static_cast<uint64_t>(z0 * esize);
          q.smalls = p.smalls + static_cast<uint64_t>(z0 * sizeof(float));
          factor(op::FACTOR_SVD_SMALL, q, std::min(per, B - z0), a3.scalar_type());
        }
        if (at::ne(status, 0).all().item<bool>()) {
          break;
        }
      }
      rounds = 0;  // (done: no sweeps below)
    }
    for (int sweep = 0; sweep < 40 && rounds > 0; ++sweep) {
      at::Tensor worst = at::zeros({}, a3.options().dtype(c10::toRealValueType(a3.scalar_type())));
      for (int64_t r = 0; r < rounds; ++r) {
        p.pairs = gpu_address(pairs) + static_cast<uint64_t>(r * per_round * 2 * sizeof(int32_t));
        factor(op::FACTOR_SVD_ROUND, p, B, a3.scalar_type(), false, false, static_cast<uint32_t>(per_round));
        worst = at::maximum(worst, at::real(off).amax());
      }
      if (worst.item<double>() <= tol) {
        break;
      }
    }
  }
  // [B, n], real: by a workgroup per matrix (SVD_NORMS), as a reduction's
  // splits turn on the batch (M203)
  at::Tensor sigma;
  if (B > 0 && m > 0 && n > 0) {
    at::Tensor norms = at::empty({B, n}, a3.options());
    FactorParams q{};
    q.a = gpu_address(wc);
    q.rows = static_cast<uint32_t>(m);
    q.cols = static_cast<uint32_t>(n);
    q.ld = static_cast<uint32_t>(m);
    q.sa = static_cast<uint32_t>(n * m);
    q.aux2 = gpu_address(norms);
    q.saux2 = static_cast<uint32_t>(n);
    factor(op::FACTOR_SVD_NORMS, q, B, a3.scalar_type());
    sigma = at::real(norms);
  } else {
    sigma = abs2(a3).sum(1).sqrt();
  }
  auto [values, order] = at::sort(sigma, /*stable=*/true, 1, /*descending=*/true);
  at::Tensor w = at::gather(a3, 2, order.unsqueeze(1).expand({B, m, n}));
  at::Tensor vs = at::gather(v, 2, order.unsqueeze(1).expand({B, n, n}));
  return {values, w, vs};
}

// Left singular vectors from W = U S: normalized columns where S is not
// negligible, completed to an orthonormal basis of `cols` columns with QR.
at::Tensor left_vectors(const at::Tensor& w, const at::Tensor& sigma, int64_t cols) {
  int64_t B = w.size(0), m = w.size(1), n = w.size(2);
  double tol = epsilon(w.scalar_type()) * static_cast<double>(std::max(m, n));
  at::Tensor big = at::gt(sigma, sigma.narrow(1, 0, std::min<int64_t>(n, 1)) * tol).unsqueeze(1);  // [B, 1, n]
  at::Tensor safe = at::where(big, sigma.unsqueeze(1), at::ones_like(sigma.unsqueeze(1))).to(w.scalar_type());
  at::Tensor u = at::where(big, w / safe, at::zeros_like(w));
  bool full_rank = big.all().item<bool>();
  if (full_rank && cols == n) {
    return u;
  }
  // Householder QR of [u | 0]: its Q's first columns are +-u, the rest an
  // orthonormal complement.
  at::Tensor basis = at::zeros({B, m, m}, w.options());
  basis.narrow(2, 0, n).copy_(u);
  at::Tensor tau = geqrf_inplace(basis);
  at::Tensor q = form_q(basis, tau, cols);
  at::Tensor keep = at::zeros({B, 1, cols}, big.options());
  keep.narrow(2, 0, n).copy_(big);
  at::Tensor ufull = at::zeros({B, m, cols}, w.options());
  ufull.narrow(2, 0, n).copy_(u);
  return at::where(keep, ufull, q);
}

// ---------------------------------------------------------------- aten kernels: LU family

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> lu_factor_ex_out(const at::Tensor& a, bool pivot, bool check,
                                                                   at::Tensor& lu, at::Tensor& pivots,
                                                                   at::Tensor& info) {
  if (!gpu_matrices_any(a) || !is_vk(lu)) {
    on_cpu("aten::linalg_lu_factor_ex", "out", a, pivot, check, lu, pivots, info);
    return {lu, pivots, info};
  }
  Lu r = lu_factor(a, pivot);
  auto bs = batch_shape(a);
  assign(lu, r.lu.view(a.sizes()));
  assign(pivots, r.piv.view(with_tail(bs, {r.piv.size(1)})));
  assign(info, r.info.view(bs));
  if (check) {
    check_errors(info, "torch.linalg.lu_factor_ex", /*is_matrix=*/a.dim() == 2);
  }
  return {lu, pivots, info};
}

// P, L, U from LU factors and pivots (lu_unpack).
std::tuple<at::Tensor, at::Tensor, at::Tensor> unpack_lu(const at::Tensor& lu3, const at::Tensor& piv, bool data,
                                                         bool pivots) {
  int64_t B = lu3.size(0), m = lu3.size(1), n = lu3.size(2), k = std::min(m, n);
  at::Tensor P, L, U;
  if (data) {
    L = lu3.narrow(2, 0, k).tril(-1);
    L.diagonal(0, 1, 2).fill_(1);
    U = lu3.narrow(1, 0, k).triu();
  }
  if (pivots) {
    // A = P L U with P^T = the interchanges applied to I's rows.
    at::Tensor pt = at::zeros({B, m, m}, lu3.options());
    pt.diagonal(0, 1, 2).fill_(1);
    apply_pivots(pt, piv, false);
    P = pt.transpose(1, 2).contiguous();
  }
  return {P, L, U};
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> lu_unpack_out(const at::Tensor& lu, const at::Tensor& pivots,
                                                                bool unpack_data, bool unpack_pivots, at::Tensor& P,
                                                                at::Tensor& L, at::Tensor& U) {
  if (!gpu_matrices_any(lu) || !is_vk(pivots) || !is_vk(P)) {
    on_cpu("aten::lu_unpack", "out", lu, pivots, unpack_data, unpack_pivots, P, L, U);
    return {P, L, U};
  }
  at::Tensor lu3 = batched(lu);
  at::Tensor piv = flat2(pivots).to(at::kInt).contiguous();
  auto [p, l, u] = unpack_lu(lu3, piv, unpack_data, unpack_pivots);
  auto bs = batch_shape(lu);
  int64_t m = lu.size(-2), n = lu.size(-1), k = std::min(m, n);
  if (unpack_pivots) assign(P, p.view(with_tail(bs, {m, m})));
  else at::native::resize_output(P, {0});
  if (unpack_data) {
    assign(L, l.view(with_tail(bs, {m, k})));
    assign(U, u.view(with_tail(bs, {k, n})));
  } else {
    at::native::resize_output(L, {0});
    at::native::resize_output(U, {0});
  }
  return {P, L, U};
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> linalg_lu_out(const at::Tensor& a, bool pivot, at::Tensor& P,
                                                                at::Tensor& L, at::Tensor& U) {
  if (!gpu_matrices_any(a) || !is_vk(P)) {
    on_cpu("aten::linalg_lu", "out", a, pivot, P, L, U);
    return {P, L, U};
  }
  Lu r = lu_factor(a, pivot);
  auto [p, l, u] = unpack_lu(r.lu, r.piv, true, pivot);
  auto bs = batch_shape(a);
  int64_t m = a.size(-2), n = a.size(-1), k = std::min(m, n);
  if (pivot) {
    assign(P, p.view(with_tail(bs, {m, m})));
  } else {
    at::native::resize_output(P, {0});  // (no permutation: an empty P, as PyTorch)
  }
  assign(L, l.view(with_tail(bs, {m, k})));
  assign(U, u.view(with_tail(bs, {k, n})));
  return {P, L, U};
}

bool is_square(const at::Tensor& a) {
  return a.size(-1) == a.size(-2);
}

// B as [B, n, k] matching A's batch (broadcast), and whether it was a vector.
at::Tensor rhs_batched(const at::Tensor& a, const at::Tensor& b, bool& vector) {
  vector = b.dim() == 1 || (b.dim() == a.dim() - 1 && b.sizes().equals(a.sizes().slice(0, a.dim() - 1)));
  at::Tensor bm = vector ? b.unsqueeze(-1) : b;
  auto bs = at::infer_size(batch_shape(a), std::vector<int64_t>(bm.sizes().begin(), bm.sizes().end() - 2));
  return flat3(bm.expand(with_tail(bs, {bm.size(-2), bm.size(-1)}))).contiguous();
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&> solve_ex_out(
    const at::Tensor& a, const at::Tensor& b, bool left, bool check, at::Tensor& result, at::Tensor& lu,
    at::Tensor& pivots, at::Tensor& info) {
  if (!gpu_matrices_any(a) || !is_square(a) || !is_vk(b) || b.scalar_type() != a.scalar_type() ||
      !is_vk(result)) {
    on_cpu("aten::_linalg_solve_ex", "result", a, b, left, check, result, lu, pivots, info);
    return {result, lu, pivots, info};
  }
  // X A = B  <=>  A^T X^T = B^T.
  at::Tensor aa = left ? a : a.transpose(-2, -1);
  at::Tensor bb = left ? b : b.transpose(-2, -1);
  bool vector = false;
  at::Tensor b3 = rhs_batched(aa, bb, vector);
  int64_t B = b3.size(0), n = aa.size(-1);
  auto bs = at::infer_size(batch_shape(aa), vector ? std::vector<int64_t>(bb.sizes().begin(), bb.sizes().end() - 1)
                                                   : batch_shape(bb));
  Lu r;
  at::Tensor x;
  if (bs == batch_shape(aa) && lu_fused(B, n, b3.size(2))) {
    std::tie(r, x) = lu_factor_solve(aa, b3);
  } else {
    r = lu_factor(aa);
    // A's factors broadcast over the batch dims of A and B (e.g. [3, 1] with [6]).
    at::Tensor lu3 = r.lu.view(with_tail(batch_shape(aa), {n, n})).expand(with_tail(bs, {n, n})).reshape({B, n, n});
    at::Tensor piv = r.piv.view(with_tail(batch_shape(aa), {n})).expand(with_tail(bs, {n})).reshape({B, n});
    x = lu_solve(lu3.contiguous(), piv.contiguous(), b3, false);
  }
  at::Tensor xr = vector ? x.view(with_tail(bs, {x.size(1)})) : x.view(with_tail(bs, {x.size(1), x.size(2)}));
  if (!left) xr = xr.transpose(-2, -1);
  assign(result, xr);
  assign(lu, r.lu.view(aa.sizes()));
  assign(pivots, r.piv.view(with_tail(batch_shape(aa), {r.piv.size(1)})));
  assign(info, r.info.view(batch_shape(aa)));
  if (check) {
    check_errors(info, "torch.linalg.solve_ex", a.dim() == 2);
  }
  return {result, lu, pivots, info};
}

std::tuple<at::Tensor&, at::Tensor&> inv_ex_out(const at::Tensor& a, bool check, at::Tensor& inverse,
                                                at::Tensor& info) {
  if (!gpu_matrices_any(a) || !is_square(a) || !is_vk(inverse)) {
    on_cpu("aten::linalg_inv_ex", "inverse", a, check, inverse, info);
    return {inverse, info};
  }
  Lu r = lu_factor(a);
  int64_t B = r.lu.size(0), n = r.lu.size(1);
  at::Tensor eye = at::zeros({B, n, n}, a.options());
  eye.diagonal(0, 1, 2).fill_(1);
  at::Tensor x = lu_solve(r.lu, r.piv, eye, false);
  assign(inverse, x.view(a.sizes()));
  assign(info, r.info.view(batch_shape(a)));
  if (check) {
    check_errors(info, "torch.linalg.inv_ex", a.dim() == 2);
  }
  return {inverse, info};
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> det_out(const at::Tensor& a, at::Tensor& result, at::Tensor& lu,
                                                          at::Tensor& pivots) {
  if (!gpu_matrices_any(a) || !is_square(a) || !is_vk(result)) {
    on_cpu("aten::_linalg_det", "result", a, result, lu, pivots);
    return {result, lu, pivots};
  }
  // As PyTorch: a contiguous real A is factored as A^T (det(A^T) = det(A)),
  // and the backward solves with the factors accordingly.
  Lu r = lu_factor(a.is_contiguous() && !a.is_complex() ? a.mH() : a);
  auto bs = batch_shape(a);
  at::Tensor det = r.lu.diagonal(0, 1, 2).prod(1) * pivot_sign(r.piv, a.options());
  assign(result, det.view(bs));
  assign(lu, r.lu.view(a.sizes()));
  assign(pivots, r.piv.view(with_tail(bs, {r.piv.size(1)})));
  return {result, lu, pivots};
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&> slogdet_out(const at::Tensor& a, at::Tensor& sign,
                                                                           at::Tensor& logabsdet, at::Tensor& lu,
                                                                           at::Tensor& pivots) {
  if (!gpu_matrices_any(a) || !is_square(a) || !is_vk(sign) || !is_vk(logabsdet)) {
    on_cpu("aten::_linalg_slogdet", "sign", a, sign, logabsdet, lu, pivots);
    return {sign, logabsdet, lu, pivots};
  }
  Lu r = lu_factor(a.is_contiguous() && !a.is_complex() ? a.mH() : a);  // (as det_out)
  auto bs = batch_shape(a);
  at::Tensor diag = r.lu.diagonal(0, 1, 2);
  assign(logabsdet, diag.abs().log().sum(1).view(bs));
  assign(sign, (diag.sgn().prod(1) * pivot_sign(r.piv, a.options())).view(bs));
  assign(lu, r.lu.view(a.sizes()));
  assign(pivots, r.piv.view(with_tail(bs, {r.piv.size(1)})));
  return {sign, logabsdet, lu, pivots};
}

at::Tensor& lu_solve_out(const at::Tensor& lu, const at::Tensor& pivots, const at::Tensor& b, bool left, bool adjoint,
                         at::Tensor& out) {
  if (!gpu_matrices_any(lu) || !is_square(lu) || !is_vk(b) || !is_vk(pivots) ||
      b.scalar_type() != lu.scalar_type() || !is_vk(out)) {
    on_cpu("aten::linalg_lu_solve", "out", lu, pivots, b, left, adjoint, out);
    return out;
  }
  // X op(A) = B  <=>  op(A)^H X^H = B^H: solve with the other adjoint flag,
  // on conjugated transposes.
  at::Tensor bb = left ? b : adj(b);
  bool tr = left ? adjoint : !adjoint;
  auto bs = at::infer_size(batch_shape(lu), batch_shape(bb));
  int64_t n = lu.size(-1);
  at::Tensor lu3 = flat3(lu.expand(with_tail(bs, {n, n})));  // (row- or column-major: triangular_solve_inplace)
  at::Tensor piv = flat2(pivots.expand(with_tail(bs, {pivots.size(-1)}))).to(at::kInt)
                       .contiguous();
  at::Tensor b3 = flat3(bb.expand(with_tail(bs, {bb.size(-2), bb.size(-1)})))
                      .contiguous();
  at::Tensor x = lu_solve(lu3, piv, b3, tr).view(with_tail(bs, {bb.size(-2), bb.size(-1)}));
  assign(out, left ? x : adj(x));
  return out;
}

// The functional linalg_lu_solve: its result laid out as PyTorch's meta kernel
// says (for left=False, complex: a conjugate view of a row-major solution,
// as the CPU's), then solved into.
at::Tensor lu_solve_vk(const at::Tensor& lu, const at::Tensor& pivots, const at::Tensor& b, bool left, bool adjoint) {
  at::Tensor m = at::linalg_lu_solve(meta_of(lu), meta_of(pivots), meta_of(b), left, adjoint);
  at::Tensor phys = m.is_conj() ? m.conj() : m;
  at::Tensor out = at::empty_strided(phys.sizes(), phys.strides(), b.options());
  if (m.is_conj()) out = out.conj();
  return lu_solve_out(lu, pivots, b, left, adjoint, out);
}

at::Tensor& solve_triangular_out(const at::Tensor& a, const at::Tensor& b, bool upper, bool left, bool unit,
                                 at::Tensor& out) {
  at::ScalarType st = a.scalar_type();
  // (16-bit floats: no kernel on the CPU, as on CUDA, even with nothing to solve)
  TORCH_CHECK_NOT_IMPLEMENTED(!is_vk(a) || ((at::isFloatingType(st) || at::isComplexType(st)) && st != at::kHalf &&
                                               st != at::kBFloat16 && st != at::kComplexHalf),
                              "\"triangular_solve_cpu\" not implemented for '", st, "'");
  if (!gpu_matrices_any(a) || !is_square(a) || !is_vk(b) || b.scalar_type() != a.scalar_type() ||
      b.dim() < 2 || !is_vk(out)) {
    on_cpu("aten::linalg_solve_triangular", "out", a, b, upper, left, unit, out);
    return out;
  }
  auto bs = at::infer_size(batch_shape(a), batch_shape(b));
  int64_t n = a.size(-1);
  at::Tensor a3 = flat3(a.expand(with_tail(bs, {n, n})));  // (row- or column-major: triangular_solve_inplace)
  at::Tensor b3 = flat3(b.expand(with_tail(bs, {b.size(-2), b.size(-1)})))
                      .contiguous();
  at::Tensor x = tri_solve(a3, b3, upper, left, unit);
  assign(out, x.reshape(with_tail(bs, {b.size(-2), b.size(-1)})));
  return out;
}

at::Tensor solve_triangular_vk(const at::Tensor& a, const at::Tensor& b, bool upper, bool left, bool unit) {
  // Laid out as the meta kernel says (column-major matrices, as LAPACK's).
  at::Tensor out = empty_like_meta(at::linalg_solve_triangular(meta_of(a), meta_of(b), upper, left, unit),
                                   b.options());
  return solve_triangular_out(a, b, upper, left, unit, out);
}

// Legacy torch.triangular_solve: (solution, copy of A).
// The CPU's out= dtype checks of linalg ops: an exact dtype (structured
// ops), or one the result can be cast to safely (with the op's words).
void check_exact_out(const at::Tensor& like, at::ScalarType result, const at::Tensor& out) {
  check_out_device(like, out);
  TORCH_CHECK(out.scalar_type() == result, "Expected out tensor to have dtype ", c10::scalarTypeToTypeMeta(result).name(),
              ", but got ", c10::scalarTypeToTypeMeta(out.scalar_type()).name(), " instead");
}

void check_castable_out(const at::Tensor& like, const char* fn, const char* what, at::ScalarType result,
                        const at::Tensor& out) {
  check_out_device(like, out);
  TORCH_CHECK(at::canCast(result, out.scalar_type()), fn, ": Expected ", what, " to be safely castable from ", result,
              " dtype, but got ", what, " with dtype ", out.scalar_type());
}

std::tuple<at::Tensor&, at::Tensor&> triangular_solve_legacy_out(const at::Tensor& b, const at::Tensor& a, bool upper,
                                                                  bool transpose, bool unit, at::Tensor& x,
                                                                  at::Tensor& m) {
  check_exact_out(a, a.scalar_type(), x);
  check_exact_out(a, a.scalar_type(), m);
  if (!gpu_matrices_any(a) || !is_vk(b)) {
    on_cpu("aten::triangular_solve", "X", b, a, upper, transpose, unit, x, m);
    return {x, m};
  }
  at::Tensor aa = transpose ? a.transpose(-2, -1) : a;
  at::Tensor sol = solve_triangular_vk(aa, b, transpose ? !upper : upper, true, unit);
  assign(x, sol);
  assign(m, a.clone());
  return {x, m};
}

// ---------------------------------------------------------------- Cholesky family

// Lower Cholesky factor of a3 [B, n, n] in place; returns info [B].
at::Tensor cholesky_inplace(const at::Tensor& a3) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  int64_t B = a3.size(0), n = a3.size(1);
  at::Tensor info = at::zeros({B}, a3.options().dtype(at::kInt));
  FactorParams p = params_for(a3);
  p.info = gpu_address(info);
  for (int64_t k = 0; k < n; k += kBlock) {
    int64_t b = std::min(kBlock, n - k);
    p.k = static_cast<uint32_t>(k);
    p.b = static_cast<uint32_t>(b);
    factor(op::FACTOR_CHOL_BLOCK, p, B, a3.scalar_type());
    if (k + b < n) {
      // L21 = A21 L11^{-H};  A22 -= L21 L21^H.
      at::Tensor inv = block_inverse(a3, k, b, /*upper=*/false, /*unit=*/false);
      at::Tensor a21 = a3.narrow(1, k + b, n - k - b).narrow(2, k, b);
      a21.copy_(at::bmm(a21, adj(inv)));
      a3.narrow(1, k + b, n - k - b).narrow(2, k + b, n - k - b).baddbmm_(a21, adj(a21), 1.0, -1.0);
    }
  }
  return info;
}

std::tuple<at::Tensor&, at::Tensor&> cholesky_ex_out(const at::Tensor& self, bool upper, bool check, at::Tensor& l,
                                                     at::Tensor& info) {
  if (gpu_matrices_chunked(self) && is_square(self) && is_vk(l) && is_vk(info)) {
    int64_t n = self.size(-1);
    at::Tensor a3 = self.reshape({-1, n, n});
    int64_t B = a3.size(0);
    at::Tensor l3 = at::empty_like(a3), info1 = at::empty({B}, info.options());
    int64_t step = chunk_matrices(n * n);
    for (int64_t s = 0; s < B; s += step) {
      int64_t len = std::min(step, B - s);
      auto [lc, ic] = at::linalg_cholesky_ex(a3.narrow(0, s, len), upper, false);
      l3.narrow(0, s, len).copy_(lc);
      info1.narrow(0, s, len).copy_(ic);
    }
    assign(l, l3.view(self.sizes()));
    assign(info, info1.view(batch_shape(self)));
    if (check) check_errors(info, "torch.linalg.cholesky_ex", false);
    return {l, info};
  }
  if (!gpu_matrices(self) || !is_square(self) || !is_vk(l)) {
    on_cpu("aten::linalg_cholesky_ex", "L", self, upper, check, l, info);
    return {l, info};
  }
  // The lower factor of A (upper=True: from A^H's lower triangle, as LAPACK reads it).
  at::Tensor a3 = batched(upper ? adj(self) : self);
  at::Tensor status = cholesky_inplace(a3);
  at::Tensor lower = a3.tril();
  assign(l, (upper ? adj(lower) : lower).reshape(self.sizes()));
  assign(info, status.view(batch_shape(self)));
  if (check) {
    check_errors(info, "torch.linalg.cholesky_ex", self.dim() == 2);
  }
  return {l, info};
}

// cholesky_solve: A X = B with A = L L^H (or U^H U), self = B.
// True if every batch dim of t has stride 0 (one matrix, broadcast).
bool one_matrix_broadcast(const at::Tensor& t) {
  if (t.dim() <= 2) return false;
  for (int64_t d = 0; d + 2 < t.dim(); ++d) {
    if (t.stride(d) != 0 && t.size(d) != 1) return false;
  }
  return true;
}

at::Tensor cholesky_solve_helper(const at::Tensor& self, const at::Tensor& a, bool upper) {
  if (one_matrix_broadcast(a) && is_vk(self) && self.dim() == a.dim() &&
      float_dtype(a.scalar_type()) && is_vk(a) && !linalg_on_cpu() && a.size(-1) * a.size(-1) <= dense_elements()) {
    // (one factor for every batch, as cholesky_solve's broadcasting gives: one
    // solve of the batches side by side, [n, batch * k])
    int64_t n = a.size(-1), k = self.size(-1);
    at::Tensor a0 = a.reshape({-1, n, n}).select(0, 0);
    at::Tensor b3 = self.reshape({-1, n, k});
    int64_t B = b3.size(0);
    at::Tensor side = b3.permute({1, 0, 2}).reshape({n, B * k});
    at::Tensor l = upper ? adj(a0) : a0;
    at::Tensor y = solve_triangular_vk(l, side, /*upper=*/false, true, false);
    at::Tensor x = solve_triangular_vk(adj(l), y, /*upper=*/true, true, false);
    return x.reshape({n, B, k}).permute({1, 0, 2}).reshape(self.sizes());
  }
  if (gpu_matrices_chunked(a) && is_vk(self) && self.dim() == a.dim() &&
      self.sizes().slice(0, a.dim() - 2).equals(a.sizes().slice(0, a.dim() - 2))) {
    // (its inputs come broadcast to one batch shape: in chunks of chunk_matrices)
    int64_t n = a.size(-1), k = self.size(-1);
    at::Tensor a3 = a.reshape({-1, n, n}), b3 = self.reshape({-1, self.size(-2), k});
    std::vector<at::Tensor> parts;
    int64_t step = std::min(chunk_matrices(n * n), chunk_matrices(self.size(-2) * k));
    for (int64_t s = 0; s < a3.size(0); s += step) {
      int64_t len = std::min(step, a3.size(0) - s);
      parts.push_back(at::_cholesky_solve_helper(b3.narrow(0, s, len), a3.narrow(0, s, len), upper));
    }
    return at::cat(parts).view(self.sizes());
  }
  if (!gpu_matrices(a) || !is_vk(self)) {
    return on_cpu("aten::_cholesky_solve_helper", "", self, a, upper)[0].toTensor();
  }
  at::Tensor l = upper ? adj(a) : a;  // lower factor
  at::Tensor y = solve_triangular_vk(l, self, /*upper=*/false, true, false);
  return solve_triangular_vk(adj(l), y, /*upper=*/true, true, false);
}

at::Tensor& cholesky_inverse_out(const at::Tensor& a, bool upper, at::Tensor& out) {
  TORCH_CHECK(a.dim() >= 2, "cholesky_inverse", ": The input tensor A must have at least 2 dimensions.");
  TORCH_CHECK(a.size(-1) == a.size(-2), "cholesky_inverse", ": A must be batches of square matrices, but they are ", a.size(-2), " by ",
              a.size(-1), " matrices");
  check_castable_out(a, "cholesky_inverse", "result", a.scalar_type(), out);
  if (!gpu_matrices_any(a) || !is_vk(out)) {
    on_cpu("aten::cholesky_inverse", "out", a, upper, out);
    return out;
  }
  int64_t n = a.size(-1);
  at::Tensor eye = at::zeros(a.sizes(), a.options());
  eye.diagonal(0, -2, -1).fill_(1);
  assign(out, cholesky_solve_helper(eye, a, upper).view(a.sizes()), /*castable=*/true);
  (void)n;
  return out;
}

at::Tensor cholesky_inverse_vk(const at::Tensor& a, bool upper) {
  at::Tensor out = empty_column_major(a.sizes(), a.options());  // (as LAPACK's, on the CPU)
  return cholesky_inverse_out(a, upper, out);
}

// ---------------------------------------------------------------- QR family

std::tuple<at::Tensor&, at::Tensor&> geqrf_out(const at::Tensor& a, at::Tensor& qr, at::Tensor& tau) {
  if (!gpu_matrices_any(a) || !is_vk(qr)) {
    on_cpu("aten::geqrf", "a", a, qr, tau);
    return {qr, tau};
  }
  if (int64_t step = piece_matrices(a, qr_work(a))) {
    // (in pieces: M206)
    at::Tensor a3 = matrices3(a);
    int64_t m = a.size(-2), n = a.size(-1);
    if (pieces_into(batch_shape(a), a3.size(0), step,
                    {{&qr, {m, n}, a.scalar_type()}, {&tau, {std::min(m, n)}, a.scalar_type()}},
                    [&](int64_t i, int64_t len, std::vector<at::Tensor>& o) {
                      at::geqrf_outf(a3.narrow(0, i, len), o[0], o[1]);
                    })) {
      return {qr, tau};
    }
    std::vector<at::Tensor> qs, ts;
    in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
      auto [q, t] = at::geqrf(a3.narrow(0, i, len));
      qs.push_back(q);
      ts.push_back(t);
    });
    at::Tensor t = at::cat(ts);
    assign(qr, at::cat(qs).view(a.sizes()));
    assign(tau, t.view(with_tail(batch_shape(a), {t.size(1)})));
    return {qr, tau};
  }
  at::Tensor a3 = batched(a);
  at::Tensor t = geqrf_inplace(a3);
  assign(qr, a3.view(a.sizes()));
  assign(tau, t.view(with_tail(batch_shape(a), {t.size(1)})));
  return {qr, tau};
}

std::tuple<at::Tensor, at::Tensor> geqrf_vk(const at::Tensor& a) {
  // Column-major reflectors, as LAPACK's geqrf returns them on the CPU.
  at::Tensor qr = empty_column_major(a.sizes(), a.options()), tau = at::empty({0}, a.options());
  geqrf_out(a, qr, tau);
  return {qr, tau};
}

at::Tensor& householder_product_out(const at::Tensor& a, const at::Tensor& tau, at::Tensor& out) {
  TORCH_CHECK(a.dim() >= 2, "torch.linalg.householder_product: input must have at least 2 dimensions.");
  TORCH_CHECK(a.size(-2) >= a.size(-1),
              "torch.linalg.householder_product: input.shape[-2] must be greater than or equal to input.shape[-1]");
  TORCH_CHECK(a.size(-1) >= tau.size(-1),
              "torch.linalg.householder_product: input.shape[-1] must be greater than or equal to tau.shape[-1]");
  TORCH_CHECK(tau.scalar_type() == a.scalar_type(), "torch.linalg.householder_product: tau dtype ", tau.scalar_type(),
              " does not match input dtype ", a.scalar_type());
  check_castable_out(a, "torch.linalg.householder_product", "result", a.scalar_type(), out);
  if (!gpu_matrices_any(a) || !is_vk(tau) || !is_vk(out)) {
    on_cpu("aten::linalg_householder_product", "out", a, tau, out);
    return out;
  }
  if (int64_t step = piece_matrices(a, qr_work(a))) {
    // (in pieces: M206)
    at::Tensor a3 = matrices3(a), t2 = tau.reshape({-1, tau.size(-1)});
    std::vector<at::Tensor> qs;
    in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
      qs.push_back(at::linalg_householder_product(a3.narrow(0, i, len), t2.narrow(0, i, len)));
    });
    assign(out, at::cat(qs).view(a.sizes()), /*castable=*/true);
    return out;
  }
  at::Tensor a3 = batched(a);
  at::Tensor t = flat2(tau).contiguous();
  at::Tensor q = form_q(a3, t, a.size(-1));
  assign(out, q.view(a.sizes()), /*castable=*/true);
  return out;
}

at::Tensor householder_product_vk(const at::Tensor& a, const at::Tensor& tau) {
  at::Tensor out = empty_column_major(a.sizes(), a.options());  // (as LAPACK's, on the CPU)
  return householder_product_out(a, tau, out);
}

at::Tensor& ormqr_out(const at::Tensor& a, const at::Tensor& tau, const at::Tensor& c, bool left, bool transpose,
                      at::Tensor& out) {
  // (the CPU's checks)
  TORCH_CHECK(a.dim() >= 2, "torch.ormqr: input must have at least 2 dimensions.");
  TORCH_CHECK(c.dim() >= 2, "torch.ormqr: other must have at least 2 dimensions.");
  int64_t side = left ? -2 : -1;
  TORCH_CHECK(c.size(side) == a.size(-2), "torch.ormqr: other.shape[", side, "] must be equal to input.shape[-2]");
  TORCH_CHECK(tau.size(-1) == std::min(c.size(side), a.size(-1)), "torch.ormqr: tau.shape[-1] must be equal to "
              "min(other.shape[", side, "], input.shape[-1])");
  TORCH_CHECK(a.dim() - tau.dim() == 1, "torch.ormqr: Expected tau to have one dimension less than input, but got "
              "tau.ndim equal to ", tau.dim(), " and input.ndim is equal to ", a.dim());
  TORCH_CHECK(a.dim() == c.dim(), "torch.ormqr: Expected other to have the same number of dimensions as input, but "
              "got other.ndim equal to ", c.dim(), " and input.ndim is equal to ", a.dim());
  if (a.dim() > 2) {
    at::IntArrayRef batch = a.sizes().slice(0, a.dim() - 2);
    TORCH_CHECK(tau.sizes().slice(0, tau.dim() - 1).equals(batch), "torch.ormqr: Expected batch dimensions of tau to "
                "be equal to input.shape[:-2], but got ", tau.sizes().slice(0, tau.dim() - 1));
    TORCH_CHECK(c.sizes().slice(0, c.dim() - 2).equals(batch), "torch.ormqr: Expected batch dimensions of other to "
                "be equal to input.shape[:-2], but got ", c.sizes().slice(0, c.dim() - 2));
  }
  if (!gpu_matrices_any(a) || !is_vk(tau) || !is_vk(c) || !is_vk(out) || c.scalar_type() != a.scalar_type()) {
    on_cpu("aten::ormqr", "out", a, tau, c, left, transpose, out);
    return out;
  }
  int64_t pa = piece_matrices(a, qr_work(a)), pc = piece_matrices(c, qr_work(c));
  if (pa > 0 || pc > 0) {
    // (in pieces: M206; a, tau and c have the same batch)
    int64_t s2 = pa > 0 && pc > 0 ? std::min(pa, pc) : std::max(pa, pc);
    at::Tensor a3 = matrices3(a), t2 = tau.reshape({-1, tau.size(-1)}), c3 = matrices3(c);
    std::vector<at::Tensor> cs;
    in_pieces(a3.size(0), s2, [&](int64_t i, int64_t len) {
      cs.push_back(at::ormqr(a3.narrow(0, i, len), t2.narrow(0, i, len), c3.narrow(0, i, len), left, transpose));
    });
    assign(out, at::cat(cs).view(c.sizes()));
    return out;
  }
  // Reflectors as an m x m-wide block (Q is m x m for left, n x n for right).
  at::Tensor a3 = batched(a);
  at::Tensor t = flat2(tau).contiguous();
  at::Tensor c3 = batched(c);
  apply_q(a3, t, c3, left, transpose);
  assign(out, c3.view(c.sizes()));
  return out;
}

at::Tensor ormqr_vk(const at::Tensor& a, const at::Tensor& tau, const at::Tensor& c, bool left, bool transpose) {
  at::Tensor out = empty_column_major(c.sizes(), c.options());  // (as LAPACK's, on the CPU)
  return ormqr_out(a, tau, c, left, transpose, out);
}

std::tuple<at::Tensor&, at::Tensor&> linalg_qr_out(const at::Tensor& a, c10::string_view mode, at::Tensor& Q,
                                                   at::Tensor& R) {
  if (!gpu_matrices_any(a) || !is_vk(Q)) {
    on_cpu("aten::linalg_qr", "out", a, mode, Q, R);
    return {Q, R};
  }
  if (int64_t step = piece_matrices(a, qr_work(a))) {
    // (in pieces: M206)
    at::Tensor a3 = matrices3(a);
    {
      int64_t m = a.size(-2), n = a.size(-1), k = std::min(m, n);
      int64_t rr = mode == "complete" ? m : k;
      std::vector<PieceOut> outs{{&R, {rr, n}, a.scalar_type()}};
      if (mode != "r") {
        outs.push_back({&Q, {m, rr}, a.scalar_type()});
      }
      if (pieces_into(batch_shape(a), a3.size(0), step, outs, [&](int64_t i, int64_t len, std::vector<at::Tensor>& o) {
            at::Tensor q = mode != "r" ? o[1] : at::empty({0}, a.options());
            at::linalg_qr_outf(a3.narrow(0, i, len), mode, q, o[0]);
          })) {
        if (mode == "r") {
          at::native::resize_output(Q, {0});
        }
        return {Q, R};
      }
    }
    std::vector<at::Tensor> qs, rs;
    in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
      auto [q, r] = at::linalg_qr(a3.narrow(0, i, len), mode);
      qs.push_back(q);
      rs.push_back(r);
    });
    auto bs = batch_shape(a);
    at::Tensor r = at::cat(rs);
    assign(R, r.view(with_tail(bs, {r.size(1), r.size(2)})));
    if (mode != "r") {
      at::Tensor q = at::cat(qs);
      assign(Q, q.view(with_tail(bs, {q.size(1), q.size(2)})));
    } else {
      at::native::resize_output(Q, {0});
    }
    return {Q, R};
  }
  bool complete = mode == "complete", want_q = mode != "r";
  int64_t m = a.size(-2), n = a.size(-1), k = std::min(m, n);
  int64_t qcols = complete ? m : k, rrows = complete ? m : k;
  at::Tensor a3 = batched(a);
  at::Tensor tau = geqrf_inplace(a3);
  auto bs = batch_shape(a);
  assign(R, a3.narrow(1, 0, rrows).triu().reshape(with_tail(bs, {rrows, n})));
  if (want_q) {
    assign(Q, form_q(a3, tau, qcols).reshape(with_tail(bs, {m, qcols})));
  } else {
    at::native::resize_output(Q, {0});
  }
  return {Q, R};
}

// ---------------------------------------------------------------- eigh, SVD, least squares

std::tuple<at::Tensor&, at::Tensor&> eigh_out(const at::Tensor& a, c10::string_view uplo, bool compute_v,
                                              at::Tensor& values, at::Tensor& vectors) {
  check_out_device(a, values);  // (all devices first, then dtypes, as the CPU)
  if (compute_v) check_out_device(a, vectors);
  check_exact_out(a, c10::toRealValueType(a.scalar_type()), values);
  if (compute_v) check_exact_out(a, a.scalar_type(), vectors);
  if (!gpu_matrices_any(a) || !is_square(a) || !is_vk(values)) {
    on_cpu("aten::_linalg_eigh", "eigenvalues", a, uplo, compute_v, values, vectors);
    return {values, vectors};
  }
  BatchInvariantProducts invariant;  // (M203)
  int64_t na = a.size(-1);
  if (int64_t step = piece_matrices(a, na * na * std::min<int64_t>(na, kBlock))) {
    // (in pieces: M206)
    at::Tensor a3 = matrices3(a);
    std::vector<at::Tensor> ws, vs;
    in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
      auto [w, v] = at::_linalg_eigh(a3.narrow(0, i, len), uplo, compute_v);
      ws.push_back(w);
      vs.push_back(v);
    });
    assign(values, at::cat(ws).view(with_tail(batch_shape(a), {na})));
    if (compute_v) {
      assign(vectors, at::cat(vs).view(a.sizes()));
    } else {
      at::native::resize_output(vectors, {0});
    }
    return {values, vectors};
  }
  // Symmetric (Hermitian) matrix from the chosen triangle and the real part
  // of the diagonal.
  bool upper = uplo == "U" || uplo == "u";  // (either case, as the CPU)
  at::Tensor strict = upper ? a.triu(1) : a.tril(-1);
  at::Tensor diag = at::real(a.diagonal(0, -2, -1)).to(a.scalar_type());
  at::Tensor sym = strict + adj(strict) + at::diag_embed(diag);
  at::Tensor a3 = batched(sym);
  // Tridiagonal reduction and QL (LAPACK's algorithm) from kTridiagMin up;
  // Jacobi below it, for large batches of 2 x 2 and 3 x 3 matrices, and as
  // the fallback should QL not converge.
  at::Tensor w, v;
  int64_t n = a.size(-1);
  bool small = n < kTridiagMin || a3.size(0) == 0;
  if (small || !tridiag_eigh(a3, compute_v, w, v)) {
    std::tie(w, v) = jacobi_eigh(small ? a3 : batched(sym), compute_v);
  }
  auto bs = batch_shape(a);
  assign(values, w.view(with_tail(bs, {n})));
  if (compute_v) {
    assign(vectors, v.view(a.sizes()));
  } else {
    at::native::resize_output(vectors, {0});
  }
  return {values, vectors};
}

std::tuple<at::Tensor, at::Tensor> eigh_vk(const at::Tensor& a, c10::string_view uplo, bool compute_v) {
  auto [mw, mv] = at::_linalg_eigh(meta_of(a), uplo, compute_v);
  at::Tensor w = empty_like_meta(mw, a.options());
  at::Tensor v = empty_like_meta(mv, a.options());
  eigh_out(a, uplo, compute_v, w, v);
  return {w, v};
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> svd_out(const at::Tensor& a, bool full_matrices, bool compute_uv,
                                                          std::optional<c10::string_view> driver, at::Tensor& U,
                                                          at::Tensor& S, at::Tensor& Vh) {
  if (!gpu_matrices_any(a) || !is_vk(S)) {
    on_cpu("aten::_linalg_svd", "U", a, full_matrices, compute_uv, driver, U, S, Vh);
    return {U, S, Vh};
  }
  BatchInvariantProducts invariant;  // (M203)
  {
    int64_t m = a.size(-2), n = a.size(-1), k = std::min(m, n);
    if (int64_t step = piece_matrices(a, std::max(m, n) * k * std::min<int64_t>(k, kBlock))) {
      // (in pieces: M206)
      at::Tensor a3 = matrices3(a);
      std::vector<at::Tensor> us, ss, vs;
      in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
        auto [u, sv, vh] = at::_linalg_svd(a3.narrow(0, i, len), full_matrices, compute_uv, driver);
        us.push_back(u);
        ss.push_back(sv);
        vs.push_back(vh);
      });
      auto bs = batch_shape(a);
      assign(S, at::cat(ss).view(with_tail(bs, {k})));
      if (!compute_uv) {
        at::native::resize_output(U, {0});
        at::native::resize_output(Vh, {0});
        return {U, S, Vh};
      }
      at::Tensor u = at::cat(us), vh = at::cat(vs);
      assign(U, u.view(with_tail(bs, {u.size(1), u.size(2)})));
      assign(Vh, vh.view(with_tail(bs, {vh.size(1), vh.size(2)})));
      return {U, S, Vh};
    }
  }
  int64_t m = a.size(-2), n = a.size(-1), k = std::min(m, n);
  bool wide = m < n;  // work with A^H (tall): A = U S V^H  <=>  A^H = V S U^H
  at::Tensor a3 = batched(wide ? adj(a) : a);
  int64_t tm = a3.size(1), tn = a3.size(2);  // tm >= tn = k
  auto bs = batch_shape(a);
  at::Tensor sigma, left, v;
  bool done = false;
  if (a3.size(0) == 0) {
    // no matrices (PyTorch's test helpers make such batches): nothing to dispatch
    sigma = at::empty({0, tn}, a3.options().dtype(c10::toRealValueType(a3.scalar_type())));
    left = at::empty({0, tm, full_matrices ? tm : tn}, a3.options());
    v = at::empty({0, tn, tn}, a3.options());
    done = true;
  }
  if (!done && tn >= kSvdBidiagMin && !force_svd_jacobi() && !svd_small(tm, tn)) {
    // (a3 is a fresh copy: batched() of a view, or of adj(a), copies)
    at::Tensor work = a3.contiguous().clone();
    done = bidiag_svd(work, compute_uv && full_matrices, sigma, left, v);
  }
  if (!done) {
    at::Tensor w;
    std::tie(sigma, w, v) = jacobi_svd(a3);
    if (compute_uv) {
      left = left_vectors(w, sigma, full_matrices ? tm : tn);  // [B, tm, tm or k]
    }
  }
  assign(S, sigma.view(with_tail(bs, {k})));
  if (!compute_uv) {
    at::native::resize_output(U, {0});
    at::native::resize_output(Vh, {0});
    return {U, S, Vh};
  }
  // For the tall problem: U_t = left, V_t = v (tn x tn).
  at::Tensor u_out = wide ? v : left;
  at::Tensor v_out = wide ? left : v;
  int64_t ucols = full_matrices ? m : k, vrows = full_matrices ? n : k;
  assign(U, u_out.reshape(with_tail(bs, {m, ucols})));
  assign(Vh, adj(v_out).reshape(with_tail(bs, {vrows, n})));
  return {U, S, Vh};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> svd_vk(const at::Tensor& a, bool full_matrices, bool compute_uv,
                                                   std::optional<c10::string_view> driver) {
  // (PyTorch's meta kernel treats meta tensors as CUDA ones, whose Vh is
  // row-major; for other devices, as on the CPU, Vh is column-major.)
  auto [mU, mS, mVh] = at::_linalg_svd(meta_of(a), full_matrices, compute_uv, driver);
  at::Tensor U = empty_like_meta(mU, a.options());
  at::Tensor Vh = compute_uv ? empty_column_major(mVh.sizes(), a.options()) : empty_like_meta(mVh, a.options());
  at::Tensor S = empty_like_meta(mS, a.options());
  svd_out(a, full_matrices, compute_uv, driver, U, S, Vh);
  return {U, S, Vh};
}

// Least squares through the SVD: the minimum-norm solution, which is what
// LAPACK's default gelsy driver also returns (also for rank-deficient A).
// lstsq's driver where none is given: "gelsy", the CPU's (LAPACK's rank-revealing
// driver, here the SVD route). ATen's default on other devices, CUDA's, is "gels":
// QR, full rank assumed (M230 measures both; a rank-deficient A then gives inf or
// NaN where "gelsy" gives the least-norm solution).
constexpr const char* kLstsqDefaultDriver = "gelsy";

// lstsq by QR, as LAPACK's gels (full rank assumed): for m >= n, A = Q R and
// x = R^-1 (Q^H b)[:n], the residuals |(Q^H b)[n:]|^2 for m > n; for m < n, the
// least-norm solution from A^H = Q R: x = Q [R^-H b; 0]. On the GPU's geqrf,
// ormqr and triangular solve (M230).
void lstsq_gels(const at::Tensor& ae, const at::Tensor& be, bool vector, at::Tensor& solution,
                at::Tensor& residuals) {
  int64_t m = ae.size(-2), n = ae.size(-1);
  at::Tensor x;
  if (m >= n) {
    auto [qr, tau] = at::geqrf(ae);
    at::Tensor c = at::ormqr(qr, tau, be, /*left=*/true, /*transpose=*/true);
    at::Tensor r = qr.narrow(-2, 0, n).triu();
    x = at::linalg_solve_triangular(r, c.narrow(-2, 0, n), /*upper=*/true);
    if (m > n) {
      // (a vector right side keeps its one column here, as the CPU's)
      assign(residuals, abs2(c.narrow(-2, n, m - n)).sum(-2));
    } else {
      at::native::resize_output(residuals, {0});
    }
  } else {
    auto [qr, tau] = at::geqrf(adj(ae));
    at::Tensor r = qr.narrow(-2, 0, m).triu();
    at::Tensor y = at::linalg_solve_triangular(adj(r), be, /*upper=*/false);
    std::vector<int64_t> shape(be.sizes().begin(), be.sizes().end());
    shape[shape.size() - 2] = n;
    at::Tensor ypad = at::zeros(shape, be.options());
    ypad.narrow(-2, 0, m).copy_(y);
    x = at::ormqr(qr, tau, ypad, /*left=*/true, /*transpose=*/false);
    at::native::resize_output(residuals, {0});
  }
  assign(solution, vector ? x.squeeze(-1) : x);
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&> lstsq_out(
    const at::Tensor& a, const at::Tensor& b, std::optional<double> rcond, std::optional<c10::string_view> driver,
    at::Tensor& solution, at::Tensor& residuals, at::Tensor& rank, at::Tensor& singular_values) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  TORCH_CHECK(a.dim() >= 2, "torch.linalg.lstsq: input must have at least 2 dimensions.");
  TORCH_CHECK(b.dim() >= 1, "torch.linalg.lstsq: other must have at least 1 dimension.");
  TORCH_CHECK(a.device() == b.device(), "torch.linalg.lstsq: Expected input and other to be on the same device, "
              "but got input on ", a.device(), " and other on ", b.device());
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "torch.linalg.lstsq: Expected input and other to have the same "
              "dtype, but got input's dtype ", a.scalar_type(), " and other's dtype ", b.scalar_type());
  int64_t dim_diff = a.dim() - b.dim();
  TORCH_CHECK(0 <= dim_diff && dim_diff <= 1, "torch.linalg.lstsq: input.dim() must be greater or equal to "
              "other.dim() and (input.dim() - other.dim()) <= 1");
  // (PyTorch's linalg_solve_is_vector_rhs)
  bool vector = b.dim() == 1 || (dim_diff == 1 && b.sizes() == a.sizes().slice(0, a.dim() - 1));
  TORCH_CHECK(a.size(-2) == (vector ? b.size(-1) : b.size(-2)),
              vector ? "torch.linalg.lstsq: input.size(-2) should match other.size(-1)"
                     : "torch.linalg.lstsq: input.size(-2) should match other.size(-2)");
  if (!gpu_matrices_any(a) || !is_vk(b) || b.scalar_type() != a.scalar_type() || !is_vk(solution)) {
    on_cpu("aten::linalg_lstsq", "out", a, b, rcond, driver, solution, residuals, rank, singular_values);
    return {solution, residuals, rank, singular_values};
  }
  BatchInvariantProducts invariant;  // (M203)
  std::string drv = driver.has_value() ? std::string(*driver) : kLstsqDefaultDriver;
  TORCH_CHECK(drv == "gels" || drv == "gelsy" || drv == "gelsd" || drv == "gelss",
              "torch.linalg.lstsq: parameter `driver` should be one of (gels, gelsy, gelsd, gelss)");
  int64_t m = a.size(-2), n = a.size(-1);
  at::Tensor bm = vector ? b.unsqueeze(-1) : b;
  auto bs = at::infer_size(batch_shape(a), batch_shape(bm));
  at::Tensor ae = a.expand(with_tail(bs, {m, n}));
  at::Tensor be = bm.expand(with_tail(bs, {m, bm.size(-1)}));
  if (drv == "gels") {
    lstsq_gels(ae, be, vector, solution, residuals);
    at::native::resize_output(rank, {0});
    at::native::resize_output(singular_values, {0});
    return {solution, residuals, rank, singular_values};
  }
  auto [U, S, Vh] = at::linalg_svd(ae, /*full_matrices=*/false);
  double rc = rcond.has_value() && *rcond > 0 ? *rcond : epsilon(a.scalar_type()) * std::max(m, n);
  at::Tensor smax = S.narrow(-1, 0, std::min<int64_t>(S.size(-1), 1));
  at::Tensor keep = at::gt(S, smax * rc);
  at::Tensor inv = at::where(keep, 1.0 / at::where(keep, S, at::ones_like(S)), at::zeros_like(S));
  at::Tensor x = at::matmul(adj(Vh), inv.unsqueeze(-1).to(a.scalar_type()) * at::matmul(adj(U), be));
  at::Tensor r = keep.sum(-1);
  assign(solution, vector ? x.squeeze(-1) : x);
  assign(rank, drv == "gels" ? at::empty({0}, r.options()) : r);
  if (drv == "gelsd" || drv == "gelss") {
    assign(singular_values, S);
  } else {
    at::native::resize_output(singular_values, {0});
  }
  // Residuals for tall, full-rank systems (as LAPACK reports them).
  bool full = m > n && at::eq(r, n).all().item<bool>();
  if (full && drv != "gelsy") {
    // (a vector right side keeps its one column here, as the CPU's: M230)
    assign(residuals, abs2(at::matmul(ae, x) - be).sum(-2));
  } else {
    at::native::resize_output(residuals, {0});
  }
  return {solution, residuals, rank, singular_values};
}

// ---------------------------------------------------------------- LDL (Bunch-Kaufman)

bool ldl_blocked(int64_t n);

// LDL's factors of a3 [B, n, n] (contiguous, in place; p: params_for(a3)
// with its pivots and info) by blocks, as LAPACK's sytrf (lower): a panel
// of kLdlPanel columns (LDL_PANEL: Bunch-Kaufman pivoting as LDL's, the
// panel's own updates delayed), then the trailing matrix's lower triangle
// less X L^T (L^H where `upper`, hermitian) by the matrix products. No
// dispatch takes a matrix's O(n^3) work on one workgroup, as LDL does
// (M221). The pivots are LDL's rule on the same values, added in another
// order: a near tie can choose another pivot, as LAPACK's sytrf and sytf2
// can.
constexpr int64_t kLdlPanel = 32;
void ldl_factor_blocked(const at::Tensor& a3, FactorParams p, bool upper) {
  BatchInvariantProducts invariant;  // (each matrix's factors its own: M203)
  int64_t B = a3.size(0), n = a3.size(1), nb = kLdlPanel, w = nb + 1;
  at::Tensor xs = at::empty({B, n * w + 3 * n}, a3.options());  // X, then 3 columns
  at::Tensor ls = at::empty({B, n * w}, a3.options());
  p.aux = gpu_address(xs);
  p.saux = static_cast<uint32_t>(xs.size(1));
  p.aux2 = gpu_address(ls);
  p.saux2 = static_cast<uint32_t>(ls.size(1));
  p.b = static_cast<uint32_t>(nb);
  at::Tensor X = xs.narrow(1, 0, n * w).view({B, n, w}), L = ls.view({B, n, w});
  for (int64_t k = 0; k < n; k += nb) {
    p.k = static_cast<uint32_t>(k);
    factor(op::FACTOR_LDL_PANEL, p, B, a3.scalar_type(), upper);
    int64_t t = k + nb, m = n - t;
    if (m > 0) {
      // The lower triangle in strips of columns, each with the rows from
      // its first down: 1/2 + 1/(2 strips) of the square's products (the
      // products were 30 to 60% of the whole on the HD 530 as one square).
      at::Tensor lt = upper ? adj(L.narrow(1, t, m)) : L.narrow(1, t, m).transpose(1, 2);
      int64_t strips = std::clamp<int64_t>(m / 128, 1, 8), sw = (m + strips - 1) / strips;
      for (int64_t c = 0; c < m; c += sw) {
        int64_t cw = std::min(sw, m - c);
        a3.narrow(1, t + c, m - c).narrow(2, t + c, cw).baddbmm_(X.narrow(1, t + c, m - c), lt.narrow(2, c, cw), 1.0, -1.0);
      }
    }
  }
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> ldl_factor_ex_out(const at::Tensor& self, bool hermitian,
                                                                    bool check, at::Tensor& LD, at::Tensor& pivots,
                                                                    at::Tensor& info) {
  if (!gpu_matrices_any(self) || !is_square(self) || !is_vk(LD)) {
    on_cpu("aten::linalg_ldl_factor_ex", "out", self, hermitian, check, LD, pivots, info);
    return {LD, pivots, info};
  }
  int64_t nl = self.size(-1);
  // (n^3 / 3: LDL's one unblocked kernel a matrix takes about a third of
  // LU's time per unit of its bound, 4096 matrices of 64 x 64 in 412 ms on
  // the HD 530 in float32, M206. The blocked route's longest dispatch is a
  // panel, about n nb^2 a matrix (each column brought up to date against
  // the panel's earlier ones, with column imax's): twice that, M221)
  int64_t per = ldl_blocked(nl) ? 2 * nl * kLdlPanel * kLdlPanel : nl * nl * nl / 3;
  if (int64_t step = piece_matrices(self, std::max<int64_t>(per, 1))) {
    // (in pieces: M206)
    at::Tensor a3 = matrices3(self);
    if (pieces_into(batch_shape(self), a3.size(0), step,
                    {{&LD, {nl, nl}, self.scalar_type()}, {&pivots, {nl}, at::kInt}, {&info, {}, at::kInt}},
                    [&](int64_t i, int64_t len, std::vector<at::Tensor>& o) {
                      at::linalg_ldl_factor_ex_outf(a3.narrow(0, i, len), hermitian, false, o[0], o[1], o[2]);
                    })) {
      if (check) {
        check_errors(info, "torch.linalg.ldl_factor_ex", self.dim() == 2);
      }
      return {LD, pivots, info};
    }
    std::vector<at::Tensor> ls, ps, is;
    in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
      auto [l, pv, in] = at::linalg_ldl_factor_ex(a3.narrow(0, i, len), hermitian, false);
      ls.push_back(l);
      ps.push_back(pv);
      is.push_back(in);
    });
    auto bs = batch_shape(self);
    assign(LD, at::cat(ls).view(self.sizes()));
    assign(pivots, at::cat(ps).view(with_tail(bs, {nl})));
    assign(info, at::cat(is).view(bs));
    if (check) {
      check_errors(info, "torch.linalg.ldl_factor_ex", self.dim() == 2);
    }
    return {LD, pivots, info};
  }
  at::Tensor a3 = batched(self);
  int64_t B = a3.size(0), n = a3.size(1);
  at::Tensor piv = at::zeros({B, n}, a3.options().dtype(at::kInt));
  at::Tensor status = at::zeros({B}, a3.options().dtype(at::kInt));
  at::Tensor scratch = at::empty({B, 2 * std::max<int64_t>(n, 1)}, a3.options());
  FactorParams p = params_for(a3);
  p.piv = gpu_address(piv);
  p.spiv = static_cast<uint32_t>(n);
  p.info = gpu_address(status);
  p.aux = gpu_address(scratch);
  p.saux = static_cast<uint32_t>(scratch.size(1));
  bool upper = hermitian && a3.is_complex();
  if (n > 0 && ldl_blocked(n)) {
    ldl_factor_blocked(a3, p, upper);
  } else if (n > 0) {
    factor(op::FACTOR_LDL, p, B, a3.scalar_type(), upper);
  }
  auto bs = batch_shape(self);
  assign(LD, a3.tril().view(self.sizes()));
  assign(pivots, piv.view(with_tail(bs, {n})));
  assign(info, status.view(bs));
  if (check) {
    check_errors(info, "torch.linalg.ldl_factor_ex", self.dim() == 2);
  }
  return {LD, pivots, info};
}

// The blocked LDL solve (LAPACK's sytrs2) from this many rows up
// (TORCH_VK_LDL_BLOCKED: 0 never, 1 always), else LDL_SOLVE (M220); the
// blocked factorisation likewise, else LDL (M221).
bool ldl_blocked(int64_t n) {
  static const int64_t from = [] {
    const char* e = std::getenv("TORCH_VK_LDL_BLOCKED");
    if (e == nullptr || *e == '\0') return int64_t(256);
    return std::string(e) == "0" ? std::numeric_limits<int64_t>::max() : int64_t(0);
  }();
  return n >= from;
}

// Solves A X = B in place in x [B, n, k] (contiguous) from LDL's factors a3
// [B, n, n] and pivots piv [B, n] (int) as sytrs2 / hetrs2 do (M220): L
// unit lower with the interchanges moved to the right-hand sides (LDL_CONV,
// as syconv), then P^T B, L's triangular solve, D's blocks (LDL_DIAG), the
// solve with L^T (L^H for hermitian) and P. The triangular solves are
// tri_solve's (blocks, in pieces), so no dispatch walks all of L for a
// column, as LDL_SOLVE's thread does.
void ldl_solve_blocked(const at::Tensor& a3, const at::Tensor& piv, at::Tensor& x, bool hermitian) {
  int64_t B = a3.size(0), n = a3.size(1), k = x.size(2);
  bool herm = hermitian && a3.is_complex();
  at::Tensor L = at::empty({B, n, n}, a3.options());
  at::Tensor ints = at::empty({B, 2 * n}, a3.options().dtype(at::kInt));
  uint32_t groups = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, kMaxBatch));
  in_pieces(B, chunk_matrices(n * n), [&](int64_t i, int64_t len) {
    at::Tensor ap = a3.narrow(0, i, len);
    FactorParams p = params_for(ap);
    p.piv = gpu_address(piv.narrow(0, i, len));
    p.spiv = static_cast<uint32_t>(n);
    p.aux = gpu_address(L.narrow(0, i, len));
    p.saux = static_cast<uint32_t>(n * n);
    p.info = gpu_address(ints.narrow(0, i, len));
    p.b = groups;
    factor(op::FACTOR_LDL_CONV, p, len, ap.scalar_type(), herm, false, groups);
  });
  at::Tensor order = ints.narrow(1, 0, n).to(at::kLong).unsqueeze(2).expand({B, n, k});
  at::Tensor y = tri_solve(L, x.gather(1, order), /*upper=*/false, /*left=*/true, /*unit=*/true);
  solve_in_pieces(y, n, y.scalar_type(), [&](int64_t i, const at::Tensor& yp) {
    int64_t len = yp.size(0), kc = yp.size(2);
    at::Tensor ap = a3.narrow(0, i, len);
    FactorParams p = params_for(ap);
    p.cols = static_cast<uint32_t>(kc);
    p.aux = gpu_address(yp);
    p.saux = static_cast<uint32_t>(n * kc);
    p.info = gpu_address(ints.narrow(0, i, len));
    uint32_t g = static_cast<uint32_t>(std::min<int64_t>((kc + 255) / 256, kMaxBatch));
    p.b = g;
    factor(op::FACTOR_LDL_DIAG, p, len, ap.scalar_type(), herm, false, g);
  });
  at::Tensor lt = (herm ? adj(L) : L.transpose(1, 2)).contiguous();
  y = tri_solve(lt, y, /*upper=*/true, /*left=*/true, /*unit=*/true);
  x.scatter_(1, order, y);
}

at::Tensor& ldl_solve_out(const at::Tensor& LD, const at::Tensor& pivots, const at::Tensor& b, bool hermitian,
                          at::Tensor& out) {
  if (!gpu_matrices_any(LD) || !is_square(LD) || !is_vk(b) || !is_vk(pivots) ||
      b.scalar_type() != LD.scalar_type() || b.dim() < 2 || !is_vk(out)) {
    on_cpu("aten::linalg_ldl_solve", "out", LD, pivots, b, hermitian, out);
    return out;
  }
  auto bs = at::infer_size(batch_shape(LD), batch_shape(b));
  int64_t n = LD.size(-1), k = b.size(-1);
  at::Tensor a3 = flat3(LD.expand(with_tail(bs, {n, n}))).contiguous();
  at::Tensor piv = flat2(pivots.expand(with_tail(bs, {n}))).to(at::kInt).contiguous();
  at::Tensor x = flat3(b.expand(with_tail(bs, {n, k}))).clone(at::MemoryFormat::Contiguous);
  if (n > 0 && k > 0 && ldl_blocked(n)) {
    ldl_solve_blocked(a3, piv, x, hermitian);
  } else if (n > 0) {
    // (in pieces, any number of matrices and right-hand sides; a column a
    // thread, on as many workgroups per matrix as its columns need, at most
    // 65535: each column's arithmetic that of one workgroup per matrix, M202)
    solve_in_pieces(x, n, x.scalar_type(), [&](int64_t i, const at::Tensor& xp) {
      int64_t len = xp.size(0), kc = xp.size(2);
      at::Tensor ap = a3.narrow(0, i, len), pp = piv.narrow(0, i, len);
      FactorParams p = params_for(ap);
      p.cols = static_cast<uint32_t>(kc);
      p.piv = gpu_address(pp);
      p.spiv = static_cast<uint32_t>(n);
      p.aux = gpu_address(xp);
      p.saux = static_cast<uint32_t>(n * kc);
      uint32_t groups = static_cast<uint32_t>(std::min<int64_t>((kc + 255) / 256, kMaxBatch));
      p.b = groups;
      factor(op::FACTOR_LDL_SOLVE, p, len, ap.scalar_type(), hermitian && ap.is_complex(), false, groups);
    });
  }
  assign(out, x.view(with_tail(bs, {n, k})));
  return out;
}

// ---------------------------------------------------------------- general eigendecomposition

struct EigParams {
  uint64_t a, z, aux, aux2, state;
  uint32_t n, budget, k, pad;
  uint64_t shifts;
  uint32_t l, nact, m, t0, adv, w0, wc, pad2;
};
static_assert(sizeof(EigParams) == 96, "must match shaders/eig.slang");

// The Hessenberg reduction by columns (EIG_REFLECT, LEFT, RIGHT: gehd2's
// steps over workgroups) from this many rows up, else in one kernel a
// matrix (EIG_HESSENBERG) (TORCH_VK_EIG_COLUMNS: 0 never, 1 always; M222).
bool eig_by_columns(int64_t n) {
  static const int64_t from = [] {
    const char* e = std::getenv("TORCH_VK_EIG_COLUMNS");
    if (e == nullptr || *e == '\0') return int64_t(256);
    return std::string(e) == "0" ? std::numeric_limits<int64_t>::max() : int64_t(0);
  }();
  return n >= from;
}

// The reduction by columns with each column step's sums spread over lanes
// (EIG_LEFT_SPREAD, RIGHT_SPREAD: many more workgroups a step) from this
// many rows up, else a thread a column and a row (EIG_LEFT, RIGHT)
// (TORCH_VK_EIG_SPREAD: 0 never, 1 always; M226).
bool eig_spread(int64_t n) {
  static const int64_t from = [] {
    const char* e = std::getenv("TORCH_VK_EIG_SPREAD");
    if (e == nullptr || *e == '\0') return int64_t(0);
    return std::string(e) == "0" ? std::numeric_limits<int64_t>::max() : int64_t(0);
  }();
  return n >= from;
}

// The rows a VECTOR_ROWS dispatch takes for n x n matrices: at most about
// 2^17 steps a thread (M223).
int64_t eig_vector_rows(int64_t n) {
  return std::clamp<int64_t>((int64_t(1) << 17) / std::max<int64_t>(n, 1), 32, 256);
}

// eig's work a matrix for piece_matrices (M206 units): its longest
// dispatch, the one-kernel Hessenberg reduction (about 10/3 n^3 complex
// multiply-adds) or, by columns, a VECTOR_ROWS dispatch (rows n^2 / 2) or a
// QR one (8 sweeps of about 3 n^2), each complex step four real ones (M222,
// M223).
int64_t eig_work(int64_t n) {
  return 4 * (eig_by_columns(n) ? std::max(eig_vector_rows(n) * n * n / 2, 24 * n * n) : 10 * n * n * n / 3);
}

// The multishift QR (M224) from 512 rows, else the single-shift QR, a
// workgroup a matrix (TORCH_VK_EIG_MULTISHIFT: 0 never, 1 always). By size
// alone, so that a matrix's results are those it gets alone: the
// multishift QR takes one matrix at a time, so at 384 rows it is faster for
// one matrix but slower for four than the single-shift QR's batch (HD 530).
bool eig_multishift(int64_t n) {
  static const int force = [] {
    const char* e = std::getenv("TORCH_VK_EIG_MULTISHIFT");
    if (e == nullptr || *e == '\0') return -1;
    return std::string(e) == "0" ? 0 : 1;
  }();
  return force >= 0 ? force == 1 : n >= 512;
}

// HESSENBERG and QR four matrices a workgroup, 64 lanes each (eig.slang's
// HESS_PACKED, QR_PACKED: the same results) for 2 to 64 rows and at least
// four matrices (a single matrix was up to a third slower packed on the
// HD 530: 64 lanes instead of 256, and more barriers a step), else a
// workgroup a matrix (TORCH_VK_EIG_PACKED=0: always; M229).
bool eig_packed(int64_t n, int64_t batch) {
  static const bool on = [] {
    const char* e = std::getenv("TORCH_VK_EIG_PACKED");
    return e == nullptr || std::string(e) != "0";
  }();
  return on && n >= 2 && n <= 64 && batch >= 4;
}

// The shifts a chain takes on an unreduced block of N rows (even; at most
// N / 4, so that the chain fits its windows; TORCH_VK_EIG_SHIFTS caps it).
int64_t eig_shift_count(int64_t N) {
  static const int64_t cap = [] {
    const char* e = std::getenv("TORCH_VK_EIG_SHIFTS");
    // (at most 32: APPLY's tile holds a window of 4 m + 4 = 132 rows)
    return e == nullptr || *e == '\0' ? int64_t(32) : std::clamp<int64_t>(std::atoll(e), 2, 32);
  }();
  int64_t m = std::min<int64_t>({cap, N / 4, std::max<int64_t>(N / 16, 4)});
  return std::max<int64_t>(m - m % 2, 2);
}

// APPLY's tile (columns or rows a workgroup): eig.slang's TS, 16 (8 for
// complex128) in its V=w kernels, for devices with 32 KiB of shared memory
// or more, and half that in its V=n kernels.
int64_t eig_apply_tile(at::ScalarType t) {
  return (t == at::kComplexFloat ? 16 : 8) / (has_feature(kFeatureShared32K) ? 1 : 2);
}

// The multishift QR on one matrix (h, z: n x n; state: its 4 ints, hi
// set): passes until H is triangular, each from SCAN's bottom block
// [l, hi]. Small blocks (under 48 rows) take QR's single-shift sweeps (8 a
// dispatch); larger ones a chain of m shifts. Before each chain, aggressive
// early deflation (zlaqr3's, the trailing run only; M225): QR on a copy of
// the trailing window of 3 m / 2 rows with its vectors V, then the spike
// H[kw, kw - 1] V[0, :] decides how many of the window's last eigenvalues
// are converged; those deflate at once (the rest of the window is reduced
// back to Hessenberg form and V applied as a chain's U is), and if enough
// did (over 14 %), the pass ends there. Otherwise the shifts are the
// window's undeflated eigenvalues nearest its bottom or, after 6 passes
// without deflation, ad hoc ones (as zlaqr0's). The chain moves down in
// windows of 4 m + 4 rows (CHASE, one workgroup), each window's accumulated
// rotations U then applied to H's rows right of it, its columns above it
// and Z's columns by matrix products over the whole GPU (M224).
void eig_multishift_qr(const std::string& kernel, const at::Tensor& h, const at::Tensor& z, const at::Tensor& state) {
  int64_t n = h.size(0);
  EigParams p{};
  p.a = gpu_address(h);
  p.z = gpu_address(z);
  p.state = gpu_address(state);
  p.n = static_cast<uint32_t>(n);
  at::Tensor u = at::empty({(4 * 64 + 4) * (4 * 64 + 4)}, h.options());
  p.aux = gpu_address(u);
  int64_t last = -1, still = 0;
  for (int64_t pass = 0; pass < 30 * n + 10; ++pass) {
    dispatch(kernel, {op::EIG_SCAN}, p, 1);
    at::Tensor st = state.cpu();
    int64_t hi = st[0].item<int>(), l = st[2].item<int>();
    if (hi < 0) return;
    int64_t N = hi - l + 1;
    still = hi == last ? still + 1 : 0;
    last = hi;
    if (N < 48) {
      p.budget = 8;
      dispatch(kernel, {op::EIG_QR}, p, 1);
      continue;
    }
    int64_t m = eig_shift_count(N);
    at::Tensor mu;
    if (still > 0 && still % 6 == 0) {
      // (ad hoc shifts: a diagonal entry plus 3/4 of its subdiagonal's size)
      at::Tensor d = h.diagonal().narrow(0, hi - m + 1, m);
      at::Tensor sub = at::abs(h.diagonal(-1).narrow(0, hi - m, m));
      mu = (d + sub.to(h.scalar_type()) * 0.75).contiguous();
    } else {
      // Aggressive early deflation (zlaqr3's, the trailing run only): the
      // bottom nw x nw window to Schur form T = V^H H_w V by QR on a copy;
      // the spike h[kw, kw - 1] V[0, :]^H; its trailing entries below
      // ulp |t_ii| deflate. The rest of the window back to Hessenberg form
      // (HESSENBERG on the spike and T's undeflated block), and V applied
      // to the rest of H and Z (APPLY). T's undeflated eigenvalues are the
      // shifts (M225).
      int64_t nw = std::min<int64_t>(N - 1, 3 * m / 2), kw = hi - nw + 1;
      at::Tensor t = h.narrow(0, kw, nw).narrow(1, kw, nw).clone(at::MemoryFormat::Contiguous);
      at::Tensor v = at::eye(nw, h.options());
      at::Tensor ss = at::zeros({4}, state.options());
      ss.narrow(0, 0, 1).fill_(static_cast<int>(nw - 1));
      EigParams q{};
      q.a = gpu_address(t);
      q.z = gpu_address(v);
      q.state = gpu_address(ss);
      q.n = static_cast<uint32_t>(nw);
      q.budget = static_cast<uint32_t>(4 * nw);
      bool ok = false;
      for (int r = 0; r < 8 && !ok; ++r) {
        dispatch(kernel, {op::EIG_QR}, q, 1);
        ok = ss[0].item<int>() < 0;
      }
      int64_t nd = 0;
      if (ok) {
        bool f32 = h.scalar_type() == at::kComplexFloat;
        double ulp = f32 ? 5.9604644775390625e-8 : 1.1102230246251565e-16;
        double smlnum = (f32 ? 1.17549435e-38 : 2.2250738585072014e-308) * (static_cast<double>(nw) / ulp);
        at::Tensor spike = h.narrow(0, kw, 1).narrow(1, kw - 1, 1).reshape({}) * at::conj_physical(v.select(0, 0));
        auto abs1 = [](const at::Tensor& x) { return at::view_as_real(x).abs().sum(-1); };
        at::Tensor small = at::le(abs1(spike), at::clamp_min(abs1(t.diagonal()) * ulp, smlnum));
        nd = small.flip(0).to(at::kInt).cumprod(0).sum().item<int64_t>();
        if (nd > 0) {
          int64_t k = nw - nd;
          if (k >= 2) {
            // ([0 0; s T] reduced to Hessenberg form: its first column maps s
            // to a multiple of e_1, the rest is gehd2's on T's leading k x k)
            at::Tensor b = at::zeros({k + 1, k + 1}, h.options());
            b.narrow(0, 1, k).select(1, 0).copy_(spike.narrow(0, 0, k));
            b.narrow(0, 1, k).narrow(1, 1, k).copy_(t.narrow(0, 0, k).narrow(1, 0, k));
            at::Tensor zb = at::empty({k + 1, k + 1}, h.options()), vb = at::empty({k + 1}, h.options());
            EigParams r{};
            r.a = gpu_address(b);
            r.z = gpu_address(zb);
            r.aux = gpu_address(vb);
            r.n = static_cast<uint32_t>(k + 1);
            dispatch(kernel, {op::EIG_HESSENBERG}, r, 1);
            at::Tensor qk = zb.narrow(0, 1, k).narrow(1, 1, k);
            t.narrow(0, 0, k).narrow(1, 0, k).copy_(b.narrow(0, 1, k).narrow(1, 1, k));
            spike.narrow(0, 0, k).copy_(b.narrow(0, 1, k).select(1, 0));
            at::Tensor tr = t.narrow(0, 0, k).narrow(1, k, nd);
            tr.copy_(at::mm(at::conj_physical(qk).t(), tr));
            at::Tensor vl = v.narrow(1, 0, k);
            vl.copy_(at::mm(vl, qk));
          }
          spike.narrow(0, k, nd).zero_();
          h.narrow(0, kw, nw).narrow(1, kw, nw).copy_(t);
          h.narrow(0, kw, nw).select(1, kw - 1).copy_(spike);
          // (V applied to H's rows of the window right of it, its columns
          // above it, and Z's columns)
          u.narrow(0, 0, nw * nw).copy_(v.reshape({nw * nw}));
          int64_t ts = eig_apply_tile(h.scalar_type());
          int64_t right = (n - kw - nw + ts - 1) / ts, above = (kw + ts - 1) / ts, zr = (n + ts - 1) / ts;
          p.l = static_cast<uint32_t>(kw);
          p.w0 = 0;
          p.wc = static_cast<uint32_t>(nw);
          p.k = static_cast<uint32_t>(right);
          p.budget = static_cast<uint32_t>(above);
          dispatch(kernel, {op::EIG_APPLY}, p, static_cast<uint32_t>(right + above + zr));
          hi -= nd;
          N = hi - l + 1;
          // (deflate again before a sweep where this window deflated over
          // 14%: zlaqr0's nibble)
          if (100 * nd > 14 * nw || N < 48) continue;
          m = std::min(m, eig_shift_count(N));
        }
      }
      // (the bottom m of T's undeflated eigenvalues, largest first, as
      // zlaqr0 sorts them)
      mu = t.diagonal().narrow(0, nw - nd - m, m).clone();
      at::Tensor order = std::get<1>(at::sort(at::abs(mu), 0, true));
      mu = mu.index_select(0, order).contiguous();
    }
    p.shifts = gpu_address(mu);
    p.l = static_cast<uint32_t>(l);
    p.nact = static_cast<uint32_t>(N);
    p.m = static_cast<uint32_t>(m);
    int64_t W = std::min<int64_t>(4 * m + 4, N), adv = W - 2 * m - 1, tend = N - 2 + 2 * (m - 1);
    TORCH_CHECK(adv >= 1, "eig: internal error: multishift window");
    for (int64_t t0 = 0; t0 <= tend; t0 += adv) {
      int64_t kw = std::max<int64_t>(t0 - 2 * m + 1, 0), wc = std::min<int64_t>(W, N - kw);
      p.t0 = static_cast<uint32_t>(t0);
      p.adv = static_cast<uint32_t>(std::min(adv, tend - t0 + 1));
      p.w0 = static_cast<uint32_t>(kw);
      p.wc = static_cast<uint32_t>(wc);
      dispatch(kernel, {op::EIG_CHASE}, p, 1);
      // (U applied to the rest of H and Z: tiles of columns right of the
      // window, then rows above it, then Z's rows)
      int64_t w0 = l + kw, ts = eig_apply_tile(h.scalar_type());
      int64_t right = (n - w0 - wc + ts - 1) / ts, above = (w0 + ts - 1) / ts, zr = (n + ts - 1) / ts;
      p.k = static_cast<uint32_t>(right);
      p.budget = static_cast<uint32_t>(above);
      dispatch(kernel, {op::EIG_APPLY}, p, static_cast<uint32_t>(right + above + zr));
    }
  }
}

at::ScalarType complex_of(at::ScalarType t) {
  return t == at::kFloat || t == at::kComplexFloat ? at::kComplexFloat : at::kComplexDouble;
}

std::tuple<at::Tensor, at::Tensor> real_eig_pairs(const at::Tensor& w, const at::Tensor& v);

// Eigenvalues [B, n] and (want_vectors) unit eigenvectors [B, n, n] of a's
// matrices, complex: Hessenberg reduction, shifted QR to the complex Schur
// form T = Z^H A Z, eigenvectors of T by back substitution, times Z. Each
// vector has unit norm and its largest component real, as LAPACK's geev.
std::tuple<at::Tensor, at::Tensor> general_eig(const at::Tensor& a, bool want_vectors) {
  at::NoTF32Guard exact;  // (its products in float32 at any torch.set_float32_matmul_precision: linalg.cpp)
  TORCH_CHECK(at::isfinite(a).all().item<bool>(), "torch.linalg.eig: input tensor should not contain infs or NaNs.");
  BatchInvariantProducts invariant;  // (each matrix's results its own, in pieces: M206)
  at::ScalarType ct = complex_of(a.scalar_type());
  if (int64_t step = piece_matrices(a, eig_work(a.size(-1)))) {
    // (in pieces: M206, M222)
    at::Tensor a3 = matrices3(a);
    std::vector<at::Tensor> ws, vs;
    in_pieces(a3.size(0), step, [&](int64_t i, int64_t len) {
      auto [w, v] = general_eig(a3.narrow(0, i, len), want_vectors);
      ws.push_back(w);
      if (want_vectors) vs.push_back(v);
    });
    return {at::cat(ws), want_vectors ? at::cat(vs) : at::Tensor()};
  }
  at::Tensor h = flat3(a).to(ct).clone(at::MemoryFormat::Contiguous);
  int64_t B = h.size(0), n = h.size(1);
  at::Tensor z = at::empty({B, n, n}, h.options());
  at::Tensor aux = at::empty({B, std::max<int64_t>(n * n, 1)}, h.options());
  at::Tensor state = at::zeros({B, 4}, h.options().dtype(at::kInt));
  state.select(1, 0).fill_(n - 1);
  // (APPLY's larger tile where the device has 32 KiB of shared memory)
  std::string kernel = std::string("eig_") + dtype_label(ct) + (has_feature(kFeatureShared32K) ? "_w" : "_n");
  EigParams p{};
  p.a = gpu_address(h);
  p.z = gpu_address(z);
  p.aux = gpu_address(aux);
  p.state = gpu_address(state);
  p.n = static_cast<uint32_t>(n);
  if (B > 0 && n > 0 && eig_by_columns(n)) {
    // (column k's reflector, then its updates of H's columns and of H's
    // and Z's rows over workgroups: no dispatch takes a matrix's O(n^3)
    // work, as HESSENBERG's one workgroup does; the same arithmetic, M222)
    at::Tensor taus = at::empty({B}, h.options());
    p.aux2 = gpu_address(taus);
    uint32_t b = static_cast<uint32_t>(B), rows = static_cast<uint32_t>((2 * n + 255) / 256);
    const bool spread = eig_spread(n);
    for (int64_t k = 0; k + 2 < n; ++k) {
      p.k = static_cast<uint32_t>(k);
      dispatch(kernel, {op::EIG_REFLECT}, p, 1, b);
      if (spread) {
        // (16 columns, 8 rows a workgroup)
        dispatch(kernel, {op::EIG_LEFT_SPREAD}, p, static_cast<uint32_t>((n - k - 1 + 15) / 16), b);
        dispatch(kernel, {op::EIG_RIGHT_SPREAD}, p, static_cast<uint32_t>((2 * n + 7) / 8), b);
      } else {
        dispatch(kernel, {op::EIG_LEFT}, p, static_cast<uint32_t>((n - k - 1 + 255) / 256), b);
        dispatch(kernel, {op::EIG_RIGHT}, p, rows, b);
      }
    }
    p.aux2 = 0;
  } else if (B > 0 && n > 0) {
    if (eig_packed(n, B)) {
      p.pad = static_cast<uint32_t>(B);  // (the batch)
      dispatch(kernel, {op::EIG_HESS_PACKED}, p, static_cast<uint32_t>((B + 3) / 4));
    } else {
      dispatch(kernel, {op::EIG_HESSENBERG}, p, static_cast<uint32_t>(B));
    }
  }
  if (B > 0 && n > 0 && eig_multishift(n)) {
    // (one matrix at a time: each pass's windows sized by its own blocks)
    for (int64_t i = 0; i < B; ++i) {
      eig_multishift_qr(kernel, h.select(0, i), z.select(0, i), state.select(0, i));
    }
  } else if (B > 0 && n > 0) {
    // A few sweeps per dispatch keeps each dispatch short; QR needs ~2-3
    // sweeps per eigenvalue, 30 per eigenvalue at most.
    p.budget = 8;
    const bool packed = eig_packed(n, B);
    p.pad = static_cast<uint32_t>(B);  // (QR_PACKED's batch)
    for (int64_t round = 0; round < (30 * n) / 8 + 2; ++round) {
      if (packed) {
        dispatch(kernel, {op::EIG_QR_PACKED}, p, static_cast<uint32_t>((B + 3) / 4));
      } else {
        dispatch(kernel, {op::EIG_QR}, p, static_cast<uint32_t>(B));
      }
      if (at::lt(state.select(1, 0), 0).all().item<bool>()) {
        break;
      }
    }
  }
  at::Tensor values = h.diagonal(0, 1, 2).clone();
  if (!want_vectors) {
    return a.is_complex() ? std::make_tuple(values, at::Tensor()) : real_eig_pairs(values, at::Tensor());
  }
  if (B == 0 || n == 0) {
    return {values, z};
  }
  // Pivots below smin = eps |T| are replaced by smin (ztrevc).
  at::Tensor tabs = at::view_as_real(h).abs().sum(-1).amax({1, 2});
  at::Tensor smin = at::clamp_min(tabs * epsilon(c10::toRealValueType(ct)),
                                  std::numeric_limits<float>::min()).to(ct);
  p.aux2 = gpu_address(smin);
  if (eig_by_columns(n)) {
    // (blocks of rows from the bottom up, a thread a column over
    // workgroups: at most about 2^17 steps a thread a dispatch, where
    // VECTORS' thread walks its whole column, O(n^2); the same sums, M223)
    int64_t rows = eig_vector_rows(n);
    for (int64_t r1 = n; r1 > 0; r1 -= rows) {
      p.k = static_cast<uint32_t>(std::max<int64_t>(r1 - rows, 0));
      p.budget = static_cast<uint32_t>(r1);
      dispatch(kernel, {op::EIG_VECTOR_ROWS}, p, static_cast<uint32_t>((n + 255) / 256), static_cast<uint32_t>(B));
    }
  } else {
    dispatch(kernel, {op::EIG_VECTORS}, p, static_cast<uint32_t>(B));
  }
  at::Tensor v = at::bmm(z, aux.narrow(1, 0, n * n).view({B, n, n})).contiguous();
  // (unit columns, each's largest component real, in a kernel: each
  // matrix's own sums, whatever the batch, M222)
  p.aux = gpu_address(v);
  dispatch(kernel, {op::EIG_NORMALISE}, p, static_cast<uint32_t>((n + 255) / 256), static_cast<uint32_t>(B));
  if (a.is_complex()) {
    return {values, v};
  }
  // A real eigenvalue's vector is its complex one's real part: still an
  // eigenvector, but shorter where the eigenvalue is repeated (any complex
  // vector of its eigenspace): unit again (M222).
  auto [w2, v2] = real_eig_pairs(values, v);
  v2 = v2.contiguous();
  p.aux = gpu_address(v2);
  dispatch(kernel, {op::EIG_NORMALISE}, p, static_cast<uint32_t>((n + 255) / 256), static_cast<uint32_t>(B));
  return {w2, v2};
}

// For a real matrix, eigenvalues as LAPACK's dgeev returns them: real ones
// with zero imaginary parts and the others in exact conjugate pairs (each
// with its conjugate eigenvector), where the complex Schur form leaves them
// a rounding error apart (which reorders a sort by real part).
std::tuple<at::Tensor, at::Tensor> real_eig_pairs(const at::Tensor& w, const at::Tensor& v) {
  int64_t n = w.size(1);
  if (n == 0) return {w, v};
  // Each eigenvalue's partner: the one nearest its conjugate (itself if real).
  at::Tensor d = at::abs(w.unsqueeze(2) - at::conj_physical(w).unsqueeze(1));  // [B, n, n]
  at::Tensor partner = d.argmin(2);
  at::Tensor self = at::arange(n, partner.options()).unsqueeze(0);
  at::Tensor mutual = at::eq(at::gather(partner, 1, partner), self);
  at::Tensor avg = (w + at::conj_physical(at::gather(w, 1, partner))) * 0.5;  // (exact conjugates of each other)
  at::Tensor w2 = at::where(mutual, avg, w);
  if (!v.defined()) return {w2, v};
  at::Tensor is_real = at::logical_and(mutual, at::eq(partner, self)).unsqueeze(1);       // [B, 1, n]
  at::Tensor lower = at::logical_and(at::logical_and(mutual, at::ne(partner, self)), at::lt(at::imag(w), 0))
                         .unsqueeze(1);
  at::Tensor vp = at::conj_physical(at::gather(v, 2, partner.unsqueeze(1).expand_as(v)));
  at::Tensor v2 = at::where(lower, vp, v);
  v2 = at::where(is_real, at::real(v2).to(v.scalar_type()), v2);
  return {w2, v2};
}

bool eig_ok(const at::Tensor& a) {
  return gpu_matrices_any(a) && is_square(a);  // (in pieces: M222)
}

std::tuple<at::Tensor&, at::Tensor&> eig_out(const at::Tensor& a, at::Tensor& values, at::Tensor& vectors) {
  TORCH_CHECK(a.dim() >= 2, "linalg.eig", ": The input tensor A must have at least 2 dimensions.");
  TORCH_CHECK(a.size(-1) == a.size(-2), "linalg.eig", ": A must be batches of square matrices, but they are ", a.size(-2), " by ",
              a.size(-1), " matrices");
  check_castable_out(a, "torch.linalg.eig", "eigenvalues", complex_of(a.scalar_type()), values);
  check_castable_out(a, "torch.linalg.eig", "eigenvectors", complex_of(a.scalar_type()), vectors);
  if (!eig_ok(a) || !is_vk(values) || !is_vk(vectors)) {
    on_cpu("aten::linalg_eig", "out", a, values, vectors);
    return {values, vectors};
  }
  auto [w, v] = general_eig(a, true);
  auto bs = batch_shape(a);
  int64_t n = a.size(-1);
  assign(values, w.view(with_tail(bs, {n})), /*castable=*/true);
  assign(vectors, v.view(with_tail(bs, {n, n})), /*castable=*/true);
  return {values, vectors};
}

std::tuple<at::Tensor, at::Tensor> eig_vk(const at::Tensor& a) {
  at::ScalarType ct = complex_of(a.scalar_type());
  // Column-major eigenvectors, as LAPACK's geev returns them on the CPU.
  at::Tensor w = at::empty({0}, a.options().dtype(ct));
  at::Tensor v = empty_column_major(a.sizes(), a.options().dtype(ct));
  eig_out(a, w, v);
  return {w, v};
}

at::Tensor& eigvals_out(const at::Tensor& a, at::Tensor& out) {
  TORCH_CHECK(a.dim() >= 2, "linalg.eigvals", ": The input tensor A must have at least 2 dimensions.");
  TORCH_CHECK(a.size(-1) == a.size(-2), "linalg.eigvals", ": A must be batches of square matrices, but they are ", a.size(-2), " by ",
              a.size(-1), " matrices");
  check_castable_out(a, "torch.linalg.eigvals", "eigenvalues", complex_of(a.scalar_type()), out);
  if (!eig_ok(a) || !is_vk(out)) {
    on_cpu("aten::linalg_eigvals", "out", a, out);
    return out;
  }
  auto [w, v] = general_eig(a, false);
  assign(out, w.view(with_tail(batch_shape(a), {a.size(-1)})), /*castable=*/true);
  return out;
}

at::Tensor eigvals_vk(const at::Tensor& a) {
  TORCH_CHECK(a.dim() >= 2, "linalg.eigvals", ": The input tensor A must have at least 2 dimensions.");
  TORCH_CHECK(a.size(-1) == a.size(-2), "linalg.eigvals", ": A must be batches of square matrices, but they are ", a.size(-2), " by ",
              a.size(-1), " matrices");
  if (!eig_ok(a)) {
    return on_cpu("aten::_linalg_eigvals", "", a)[0].toTensor();
  }
  at::Tensor out = at::empty({0}, a.options().dtype(complex_of(a.scalar_type())));
  return eigvals_out(a, out);
}

// ---------------------------------------------------------------- tril / triu

template <bool Upper>
at::Tensor& triangle_out(const at::Tensor& self, int64_t diagonal, at::Tensor& out) {
  const char* label = dtype_label(self.scalar_type());
  if (label == nullptr && !self.is_complex()) {
    // (1- and 2-byte dtypes, float16 and bfloat16 among them: their bits,
    // zero being all zero bits, in one launch rather than a widening copy
    // and a narrowing one around the float32 kernel: M125)
    int64_t size = self.element_size();
    label = size == 1 && has_feature(kFeatureInt8) ? "b8" : size == 2 && has_feature(kFeatureInt16) ? "b2" : nullptr;
  }
  at::native::resize_output(out, self.sizes());
  if (label == nullptr || !is_vk(self) || !is_vk(out) || self.dim() < 2 || out.scalar_type() != self.scalar_type()) {
    on_cpu(Upper ? "aten::triu" : "aten::tril", "out", self, diagonal, out);
    return out;
  }
  if (self.numel() == 0) {
    return out;
  }
  if (!offsets_fit(self) || !offsets_fit(out)) {  // (triangle.slang's 32-bit offsets: docs/log/M56)
    on_cpu(Upper ? "aten::triu" : "aten::tril", "out", self, diagonal, out);
    return out;
  }
  at::Tensor in3 = flat3(self);
  bool direct = out.is_contiguous();
  at::Tensor target = direct ? out : at::empty(out.sizes(), out.options());
  at::Tensor out3 = target.view({-1, out.size(-2), out.size(-1)});
  TriangleParams p{};
  p.in = gpu_address(in3);
  p.out = gpu_address_out(out3);
  p.batch = static_cast<uint32_t>(in3.size(0));
  p.rows = static_cast<uint32_t>(in3.size(1));
  p.cols = static_cast<uint32_t>(in3.size(2));
  // (diagonals beyond the matrix act as the matrix edge: clamped to fit int32)
  int64_t span = std::max<int64_t>(in3.size(1), in3.size(2)) + 1;
  p.diag = static_cast<int32_t>(std::clamp<int64_t>(diagonal, -span, span));
  p.in_sb = static_cast<int32_t>(in3.stride(0));
  p.in_sr = static_cast<int32_t>(in3.stride(1));
  p.in_sc = static_cast<int32_t>(in3.stride(2));
  p.out_sb = static_cast<int32_t>(out3.stride(0));
  p.out_sr = static_cast<int32_t>(out3.stride(1));
  p.out_sc = static_cast<int32_t>(out3.stride(2));
  p.ngroups = groups_for(in3.numel());
  dispatch(std::string("triangle_") + label, {Upper ? 1u : 0u}, p, p.ngroups);
  if (!direct) {
    out.copy_(target);
  }
  return out;
}

}  // namespace
}  // namespace vk

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  using namespace vk;
  m.impl("linalg_lu_factor_ex.out", &lu_factor_ex_out);
  m.impl("linalg_lu.out", &linalg_lu_out);
  m.impl("lu_unpack.out", &lu_unpack_out);
  m.impl("_linalg_solve_ex.result", &solve_ex_out);
  m.impl("linalg_inv_ex.inverse", &inv_ex_out);
  m.impl("_linalg_det.result", &det_out);
  m.impl("_linalg_slogdet.sign", &slogdet_out);
  m.impl("linalg_lu_solve.out", &lu_solve_out);
  m.impl("linalg_lu_solve", &vk::lu_solve_vk);
  m.impl("linalg_solve_triangular.out", &solve_triangular_out);
  m.impl("linalg_solve_triangular", &solve_triangular_vk);
  m.impl("triangular_solve.X", &triangular_solve_legacy_out);
  m.impl("linalg_cholesky_ex.L", &cholesky_ex_out);
  m.impl("_cholesky_solve_helper", &cholesky_solve_helper);
  m.impl("cholesky_inverse", &vk::cholesky_inverse_vk);
  m.impl("cholesky_inverse.out", &cholesky_inverse_out);
  m.impl("geqrf", &vk::geqrf_vk);
  m.impl("geqrf.a", &geqrf_out);
  m.impl("linalg_householder_product", &householder_product_vk);
  m.impl("linalg_householder_product.out", &householder_product_out);
  m.impl("ormqr", &vk::ormqr_vk);
  m.impl("ormqr.out", &ormqr_out);
  m.impl("linalg_qr.out", &linalg_qr_out);
  m.impl("_linalg_eigh", &vk::eigh_vk);
  m.impl("_linalg_eigh.eigenvalues", &eigh_out);
  m.impl("_linalg_svd", &vk::svd_vk);
  m.impl("_linalg_svd.U", &svd_out);
  m.impl("linalg_lstsq.out", &lstsq_out);
  m.impl("linalg_ldl_factor_ex.out", &ldl_factor_ex_out);
  m.impl("linalg_ldl_solve.out", &ldl_solve_out);
  m.impl("linalg_eig", &vk::eig_vk);
  m.impl("linalg_eig.out", &eig_out);
  m.impl("_linalg_eigvals", &vk::eigvals_vk);
  m.impl("linalg_eigvals.out", &eigvals_out);
  m.impl("tril.out", &triangle_out<false>);
  m.impl("triu.out", &triangle_out<true>);
}
