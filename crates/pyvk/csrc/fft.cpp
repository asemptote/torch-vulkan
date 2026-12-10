// FFTs for device "vk": _fft_c2c, _fft_r2c, _fft_c2r (everything in
// torch.fft reduces to these), complex64 and complex128.
//
// A multi-dim transform is a sequence of 1-D transforms along each dim; each
// works on contiguous rows [batch, n] (the dim moved last):
// - n a power of two: Stockham FFTs, the whole row in shared memory up to
//   fft.slang's LOCAL_MAX, radix-r passes (shaders/fft_radix.slang, r <= 128)
//   beyond, with twiddles exp(-2 pi i t / n) computed on the host in float64;
// - n = 2^a 3^b 5^c 7^d 11^e 13^f up to LOCAL_MAX: mixed-radix Stockham
//   passes in shared memory (fft.slang FFT_MIXED, M86, M140); longer such n
//   as two shorter transforms (the four-step FFT, M87);
// - any other n: Bluestein's algorithm, a convolution with the chirp
//   w_k = exp(-+ i pi k^2 / n) done with power-of-two FFTs of length >= 2n - 1.
// r2c and c2r of even length run at half length (fft.slang FFT_R2C /
// FFT_C2R: the real row read as complex pairs); of odd length, r2c
// transforms the input as complex and keeps n/2 + 1 outputs, and c2r rebuilds
// the Hermitian-symmetric spectrum (fft.slang PHASE 1), inverts it and keeps
// the real part. Twiddle and chirp tables are cached per (n, dtype).

#include "vk.h"

#include "opcodes.h"

#include <ATen/WrapDimUtils.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <tuple>

namespace vk {
namespace {

struct FftParams {
  uint64_t in, out, table;
  uint32_t n, ns, batch, m, ngroups, pad;
};
static_assert(sizeof(FftParams) == 48, "must match shaders/fft.slang");

struct RadixParams {
  uint64_t in, out, table;
  uint32_t n, ns, batch, r, g, ngroups;
};
static_assert(sizeof(RadixParams) == 48, "must match shaders/fft_radix.slang");

struct RegParams {
  uint64_t in, out, table, rtab;
  uint32_t n, ns, batch, r, ngroups, pad;
  uint64_t etab;  // (EPILOGUE only)
};
static_assert(sizeof(RegParams) == 64, "must match shaders/fft_reg.slang");

constexpr double kPi = 3.14159265358979323846;

bool is_pow2(int64_t n) {
  return n > 0 && (n & (n - 1)) == 0;
}

std::mutex g_cache_mutex;
std::map<std::tuple<int, int64_t, at::ScalarType>, at::Tensor> g_twiddles;
std::map<std::tuple<int, int64_t, at::ScalarType, bool>, std::pair<at::Tensor, at::Tensor>> g_bluestein;  // (by device first)

at::Tensor to_device(const at::Tensor& host, at::ScalarType dtype) {
  return host.to(dtype).to(current_device());
}

// exp(-2 pi i t / n) for t < n/2, on the device.
at::Tensor twiddles(int64_t n, at::ScalarType dtype) {
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto key = std::make_tuple(current_device_index(), n, dtype);
  auto it = g_twiddles.find(key);
  if (it != g_twiddles.end()) {
    return it->second;
  }
  at::Tensor host = at::empty({std::max<int64_t>(n / 2, 1)}, at::kComplexDouble);
  auto* w = host.data_ptr<c10::complex<double>>();
  for (int64_t t = 0; t < host.numel(); ++t) {
    double angle = -2.0 * kPi * static_cast<double>(t) / static_cast<double>(n);
    w[t] = {std::cos(angle), std::sin(angle)};
  }
  at::Tensor table = to_device(host, dtype);
  g_twiddles.emplace(key, table);
  return table;
}

// fft_radix.slang's two-level table for n (a power of two): w^i for
// i < 2^L, then w^(i 2^L) for i < n / 2^L, with w = exp(-2 pi i / n) and
// L = ceil(log2(n) / 2).
at::Tensor twiddles_2level(int64_t n, at::ScalarType dtype) {
  static std::map<std::tuple<int, int64_t, at::ScalarType>, at::Tensor> cache;
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto key = std::make_tuple(current_device_index(), n, dtype);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  int64_t ln = 0;
  while ((int64_t(1) << ln) < n) ++ln;
  int64_t lo = int64_t(1) << ((ln + 1) / 2), hi = n / lo;
  at::Tensor host = at::empty({lo + hi}, at::kComplexDouble);
  auto* w = host.data_ptr<c10::complex<double>>();
  auto root = [n](int64_t t) {
    double angle = -2.0 * kPi * static_cast<double>(t) / static_cast<double>(n);
    return c10::complex<double>(std::cos(angle), std::sin(angle));
  };
  for (int64_t i = 0; i < lo; ++i) w[i] = root(i);
  for (int64_t i = 0; i < hi; ++i) w[lo + i] = root(i * lo);
  at::Tensor table = to_device(host, dtype);
  cache.emplace(key, table);
  return table;
}

// W_r^t = exp(-2 pi i t / r) for t < r (fft_reg.slang's rtab).
at::Tensor roots_full(int64_t r, at::ScalarType dtype) {
  static std::map<std::tuple<int, int64_t, at::ScalarType>, at::Tensor> cache;
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto key = std::make_tuple(current_device_index(), r, dtype);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  at::Tensor host = at::empty({r}, at::kComplexDouble);
  auto* w = host.data_ptr<c10::complex<double>>();
  for (int64_t t = 0; t < r; ++t) {
    double angle = -2.0 * kPi * static_cast<double>(t) / static_cast<double>(r);
    w[t] = {std::cos(angle), std::sin(angle)};
  }
  at::Tensor table = to_device(host, dtype);
  cache.emplace(key, table);
  return table;
}

// Unnormalized FFT of contiguous rows x [batch, n], n a power of two.
//
// r2c (forward only): where the register passes take the row, their last
// pass writes the onesided spectrum of the real rows whose complex pairs x
// holds ([batch, n + 1], as fft.slang's FFT_R2C: fft_reg.slang's EPILOGUE)
// into *r2c, and that is returned; otherwise the complex FFT, as without it.
//
// c2r_m > 0 (inverse only): x is the onesided spectrum [batch, c2r_m >= n + 1]
// of real rows of 2n, and the first register pass folds it as fft.slang's
// FFT_C2R does (fft_reg.slang's EPILOGUE = 2): the result is the inverse FFT
// of the folded rows, [batch, n]. Where the register passes do not take the
// row, an undefined tensor (the caller folds and transforms).
at::Tensor fft_pow2(const at::Tensor& x, int64_t batch, int64_t n, bool inverse, const at::Tensor* r2c = nullptr,
                    int64_t c2r_m = 0) {
  if (c2r_m > 0 && (n < (int64_t(1) << 14) || !inverse)) {
    return at::Tensor();  // (folding only in the register passes, which start at 2^14)
  }
  if (n == 1) {
    return x.clone();
  }
  std::string kernel = std::string("fft_") + dtype_label(x.scalar_type());
  // fft.slang's FFT_LOCAL takes rows up to LOCAL_MAX (2048 complex64 or 1024
  // complex128) longer than fft_radix.slang's RMAX (1024 or 512), one row per
  // workgroup (faster there than two radix passes).
  bool c64 = x.scalar_type() == at::kComplexFloat;
  int64_t rmax = c64 ? 1024 : 512;
  if (n > rmax && n <= 2 * rmax) {
    at::Tensor table = twiddles(n, x.scalar_type());
    at::Tensor out = at::empty_like(x);
    FftParams p{};
    p.in = gpu_address(x);
    p.out = gpu_address_out(out);
    p.table = gpu_address(table);
    p.n = static_cast<uint32_t>(n);
    p.batch = static_cast<uint32_t>(batch);
    p.ngroups = static_cast<uint32_t>(std::min<int64_t>(batch, 65535));
    dispatch(kernel, {op::FFT_LOCAL, inverse ? 1u : 0u}, p, p.ngroups);
    return out;
  }
  // Otherwise radix-r Stockham passes (fft_radix.slang): one pass of r = n
  // for rows up to RMAX, else r <= 128, as few passes as that allows, with
  // the bits of n split evenly between them, and g = budget / r groups per
  // workgroup (budget = RMAX values, 8 KiB) so that every workgroup is full.
  int64_t budget = rmax;
  int64_t bits = 0;
  while ((int64_t(1) << bits) < n) ++bits;
  // Rows from 2^14: radix-R passes with the values in registers
  // (fft_reg.slang), R = 128 to 1024: two up to 2^20, three up to 2^30
  // (fft_radix.slang's passes, r <= 128, need one more). Its variant (values
  // per thread) as measured on the H100 and L40S: 16 for complex64 up to
  // 2^20 (4 columns per workgroup at R = 1024: 32-byte runs), 8 beyond and
  // for complex128.
  // complex128 keeps fft_radix.slang's passes on integrated Intel GPUs under
  // Windows: there (UHD 620, driver 101.2134) fft_reg made fft 2^20 complex128
  // about 1.5x slower and rfft 2^22 float64 1.3x, while complex64 gained.
  // Under Mesa (HD 530) fft_reg is as fast or faster for both, so the rule is
  // the driver's, not the GPU's.
#ifdef _WIN32
  static DeviceLocal<bool> intel_windows_;
  const bool intel_windows = intel_windows_.get([] { return has_feature(kFeatureIntegrated) && vkt_vendor_id() == 0x8086; });
#else
  static const bool intel_windows = false;
#endif
  std::string variant = c64 && bits <= 20 ? "e16" : "e8";
  bool fits = (has_feature(kFeatureShared32K) || (c64 && variant == "e8")) &&  // (16 KiB for complex64 with 8)
              (c64 || !intel_windows);
  int64_t reg_passes = bits <= 20 ? 2 : 3;
  bool c2r = c2r_m > 0 && inverse;
  if (c2r) {
    // (the folding first pass pairs columns: g = slots / r >= 2 of them, r
    // the first pass's radix, the largest)
    int64_t slots = variant == "e16" && c64 ? 4096 : 2048;
    int64_t r0 = int64_t(1) << (bits / reg_passes + (bits % reg_passes ? 1 : 0));
    if (!(fits && bits >= 14 && bits <= 30 && slots / r0 >= 2)) {
      return at::Tensor();
    }
  }
  if (fits && bits >= 14 && bits <= 30) {
    std::string reg = std::string("fft_reg_") + dtype_label(x.scalar_type()) + "_" + variant;
    at::Tensor table2 = twiddles_2level(n, x.scalar_type());
    int64_t slots = variant == "e16" ? (c64 ? 4096 : 2048) : 2048;  // WG E values per workgroup
    at::Tensor src = x;
    bool epilogue = r2c != nullptr && !inverse;
    for (int64_t pass = 0, ns = 1; pass < reg_passes; ++pass) {
      int64_t r = int64_t(1) << (bits / reg_passes + (pass < bits % reg_passes ? 1 : 0));
      // (the epilogue pairs columns: g = slots / r >= 2 of them in the last pass)
      bool fused = epilogue && pass == reg_passes - 1 && slots / r >= 2;
      bool folded = c2r && pass == 0;  // (r = the largest radix: g >= 2 checked above)
      at::Tensor table_r = roots_full(r, x.scalar_type());
      at::Tensor dst = fused ? *r2c : at::empty({batch, n}, x.options());  // (x may be the wider spectrum)
      RegParams p{};
      p.in = gpu_address(src);
      p.out = gpu_address_out(dst);
      p.etab = fused || folded ? gpu_address(twiddles_2level(2 * n, x.scalar_type())) : 0;
      p.pad = folded ? static_cast<uint32_t>(c2r_m) : 0;  // (the spectrum's row length)
      p.table = gpu_address(table2);
      p.rtab = gpu_address(table_r);
      p.n = static_cast<uint32_t>(n);
      p.ns = static_cast<uint32_t>(ns);
      p.batch = static_cast<uint32_t>(batch);
      p.r = static_cast<uint32_t>(r);
      int64_t g = slots / r;
      p.ngroups = static_cast<uint32_t>(std::min<int64_t>((batch * (n / r) + g - 1) / g, 65535));
      if (fused || folded) {
        // (blocks of g / 2 mirrored column pairs: (n / r) / 2 + 1 a row)
        int64_t pairs = batch * ((n / r) / 2 + 1);
        p.ngroups = static_cast<uint32_t>(std::min<int64_t>((pairs + g / 2 - 1) / (g / 2), 65535));
      }
      dispatch(reg, {inverse ? 1u : 0u, fused ? 1u : folded ? 2u : 0u}, p, p.ngroups);
      src = dst;
      ns *= r;
    }
    return src;
  }
  int64_t passes = n <= rmax ? 1 : (bits + 6) / 7;
  // A workgroup loops over blocks, loading the next while it transforms the
  // current one: at most kRadixGroups workgroups (4096 suited both the H100
  // and the L40S; without a cap, a workgroup per block, nothing overlapped
  // on the H100, which was 15% slower at n = 2^24).
  constexpr int64_t kRadixGroups = 4096;
  std::string radix = std::string("fft_radix_") + dtype_label(x.scalar_type());
  at::Tensor table2 = twiddles_2level(n, x.scalar_type());
  at::Tensor src = x, buffers[2] = {at::empty_like(x), at::empty_like(x)};
  int which = 0;
  for (int64_t pass = 0, ns = 1; pass < passes; ++pass) {
    int64_t r = int64_t(1) << (bits / passes + (pass < bits % passes ? 1 : 0));
    int64_t g = budget / r;
    at::Tensor& dst = buffers[which];
    RadixParams p{};
    p.in = gpu_address(src);
    p.out = gpu_address_out(dst);
    p.table = gpu_address(table2);
    p.n = static_cast<uint32_t>(n);
    p.ns = static_cast<uint32_t>(ns);
    p.batch = static_cast<uint32_t>(batch);
    p.r = static_cast<uint32_t>(r);
    p.g = static_cast<uint32_t>(g);
    p.ngroups = static_cast<uint32_t>(std::min<int64_t>((batch * (n / r) + g - 1) / g, kRadixGroups));
    dispatch(radix, {inverse ? 1u : 0u}, p, p.ngroups);
    src = dst;
    which ^= 1;
    ns *= r;
  }
  return src;
}

// (chirp w [n], FFT of the convolution kernel b [M]) for Bluestein of size n.
std::pair<at::Tensor, at::Tensor> bluestein_tables(int64_t n, int64_t m, at::ScalarType dtype, bool inverse) {
  {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    auto it = g_bluestein.find({current_device_index(), n, dtype, inverse});
    if (it != g_bluestein.end()) {
      return it->second;
    }
  }
  at::Tensor w_host = at::empty({n}, at::kComplexDouble);
  at::Tensor b_host = at::zeros({m}, at::kComplexDouble);
  auto* w = w_host.data_ptr<c10::complex<double>>();
  auto* b = b_host.data_ptr<c10::complex<double>>();
  double sign = inverse ? 1.0 : -1.0;
  for (int64_t k = 0; k < n; ++k) {
    // k^2 mod 2n keeps the angle exact for large k.
    int64_t k2 = static_cast<int64_t>((static_cast<uint64_t>(k) * static_cast<uint64_t>(k)) % (2 * static_cast<uint64_t>(n)));
    double angle = sign * kPi * static_cast<double>(k2) / static_cast<double>(n);
    w[k] = {std::cos(angle), std::sin(angle)};
    b[k] = std::conj(w[k]);
    if (k > 0) {
      b[m - k] = std::conj(w[k]);
    }
  }
  at::Tensor chirp = to_device(w_host, dtype);
  at::Tensor kernel = fft_pow2(to_device(b_host, dtype).view({1, m}), 1, m, false).view({m});
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto entry = std::make_pair(chirp, kernel);
  g_bluestein.emplace(std::make_tuple(current_device_index(), n, dtype, inverse), entry);
  return entry;
}

// fft.slang's FFT_MIXED radices of n, 4 bits each from the lowest (4s, then
// 2, 3, 5, 7, 11 and 13), or 0 where n has another prime factor or would take more
// than 8 passes.
uint32_t mixed_radices(int64_t n) {
  uint32_t codes = 0;
  int shift = 0;
  for (int64_t r : {4, 2, 3, 5, 7, 11, 13}) {
    while (n % r == 0 && shift < 32) {
      codes |= static_cast<uint32_t>(r) << shift;
      shift += 4;
      n /= r;
    }
  }
  return n == 1 ? codes : 0;
}

// Unnormalized FFT of contiguous rows x [batch, n] by fft.slang's FFT_MIXED
// (n <= LOCAL_MAX, `radices` from mixed_radices): several rows per workgroup
// where they fit, while that leaves at least 128 workgroups.
at::Tensor fft_mixed(const at::Tensor& x, int64_t batch, int64_t n, uint32_t radices, bool inverse) {
  int64_t local_max = x.scalar_type() == at::kComplexFloat ? 2048 : 1024;
  int64_t rows = std::max<int64_t>(1, std::min<int64_t>(local_max / n, (batch + 127) / 128));
  at::Tensor out = at::empty_like(x);
  FftParams p{};
  p.in = gpu_address(x);
  p.out = gpu_address_out(out);
  p.table = gpu_address(roots_full(n, x.scalar_type()));
  p.n = static_cast<uint32_t>(n);
  p.ns = radices;
  p.batch = static_cast<uint32_t>(batch);
  p.m = static_cast<uint32_t>(rows);
  p.ngroups = static_cast<uint32_t>(std::min<int64_t>((batch + rows - 1) / rows, 65535));
  dispatch(std::string("fft_") + dtype_label(x.scalar_type()), {op::FFT_MIXED, inverse ? 1u : 0u}, p, p.ngroups);
  return out;
}

// Whether n has no prime factor above 13.
bool smooth(int64_t n) {
  for (int64_t r : {2, 3, 5, 7, 11, 13}) {
    while (n % r == 0) {
      n /= r;
    }
  }
  return n == 1;
}

// w^(j k mod n) for j < n2, k < n1 ([n2, n1]), w = exp(-+2 pi i / n):
// fft_four_step's twiddles, computed in float64.
at::Tensor four_step_twiddles(int64_t n, int64_t n1, at::ScalarType dtype, bool inverse) {
  static std::map<std::tuple<int, int64_t, int64_t, at::ScalarType, bool>, at::Tensor> cache;
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto key = std::make_tuple(current_device_index(), n, n1, dtype, inverse);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  int64_t n2 = n / n1;
  at::Tensor host = at::empty({n2, n1}, at::kComplexDouble);
  auto* w = host.data_ptr<c10::complex<double>>();
  double sign = inverse ? 2.0 : -2.0;
  for (int64_t j = 0; j < n2; ++j) {
    for (int64_t k = 0; k < n1; ++k) {
      double angle = sign * kPi * static_cast<double>((j * k) % n) / static_cast<double>(n);
      w[j * n1 + k] = {std::cos(angle), std::sin(angle)};
    }
  }
  at::Tensor table = to_device(host, dtype);
  cache.emplace(key, table);
  return table;
}

at::Tensor fft_rows(const at::Tensor& x, bool inverse);

// Unnormalized FFT of contiguous rows x [batch, n], n = n1 n2 (smooth, longer
// than shared memory holds), as transforms of the shorter lengths (the
// four-step FFT): with x[n2 j1 + j2],
//   X[k1 + n1 k2] = sum_j2 W_n2^(j2 k2) w^(j2 k1) sum_j1 x[n2 j1 + j2] W_n1^(j1 k1),
// as transposing copies, rows of n1, the twiddles, rows of n2 and a last
// transposing copy (each length by fft_rows: one launch where it fits in
// shared memory). n1 is n's largest divisor up to sqrt(n).
at::Tensor fft_four_step(const at::Tensor& x, int64_t batch, int64_t n, bool inverse) {
  int64_t n1 = 1;
  for (int64_t d = 2; d * d <= n; ++d) {
    if (n % d == 0) {
      n1 = d;
    }
  }
  int64_t n2 = n / n1;
  at::Tensor a = x.view({batch, n1, n2}).transpose(1, 2).contiguous().view({batch * n2, n1});
  a = fft_rows(a, inverse).view({batch, n2, n1});
  a.mul_(four_step_twiddles(n, n1, x.scalar_type(), inverse));
  a = a.transpose(1, 2).contiguous().view({batch * n1, n2});
  a = fft_rows(a, inverse).view({batch, n1, n2});
  return a.transpose(1, 2).contiguous().view({batch, n});
}

// Unnormalized FFT of contiguous rows x [batch, n].
at::Tensor fft_rows(const at::Tensor& x, bool inverse) {
  int64_t batch = x.size(0), n = x.size(1);
  if (is_pow2(n)) {
    return fft_pow2(x, batch, n, inverse);
  }
  // Lengths with only the factors 2, 3, 5, 7, 11 and 13 that fit in shared memory:
  // one launch of mixed-radix passes (M86), in place of Bluestein's three
  // transforms of twice the length or more; longer ones as two shorter
  // transforms (fft_four_step, M87).
  if (n <= (x.scalar_type() == at::kComplexFloat ? 2048 : 1024)) {
    if (uint32_t radices = mixed_radices(n)) {
      return fft_mixed(x, batch, n, radices, inverse);
    }
  } else if (smooth(n)) {
    return fft_four_step(x, batch, n, inverse);
  }
  int64_t m = 1;
  while (m < 2 * n - 1) {
    m *= 2;
  }
  auto [chirp, kernel] = bluestein_tables(n, m, x.scalar_type(), inverse);
  at::Tensor a = at::zeros({batch, m}, x.options());
  a.narrow(1, 0, n).copy_(x * chirp);
  at::Tensor spectrum = fft_pow2(a, batch, m, false);
  spectrum.mul_(kernel);
  at::Tensor conv = fft_pow2(spectrum, batch, m, true);
  return (conv.narrow(1, 0, n) * chirp).mul_(1.0 / static_cast<double>(m));
}

// Unnormalized FFT of `x` along `dim`.
at::Tensor fft_dim(const at::Tensor& x, int64_t dim, bool inverse) {
  at::Tensor moved = x.movedim(dim, -1).contiguous();
  int64_t n = moved.size(-1);
  if (moved.numel() == 0 || n == 0) {
    return moved.movedim(-1, dim);
  }
  at::Tensor rows = moved.view({-1, n});
  return fft_rows(rows, inverse).view(moved.sizes()).movedim(-1, dim);
}

// fft_norm_mode: 0 none, 1 1/sqrt(n), 2 1/n.
at::Tensor& normalize(at::Tensor& t, int64_t mode, int64_t n) {
  if (mode == 1) {
    t.mul_(1.0 / std::sqrt(static_cast<double>(n)));
  } else if (mode == 2) {
    t.mul_(1.0 / static_cast<double>(n));
  }
  return t;
}

bool fft_dtype(const at::Tensor& t) {
  return is_vk(t) && dtype_label(t.scalar_type()) != nullptr;
}

// Whether the FFT kernels' 32-bit offsets reach every element of the buffers
// a transform of `t` (`elements` complex values, the larger of input and
// output) uses: Bluestein's padded rows are up to 4 times as long, and some
// passes index real components, twice as many (docs/log/M56). Larger
// transforms run on the CPU (where the fallback is on).
bool fft_fits(int64_t elements) {
  return elements < kKernelOffsets / 8;
}

// float16 and complex32 (which the CPU does not transform; CUDA does): in
// float32 / complex64, the result rounded back, any size.
bool half_fft(const at::Tensor& t) {
  return is_vk(t) && (t.scalar_type() == at::kHalf || t.scalar_type() == at::kComplexHalf);
}

at::Tensor widen_fft(const at::Tensor& t) {
  return t.to(t.scalar_type() == at::kHalf ? at::kFloat : at::kComplexFloat);
}

at::Tensor narrow_fft(const at::Tensor& t) {
  return t.to(t.is_complex() ? at::kComplexHalf : at::kHalf);
}

// Runs fft.slang's elementwise `phase` (FFT_R2C, FFT_C2R, FFT_HERMITIAN)
// over rows in -> out for transform length n (in rows of m elements).
void fft_phase(uint32_t phase, const at::Tensor& in, const at::Tensor& out, int64_t n, int64_t m, int64_t batch,
               int64_t threads) {
  if (batch == 0 || threads == 0) {
    return;
  }
  FftParams p{};
  p.in = gpu_address(in);
  p.out = gpu_address_out(out);
  p.table = phase == op::FFT_HERMITIAN ? 0 : gpu_address(twiddles(n, in.scalar_type()));
  p.n = static_cast<uint32_t>(n);
  p.m = static_cast<uint32_t>(m);
  p.batch = static_cast<uint32_t>(batch);
  p.ngroups = groups_for(threads);
  dispatch(std::string("fft_") + dtype_label(in.scalar_type()), {phase, 0}, p, p.ngroups);
}

// The onesided spectrum [.., n/2 + 1] of real `x` along its last dim, n even:
// a complex FFT of half length (the row read as complex pairs) and
// fft.slang's FFT_R2C to separate the even and odd samples' spectra.
at::Tensor rfft_last_even(const at::Tensor& x) {
  at::Tensor moved = x.contiguous();
  if (moved.storage_offset() % 2 != 0) {
    moved = moved.clone();  // (complex pairs must start at an even offset)
  }
  int64_t n = moved.size(-1), h = n / 2, batch = moved.numel() / std::max<int64_t>(n, 1);
  at::Tensor z = at::view_as_complex(moved.view({batch, h, 2}));
  at::Tensor out = at::empty({batch, h + 1}, z.options());
  // (where the register passes take the row, their last pass writes the
  // spectrum: fft_reg.slang's EPILOGUE)
  at::Tensor spectrum = is_pow2(h) ? fft_pow2(z, batch, h, false, &out) : fft_rows(z, false);
  if (!spectrum.is_same(out)) {
    fft_phase(op::FFT_R2C, spectrum, out, n, h, batch, batch * (h / 2 + 1));  // (a thread per mirrored pair)
  }
  std::vector<int64_t> shape = moved.sizes().vec();
  shape.back() = h + 1;
  return out.view(shape);
}

at::Tensor fft_c2c_compute(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, bool forward) {
  if (half_fft(self) && self.is_complex()) {
    return narrow_fft(fft_c2c_compute(widen_fft(self), dim, normalization, forward));
  }
  if (!fft_dtype(self) || !at::isComplexType(self.scalar_type()) || !fft_fits(self.numel())) {
    return on_cpu("aten::_fft_c2c", "", self, dim, normalization, forward)[0].toTensor();
  }
  at::Tensor out = self;
  int64_t n = 1;
  for (int64_t d : dim) {
    n *= self.size(d);
    out = fft_dim(out, d, !forward);
  }
  if (dim.empty()) {
    out = self.clone();
  }
  return normalize(out, normalization, n);
}

at::Tensor fft_r2c_compute(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, bool onesided) {
  if (half_fft(self) && !self.is_complex() && !dim.empty()) {
    return narrow_fft(fft_r2c_compute(widen_fft(self), dim, normalization, onesided));
  }
  if (!fft_dtype(self) || !at::isFloatingType(self.scalar_type()) || dim.empty() || !fft_fits(self.numel())) {
    return on_cpu("aten::_fft_r2c", "", self, dim, normalization, onesided)[0].toTensor();
  }
  int64_t n = 1;
  for (int64_t d : dim) n *= self.size(d);
  int64_t last = at::maybe_wrap_dim(dim.back(), self.dim()), len = self.size(last);
  at::Tensor out;
  if (len % 2 == 0 && len > 0 && self.numel() > 0) {
    // Even length: the last dim's real transform at half length first, then
    // the other dims' complex transforms (the CPU's order too).
    out = rfft_last_even(self.movedim(last, -1)).movedim(-1, last);
    if (!onesided) {
      // The full spectrum, from Hermitian symmetry along the last dim.
      at::Tensor half = out.movedim(last, -1).contiguous();
      int64_t batch = half.numel() / half.size(-1);
      at::Tensor full = at::empty({batch, len}, half.options());
      fft_phase(op::FFT_HERMITIAN, half.view({batch, half.size(-1)}), full, len, half.size(-1), batch, batch * len);
      std::vector<int64_t> shape = half.sizes().vec();
      shape.back() = len;
      out = full.view(shape).movedim(-1, last);
    }
    for (size_t i = 0; i + 1 < dim.size(); ++i) {
      out = fft_dim(out, dim[i], false);
    }
  } else {
    out = self.to(c10::toComplexType(self.scalar_type()));
    for (int64_t d : dim) {
      out = fft_dim(out, d, false);
    }
    if (onesided) {
      out = out.narrow(last, 0, out.size(last) / 2 + 1);
    }
  }
  return normalize(out, normalization, n);
}

at::Tensor fft_c2r_compute(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, int64_t last_dim_size) {
  if (half_fft(self) && self.is_complex() && !dim.empty()) {
    return narrow_fft(fft_c2r_compute(widen_fft(self), dim, normalization, last_dim_size));
  }
  int64_t last = dim.empty() ? 0 : at::maybe_wrap_dim(dim.back(), self.dim());
  if (!fft_dtype(self) || !at::isComplexType(self.scalar_type()) || dim.empty() ||
      self.size(last) < last_dim_size / 2 + 1 || last_dim_size < 1 ||
      !fft_fits(std::max(self.numel(), self.numel() / std::max<int64_t>(self.size(last), 1) * last_dim_size))) {
    return on_cpu("aten::_fft_c2r", "", self, dim, normalization, last_dim_size)[0].toTensor();
  }
  at::Tensor x = self;
  int64_t n = last_dim_size;
  for (size_t i = 0; i + 1 < dim.size(); ++i) {
    n *= self.size(dim[i]);
    x = fft_dim(x, dim[i], true);
  }
  at::Tensor moved = x.movedim(last, -1).contiguous();
  int64_t m = moved.size(-1);
  at::Tensor rows = moved.view({-1, m});
  int64_t batch = rows.size(0);
  std::vector<int64_t> shape = moved.sizes().vec();
  shape.back() = last_dim_size;
  at::Tensor out;
  if (last_dim_size % 2 == 0 && batch > 0) {
    // Even length: fft.slang's FFT_C2R folds the half spectrum into one of
    // half length, whose inverse FFT, read as reals, is the output (times n).
    int64_t h = last_dim_size / 2;
    // (where the register passes take the row, their first pass folds it:
    // fft_reg.slang's EPILOGUE = 2)
    at::Tensor z = is_pow2(h) ? fft_pow2(rows, batch, h, true, nullptr, m) : at::Tensor();
    if (!z.defined()) {
      at::Tensor folded = at::empty({batch, h}, rows.options());
      fft_phase(op::FFT_C2R, rows, folded, last_dim_size, m, batch, batch * (h / 2 + 1));  // (a thread per mirrored pair)
      z = fft_rows(folded, true);
    }
    out = at::view_as_real(z).view(shape).movedim(-1, last);
  } else {
    // Rebuild the full Hermitian spectrum along the last dim, then invert it.
    at::Tensor full = at::empty({batch, n == 0 ? 0 : last_dim_size}, rows.options());
    fft_phase(op::FFT_HERMITIAN, rows, full, last_dim_size, m, batch, batch * last_dim_size);
    at::Tensor spectrum = fft_rows(full, true);
    out = at::real(spectrum).view(shape).movedim(-1, last);
  }
  return normalize(out, normalization, n);
}

// ---------------------------------------------------------------- output layouts

// The CPU's FFT output layouts (MKL's _exec_fft, which PyTorch's meta kernels
// reproduce for every non-CUDA device, so FakeTensor expects them too): the
// untransformed dims ordered by the input's strides (largest first), then
// the transformed dims in `dims` order, contiguous in that permuted order.
std::vector<int64_t> exec_fft_strides(at::IntArrayRef in_strides, at::IntArrayRef out_sizes,
                                      const std::vector<int64_t>& dims) {
  int64_t ndim = static_cast<int64_t>(out_sizes.size());
  std::vector<bool> transformed(ndim, false);
  for (int64_t d : dims) transformed[d] = true;
  std::vector<int64_t> batch;
  for (int64_t d = 0; d < ndim; ++d) {
    if (!transformed[d]) batch.push_back(d);
  }
  std::stable_sort(batch.begin(), batch.end(), [&](int64_t a, int64_t b) { return in_strides[a] > in_strides[b]; });
  std::vector<int64_t> strides(ndim);
  int64_t step = 1;  // contiguous over [batch..., dims...] (sizes of 0 count as 1)
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    strides[*it] = step;
    step *= std::max<int64_t>(out_sizes[*it], 1);
  }
  for (auto it = batch.rbegin(); it != batch.rend(); ++it) {
    strides[*it] = step;
    step *= std::max<int64_t>(out_sizes[*it], 1);
  }
  return strides;
}

// dims sorted by the input's strides, largest first (all but the last with exclude_last).
std::vector<int64_t> sort_dims(at::IntArrayRef in_strides, at::IntArrayRef dim, bool exclude_last) {
  std::vector<int64_t> sorted(dim.begin(), dim.end());
  auto end = sorted.end() - (exclude_last && !sorted.empty() ? 1 : 0);
  std::stable_sort(sorted.begin(), end, [&](int64_t a, int64_t b) { return in_strides[a] > in_strides[b]; });
  return sorted;
}

at::Tensor with_strides(const at::Tensor& result, std::vector<int64_t> strides) {
  // The transforms above leave each result in the layout of its last pass
  // (e.g. a column transform's, transposed), often the CPU's own: copied
  // only when it differs. Without MKL the CPU's outputs are contiguous.
  if (!at::hasMKL()) {
    int64_t step = 1;
    for (int64_t d = result.dim() - 1; d >= 0; --d) {
      strides[d] = step;
      step *= std::max<int64_t>(result.size(d), 1);
    }
  }
  if (result.strides() != at::IntArrayRef(strides)) {
    at::Tensor out = at::empty_strided(result.sizes(), strides, result.options());
    out.copy_(result);
    return out;
  }
  if (!result.is_view()) {
    return result;
  }
  // An op's output must not be a view: a view covering all of its storage
  // (a permutation of a working buffer) takes the storage over, any other
  // (e.g. the onesided half of a full spectrum) is copied.
  if (result.storage_offset() == 0 && result.is_non_overlapping_and_dense() &&
      result.storage().nbytes() == static_cast<size_t>(result.numel()) * result.element_size()) {
    return at::empty({0}, result.options()).set_(result.storage(), 0, result.sizes(), result.strides());
  }
  return result.clone();
}

// The registered kernels: results in the CPU's layouts.
// (never the input or a view of it: an empty or length-1 transform can
// compute nothing, and PyTorch 2.15's custom-op and FakeTensor checks reject
// an output that aliases an input)
at::Tensor fresh_result(const at::Tensor& result, const at::Tensor& self) {
  return result.is_alias_of(self) ? result.clone() : result;
}

// bfloat16 (and bcomplex32): no FFT on the CPU or CUDA either; their error.
void reject_bfloat16_fft(const at::Tensor& t) {
  at::ScalarType st = t.scalar_type();
  TORCH_CHECK_NOT_IMPLEMENTED(!is_vk(t) || (st != at::kBFloat16 && st != at::ScalarType::BComplex32),
                              "Unsupported dtype ", st);
}

at::Tensor fft_c2c(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, bool forward) {
  reject_bfloat16_fft(self);
  at::Tensor result = fresh_result(fft_c2c_compute(self, dim, normalization, forward), self);
  if (dim.empty() || !is_vk(result)) {
    return result;
  }
  return with_strides(result, exec_fft_strides(self.strides(), result.sizes(), sort_dims(self.strides(), dim, false)));
}

at::Tensor fft_r2c(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, bool onesided) {
  reject_bfloat16_fft(self);
  TORCH_CHECK_TYPE(!self.is_complex() || !is_vk(self), "Only supports floating-point dtypes, but found: ",
                   self.scalar_type());  // (the CPU's error, a TypeError)
  at::Tensor result = fresh_result(fft_r2c_compute(self, dim, normalization, onesided), self);
  if (dim.empty() || !is_vk(result)) {
    return result;
  }
  return with_strides(result, exec_fft_strides(self.strides(), result.sizes(), sort_dims(self.strides(), dim, true)));
}

at::Tensor fft_c2r(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, int64_t last_dim_size) {
  reject_bfloat16_fft(self);
  at::Tensor result = fresh_result(fft_c2r_compute(self, dim, normalization, last_dim_size), self);
  if (dim.empty() || !is_vk(result)) {
    return result;
  }
  // The CPU first does the c2c transforms of all but the last dim, then the c2r of the last.
  std::vector<int64_t> in_strides(self.strides().begin(), self.strides().end());
  if (dim.size() > 1) {
    at::IntArrayRef c2c_dims = dim.slice(0, dim.size() - 1);
    in_strides = exec_fft_strides(self.strides(), self.sizes(), sort_dims(self.strides(), c2c_dims, false));
  }
  return with_strides(result, exec_fft_strides(in_strides, result.sizes(), {dim.back()}));
}

// out= forms: the functional result in out (resized and cast as PyTorch's
// out= rules; otherwise they would run on the CPU and differ slightly).
at::Tensor& fft_out(const at::Tensor& result, at::Tensor& out) {
  check_out_device(result, out);
  check_out_cast(result.scalar_type(), out);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
}

at::Tensor& fft_c2c_out(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, bool forward,
                        at::Tensor& out) {
  return fft_out(fft_c2c(self, dim, normalization, forward), out);
}

at::Tensor& fft_r2c_out(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, bool onesided,
                        at::Tensor& out) {
  return fft_out(fft_r2c(self, dim, normalization, onesided), out);
}

at::Tensor& fft_c2r_out(const at::Tensor& self, at::IntArrayRef dim, int64_t normalization, int64_t last_dim_size,
                        at::Tensor& out) {
  return fft_out(fft_c2r(self, dim, normalization, last_dim_size), out);
}

}  // namespace
}  // namespace vk

// Releases cached device tables (called before the runtime shuts down).
extern "C" void vkt_clear_fft_caches() {
  std::lock_guard<std::mutex> lock(vk::g_cache_mutex);
  vk::g_twiddles.clear();
  vk::g_bluestein.clear();
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, lib) {
  vk::DeviceLibrary m(lib);  // (each kernel with its tensors' device current)
  m.impl("_fft_c2c", &vk::fft_c2c);
  m.impl("_fft_r2c", &vk::fft_r2c);
  m.impl("_fft_c2r", &vk::fft_c2r);
  m.impl("_fft_c2c.out", &vk::fft_c2c_out);
  m.impl("_fft_r2c.out", &vk::fft_r2c_out);
  m.impl("_fft_c2r.out", &vk::fft_c2r_out);
}
