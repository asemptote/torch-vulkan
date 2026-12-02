# AMD's Windows driver and pointers to 8- and 16-bit data (M58)

torch-vulkan first ran on an AMD GPU on an RDNA2 Radeon iGPU (12 compute
units, 64-lane subgroups with size control) under Windows 11, with AMD's driver 26.1.1 (Vulkan 1.4.315).
Each test file in its own process, only the complex, FFT and float32/float64
maths files passed; elsewhere the first failures were wrong results on bool
tensors (`sum`, a stable sort, comparisons), `VK_ERROR_DEVICE_LOST` in ten
files, access violations in the Python process in three, and a PyTorch
internal assert from LU.

## The cause: typed pointers to small data

The kernels take each tensor as a buffer device address in their push
constants, typed by element: `uint8_t* out`, `half* a` (slang compiles them
to members of type `OpTypePointer PhysicalStorageBuffer %uchar`, and so on).
With any kernel on bool, int8, uint8, int16, float16 or bfloat16 tensors,
even `torch.full(..., dtype=torch.uint8)`, nothing was written where it
should be. A test kernel that stored, among others, each pointer it was given
as a 64-bit integer (host addresses 0x300300000, 0x300300100, 0x300300200):

| member | the kernel saw |
|---|---|
| `uint8_t*` | 0x3a7e40f800000000 (different in every run) |
| `uint16_t*` | 0x10000000100 |
| `uint*` | 0x300300200 (right) |
| `uint64_t`, converted with `(uint8_t*)a` (OpConvertUToPtr) | 0x300300000 (right) |

So AMD's driver reads a push-constant member that is a pointer to 8- or
16-bit data as garbage; pointers to 32-bit (and larger) data are read
correctly. Loads came from, and stores went to, random addresses: wrong
results, and, once a store hit memory the GPU had mapped for something else,
a lost device. A uint8 `fill_` in one process wrote its 7s where a uint8 cast
in the next process then read them.

Two other forms, tried in the same kernel:

- a `uint*` member cast to `uint8_t*` in the kernel (slang: `OpBitcast` from
  one pointer type to another, as `gemv4.slang` reads 16-bit weights and
  8-bit quantised ones): the driver's compiler crashed the process inside
  `vkCreateComputePipelines`, the access violations in `test_gemv4` (and the
  default vector products on AMD for float16, bfloat16 and int8 weights:
  `TORCH_VK_GEMV`);
- a `uint2` member bitcast to the pointer (`OpBitcast`, as GLSL's
  `GL_EXT_buffer_reference_uvec2` does, without the Int64 capability): no
  crash, but wrong addresses again (0 and 0x3000000100).

Only `OpConvertUToPtr` from a 64-bit integer gave right pointers. All the
modules involved pass `spirv-val` and run correctly on Intel, NVIDIA, Mali and
lavapipe: these are driver bugs. They need a pointer whose pointee is itself
an 8- or 16-bit scalar, as slang declares them: the same test kernel in GLSL
(`GL_EXT_buffer_reference`), whose pointers point to a block struct holding
an array of bytes, with the same cast between them, compiled by glslang ran
correctly on AMD's driver without any rewrite. That is presumably the shape
the driver is tested with.

## Integer pointers on AMD

`crates/vkcore/src/push_pointers.rs` (`integer_pointers`) rewrites a kernel
when it is loaded:

- push-constant members that are pointers to 8- or 16-bit data become
  `uint64` members (the layout is the same: both 8 bytes), and each load of
  one is followed by an `OpConvertUToPtr` to the original pointer type, so
  the rest of the kernel is unchanged;
- each `OpBitcast` from a pointer to a pointer, either of them to 8- or
  16-bit data, becomes `OpConvertPtrToU` to `uint64` and `OpConvertUToPtr`;

adding the Int64 capability. It runs before the 64-bit addressing (M56), on
every kernel, on AMD GPUs (vendor 0x1002) only: elsewhere the kernels run as
compiled, the code their authors measured. 213 of the 425 kernels change (207 with such members, the rest with
casts only).
A unit test checks that every kernel's push constants and casts are
understood (none left, nothing unhandled); all 429 rewritten modules,
the test kernels' included, pass `spirv-val`.

`TORCH_VK_INT_POINTERS=1` (a developer switch) rewrites every kernel on any
GPU with `shaderInt64`, and `=0` none, on AMD too. `test_addressing.py`'s
`test_int_pointer_kernels` runs the bool, integer and 16-bit element-wise,
sorting and vector-product tests with it, so CI's lavapipe runs the
rewritten kernels; vkcore's `small_pointers` test runs a kernel with both
forms (typed members, and the cast) on any GPU.

Why not rewrite every kernel on every GPU, one SPIR-V everywhere: the only
form that needs no Int64 (Mali GPUs have none) is the `uint2` bitcast, which
AMD gets wrong too; a `uint64` form everywhere else would still be two forms.
The conversion costs nothing measurable where it was tried, but the other
GPUs could not be measured from the machine this was written on.

## Results

`tests/python`, each file in its own process, on the AMD iGPU (driver
26.1.1), passed / failed (skipped):

| file | before | after |
|---|---|---|
| test_attention | 2 / 71 | 73 / 0 |
| test_barriers | 0 / 13 | 13 / 0 |
| test_completion | 0 / 22 | 22 / 0 |
| test_core | 23 / 9 | 30 / 2 (below) |
| test_cpu_rounding | 8 / 14 | 22 / 0 |
| test_elementwise | 86 / 66 | 152 / 0 |
| test_fallback_ops | 37 / 232 | 269 / 0 |
| test_fp16_arithmetic | 1 / 9 | 10 / 0 |
| test_gemv4 | crashed (compiler) | 265 / 0 |
| test_indexing | 13 / 150 | 163 / 0 |
| test_linalg, _complex, _gpu | 2 / 295 (LU's internal assert) | 297 / 0 |
| test_matmul | 70 / 8 (9) | 78 / 0 (9) |
| test_nn | 27 / 68 (2) | 95 / 0 (2) |
| test_no_float64 | 0 / 6 (3) | 6 / 0 (3) |
| test_optim | 1 / 79 | 80 / 0 |
| test_quant | crashed | 58 / 0 (3) |
| test_random | 4 / 18 | 22 / 0 |
| test_reductions | 0 / 75 | 75 / 0 |
| test_sorting | 4 / 47 | 51 / 0 |
| test_sparse | 0 / 13 | 13 / 0 |
| test_special | crashed at its 41st test | the same (below) |

(test_complex_fft, test_complex_math, test_math and test_math64 passed
before and after.) With `TORCH_VK_VALIDATE=1`, test_completion, test_sorting,
test_gemv4, test_elementwise, test_indexing, test_quant and test_reductions
(786 tests, every one failing on any validation message) passed. Every
failure listed as a hypothesis for AMD before this run (batches long enough for Windows' 2 s timeout, 64-lane subgroups
exposing missing barriers, out-of-range loads, AMD's transcendentals, LU's
pivots) was this bug: none needed its own fix. `TORCH_VK_MAX_BATCH_GROUPS`
was not needed for any test.

What is left, not from this bug:

- float64 `chebyshev_polynomial_{t,v,w}` and their shifted forms return NaN
  where PyTorch's algorithm takes `cos(n acos x)` (n > 6, |x| < 1), and
  `chebyshev_polynomial_u` (and shifted) crash the driver's compiler: in the
  `special_f64_poly` module `acos64` returns NaN (even at 0), while the same
  function is right in `unary_f64`; `atan`, `sqrt` and the range checks are
  right in both. Not the int64 degree's conversion and not `-fp-mode
  precise`. float32 is right. A third driver bug: #151.
- `test_core`'s `test_unmapped_memory` (and `test_addressing`'s
  `test_wide_kernels`, which reruns it) compared `v.sum()` with the CPU's
  sum exactly, and failed on this machine. Not AMD: `torch.randn` with seed
  0 gives slightly different numbers on this machine's CPU (AVX2, Windows)
  than on the cluster's (AVX512, Linux), and the GPU sum (Kahan in each
  lane, then a tree) is a different rounding of the exact sum from the
  CPU's. For the cluster's numbers the two happen to agree to the last
  bit; for this machine's, the GPU's is 0.72 ulp from the exact sum and the
  CPU's 0.06. Every device gave exactly what a float32 emulation of
  reduce.slang gives for its input, chunk by chunk (AMD here; NVIDIA's L40S
  and lavapipe on the cluster), so the test now compares the sum with the
  exact one within a tolerance. (#152, opened on the first reading, was
  closed.)

On NVIDIA's driver (Tesla M4) the bool, integer, 16-bit, sorting, indexing,
reduction, quantised and vector-product tests gave the same results with
`TORCH_VK_INT_POINTERS=1` as without it (437 passed; the same 28 failures,
`NotImplementedError`s for features the M4 lacks, both ways).

## Not done

- Reports to AMD of the two driver bugs (drafted; filed only with the
  maintainer's approval).
- Linux (RADV) on AMD: the rewrite runs there too (vendor 0x1002), though
  Mesa's compiler may not need it.
