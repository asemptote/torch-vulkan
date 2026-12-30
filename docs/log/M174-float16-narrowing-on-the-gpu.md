# Float16 narrowed by the GPU's conversion (M174)

Issue #75, M173's follow-up. M173 moved the widening of float16 to the
GPU's conversion. What was left of float16's gap to bfloat16 was the
narrowing: `f16_bits_rne` rounds float32 to float16 on its bits, with
branches for NaN, overflow and denormals, on every float16 value written.

Unlike the widening, the narrowing rounds. Vulkan leaves the rounding of
a float32 → float16 `OpFConvert` to the driver unless the kernel declares
`RoundingModeRTE 16`. PyTorch rounds to nearest even. So the GPU's
conversion stands in for the bits path only with that mode, and only
after a check over every input.

## Change

- **The switch.** `_half.slang`'s `narrow_f16` reads specialization
  constant 101, `F16_NARROW_HW`. At 1 it narrows with `half(f)`; at 0
  (the default) with `to_half`, the bits path. `_store16.slang`'s
  `store16`, which every 16-bit element-wise, reduction, normalisation,
  softmax, scan, pooling and `gemmsg` kernel writes through, and
  `cast.slang`'s float16 store use it. The cooperative-matrix products,
  the native float16 kernels (`gemm4s`, `conv4s`, `gemv4`, `dwconv`,
  `qmm8`) and attention keep `to_half`.
- **NaNs.** Every float32 NaN, of either sign, quiet or signalling, with
  any payload, becomes `sign | 0x7e00`, PyTorch's float16 NaN, on both
  paths. On the GPU path this is a test on the bits
  (`(x & 0x7fffffff) > 0x7f800000`) before the conversion, which might
  keep part of the payload. It is not `isnan`, which a compiler may fold
  away.
- **The device rule** (`context.rs`, `f16_narrow_rte`). The switch is on
  where the device keeps float16 denormals as for the widening (M173: a
  denormal result must not be flushed), has
  `shaderRoundingModeRTEFloat16`, and its `roundingModeIndependence`
  allows that mode beside the 32- and 64-bit rounding:
  - ALL: `RoundingModeRTE 16` alone.
  - 32_BIT_ONLY: the 16- and 64-bit modes must be the same, so RTE 16 and
    RTE 64, which needs `shaderRoundingModeRTEFloat64`.
  - NONE: all three, which needs RTE for float32 and float64 too.

  `TORCH_VK_DISABLE=f16narrow` turns it off; so does `denorm` (or
  `float16`). The widening has its own switch, `f16hw`.
- **The kernels** (`kernels.rs`). Kernels that have constant 101 get
  `DenormPreserve 16` (and `SignedZeroInfNanPreserve 16` where the device
  has it), `RoundingModeRTE` for the widths above, and the constant set
  to 1. Round to nearest even is what float32 and float64 arithmetic
  rounds to anyway, so where the 32- or 64-bit modes are declared too,
  they only state it.
- **Capability bit 1024** of `torch_vulkan._native.capabilities()`.

| device | RTE 16 | rounding independence | modes declared | switch |
|---|---|---|---|---|
| AMD integrated (Windows) | yes | 32_BIT_ONLY | RTE 16, 64 | on |
| Intel HD 530 (Mesa) | yes | NONE | RTE 16, 32, 64 | on |
| lavapipe (CI) | yes | ALL | none (no DenormPreserve 16) | off |

## The check

`test_float16_narrowing.py` compares the narrowing of float32 bit
patterns by `x.to(torch.float16)` (`cast.slang`) with the CPU's
conversion with NaNs made canonical, which is the bits path's
definition. It does this in two processes, one with the switch on and
one with `TORCH_VK_DISABLE=f16narrow`, so a pass on both means the two
paths are byte-equal.

- **Exhaustive** (`TORCH_VK_EXHAUSTIVE=1`): all 2^32 float32 bit patterns,
  in 256 pieces of 2^24, each a few launches of a few milliseconds.

  | device | hardware | software |
  |---|---|---|
  | AMD integrated | 0 mismatches (38 s) | 0 mismatches (37 s) |
  | Intel HD 530 | 0 mismatches (89 s) | 0 mismatches (79 s) |

  So neither driver disagrees anywhere, and both vendors take the GPU
  path.
- **Default** (each run of the suite): every finite float16 value as
  float32; the ties to its upper neighbour (65504's tie with 65536 is
  65520, which rounds to infinity); one float32 ulp either side of both;
  the largest float32, infinities, signalling and quiet NaNs with
  payloads, the smallest denormals; both signs; and 2^24 random patterns.
  That is 17 million inputs, 35–45 s.
- **Suites:** the full suite on the AMD GPU with both switches on (3231
  passed, 185 skipped), and the 20 float16-related files on the HD 530
  (2171 passed, 163 skipped).
- **Rust tests:** the rounding modes are added for the requested widths
  only, with the capability once. Which kernels carry constant 101:
  `unary_f16`, `binary_f16`, `reduce_f16`, `layernorm_f16` and the casts
  to float16 do; `splitk_f16`, `cast_f16_f32` and the bfloat16 kernels do
  not.

## Timings

Float16, ms per call, the same build with the narrowing switch on (hw)
and off (sw), the widening on in both.

AMD integrated GPU, 6 alternating rounds. Its element-wise times are
bimodal (clock states), so the medians and the minima are both given;
other agents' builds shared the machine (not its GPU).

| op | hw / sw (median) | hw / sw (min) | hw / bf16 (min) |
|---|--:|--:|--:|
| softmax | 0.87 | 0.91 | 1.08 |
| layer_norm | 0.90 | 0.94 | 1.05 |
| add | 0.89 | 0.94 | 1.01 |
| gelu | 0.78 | 0.88 | 0.98 |
| matmul 1024, sum, exp, where, clone | 0.96–1.04 | 0.96–1.12 | |

Intel HD 530, 5 alternating rounds on an idle machine (load average
under 1), medians. A first run, while other agents' jobs had the
machine's load average at 5–11, was too noisy and is not used.

| op | sw | hw | hw / sw | f16 / bf16 before M173 → now |
|---|--:|--:|--:|--:|
| add | 3.01 | 2.55 | 0.85 | 1.43 → 1.11 |
| softmax | 6.83 | 6.18 | 0.91 | 1.31 → 1.10 |
| layer_norm | 5.11 | 4.71 | 0.92 | 1.52 → 1.21 |
| exp | 6.08 | 5.65 | 0.93 | 1.14 → 1.04 |
| matmul 1024 | 22.7 | 21.2 | 0.93 | 1.21 → 1.07 |
| gelu | 8.21 | 7.76 | 0.94 | 1.10 → 1.02 |
| sum(1) | 1.96 | 1.91 | 0.98 | 1.15 → 1.07 |
| sum, where, mixed mul (f32 out), clone | | | 1.00 | |

The last column covers M173 and this note together: "before" is
software both ways. What remains on the HD 530 is mostly in ops that
write float32 from float16 (`to float32` 1.16, through `cast.slang`'s
bits widening, kept for its NaN payloads) and in reductions.

## Left

`gemmcm`/`splitk` (cooperative matrices), the native float16 kernels and
attention still narrow with `to_half`. Their callers would need their own
check, and the cooperative-matrix GPUs (the L40S, H100) cannot be reached
while the cluster is down.
