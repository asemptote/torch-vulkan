# Float16 widened by the GPU's conversion (M173)

Issue #75. Float16 ops were slower than bfloat16 ones, although both are
stored in 16 bits and computed in float32. Medians of 5 alternating rounds
on an Intel HD 530 (Mesa) put float16 at 1.06–1.52 times bfloat16's time:

| op (4M elements, 2048² or 1024²) | f16 / bf16 |
|---|--:|
| layer_norm | 1.52 |
| add | 1.43 |
| softmax | 1.31 |
| matmul 1024 | 1.21 |
| to float32 | 1.17 |
| sum, sum(1) | 1.15–1.16 |
| exp | 1.14 |
| gelu, mixed mul (f16 · f32) | 1.10 |
| where | 1.06 |
| clone | 1.00 |

On an AMD integrated GPU (Windows driver) the element-wise ops sit within
the noise (their times jump between two clock states from run to run), and
the gap is clearest where each value read takes some arithmetic: softmax
1.32–1.45, layer_norm 1.36–1.38, matmul 1.12.

## Why

Bfloat16 converts with a shift: its bits are float32's top 16. Float16
converted in software on its bits both ways (`_half.slang`):

- **Widening**, `f32_from_f16_bits`: about eight integer operations plus a
  float multiply for the denormals, on every value read.
- **Narrowing**, `f16_bits_rne`: rounding to nearest even with branches for
  NaN, overflow and denormals, on every value written.

Neither was for want of hardware: the float16 kernels already declare
`Float16` and 16-bit storage, and both GPUs (and lavapipe) report
`shaderFloat16` and `storageBuffer16BitAccess`. It was for correctness:
how the GPU's conversion treats float16 denormals is the driver's choice
unless the kernel declares `DenormPreserve 16`, which vkcore never asked
for. And Vulkan leaves the rounding of a narrowing `OpFConvert` to the
driver, where PyTorch rounds to nearest even.

Widening float16 to float32 is exact in IEEE arithmetic: every float16
value, denormals included, is a float32. So with `DenormPreserve 16` the
GPU's conversion gives the bits the software one gives.

## Change

- **The switch.** `_half.slang`'s `widen_f16` reads specialization
  constant 100, `F16_HW`. At 1 it widens with `float(x)`; at 0 (the
  default) with `f32_from_f16_bits`, as before. `_store16.slang`'s float16
  `load16`, which every 16-bit element-wise, reduction, normalisation,
  softmax, scan, pooling and `gemmsg` kernel reads through, and `splitk`'s
  Cin both widen with it. `cast.slang` keeps the bits path: it is the one
  kernel whose float32 output is the widened value itself.
- **NaN payloads.** The conversion may quiet a signalling NaN. A NaN takes
  the bits path's result (`sign | 0x7f800000 | m << 13`, a select), so
  payloads are kept as before.
- **The device rule** (`context.rs`, `f16_widen_hw`). The switch is on
  where the device has float controls, `shaderFloat16`, 16-bit storage and
  `shaderDenormPreserveFloat16`, and where a 16-bit `DenormPreserve` mode
  may sit beside the kernels' 32- and 64-bit ones:
  `denormBehaviorIndependence` ALL; 32_BIT_ONLY (16 and 64 must match)
  with float64 denormals kept; NONE (all must match) with float32 and
  float64 denormals kept. `TORCH_VK_DISABLE=f16hw` (or `denorm`) turns it
  off.
- **The kernels** (`kernels.rs`). Where the switch is on, kernels that
  have specialization constant 100 get `DenormPreserve 16` (and
  `SignedZeroInfNanPreserve 16` where the device has it) on their entry
  point, and the constant set to 1. Only those kernels: the
  cooperative-matrix products and the native float16 arithmetic
  (`*_f16h`) are untouched. `add_nan_preserve_f64` became one case of
  `add_float_mode`, which adds a mode to entry points that lack it and the
  capability only where the module lacks it (`DenormPreserve` is already
  declared for the 32- and 64-bit modes).
- **Capability bit 512** of `torch_vulkan._native.capabilities()`.

| device | DenormPreserve 16 | independence | switch |
|---|---|---|---|
| AMD integrated (Windows) | yes | 32_BIT_ONLY, f64 preserved | on |
| Intel HD 530 (Mesa) | yes | NONE, f32 and f64 preserved | on |
| lavapipe (CI) | no | ALL | off |

## Tests

- `test_float16_widening.py` runs every float16 bit pattern (65536,
  denormals, infinities, signalling and quiet NaNs with payloads) through
  17 ops covering the kernels that widen (binary with a float16 and a
  float32 output, ternary with float32 output and no arithmetic, unary,
  compare, reductions to float16 and float32, argmax, cumsum, softmax,
  layer_norm, max pooling, a `gemmsg` product, addmm's Cin, index_add) in
  two processes, with the switch on and with `TORCH_VK_DISABLE=f16hw`. The
  outputs' bytes are equal on the AMD GPU and on the HD 530. On lavapipe
  the switch is off and the comparison skips.
- Rust tests: the mode is added once, beside the existing capability;
  `unary_f16`, `binary_f16`, `reduce_f16`, `layernorm_f16` and
  `splitk_f16` have the constant, `cast_f16_f32` and the bfloat16 and
  float32 kernels do not.
- Full suite on the AMD GPU with the switch on; the float16-related files
  (19, 2139 tests) on the HD 530.

## Timings

Float16, ms per call, the same build with the switch on (hw) and off (sw).
HD 530: medians of 5 alternating rounds, the machine otherwise idle.

| op | sw | hw | hw / sw | hw / bf16 |
|---|--:|--:|--:|--:|
| layer_norm | 5.92 | 5.12 | 0.86 | 1.31 |
| add | 3.30 | 3.01 | 0.91 | 1.31 |
| sum | 1.73 | 1.62 | 0.93 | 1.09 |
| softmax | 7.35 | 6.83 | 0.93 | 1.22 |
| matmul 1024 | 23.9 | 22.7 | 0.95 | 1.14 |
| sum(1) | 2.06 | 1.96 | 0.95 | 1.10 |
| mixed mul f32 | 2.38 | 2.28 | 0.96 | 1.06 |
| exp | 6.24 | 6.08 | 0.97 | 1.11 |
| gelu | 8.35 | 8.21 | 0.98 | 1.08 |
| where | 4.88 | 4.78 | 0.98 | 1.04 |
| to float32, clone | | | 1.00 | |

AMD integrated GPU, main and the branch's two settings in alternating
rounds, 8 rounds. Other agents' builds and tests shared the machine (not
its GPU), and the element-wise times are bimodal (clock states), so only
ops whose medians and minima agree are listed: layer_norm 0.85 (both),
softmax 0.90–0.91, matmul 1024 0.94–0.97, sum(1) 0.83–0.97. Element-wise
ops: no change measurable.

## What is left

The rest of the gap to bfloat16 is the narrowing, which every float16
output pays (add, softmax and layer_norm write as many values as they
read). Doing it on the GPU needs `RoundingModeRTE 16` beside the 32- and
64-bit rounding modes under the same independence rules
(`shaderRoundingModeRTEFloat16` is reported by both GPUs), a NaN select
for PyTorch's canonical 0x7e00, and a test over float16 rounding
boundaries (each value, the ties between neighbours and one float32 ulp
either side) rather than over all inputs. Not done here: unlike the
widening, that conversion rounds, so its exactness rests on the driver
honouring the mode.
