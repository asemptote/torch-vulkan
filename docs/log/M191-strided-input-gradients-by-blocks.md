# M191: strided depthwise and grouped input gradients by blocks

Issue #161, from training profiles of MobileNet-V2 and ResNeXt-50 (32 × 4d)
on the AMD test GPU and the Intel HD 530, which have no cooperative
matrices.

M96 gathers the input's gradient of a strided depthwise convolution in one
launch (`dwconv.slang` MODE 3), an invocation per input element. Along a
dim with stride 2 and 3 taps, neighbouring elements alternate between
phases reached by 2 taps and by 1, so neighbouring lanes run different
loop counts. On the AMD GPU the gradient still took 2.5–3 times the
forward's time.

Grouped convolutions' strided input gradients ran as M46's transposed
convolution by phases: one grouped convolution with stride² times the
outputs, then a copy interleaving the phases and another trimming the
padding. ResNeXt's 128-channel stride-2 layer at 56 × 56 (4 channels a
group) took 2.5 ms on the AMD GPU against 1.0 for its forward.

## Change

- **MODE 4** (`input_grad_block`): an invocation per block of st_d × st_h ×
  st_w input elements, one of each phase, each computed as MODE 3 computes
  it. Every lane runs the same taps, and the index arithmetic is shared.
- **Groups.** MODE 3's and 4's gather now takes CG input channels a group:
  element (n, c) of group g = c / CG and channel j = c mod CG sums
  w[g M + m, j, t] gy[n, g M + m, o] over the group's M output channels and
  the taps. Depthwise is CG = 1. This is what M96's note tried per element
  on the L40S and dropped for 16 and 32 channels a group; here it is taken
  only where it was measured faster.
- **Defaults.** On AMD (vendor 0x1002) and Intel (0x8086): depthwise by
  MODE 4, and grouped by MODE 4 for up to 16 input channels a group on AMD
  and 4 on Intel. Elsewhere M96's routes are unchanged (MODE 3 for
  depthwise, phases for grouped) until measured on the L40S.
  `TORCH_VK_DW_INPUT_GRAD` (`0`, `elem`, `block`) and
  `TORCH_VK_GRP_INPUT_GRAD` (the channel limit, 0 off) override them.

Sums are in float32 for 16-bit types and rounded once, as before.

## Results

Input gradient alone, batch 8, ms, best of 3 alternating runs of 10 × 10
calls after a warm-up; old = `TORCH_VK_DW_INPUT_GRAD=elem` or
`TORCH_VK_GRP_INPUT_GRAD=0`.

Depthwise, stride 2 (MobileNet-V2's layers):

| layer | AMD f32 | AMD bf16 | HD 530 f32 | HD 530 bf16 |
|---|--:|--:|--:|--:|
| 32 ch, 112² | 0.886 → 0.785 | 0.908 → 0.797 | 7.01 → 5.64 | 10.25 → 8.90 |
| 96 ch, 112² | 2.275 → 2.126 | 2.360 → 2.167 | 21.21 → 16.86 | 29.70 → 25.35 |
| 144 ch, 56² | 0.998 → 0.860 | 1.027 → 0.853 | 7.97 → 6.34 | 11.56 → 9.95 |
| 192 ch, 56² | 1.277 → 1.116 | 1.330 → 1.107 | 10.64 → 8.42 | 15.31 → 13.11 |
| 576 ch, 14² | 0.332 → 0.260 | 0.348 → 0.283 | 2.09 → 1.71 | 3.00 → 2.55 |

Grouped, stride 2, 32 groups (ResNeXt's layers; the gather for all
widths, against the phases):

| layer (channels a group) | AMD f32 | AMD bf16 | HD 530 f32 | HD 530 bf16 |
|---|--:|--:|--:|--:|
| 64 ch, 56², 16 groups (4) | 1.479 → 0.745 | 1.319 → 0.787 | 8.25 → 6.31 | 9.90 → 7.92 |
| 128 ch, 56² (4) | 2.539 → 1.402 | 2.624 → 1.476 | 16.41 → 12.54 | 19.65 → 15.79 |
| 256 ch, 28² (8) | 1.553 → 1.159 | 1.646 → 1.196 | 9.16 → 11.45 | 10.82 → 13.07 |
| 512 ch, 14² (16) | 1.210 → 1.032 | 1.051 → 1.042 | 5.37 → 11.06 | 6.22 → 11.90 |
| 1024 ch, 7² (32) | 1.103 → 1.191 | 1.083 → 1.257 | 5.39 → 14.18 | 5.97 → 14.74 |

Hence the limits: 16 on AMD (faster or level up to 16, slower at 32), 4
on Intel (slower from 8). With more channels a group each element sums
more outputs over gy's planes, which the phases' convolution reads as a
product.

Training steps (MobileNet-V2 and ResNeXt-50 at 112², batch 8) did not move
beyond the AMD GPU's run-to-run noise (±5%): these layers are a few
percent of the step, which the 1 × 1 convolutions' gradients dominate.

## Tests

- `test_conv_depthwise_strided_input_grad` (M96's cases) and the new
  `test_conv_grouped_strided_input_grad`: 1-D to 3-D, 2 to 32 channels a
  group, multipliers 2 to 16, strides 2, 3 and (2, 1), dilation 2, odd
  sizes; float32 against the CPU, float16 and bfloat16 within a rounding
  of float64.
- `test_strided_input_grad_switched` reruns both in a subprocess with
  `TORCH_VK_DW_INPUT_GRAD=elem`, and with `block` and
  `TORCH_VK_GRP_INPUT_GRAD=32`, so MODE 3 and MODE 4 run on every GPU
  (lavapipe in CI included).
