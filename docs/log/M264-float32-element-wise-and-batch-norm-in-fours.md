# M264: float32 element-wise and batch norm in fours on Intel

Issue #161, after M243, M260 and M261, which did the same for 16-bit
tensors. On the HD 530, MobileNetV2's ReLU6 and batch norm were the
slowest part of its float32 training step for the bytes they move. Timed
as GPU kernel times at the step's shapes (batch 8, 224²), against a copy
of the same tensor (`move_b16`, 16 bytes per access):

| op | kernels | time | copy of x |
|---|---|--:|--:|
| ReLU6 forward | `unary_f32`, one value a thread | 23.5 ms | 15.7 ms |
| ReLU6 backward | `binary_f32` | 29.9 ms | 13.6 ms |
| batch norm forward | moments 16.8 ms, affine 19.7 ms | 37.3 ms | 15.6 ms |
| batch norm backward | sums 24.6 ms, apply 30.3 ms | 54.9 ms | 10.3 ms |

The element-wise kernels did one 4-byte access per value, the copy one
16-byte access per four. On this GPU that costs about a third of the
bandwidth. The bfloat16 kernels took as long per value as the float32
ones, at half the bytes.

## Change

Intel by default, under a new switch `TORCH_VK_VEC32` (as `TORCH_VK_VEC16`
for 16-bit: `1` on, `0` off, on every GPU):

- **`unary_f32v`, `binary_f32v`** (`unary.slang`, `binary.slang`): the
  float32 kernels on `float4`, four values per access, where the operands
  (after merging dimensions) are one contiguous run of a multiple of 4
  values, 16-byte aligned and not broadcast. The host picks them in
  `launch.cpp` as it picks `f16v` and `bf16v`. Each value goes through the
  same `apply`, so the results are the same bits.
- **Batch norm and group norm** (`normgrad.slang`'s `VEC`): the float32
  kernel takes M260's and M261's four-value paths too, with `float4`
  accesses and 16-byte alignment. The element-wise launches (output, input
  gradient) give the same bits. The sums (`NORMGRAD_MOMENTS`,
  `NORMGRAD_STATS` and their `_PART` launches) add each thread's values in
  another order, as M261's 16-bit sums do.

Not on AMD: M246's two lost devices on the 680M both had the 16-bit fours
forced on. Until that is understood, a new path of this kind stays off
there, and the tests that force `TORCH_VK_VEC32=1` skip on AMD.

## Tests

- `test_float32_vectors_and_strided_agree`: M243's script on float32 with
  `TORCH_VK_VEC32=1`: every op (ReLU6's backward added) against the same op
  on a strided copy, the same bits, NaN and infinities included.
- `test_norm_float32_vectors_bit_identical`: M260's script on float32:
  evaluation's output and input gradient with the bits of
  `TORCH_VK_VEC32=0`, and the four-value launches used.
- `test_norm_float32_statistics_in_fours`:
  `test_norm_statistics_against_float64` with `TORCH_VK_VEC32=1`, the
  moments in one pass and in two: the statistics, outputs and gradients
  within 4 times the CPU's float32 error of float64.

## Measurements

HD 530 (Mesa), float32, MobileNetV2 training step, batch 8, 224², best
of 5 × 3 steps. Before each run the 1-minute load was at most 3.

| build | steps, ms | best |
|---|---|--:|
| main (this branch with `TORCH_VK_VEC32=0`) | 372.6, 374.3, 391.3 | 372.6 |
| element-wise in fours only | 346.9, 347.4, 347.5 | 346.9 (−6.9 %) |
| element-wise and sums in fours (this change) | 343.4, 343.8, 343.4, 344.2, 343.7, 343.4 | 343.4 (−7.8 %) |

(One further round of each, 430.2 and 435.1 ms, ran while the lab's
load rose, and the table leaves it out.)

Replays of the step's ReLU6 and batch norm ops (each distinct op 20 times
between synchronisations, per shape the best of three rounds, summed over
the step's counts), ms:

| op | main | this change | copy of x |
|---|--:|--:|--:|
| ReLU6 forward | 22.5 | 13.0 | 12.9 |
| ReLU6 backward | 25.8 | 20.9 | 12.9 |
| batch norm forward | 36.7 | 27.2 | 14.6 |
| batch norm backward | 44.6 | 41.6 | 14.6 |

The sums in fours speed up the forward's one-pass moments: at
8 × 96 × 112², 5.49 → 4.52 ms. The backward's sums (reading x and g)
are unchanged: 7.48 → 7.58 ms. One earlier series had put the backward
at 12 ms with the sums in fours. A copy in the same rounds also took
40 % longer there, and the clean rounds above do not show it.

## bfloat16: eight values per access

The bfloat16 ReLU6 kernels (`bf16v`, four values per 8-byte access) ran at
the float32 kernels' speed per value. `f16w` and `bf16w` take eight 16-bit
values per 16-byte access: a `uint4`, two values to a word, each
converted as `load16` and `store16` convert it. The host picks them where
`TORCH_VK_VEC16` applies and the run is a multiple of 8 values, 16-byte
aligned. They are on by default on Intel under `TORCH_VK_VEC16W`, with the
same bits as the one-value kernels (`test_16bit_eight_values_and_strided_agree`).

HD 530, bfloat16, the same replays (best of three rounds per shape),
`TORCH_VK_VEC16W` 0 → 1, ms: ReLU6 forward 10.4 → 7.3 and backward
13.3 → 10.0, against 6.3–6.8 for a copy. MobileNetV2's bfloat16 step
(best of 3): 417.5 → 413.3 ms (−1.0 %). The rounds were noisy: the copy
varied by 60 % between them.

Compile time: with the eight values unrolled, each a copy of `apply`'s
whole switch over the unary ops, slangc took 136 s and several gigabytes
for `unary_bf16w` (as long again for `f16w`; 37 s for `unary_f32v`), and
CI's parallel shader build was killed twice. The kernels now loop over the
values with one `apply` (12 s, as the one-value kernel). The same replays
on the HD 530, per-shape best of three rounds, ms: float32 ReLU6 forward
12.9 and backward 20.7 (13.0 and 20.9 unrolled); bfloat16 with eights
7.8 and 10.5 against fours 10.7 and 13.7 (7.3 and 10.0 against 10.4 and
13.3 unrolled, with the copy 7 % slower in these rounds): no slower.

## Left

- ReLU6's backward is at 1.6 times a copy (reading two tensors, writing
  one: 1.5 is the floor).
- Batch norm's backward sums and the forward's one-pass moments on large
  planes are still short of the bytes they read.
- AMD: measure once M246 is understood.
