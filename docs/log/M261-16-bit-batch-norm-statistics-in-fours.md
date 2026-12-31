# M261: 16-bit batch norm's statistics in fours

Issue #161, after M260. M260 left the 16-bit statistics launches reading
one 2-byte value per access. On the HD 530, timed alone at
8 × 96 × 112² in bfloat16, the forward's moments (`NORMGRAD_MOMENTS`) ran
at 7.2 GB/s and the backward's sums (`NORMGRAD_STATS`) at 15.3 GB/s.

## Change

The f16 and bf16 kernels with `VEC` (M260) also read four contiguous
values per access in the statistics loops. That covers `NORMGRAD_MOMENTS`
(one pass and two), `NORMGRAD_STATS`, and their `_PART` launches for few
long channels. Two macros in `normgrad.slang`, `FOR_X` and `FOR_XG`, walk a
channel's values for these loops:

- the one-value walk: a thread takes value `lane` and every `LANES`-th
  value after it, as before;
- with `VEC`: a thread takes group of four `lane` and every `LANES`-th
  group after it, adding each group's four values in order.

The host sets `VEC` under M260's conditions: 16-bit input, L a multiple of
4, 8-byte aligned, `TORCH_VK_VEC16` (on by default on Intel). The
channels-last launches (`_COLS`, L = 1) and float32 are unchanged.

Each thread now adds other values in another order, so the sums, and the
statistics, gradients and outputs derived from them, are not main's bits.
Their accuracy is what the one-value sums had: float32 sums of the 16-bit
values. Two tests check it:

- `test_norm_16bit_statistics_against_float64`: batch norm's and group
  norm's 16-bit training statistics, outputs and gradients against float64
  on the CPU from the same 16-bit values. The statistics and the float32
  parameter gradients must be within 4 times the CPU's own float32 error
  plus a small floor, as `test_norm_statistics_against_float64` asks of
  float32. The 16-bit outputs must be within one unit in the last place of
  their largest value, plus the known roundings: x · scale in float32 for
  the output, and group norm's 16-bit statistics, which it rounds as the CPU
  does. Shapes cover L a multiple of 4 and not, few long channels (the
  `_PART` launches), and means of 5 and 1000.
- `test_norm_16bit_statistics_in_fours` runs that test with
  `TORCH_VK_VEC16=1`, on every GPU, with the moments in one pass and in
  two.

`test_16bit_norms_read_16_bits` checks that the 16-bit route gives the
float32 route's bits, rounded once. Where the sums run in fours, it now
accepts one unit in the last place for batch norm's and group norm's
training outputs and gradients. M260's bit-for-bit test keeps comparing
evaluation's output and input gradient, which do not depend on the sums.

## Measurements

HD 530 (Mesa), bfloat16, M260's branch (82136c0, built 15:25) against
this one (55b8863, built 16:05), alternating. Each op timed unsynchronised
over 200 calls, ms:

| N, C, H, W | forward | backward |
|---|--:|--:|
| 8, 960, 7, 7 (L = 49: unchanged) | 0.284 → 0.286 | 0.296 → 0.291 |
| 8, 576, 14, 14 | 0.371 → 0.277 | 0.389 → 0.305 |
| 8, 384, 14, 14 | 0.268 → 0.203 | 0.286 → 0.235 |
| 8, 192, 28, 28 | 0.503 → 0.370 | 0.508 → 0.394 |
| 8, 144, 56, 56 | 1.704 → 1.243 | 1.963 → 1.747 |

MobileNetV2 training step, bfloat16, batch 8, 224², 3 rounds:
607.3, 607.3, 607.2 ms → 597.7, 598.8, 597.6 ms (−1.6 %). From main
before M260 (625.5 ms), the two together take the step to 597.7 ms
(−4.4 %). Batch norm's replayed ops were too noisy in these rounds to
total (±5 ms a round). The per-op table is the steadier measure.

## Left

- Planes of 7² (L = 49): 12 of MobileNetV2's 52 batch norms. They stay one
  value a thread, since a group of four would straddle two channels.
- float32's moments at large planes (14.6 GB/s, from Welford's division
  per value) still needs a
  proposal.
