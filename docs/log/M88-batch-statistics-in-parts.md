# Batch norm's statistics in parts of the batch (M88)

Issue #161. Batch norm's forward statistics (NORMGRAD_MOMENTS) and its
backward sums (NORMGRAD_STATS) ran one workgroup per channel. That is
512 workgroups for ResNet's last layers but only 32–144 for the first
layers of MobileNetV2 and ResNet, whose channels are long: 32 × 112 × 112
values each. On the L40S (142 SMs), 32 channels at 112 × 112 ran at 390 GB/s
in float32 and 227 GB/s in bfloat16.

## Change

Where a channel would leave the GPU idle (fewer than 512 channels, a batch
of at least 2, and at least 65536 values per channel), each channel is split
into P parts of its batch rows, P = min(K, ceil(512 / O)). That takes two
launches:

- `NORMGRAD_MOMENTS_PART` and `NORMGRAD_STATS_PART`: a workgroup per (slice,
  part) runs the old loop over the part's rows. For the forward, that is
  the part's mean, then its sum of squared deviations from that mean (the
  same two passes). For the backward, it is the sums of g and g (x - mean).
- `NORMGRAD_MOMENTS_MERGE` and `NORMGRAD_STATS_MERGE`: a thread per slice
  combines the parts. The forward uses Chan et al.'s formula: the mean
  weighted by the parts' counts, and M2 = sum of (M2_p + n_p (mean_p -
  mean)^2). The backward adds the sums, then the one-launch backward's
  per-channel coefficients (FINISH, moved into a function both use).

The partial results go to scratch tensors of O P values. Rows are split by
sample, so each part walks its rows with the same SliceWalk as before, from
an offset of k0 O L. Parts of ceil(K / P) rows can leave the last
part empty (10 samples in 6 parts of 2); its count is 0, and the merge
skips it.

The push constants were at the 128-byte limit. The part count takes the
last 4 bytes (`pad`, now `parts`), and the backward's merge reads the
partial sums through the `x` and `g` pointers.

## Tests

`test_batch_norm_statistics_in_parts` checks forward and backward against the
CPU in float32 for 4 shapes:

- parts of 1 sample and of several;
- an empty last part;
- a mean of 20, to test the merge's precision.

Three dtype combinations: float32, bfloat16, and bfloat16 with float32
parameters. The last takes the backward's separate launches, which also use
`stats()`.

## Measured

L40S, main against this branch, run alternately twice (ms):

| shape | forward f32 | forward bf16 | backward f32 | backward bf16 |
|---|--:|--:|--:|--:|
| 32 × 32 × 112² | 0.265 → 0.103 | 0.227 → 0.078 | 0.397 → 0.243 | 0.141 → 0.089 |
| 32 × 64 × 112² | 0.584 → 0.526 | 0.281 → 0.130 | 0.705 → 0.671 | 0.329 → 0.272 |
| 32 × 96 × 112² | 0.893 → 0.864 | 0.403 → 0.284 | 1.056 → 1.060 | 0.524 → 0.512 |
| 32 × 144 × 56² | 0.226 → 0.165 | 0.106 → 0.086 | 0.408 → 0.298 | 0.095 → 0.095 |
| 32 × 64 × 56² | 0.081 → 0.054 | 0.081 → 0.052 | 0.056 → 0.053 | 0.064 → 0.060 |

The largest float32 shapes were already near the memory's bandwidth: their
statistics read the input twice and the output pass reads and writes it
once, about 100 MB each.

Training steps (forward and backward, 224 × 224), mean of two runs (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| mobilenet_v2 b32 | 39.46 → 38.53 | 28.35 → 27.47 | 31.90 → 29.06 |
| resnet18 b32 | 44.57 → 44.13 | 23.26 → 22.97 | 24.73 → 23.78 |
| resnext50_32x4d b16 | 59.56 → 59.68 | 35.66 → 35.59 | 38.25 → 38.02 |

Other GPUs were not measured. With fewer compute units (Intel, Mali), 512
workgroups is more than needed, but the parts only add a small merge launch.
