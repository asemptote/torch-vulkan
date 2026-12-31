# M230: batch norm's statistics for short and long channels

Issue #161. The batch-norm breakdown on the HD 530 was the starting point.
Each part is timed against the GPU's bandwidth: `x.clone()` and `x * 1.5`
both move about 22 GB/s, read plus write. By that measure two kernels in
batch norm's training steps were slow.

- **Short channels:** a channel's training statistics (the forward's
  `NORMGRAD_MOMENTS`, the backward's `NORMGRAD_STATS` with FINISH) took one
  workgroup of 256 invocations, whatever the channel's length. In the last
  layers of ResNe(X)t and MobileNetV2 a channel has 49–784 values (7² to
  14² at batch 1–16). Each workgroup then spent its time in its two
  shared-memory tree reductions, of 8 barriers each, not in reading:
  - 4 × 2048 × 7²: forward statistics about 1.25 ms and the backward's
    1.57 ms, for 1.6 MB of data.
  - The whole training forward at that shape took 1.8 ms, against
    0.5 ms for evaluation.
- **Long channels:** the forward statistics read the input twice: the mean,
  then the squared deviations from it.
  - 4 × 256 × 56²: 1.22 ms, 10.5 GB/s for one read of x, half of what
    the GPU moves.
  - On the AMD test GPU: about 38 GB/s, against 55 for a sum.

## Change

**Several channels a workgroup.** `normgrad.slang`'s `NORMGRAD_MOMENTS`
and `NORMGRAD_STATS` take `LANES` threads per channel, a specialisation
constant from 16 to 256. A workgroup of 256 then covers 256 / `LANES`
channels:

- Each run of `LANES` threads walks its channel as the workgroup did
  (`SliceWalk`, with a step of `LANES`).
- `reduce_lanes` adds within each run in one tree, so a workgroup's
  barriers serve all of its channels. A workgroup's last channels may lie
  past the end: they read nothing and write nothing.
- No subgroup operations are used, so it runs on every device.
  `LANES` = 256 is the previous kernel.

The host chooses `LANES` from the channel's length, n = N H W
(`slice_lanes` in `normgrad.cpp`):

- **Intel:** about one thread per 128 values, a power of two from 16 to
  256. That gives 16 up to 2048 values, then 32, 64 and 128, and 256 from
  16384.
- **AMD:** 64 up to 512 values, then 256.
- **Elsewhere:** 256, as before, since it hasn't been measured there.

The `_PART` launches (few long channels, in parts of the batch, M88) and
the channels-last `_COLS` launches (M113) are unchanged.

**One pass, from the channel's first value.** With `ONEPASS` (a second
specialisation constant) the forward's statistics read x once:

1. Each thread keeps Welford's running mean and sum of squared deviations
   of its values.
2. The threads' results are combined in the reduction tree by Chan et
   al.'s formula: n = na + nb, d = mb − ma, m = ma + d nb / n,
   q = qa + qb + d² na nb / n.

`NORMGRAD_MOMENTS_PART` does the same for each part, and its `_MERGE`
combined parts by that formula already. One pass is the default on AMD
and Intel, two passes elsewhere.

In both forms the values are first less c, the channel's (or part's) first
value. The mean is c plus the mean of the differences, which are small
where the mean is far from 0. Measured against float64 at a mean of 1000
with a spread of 0.01 (4 × 37 × 7², the CPU's own float32 results as the
yardstick):

| | mean error | invstd error |
|---|--:|--:|
| previous kernel (sums of x, two passes) | 9.3e-5 | 3.3e-3 |
| CPU, float32 | 2.9e-5 | 3.8e-4 |
| two passes, shifted | 2.9e-5 | 3.8e-4 |
| one pass (Welford), unshifted | 6.2e-5 | 6.2e-2 |
| one pass (Welford), shifted (this change) | 2.9e-5 | 1.0e-5 |

- **Two passes, shifted:** they now match the CPU.
- **Welford unshifted:** it loses the variance at that offset, because
  its running mean is rounded at the offset's scale. That's why the shift
  is applied in both forms.
- **One pass, shifted:** the variance is better than the CPU's.

The summation order changes in every case: the threads' share of the
values (`LANES`), the shift, and one pass against two. Results are not
bit-identical with the previous kernel on any device, including the
default 256 threads elsewhere, because the shift applies there too.

## Measurements

Training forward (`native_batch_norm`, training) and the backward's
statistics (`native_batch_norm_backward`, mask (F, T, T)), ms, best of
2–3 rounds alternating old and new, float32. Old is 256 threads in two
passes, as before. New is the default.

HD 530 (Mesa, Linux):

| N, C, H, W | values a channel | forward old → new | backward stats old → new |
|---|--:|--:|--:|
| 1, 2048, 7, 7 | 49 | 1.64 → 0.59 | 1.52 → 0.48 |
| 4, 2048, 7, 7 | 196 | 1.84 → 0.56 | 1.57 → 0.54 |
| 8, 960, 7, 7 | 392 | 1.08 → 0.62 | 0.85 → 0.47 |
| 4, 1024, 14, 14 | 784 | 1.45 → 0.75 | 0.98 → 0.56 |
| 8, 384, 14, 14 | 1568 | 0.85 → 0.68 | 0.61 → 0.52 |
| 32, 2048, 7, 7 | 1568 | 4.21 → 2.71 | 2.31 → 1.23 |
| 4, 512, 28, 28 | 3136 | 1.77 → 1.40 | (see below) |
| 8, 192, 28, 28 | 6272 | 1.21 → 1.06 | 0.64 → 0.64 |
| 4, 256, 56, 56 | 12544 | 3.07 → 2.70 | 1.19 → 1.14 |
| 8, 144, 56, 56 | 25088 | 3.40 → 3.00 | 1.28 → 1.28 |
| 32, 512, 28, 28 | 25088 | 11.67 → 10.39 | 4.17 → 4.17 |
| 8, 96, 112, 112 (in parts) | 100352 | 8.92 → 7.92 | |
| 32, 64, 56, 56 (in parts) | 100352 | 6.04 → 5.44 | |

- **bfloat16:** the same picture, for example 1.89 → 0.73 and
  3.11 → 2.77.
- **Evaluation:** unchanged.
- **Thread counts:** the sweep behind the Intel rule covered 16–256
  threads at each length. 16 was best or within noise up to 1568 values,
  32–64 at 3136–6272, and 128–256 from 12544.

AMD (RDNA, Windows):

| N, C, H, W | values a channel | forward old → new | backward stats old → new |
|---|--:|--:|--:|
| 1, 2048, 7, 7 | 49 | 0.13 → 0.07 | 0.07 → 0.04 |
| 4, 2048, 7, 7 | 196 | 0.18 → 0.12 | 0.08 → 0.07 |
| 8, 960, 7, 7 | 392 | 0.13 → 0.10 | 0.07 → 0.07 |
| 4, 1024, 14, 14 | 784 | 0.20 → 0.20 | 0.11 → 0.11 |
| 4, 256, 56, 56 | 12544 | 0.75 → 0.65 | 0.38 → 0.39 |
| 8, 144, 56, 56 | 25088 | 0.87 → 0.68 | 0.44 → 0.43 |
| 32, 512, 28, 28 | 25088 | 2.91 → 2.30 | 1.40 → 1.45 |

- **Fewer threads per channel:** on AMD they help only up to about 512
  values; from 784 up, 256 was as fast or faster.
- **One pass:** it gains on long channels and is neutral on short ones.

## The backward's two speeds

On the HD 530 the backward's statistics at some shapes take 2–3 times as
long from one run to the next. 4 × 512 × 28² took 0.82 ms or 2.17 ms, and
that's what the table leaves out. It depends on where g lies relative to
x:

- **g placed 0–64K floats after x in one buffer:** 4 × 512 × 24² took
  0.68–0.75 ms at offsets of up to 64 floats and 1.8–2.0 ms from 256 up.
- **g = x itself:** always fast.

The kernel reads x and g at the same offsets, about 10 channels at a time.
This change doesn't fix that. It's a matter of how the two streams fall in
memory, and it's left for the element-wise and vectorised-load work that
follows (#161).
