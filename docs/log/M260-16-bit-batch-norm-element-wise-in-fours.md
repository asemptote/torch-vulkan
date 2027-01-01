# M260: 16-bit batch norm's element-wise launches in fours

Issue #161. On the HD 530, bfloat16 batch norm took as long as float32
although it moves half the bytes. At 8 × 144 × 56², bfloat16's forward took
2.49 ms and float32's 2.59. The GPU's timestamps showed why (8 × 96 × 112²,
each kernel timed alone):

| launch | float32 | bfloat16 |
|---|--:|--:|
| output, `NORMGRAD_AFFINE` | 3.28 ms, 23.5 GB/s | 3.63 ms, 10.6 GB/s |
| input gradient, `NORMGRAD_APPLY_BN` | 4.50 ms, 25.7 GB/s | 4.36 ms, 13.2 GB/s |
| forward statistics, `NORMGRAD_MOMENTS` | 2.64 ms, 14.6 GB/s | 2.68 ms, 7.2 GB/s |
| backward sums, `NORMGRAD_STATS` | 3.10 ms, 24.8 GB/s | 2.52 ms, 15.3 GB/s |

float32's element-wise launches run at the bandwidth `x + y` gets (M231).
The 16-bit ones read and write one 2-byte value per access and run at
float32's element rate. The vectorised 16-bit `x + y` (`binary_bf16v`,
M243) moves the same bytes at 26 GB/s.

Fusing the forward's three launches and the backward's two for small
planes was the first plan. It would save little: a small launch costs
about 22 µs, so fusing saves about 2 ms of MobileNetV2's 104 ms of float32
batch norm (batch 8). Sweeping the existing settings (`TORCH_VK_NORM_LANES`
16, 64, 256; `TORCH_VK_NORM_ONEPASS` 0, 1; `TORCH_VK_NORM_PER` 1, 2, 8)
found main's defaults best for every small plane.

## Change

`normgrad.slang`'s element-wise launches get a new spec constant, `VEC`:
`NORMGRAD_AFFINE`, `NORMGRAD_APPLY_BN` and `NORMGRAD_APPLY_GN`, which
cover batch norm's output and input gradient and group norm's. With `VEC`,
the f16 and bf16 kernels take four contiguous values per access, as
`vector<S16, 4>`. The grid loop then counts groups of four, and L counts
them too.

The host (`normgrad.cpp`'s `elementwise4`) sets `VEC` when x is 16-bit,
each channel's run L is a multiple of 4, and x, g and out are 8-byte
aligned. A multiple of 4 keeps each four in one channel. This covers every
plane of 112², 56², 28² and 14² (L = 12544 … 196). Not 7² (L = 49).
`TORCH_VK_VEC16` switches it as it switches M243's kernels: on by default
on Intel, `1` or `0` turns it on or off everywhere. `TORCH_VK_NORM_PER`
then counts groups of four. Two and four groups a thread were within 2 %
of the default eight.

Each value's arithmetic is the one-value loop's, in the same order. On the
HD 530 the results are the same bits as `TORCH_VK_VEC16=0`, NaN included.
Forced on the AMD test GPU, a float16 output that is NaN (from an infinite
input) can come out with the other sign: which NaN operand a sum or product
passes on is the compiler's choice there. Every other value matches.

A new test, `test_norm_16bit_vectors_bit_identical`, runs batch norm in
float16 and bfloat16 with 16-bit and float32 parameters. It covers training
and evaluation, the output and all three gradients, plus group norm forward
and backward. Planes with L a multiple of 4 and not, aligned and unaligned
inputs (2 bytes past an 8-byte boundary) and infinite inputs are all
included. It compares `TORCH_VK_VEC16=1` against `0` bit for bit, NaN as
NaN, and counts the four-value launches of each op in the trace.

## Measurements

HD 530 (Mesa), bfloat16, branch 82136c0 built at 15:25, in one build with
`TORCH_VK_VEC16=0` against the default. The best of 2 rounds, ms, each op
timed unsynchronised over 200 calls. Weight, bias and running statistics
are bfloat16.

| N, C, H, W | forward | backward |
|---|--:|--:|
| 8, 960, 7, 7 (L = 49: unchanged) | 0.285 → 0.280 | 0.293 → 0.291 |
| 8, 576, 14, 14 | 0.563 → 0.369 | 0.600 → 0.388 |
| 8, 384, 14, 14 | 0.395 → 0.267 | 0.414 → 0.285 |
| 8, 192, 28, 28 | 0.760 → 0.503 | 0.804 → 0.512 |
| 8, 144, 56, 56 | 2.315 → 1.692 | 2.564 → 1.966 |

MobileNetV2 training step, bfloat16, batch 8, 224², alternating builds.
Before is main 0a8f20f; after is the branch. Three rounds each:

| | main | branch |
|---|--:|--:|
| step | 625.6, 625.6, 625.3 ms | 607.6, 607.4, 608.3 ms |
| batch norm forward (step's ops replayed) | 46.1, 41.9, 41.9 ms | 34.2, 33.5, 33.8 ms |
| batch norm backward | 44.5, 45.3, 45.0 ms | 40.2, 35.3, 35.7 ms |

Batch norm goes from about 87 to 69 ms (−21 %), and the step from 625.5
to 607.6 ms (−2.9 %). float32 is unchanged: its kernels are the same.

## Next

M261 reads the 16-bit statistics launches (`NORMGRAD_MOMENTS`,
`NORMGRAD_STATS`) four values a step as well. Their sums then add in
another order, so M261 checks them against float64 rather than bit for
bit. Planes of 7² (L = 49) stay one value a thread.
