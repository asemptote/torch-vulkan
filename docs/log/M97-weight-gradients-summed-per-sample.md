# 16-bit weight gradients from the rows, summed per sample (M97)

Issue #161, under convolution. Since M91, a 16-bit ungrouped 2-D
convolution's weight gradient has been computed from conv_forward's rows
[C K, N L] (im2col.slang), as one product with g:

  gw^T [C K, Co] = rows [C K, N L] @ g^T [N L, Co]

g is [N, Co, L], so g^T needed a transposing copy. The product, with a
long k (N L) and a small output, then ran as split-k pieces.

## Change

The weight gradient is a sum over samples:

  gw [Co, C K] = sum_n g[n] [Co, L] @ rows[:, n L : (n + 1) L]^T

`coop_bmm_sum` (M94) computes exactly this on cooperative matrices. g is
read in place, each sample's rows are a strided view (the rows transposed
by their strides), and the batch becomes split-k pieces. All of them are
summed in float32 by `splitk.slang` and rounded once. That makes the result
as accurate as the single product, with the same bits from run to run.

It needs L (the output positions per sample) to be a multiple of 8, so
that each sample's rows start 16-byte aligned for `gemmcm.slang`'s staged
loads. At 14 × 14 and 7 × 7 (L = 196 and 49), the value-by-value loads ran
1.7–5.5× slower than the old route: 0.22 → 0.37 ms and 0.18 → 1.04 ms.
Those layers keep the old route. `TORCH_VK_GW_ROWS_SUM=0` turns this off,
for comparisons.

## Tests

`test_conv_backward_16bit_cooperative_matrices` gains two cases whose
output positions are multiples of 8: 16 × 16 at stride 1, and 16 × 24 at
stride 2. Each gradient must be within half an ulp at the sum's magnitude
of float64's. On the L40S the full suite passes: 2581 passed, 26 skipped.

## Measured

L40S, one build, `TORCH_VK_GW_ROWS_SUM=0` against the default, alternately.
ResNet-18's layers at batch 32, bfloat16, weight gradient, ms:

| layer | old | new |
|---|--:|--:|
| 64 → 64, 3 × 3 at 56² | 0.71 | 0.52 |
| 64 → 128, 3 × 3 stride 2 at 56² | 0.19 | 0.12 |
| 128 → 128, 3 × 3 at 28² | 0.31 | 0.20 |
| 128 → 256, 3 × 3 stride 2 at 28² | 0.17 | 0.17 (L = 196, not taken) |

Training steps, mean of two runs, ms:

| model | dtype | old | new |
|---|---|--:|--:|
| resnet18 b32 | bfloat16 | 19.69 | 17.93 |
| | float16 | 20.40 | 18.67 |
| resnext50_32x4d b16 | bfloat16 | 28.26 | 27.84 |
| | float16 | 30.50 | 30.16 |
| mobilenet_v2 b32 | bfloat16 | 21.57 | 21.01 |
| | float16 | 23.23 | 22.71 |

float32 keeps the old route: M91's rows route applies to float32 only at
strides above 1, and a bmm-and-sum would need the per-sample results in
memory (M94's size limit).

Padding each sample's rows to a multiple of 8, so that every sample starts
aligned and the route applies at any `L`, made the small layers slower, not
faster: 256 → 512 stride 2 at 14² went 0.13 → 0.47 ms and 512 → 512 at 7²
0.18 → 1.06 ms, and ResNet-18 bfloat16 training 19.7 → 21.1 ms. The cost at
small `L` is the per-sample split itself (each sample adds only `L` ≤ 196 to
the reduction, and the partials for every sample must be summed), not
misaligned loads, so the route keeps `L % 8 == 0` and stays off for most
14² and 7² layers, where one `mm` over all samples is faster.
