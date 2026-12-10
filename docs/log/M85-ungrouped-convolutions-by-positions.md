# Batched ungrouped convolutions in the positions layout (M85)

Issue #161, under convolution. Where no direct kernel applies (on NVIDIA
and AMD, every ungrouped convolution), `conv_forward` copies the input's
patches into rows and multiplies by the weight. Two layouts were in use:

- ungrouped convolutions had one block of rows per sample, [N, C K, L],
  and a batched product, W [Co, C K] × rows[n] [C K, L] for each n, so
  the output came out as [N, Co, L] without a transposing copy;
- grouped convolutions with a batch had used the positions layout since
  M74: one [C K, N L] block, one product per group, then
  [G, Co/G, N, L] → [N, Co, L].

On the L40S, breaking `conv_forward` into its steps for ResNet-18's layers
at batch 32 showed the per-sample product was most of the time. For
64 → 64 channels at 56 × 56 in float32, the 32 products of
[64, 576] × [576, 3136] took 1.47 ms. One product of [64, 576] ×
[576, 100352] took 0.67 ms, and the output's transposing copy 0.05 ms.
The copy into rows costs the same in either layout.

## Change

Batched ungrouped convolutions now take the positions layout, as grouped
ones do (`if (groups == 1 || N == 1)` became `if (N == 1)`). One sample
keeps the per-sample rows, which for one sample is the same thing without
the copy. The bias stays the product's beta, so the result is rounded once
and 16-bit products still run on cooperative matrices.

The input gradient of a convolution is a transposed convolution, which
calls `conv_forward`, so it gains too.

## Tests

The convolution tests cover groups = 1 with batches, with and without
bias, in float32, the 16-bit types, integers and float64, against the
CPU. On the L40S the full suite passes: 2368 passed, 26 skipped.

## Measured

L40S, main against this branch, two builds run alternately twice. 3 × 3
convolutions of ResNet-18's shapes at batch 32 (ms):

| layer | float32 forward | float32 input gradient | bfloat16 forward | bfloat16 input gradient |
|---|--:|--:|--:|--:|
| 64 → 64, 56 × 56 | 1.99 → 1.25 | 2.00 → 1.27 | 0.95 → 0.61 | 0.96 → 0.62 |
| 128 → 128, 28 × 28 | 1.07 → 0.71 | 1.08 → 0.72 | 0.43 → 0.35 | 0.45 → 0.36 |
| 256 → 256, 14 × 14 | 0.67 → 0.56 | 0.70 → 0.59 | 0.32 → 0.28 | 0.34 → 0.30 |
| 512 → 512, 7 × 7 | 0.54 → 0.50 | 0.60 → 0.55 | 0.24 → 0.20 | 0.29 → 0.25 |

Training steps (forward and backward, 224 × 224), best of two (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 b32 | 59.19 → 49.03 | 35.18 → 30.47 | 36.78 → 32.07 |
| resnext50_32x4d b16 | 68.55 → 65.35 | 42.89 → 40.30 | 45.43 → 42.71 |
| mobilenet_v2 b32 | 49.52 → 48.30 | 42.40 → 41.00 | 46.28 → 44.87 |

ResNet-18 is 13–17 % faster. Its convolutions are all ungrouped and
large. These numbers do not include M84's split-k change, which speeds up
the weight gradients; the two touch different products.

Other GPUs were not measured. Intel's and Mali's direct kernel
(`conv4s`), where it applies, comes before this route and is unchanged.
