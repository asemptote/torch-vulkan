# Norm kernels without a division per element (M82)

Issues #161 and #75. `normgrad.slang` holds batch norm's and group norm's
kernels: the batch statistics, the backward sums, the output and the
input gradient. Each kernel walks a tensor seen as [K, O, L]. The
per-slice loops worked out each element's place with a division,
`k = i / L`. The element-wise loops did a division and a remainder,
`o = (i / L) % O`. Integer division is a long sequence of instructions
on GPUs. With the data in the L40S's large L2 cache, these loops were
partly limited by arithmetic rather than memory, and float16, whose
decode costs more than bfloat16's (M81), was slowed most.

## Change

- **Per-slice loops** (`NORMGRAD_MOMENTS`, `NORMGRAD_STATS`): a small
  `SliceWalk` holds the thread's position j within L and its offset
  (k O + o) L + j. Each step of G = 256 elements adds a fixed offset step,
  computed once from G / L and G % L. When j wraps past L, a select adds
  O L − L more.
- **Element-wise loops** (`APPLY_BN`, `APPLY_GN`, `AFFINE`): o and j are
  carried the same way, from the stride's quotient and remainder, with at
  most one wrap of o per step.

Every thread visits the same elements in the same order as before, so the
sums, and therefore the results, are the same bits.

## Tests

`test_norm_kernels_walk_every_element` (`test_nn.py`) covers slices shorter
than, equal to and longer than 256 elements (1, 7, 256, 323, 513 and 900
values), with one sample or 300. For each it runs batch norm (training
forward and backward) and group norm forward and backward against the CPU.

## Measured

L40S, main against this branch, two builds, run alternately twice; best of
five batches of 20 calls, 32 × 96 × 56 × 56 (ms):

| op | main | branch |
|---|--:|--:|
| float16 batch norm, training forward | 0.217 | 0.185 |
| float16 batch norm backward | 0.196 | 0.186 |
| bfloat16 batch norm, training forward | 0.087 | 0.078 |
| bfloat16 batch norm backward | 0.067 | 0.067 |

Training steps of torchvision models (forward and backward, 224 × 224),
best of two (ms):

| model | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 b32 | 59.23 → 58.95 | 35.19 → 35.02 | 38.70 → 38.19 |
| resnext50_32x4d b16 | 68.63 → 68.74 | 42.88 → 42.90 | 47.27 → 47.02 |
| mobilenet_v2 b32 | 49.50 → 49.15 | 42.37 → 42.00 | 51.28 → 50.03 |

These are small gains, 0.5–2.5 %, largest for float16 and for
mobilenet_v2's many small batch norms. This branch does not include M81.
M81 changes the float16 decode and this changes the indexing, so the two
gains should add up, but the combination has not been measured.
