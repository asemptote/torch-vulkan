# M231: batch norm's element-wise launches

Issue #161, after M230. Batch norm's other launches are element-wise, all
in `normgrad.slang`:

- the forward's output, `NORMGRAD_AFFINE`: x a[c] + b[c];
- the backward's input gradient, `NORMGRAD_APPLY_BN`;
- group norm's input gradient, `NORMGRAD_APPLY_GN`.

On the HD 530 they ran well below the GPU's bandwidth. The evaluation
forward, which is the coefficients' launch plus the affine, took 1.82 ms at
4 × 256 × 56². `x * 1.5`, the same reads and writes, takes 1.42 ms. At
8 × 96 × 112² the same comparison was 5.27 ms against 3.54.

Each thread finds its first element's channel o and position j with a
division by L and a remainder by O, and the rest's by steps (M82). The
launches had a thread for each element (`(n + 255) / 256` workgroups), so
every element paid for the divisions. On Intel GPUs an integer division
takes tens of instructions.

## Change

The host launches about one thread for each `per` elements
(`elementwise_groups` in `normgrad.cpp`), and the kernel's grid loop takes
the rest. `per` is 8 on Intel and 1 elsewhere. `TORCH_VK_NORM_PER=n` forces
n. Each element's arithmetic is unchanged, so the results are the same
bits whatever `per`. A new test runs batch norm (training and evaluation,
forward and backward) and group norm's backward with 1, 3, 8 and 16
elements a thread and compares the results bit for bit.

## Measurements

The best of 2 rounds, ms, float32 (bfloat16 in brackets where it differs
in kind), by elements a thread, 1 → 8.

HD 530:

| N, C, H, W | evaluation forward | backward, evaluation (apply only) | backward, training | `x * 1.5` |
|---|--:|--:|--:|--:|
| 4, 256, 56, 56 | 1.82 → 1.24 | 1.80 → 1.27 | 3.21 → 2.72 | 1.42 |
| 8, 96, 112, 112 | 5.27 → 3.40 | 5.15 → 3.34 | 9.05 → 7.74 | 3.54 |
| 8, 144, 56, 56 | 2.05 → 1.37 | 2.02 → 1.39 | 3.53 → 3.01 | 1.60 |
| 32, 512, 28, 28 | 7.12 → 4.51 (7.63 → 4.96) | 6.92 → 4.40 | 12.11 → 10.27 (11.52 → 8.98) | 4.60 |
| 4, 64, 56, 56 | 0.61 → 0.58 | 0.56 → 0.63 | 0.77 → 0.68 | 0.53 |
| 4, 1024, 14, 14 | 0.68 → 0.58 | 0.69 → 0.74 | 1.44 → 1.30 | 0.61 |

The affine now runs a little faster than `x * 1.5`, and the training
backward's apply at about 25 GB/s for its two reads and one write, as
`x + g` does. The small shapes, near the launch floor of about 0.5 ms,
are within noise. 16 elements a thread was within a few per cent of 8, and
4 about 5–10 % slower.

On the AMD test GPU one element a thread was already at `x * 1.5`'s speed
for float32: 0.41 against 0.41 ms at 4 × 256 × 56², 1.18 against 1.20 at
8 × 96 × 112². More elements a thread made it up to 8 % slower (1.52 →
1.74 ms at 32 × 512 × 28²). bfloat16 was a little faster with 2 in the
evaluation forward but not in the training backward, and the runs were
noisy, so AMD keeps 1.

## Vector loads

The plan was to try vector loads next, 4 elements a thread as one 16-byte
load. With 8 elements a thread both launches already run at what the
HD 530 moves for the same traffic (`x * 1.5`, `x + g`), and AMD's run at
`x * 1.5`'s speed with one. So there is nothing measurable left for vector
loads here, and they are not added.
