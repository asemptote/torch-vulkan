# Normalisations fused into one kernel (M153)

Issue #28, after M152 (`backend="vk"` fuses a reduction into the
element-wise run before it). RMSNorm as Hugging Face's LLaMA writes it,

    x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

was still three kernels after M152: the squares and their mean; `+ eps`
and `rsqrt` over the (rows, 1) values; the two products. The second and
third each go through memory for the row values and read `x` again.

## Change

When a run ending in a reduction (M152) is followed by a run over the
reduced shape that reads only the reduced value and constants (the
"tail": `+ eps`, `rsqrt`; it may be absent) and then by a run over the
first run's shape (`x * rstd * w`), the three become one call of
`torch_vulkan::fused_norm` (`csrc/fusion.cpp`, `shaders/fused_norm.slang`).

- **Two passes over each row.** One workgroup takes a row at a time. The
  first pass runs the first run's ops on each element and reduces, as
  `fused_reduce`; the row's result goes to a register no op overwrites.
  Every thread then runs the tail's ops once, and the second pass runs the
  last run's ops on each element and stores their outputs. The second pass
  reads the row again: from the cache if the rows in flight fit in it, from
  memory otherwise.
- **One program, three ranges of ops.** The pass writes the three runs as
  one program (`_fused.slang`): the first run's ops, the tail's, the last
  run's, with the two indices between them. Inputs are marked with the
  passes that read them (a weight only the second pass reads is not loaded
  in the first), and outputs with the pass that stores them, or as a row's
  value: a tail value or the reduced value used outside the kernel, such as
  the `rsqrt` the backward needs, is stored once per row. The kernel goes
  through its three steps in a loop around one call of the interpreter, so
  it has one copy of it, not three.
- **What does not merge.** The last run may not read a value of the first
  run other than through the reduction (layer norm written as ops reads
  the centred values in both passes; it keeps M152's fusion). A reduction
  without `keepdim` (the ops after it see another shape), and nodes before
  the merged kernel's place that read one of its values, also keep the
  runs apart.

## Measurements

RMSNorm as above, ms, the three builds compiled side by side in one process
and timed in turns, the best of 5 rounds (M152's three kernels: the same
build with the merge turned off). Forward, then forward and backward.

AMD Radeon integrated GPU (Windows):

| | eager | M152 (3 kernels) | one kernel |
|---|--:|--:|--:|
| float32 4096 × 4096 | 8.12 / 34.4 | 6.07 / 27.4 | 6.42 / 27.8 |
| float32 16384 × 1024 | 8.32 / 34.8 | 6.54 / 28.3 | 6.33 / 28.4 |
| bfloat16 4096 × 4096 | 5.24 / 20.6 | 5.87 / 23.3 | 5.90 / 23.6 |

Intel HD Graphics 530 (Linux, Mesa):

| | eager | M152 (3 kernels) | one kernel |
|---|--:|--:|--:|
| float32 4096 × 4096 | 36.6 / 122 | 133 / 530 | 135 / 540 |
| float32 16384 × 1024 | 41.6 / 133 | 135 / 534 | 142 / 549 |
| bfloat16 4096 × 4096 | 38.5 / 126 | 164 / 636 | 158 / 638 |

On the AMD GPU the one kernel is within a few per cent of M152's three,
faster for short rows and slower for long ones: both read `x` twice and
write `y` once (this GPU's cache holds few of the rows in flight), so what
goes is two launches and the row values' writes and reads. A GPU whose
cache holds the rows in flight would read `x` once; that is unmeasured.

On the Intel GPU every fused kernel runs three to five times slower than
eager, with or without this change (GPT-2's GELU, 2048 × 3072 float32: 118
ms fused against 32 eager, forward). The interpreter's registers are an
array indexed by numbers from the program, which Intel's compiler appears
to keep in scratch memory; M151's measurements were on AMD and NVIDIA only.

When M153 was first written (before the correctly rounded `exp`, `log`
and `tanh` of M141-M147 joined the shared op switches) the AMD figures were
lower and the one kernel was ahead throughout: forward 4.90 against 5.05 ms
(4096 × 4096), 4.72 against 5.14 (16384 × 1024), 4.62 against 4.98
(bfloat16). Every fused kernel there has slowed since (M152's reduction
of squares alone: 1.38 ms then, 2.14 now), the two-pass kernel more; the
larger switches are the likely cause, not yet confirmed.

The first version ran the tail's ops for every element of the second pass,
to keep one loop: RMSNorm's forward took 7.5 ms against M152's 5.0, since
`rsqrt` per element costs more than the pass saves. Running them once per
row fixed that. Two inlined copies of the interpreter instead of one call
in a loop measured the same (7.4 against 7.5 ms, with the tail per element).

## Limits

- One reduction per kernel: layer norm (mean, then variance) and softmax
  (maximum, then sum) need two.
- The backward of a normalisation is not one kernel: its reductions
  include the weight's gradient, summed over rows, not within one, and
  `mean`'s backward (`expand`, then `div`) is not element-wise to the pass.
- Rows are one workgroup each, as in M152, so a reduction with fewer than
  32 rows stays separate.
