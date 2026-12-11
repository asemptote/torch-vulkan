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

AMD Radeon integrated GPU (Windows), RMSNorm as above, the fastest of 5
blocks of 20 calls, ms, against M152's three kernels (the same build, the
merge turned off):

| | eager | M152 (3 kernels) | one kernel |
|---|--:|--:|--:|
| float32 4096 × 4096, forward | 8.10 | 5.05 | 4.90 |
| float32 16384 × 1024, forward | 8.28 | 5.14 | 4.72 |
| bfloat16 4096 × 4096, forward | 5.16 | 4.98 | 4.62 |
| float32 4096 × 4096, forward and backward | 34.6 | 23.9 | 23.9 |

The gain is small on this GPU because it saves little memory traffic: both
versions read `x` twice and write `y` once, the second read here coming from
memory (its cache holds few of the rows in flight), and what goes is two launches and
the row values' writes and reads. A GPU whose cache holds the rows in flight
reads `x` once; that is unmeasured (the cluster was unreachable). Training
does not change: the forward was not the slow part of the step.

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
