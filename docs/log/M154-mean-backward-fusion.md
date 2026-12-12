# Mean's backward in the fused kernels (M154)

Issue #28, after M153 (a normalisation in one kernel). In the backward
graphs AOTAutograd makes, `mean`'s gradient is `expand(g, shape) / n`: the
rows' gradient expanded to the input's shape, then divided. The expand made
a non-contiguous tensor, so the division was not fusible and ended the run:
RMSNorm's backward was four fused kernels, the division and a sum.

## Change

- **Expands are read as what they expand.** An operand of an element-wise
  op that is `aten.expand` of a tensor the kernel can broadcast (contiguous,
  its non-1 dims a block of the op's: a row's values) is read as that
  tensor in broadcast mode, as a bias is. An expand between a run's ops
  does not end the run (it moves before it), and once its readers are fused
  it is erased.
- **The tail may read other rows' values.** In `fused_norm` (M153) the ops
  between the passes read the reduced value and constants; they may now
  also read tensors with one value per row (RMSNorm's backward reads the
  forward's `rsqrt`), loaded once per row.
- **The second pass may read the first's values.** It then runs the first
  pass's ops again on each element, rather than the kernel storing and
  reading them: RMSNorm's backward adds `grad * w * rstd`, a product of the
  first pass, to the second's result. The program is laid out as the tail,
  the first pass's ops, the second's, so the second pass is one range
  starting at the first's ops.
- **Only the tail values the second pass reads keep their registers**, so
  RMSNorm's backward fits the 16 registers.

RMSNorm's backward is now two fused kernels and the weight's gradient sum
(over rows, which stays the reduction kernel): the products, then
`fused_norm` for the row sums, the tail and the input's gradient.

## Measurements

AMD Radeon integrated GPU (Windows), float32, ms; variants compiled side by
side in one process and timed in turns, the best of 5 rounds:

| training step, x 4096 × 4096 | eager | M152 | M153 | this |
|---|--:|--:|--:|--:|
| `tanh(x).mean(-1, keepdim=True)` | 7.66 | 7.32 | 7.32 | 6.68 |
| RMSNorm | 34.7 | 24.2 | 24.3 | 24.0 |

(For the mean alone M152 and M153 are the same: there is nothing after the
reduction to merge; the column is the build without expands read as rows.)

The division no longer costs a pass of its own, but in RMSNorm's backward
that pass was a small part: the backward's twelve or so interpreted ops per
element cost more than its memory traffic (M151's register traffic), and
the second pass now computes two of them again. The gain is in kernels and
memory, not yet in time, on this GPU.

## Limits

- Expands whose source is not broadcastable as a block of dims (an expand
  that also reorders or adds middle dims) stay unfused.
- Hand-written layer norm (mean, then variance of the centred values) and
  softmax (maximum, then sum) need two reductions in one kernel. They are
  not done: `F.layer_norm`, `nn.LayerNorm` and `F.softmax` reach the pass
  as `native_layer_norm` and `_softmax`, which are one kernel each already,
  forward and backward, so only models that write them as ops would gain.
