# M154: Mean's backward in the fused kernels

#28. In the backward graphs AOTAutograd makes, `mean`'s gradient is
`expand(g, shape) / n`: the rows' gradient expanded to the input's shape,
then divided. The expand is a non-contiguous tensor, which the fused
kernels cannot read, so the division was not fusible and ended the run: a
kernel of its own, reading and writing a full tensor.

## Change

An operand of an element-wise op that is `aten.expand` of a tensor the
kernel can broadcast (contiguous, its non-1 dims a block of the op's
dims: a row's values, a bias) is now read as that tensor, in broadcast
mode (M151's mode 2), as a bias is. An expand of a value from before a
run does not end the run: it moves before it. Once its readers are fused,
an expand nothing reads is erased.

(This is what remains of the first version of this change, which also
extended M153's normalisation kernel; M153 did not merge, see #227.)

## Measurements

AMD iGPU (Windows), float32, 4096 x 4096, training step (forward and
backward), ms; the three variants compiled side by side in one process
(main: expands not read as rows) and timed in turns, best of 5 rounds, two
runs:

| | eager | main | this |
|--|--:|--:|--:|
| `tanh(x).mean(-1, keepdim=True)` | 9.31–9.37 | 8.64–8.78 | 7.83–7.87 |
| RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`) | 34.1–36.6 | 19.9–20.1 | 19.4–19.6 |

The division no longer costs a pass over memory of its own: 10% of the
mean's training step, 3% of RMSNorm's, whose backward has more ops besides.

On Intel GPUs backend "vk" runs the graph's ops eagerly by default (M198),
so this applies there only with `TORCH_VK_FUSION=1`.

## Limits

Expands whose source is not broadcastable as one block of dims (an expand
that also adds middle dims) stay unfused, and end the run as before.
