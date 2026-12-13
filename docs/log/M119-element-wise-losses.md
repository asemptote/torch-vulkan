# M119: Element-wise losses in one kernel

Issue #161. `smooth_l1_loss`, `huber_loss` and
`binary_cross_entropy_with_logits` took 7 to 8.5 ms at 4M float32 values,
forward and backward, against 2.6 ms for `mse_loss`, in a survey of the
losses. `mse_loss` itself was about 50% slower in float16 and bfloat16 than
in float32.

None of the four had a vk kernel for the forward, so PyTorch's
decompositions ran it: 10 or 11 element-wise and reduction launches for the
first three, each reading and writing the whole tensor, and 4 for `mse_loss`
(7 in 16-bit, with conversions). `mse_loss_backward` was decomposed too (3
launches, 7 in 16-bit). The backward kernels of `smooth_l1_loss` and
`huber_loss` already existed.

## Change

Four binary kernel codes, in `_binary_op.slang` with the other binary
functions, compute each element's loss by the CPU's formula
(`aten/src/ATen/native/cpu/BinaryOpsKernel.cpp` and `Loss.cpp`), a being the
input and b the target:

- `MSE`: (a − b)².
- `SMOOTH_L1`: z = |a − b|; z²/(2β) where z < β, otherwise z − β/2.
- `HUBER`: z²/2 where z < δ, otherwise δ(z − δ/2).
- `BCE_WITH_LOGITS`: (1 − b)a − log σ(a), with log σ(a) = −softplus(−a)
  and softplus in its stable form (x + log1p(e^−x) for x > 0), so logits of
  ±200 give the CPU's values, not infinity or NaN.

β and δ are the kernel's scalar parameter, as for `hardtanh` and
`leaky_relu`. `ops.cpp` registers the four ops: the binary kernel (with
broadcasting and 16-bit inputs, as the other binary kernels take them),
then the mean or sum through the reduction kernels. The output's dtype and
shape are the CPU's.

`mse_loss_backward` is now the difference x − t and one binary launch,
`MSE_BACKWARD`: norm · (x − t) · grad, with norm 2/n for a mean and 2
otherwise, in the CPU kernel's order. That is how the `smooth_l1_loss` and
`huber_loss` backward kernels already worked.

`binary_cross_entropy_with_logits` with `weight` or `pos_weight` keeps the
CPU's composition of vk ops (`Loss.cpp`), since those need a third operand.
Its backward is still autograd's formula, four element-wise launches.
Fusing those would need an autograd kernel or a three-operand kernel; that
is left for later. Inputs the binary kernels don't take (integers) go to
the CPU's op only for its error message: it is defined for floating point
only. With β = 0 the smooth L1 formula is |a − b|, though
`torch.nn.functional` sends that case to `l1_loss` instead.

## Results

4M values, ms (best of 5 rounds of 5 calls), launches in brackets, main →
this change.

AMD test GPU, float32:

| | forward | forward and backward |
|---|--:|--:|
| `mse_loss` | 1.77 (4) → 1.01 (3) | 4.68 (8) → 3.21 (6) |
| `smooth_l1_loss` | 5.48 (10) → 1.02 (3) | 7.41 (13) → 3.20 (6) |
| `huber_loss` | 5.50 (10) → 1.14 (3) | 7.66 (13) → 3.22 (6) |
| `binary_cross_entropy_with_logits` | 6.51 (11) → 1.77 (3) | 10.21 (16) → 5.74 (8) |

In bfloat16 on the same GPU, a `mse_loss` training step (forward,
`backward()` and its gradient accumulation) went from 7.52 ms (16 launches)
to 2.24 (8): faster than float32 now, as a 16-bit tensor should be.

Intel HD 530, forward and backward:

| | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| `mse_loss` | 15.28 (8) → 10.06 (6) | 24.60 (15) → 10.44 (7) | 27.41 (15) → 14.91 (7) |
| `smooth_l1_loss` | 24.90 (13) → 10.25 (6) | 28.86 (16) → 10.73 (7) | 32.69 (16) → 15.18 (7) |
| `huber_loss` | 23.86 (13) → 10.18 (6) | 27.76 (16) → 10.65 (7) | 31.61 (16) → 15.10 (7) |
| `binary_cross_entropy_with_logits` | 44.60 (16) → 24.85 (8) | 46.18 (17) → 25.65 (9) | 57.17 (17) → 31.65 (9) |

A mean of 4M values is two reduction launches, so the forward takes 3
launches at this size (4 in 16-bit: the reduction's 16-bit result is
copied after its last pass, M117). `binary_cross_entropy_with_logits` with
`pos_weight` is unchanged. The L40S timing is a follow-up for when the
cluster is reachable again.

## Tests

`test_elementwise_losses_in_one_kernel` compares values and the input's
gradient with the CPU's for the four losses (β = 0.7 and 0; δ = 1.3; BCE
with and without weights, including logits of ±200 and ±0) in float32,
bfloat16 and float16, for mean, sum and no reduction, and with a broadcast
target. A mean or sum without weights must take 2 launches at that size.
