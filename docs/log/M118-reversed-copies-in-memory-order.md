# M118: Reversed copies in memory order

Issue #161. On the AMD test GPU, a small ResNet-18 training step (batch 8,
112 × 112, bfloat16) took 199 ms channels last against 79 ms contiguous.
Most of the gap was one op: the input gradient of the 3 × 3 convolutions
with 512 channels at 4 × 4, at 33.5 ms channels last against 3.9 ms
contiguous.

## Cause

The input gradient is a transposed convolution. `conv_transpose_forward`
flips the weight [Ci, Co, 3, 3] with its first two dims swapped.
`flip` (`copy_reversed`) allocates its result laid out as its input, and for a
channels-last weight that transposed view has strides (1, 4608, 1536, 512).
`copy_reversed` merged dims in PyTorch's dim order, as `plan_operands` did
before M115, so the innermost dim it gave the kernel was W, 512 elements
apart. Every write of the 2.4 million-element copy went to its own cache
line: 32.6 ms of the 33.5. Contiguous weights fared better but not well:
the transposed view of a contiguous weight has strides (9, 4608, 3, 1), so
its flip ran in an order that wasn't memory order either (4.4 ms).

## Change

`strided.h` gains `merge_in_memory_order`, M115's sort of the dims by
operand 0's stride (largest outermost) before merging, which `plan_operands`
now calls. `copy_reversed` uses it as well. A flip, like an element-wise
copy, can take its elements in any order.

## Results

AMD test GPU, ms:

| | before | after |
|---|--:|--:|
| flip of a transposed [512, 512, 3, 3] float32 weight, contiguous | 4.37 | 0.34 |
| the same, channels last | 49.9 | 0.45 |
| bfloat16 input gradient, 512 channels at 4 × 4, batch 8, channels last | 33.5 | 2.5 |
| the same, 256 channels at 7 × 7 | 5.5 | 1.8 |
| small ResNet-18 training step, channels last | 199 | 93 |
| the same, contiguous | 81 | 79 |

The rest of the channels-last gap (93 against 79 ms) is mostly batch norm
(M114, #225) and pooling (M116), which this branch does not include.

## Tests

`test_flip_many_dims` gains a channels-last weight transposed and flipped,
as the convolution flips one, and a flip of an 8-dim permutation. Values
and strides must be the CPU's.
