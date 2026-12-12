# M115: Element-wise dims in memory order

Issues #161 and #75. M113 found channels-last ResNet training about 5 times
as slow as contiguous on the L40S. M114 fixed batch norm. The element-wise
ops were the other large part. On the AMD test GPU, a bfloat16
[8, 64, 56, 56] `add` on two channels-last tensors took 1.14 ms against
0.33 contiguous; `threshold_backward` (ReLU's gradient) took 1.08 against
0.28; `relu` 0.57 against 0.22. At [8, 256, 28, 28] in float32, `add`
took 3.4 ms against 0.35.

## Cause

`plan_operands` (`strided.h`), which plans every element-wise launch and
`copy_`, merged dims in PyTorch's dim order, innermost first. A
channels-last [N, C, H, W] has strides (H W C, 1, W C, C). W and H merged,
then C (stride 1) could not follow them, nor N follow C. That gave three
strided dims, whose index arithmetic and scattered accesses the kernels
paid for each element. Operands that are all channels last are one dense
block of memory.

## Change

`plan_operands` takes the dims in the output's memory order, largest
stride outermost, as PyTorch's TensorIterator does. Each element of an
element-wise op or copy is independent, so any order is correct. Operands
laid out like the output then merge to one dim, as contiguous ones always
did, for channels last, channels last 3-D or any permutation. Operands laid
out differently keep their own strides in the same plan. A contiguous
output keeps the old path unchanged. Reductions, which plan with
`merge_dims` directly, are untouched.

## Results

AMD test GPU, ms (10 launches at a time, best of 7):

| | contiguous | channels last, before | channels last, after |
|---|--:|--:|--:|
| bf16 [8, 64, 56, 56] `add` | 0.27–0.33 | 1.14 | 0.35 |
| bf16 [8, 64, 56, 56] `threshold_backward` | 0.26–0.28 | 1.08 | 0.43 |
| bf16 [8, 64, 56, 56] `relu` | 0.20–0.22 | 0.57 | 0.28 |
| bf16 [8, 256, 28, 28] `add` | 0.28–0.45 | 1.46 | 0.33 |
| f32 [8, 256, 28, 28] `add` | 0.31–0.35 | 3.41 | 0.31 |
| f32 [8, 256, 28, 28] in-place `add_` | 0.31 | 2.77 | 0.29 |

(Contiguous: the range over the two runs, before and after, which did not
change it.)

## Tests

`test_dims_in_memory_order`: add, mul, `threshold_backward`, relu and
in-place add, in float32 and bfloat16. The layouts are channels last,
channels last 3-D, an arbitrary permutation, mixed (one operand channels
last, one contiguous) and a broadcast. Values must match the CPU's
exactly, and strides must match the CPU's except for the mixed layout,
where vk's output is channels last and the CPU's contiguous (a choice of
output allocation that this change doesn't touch).

The full `tests/python` suite passes on the AMD test GPU (2833 passed, 172
skipped).
