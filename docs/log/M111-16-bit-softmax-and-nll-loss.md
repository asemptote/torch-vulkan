# M111: 16-bit softmax and nll_loss on the GPU

Issue #161. A profile of ResNet-18's bfloat16 training step on the L40S
(M110) showed the loss taking far more of the step than its size: for a
[32, 1000] output, `cross_entropy` is a `log_softmax` and an `nll_loss`,
and both, in 16 bits, went through `on_cpu`. That copied the logits to the
host and back. The softmax kernel (`softmax.slang`) and the loss kernel
(`loss.slang`) had float32 and float64 only, and the 16-bit softmax
backward converted both inputs to float32 and its result back (three
extra launches).

The checks were slow too. `softmax.cpp` called each op's meta kernel for
PyTorch's checks, and for these ops the meta kernels are PyTorch's Python
decompositions: about 0.4 ms of host time a call, float32 included.

Host time in a call, on this project's AMD test machine (the call
enqueued, not waited for):

| | before | after |
|---|--:|--:|
| `log_softmax`, float32 | 0.42 ms | 0.006 ms |
| `log_softmax`, bfloat16 | 1.32 ms | 0.005 ms |
| `nll_loss`, bfloat16 | 0.77 ms | 0.038 ms |

## Change

**Kernels.** `softmax.slang` and `loss.slang` gain `f16` and `bf16` on
their `T` axis, as `layernorm.slang` did (#134): the tensors are 16-bit,
read as float32 (`_store16.slang`), and the arithmetic and the reductions
are the float32 kernel's, with each result rounded once. In `loss.slang`
only the input is 16-bit: the host converts the weight (C values) to
float32, and the per-sample losses and weights are float32.

**Softmax.** Forward and backward each take one launch in 16 bits. The
backward's results are unchanged: the arithmetic is what the conversion
to float32 and back did.

**nll_loss.** The forward sums the per-sample losses and weights in
float32, then, as the CPU, rounds each sum to the 16-bit dtype before the
mean's division. The CPU sums in the 16-bit dtype itself (a cascade of
partial sums), so its "sum" and "mean" are a little less accurate; with
"none" the two agree to the bit. The backward was already on the GPU.

**Checks.** The softmax forward checks the dim as the meta kernel did
(`maybe_wrap_dim`, the same `IndexError`). The backward checks that the
gradient and the output have the same size (`checkSameSize`). The CPU's
kernel does not check this at all, and the decomposition raised a
broadcasting error, so the message differs from both; mismatched sizes
still raise.

## Accuracy

Against float64, over four shapes and dims (`test_nn.py::
test_softmax_and_nll_loss_16bit`), the largest error of each result is at
most the CPU's own, in both 16-bit dtypes: for example bfloat16
`log_softmax` of [32, 1000], 0.062 against the CPU's 0.066, and the
backward 0.119 for both.

## Results

L40S, main's build against this one's, alternated (two rounds, which
agreed to within 0.1 ms but for mobilenet_v2 in bfloat16, which varied
by 0.6 ms on main), in ms:

| | main | this change |
|---|--:|--:|
| `cross_entropy` forward and backward, [32, 1000], bfloat16 | 2.13 | 0.096 |
| the same, float16 | 2.15 | 0.096 |
| the same, float32 | 0.82 | 0.084 |
| ResNet-18 training step, batch 32, bfloat16 | 17.56 | 17.06 |
| the same, float32 | 41.56 | 41.48 |
| MobileNetV2 training step, batch 32, bfloat16 | 18.2 | 18.31 |
| the same, float32 | 29.2 | 29.1 |

The loss alone is 22 times faster in 16 bits and 10 times in float32.
In a training step most of the host time it saved overlapped the GPU's
work on the step's convolutions, so the step gains less: 0.5 ms (3 %) for
ResNet-18 in bfloat16, and nothing measurable for MobileNetV2 or in
float32. A step whose GPU work is shorter (smaller images or batches)
gains up to the 2 ms.

## Left for later

- A 16-bit softmax whose rows are long and few uses one workgroup per row,
  as in float32; attention has its own kernels.
- Other ops with Python meta kernels on the hot path: `convolution.cpp`
  calls `at::convolution` on meta tensors for its result's layout (about
  0.05 ms a call).
