# M252: Backend "vk" against eager, after the row programs

#28. M198 found `torch.compile(backend="vk")` much slower than eager on
the Intel HD 530: GPT-2's GELU forward 117 ms compiled against 32 ms
eager, RMSNorm's 124 against 37. M250 (the fused kernels specialised by
vkcore), its parse-once follow-up and M251 (row programs, on by default
on Intel and AMD) were the fixes. This note measures the cases again,
adds softmax, layer norm and two training steps, and parks what is left
of #28 with estimates.

## How

Main at #335 (38eb4c3), built on each machine just before. Each case is
one process that compiles the function (or model) and times eager and
compiled in turns: two calls each first (the compiled side's first call
compiles), then five rounds of both, the figure being the median of the
rounds, in ms.

- The element-wise cases are written out as their models write them:
  GPT-2's tanh GELU over 2048 x 3072, and RMSNorm, softmax and layer
  norm over 4096 x 4096, with a weight; forward without grad, and
  forward and backward as one training step's share.
- The training steps are ResNet-18 and MobileNetV2 as torchvision
  defines them (written out, without weights), batch 8 at 224 x 224,
  float32: forward, cross-entropy, backward and an SGD step with
  momentum.
- The HD 530 (Mesa, Linux): each case alone on the GPU, with no build
  running; the 1-minute load was 0.5 to 3.0 at the start of each.
- The AMD iGPU (680M, Windows): each case alone on the GPU with no
  build running and the CPU 0 to 19% busy.

## Results

| ms, eager -> compiled | HD 530 forward | HD 530 forward + backward | AMD forward | AMD forward + backward |
|---|--:|--:|--:|--:|
| GELU, float32 | 30.9 -> 13.0 (2.38x) | 67.6 -> 21.0 (3.22x) | 7.84 -> 1.58 (4.95x) | 19.7 -> 4.72 (4.17x) |
| GELU, bfloat16 | 21.9 -> 13.2 (1.66x) | 43.4 -> 19.8 (2.20x) | 5.74 -> 1.59 (3.60x) | 13.0 -> 3.44 (3.78x) |
| RMSNorm, float32 | 36.5 -> 6.81 (5.37x) | 132 -> 49.1 (2.69x) | 8.21 -> 3.56 (2.30x) | 36.2 -> 17.8 (2.03x) |
| RMSNorm, bfloat16 | 36.2 -> 9.28 (3.90x) | 125 -> 48.2 (2.60x) | 5.24 -> 1.95 (2.70x) | 21.9 -> 10.2 (2.15x) |
| softmax, float32 | 63.7 -> 34.0 (1.87x) | 223 -> 124 (1.80x) | 11.4 -> 5.82 (1.95x) | 52.7 -> 31.9 (1.65x) |
| softmax, bfloat16 | 62.7 -> 35.7 (1.75x) | 205 -> 121 (1.69x) | 9.03 -> 5.33 (1.69x) | 36.1 -> 21.8 (1.66x) |
| layer norm, float32 | 45.5 -> 19.9 (2.28x) | 167 -> 82.2 (2.04x) | 10.6 -> 4.43 (2.39x) | 48.2 -> 23.9 (2.01x) |

| ms, eager -> compiled, a training step | HD 530 | AMD |
|---|--:|--:|
| ResNet-18 | 896 -> 891 (1.01x) | 185.0 -> 184.6 (1.00x) |
| MobileNetV2 | 374 -> 379 (0.99x) | 109.7 -> 110.1 (1.00x) |

So once a graph is compiled, backend "vk" is not slower than eager
anywhere measured: from 1.7 to 5.4 times faster where element-wise work
dominates, and level (within 1.4%) on the convolutional networks, whose
time is in convolutions and batch norm, which the fusion does not
change.

The first calls, compiling included, still cost more compiled than
eager: the first two training steps took 3.0 to 5.1 s compiled against
1.3 to 2.1 s eagerly, and the element-wise cases' first two calls 0.3
to 1.6 s against 0.04 to 0.9 s (eager's first calls build its own
kernels' pipelines). Most of the compiled side is AOTAutograd's tracing
and partitioning, once a process; the fused kernels' pipelines take
7 to 14 ms each since M250's follow-up.

## What is left of #28, parked

Neither is worth its cost now; with each, the estimate that decided it.

(a) Batch norm and ReLU in convolutional networks' training graphs.
Training graphs keep `native_batch_norm` and its backward whole, and
their per-channel statistics are column reductions (over N, H and W),
which the fusion does not take. Decomposing them and fusing the
statistics with the ReLU and residual additions around them could save
at most the memory traffic those element-wise passes add: over
ResNet-18's activations at batch 8 (about 18 million elements in all,
each read and written a few times forward and about three times as
often backward), roughly 1 GB a step, 5 to 10% of the step on either
GPU, and less once M264 brings batch norm and ReLU near copy bandwidth
on Intel. Measuring those ops' share of the two steps would settle it in
about an hour.

(b) A disk cache for the fused kernels' specialised modules (M250's
step 2, second item). Pipelines already come from the driver's cache
(M53), and vkcore's pass now costs 7 to 14 ms a program; caching the
pass's output would save that on a process's later runs, perhaps 0.3 to
1 s for a model with dozens of fused programs, and nothing on the
first. The first-call cost above is mostly AOTAutograd's, which it would
not touch.
