# M246: in-place broadcast products and 16-bit fours on AMD (not shipped)

Not shipped: the defaults below lost the Radeon 680M's device twice, and
nothing changes for AMD until that is understood. The change is kept on
the branch `amd-defaults` (not merged).

## What was tried

On Intel, `TORCH_VK_BCAST_BMM` (M244: a broadcast weight's batched product
in place, from 48 columns) and `TORCH_VK_VEC16` (M243: 16-bit element-wise
kernels in fours) are on by default. This branch turned both on for AMD:
the in-place product from 64 columns (7 x 7 positions, 49 columns, ran
14-35 % slower in place on the 680M) and the fours everywhere.

On the 680M (Windows, quiet runs), MobileNetV2 training steps, batch 8,
224^2: `BCAST_BMM` 0 -> 1 took float32 from 106.6 to 93.4 ms and float16
from 99.8 to 88.7; with the new defaults float32 took 93.4 ms against 108.0
with both off. The fours ran element-wise kernels 1.1-3 times as fast
(sigmoid over 8M values unclear).

## The lost device

The device was lost in two runs, both with the in-place product forced on
at every size (`TORCH_VK_BCAST_BMM=1`) and the fours on, float32
MobileNetV2 steps (`g_step.py mbv2 float32`), built from d88edc9 with this
branch's changes (the same build each time):

| run | time | started | result |
|---|---|---|---|
| defaults (in place from 64, fours) | 16:5x | | 93.4 ms/step |
| both off | 16:58 | right after the one above | 108.0 ms/step |
| both forced on | 16:58:47 | seconds after the one above | **device lost** (first warm-up step) |
| in-place bmm at 49 columns alone (5 shapes, 20 each) | 21:45:25 | after minutes idle | passed, error <= 1.4e-6 |
| in place forced, fours off | 21:49:55 | after minutes idle | 97.1 ms/step |
| both forced on | 22:06:31 | after minutes idle | 97.0 ms/step |
| both forced on | 22:18:42 | after minutes idle | 97.4 ms/step |
| both forced on | 22:18:51 | 9 s after the one above | **device lost** at 22:18:57, first warm-up step |

Both losses surfaced in batch norm's forward (where the queue was next
checked, not necessarily the kernel that failed); no launch trace ran, so
the failing kernel is unknown. Windows' System log has no display-driver
events (no 4101 timeout, nothing from dxgkrnl or amdkmdag) near either
loss, and the DxgKrnl logs are empty: not a watchdog reset Windows records.

Both losses were in a run that started within seconds of the previous GPU
process exiting; every run after a minute or more idle passed. Two losses
are not enough to say whether that matters, nor which of the two switches
(or neither) is needed: fours off has one clean run only.

On llvmpipe (Linux), the same build's MobileNetV2 steps, float32 and
float16, with each switch forced alone and both together, were clean under
`TORCH_VK_VALIDATE=1`, `TORCH_VK_VALIDATE=gpu` (out-of-bounds checks) and
`TORCH_VK_BARRIERS=check`; llvmpipe doesn't run the 680M's 32-lane
`gemmsg` or its cooperative-matrix kernels, though. `every_kernel_builds`
with validation on the 680M reported only the large tiles' shared memory
(M248), which it never selects.

## Decision

Nothing ships for AMD: both switches keep main's Intel-only defaults.
Isolating it would take back-to-back pairs (the condition both losses
shared) of each switch alone and of both off, stopping at the first loss.
Each risks another lost device, so that is the user's call.

`TORCH_VK_TRACE=1` already names the failing kernel: every launch is
printed to stderr and waited for before the next is queued, so the last
line before a loss is the kernel that was running (copies and host writes
aren't printed). A clean traced run wouldn't clear the configuration,
though: waiting after every launch runs one kernel at a time, with the GPU
idle between them, so a fault that needs kernels to overlap, or work to
queue up (as the back-to-back starts suggest it might), may not happen
under the trace at all. Only a traced run that loses the device tells
something.

## Follow-up: a third loss (M272)

The 680M lost its device again at 03:47:58 on 1 January, with none of the
switches above: the first run of `test_nn -k conv` on a build with M272's
im2col kernel (and M249, M270), no `TORCH_VK_*` variables set. The run
before it, `every_kernel_builds` with validation on the same build, had
passed about three minutes earlier (`gpu.sh` holds runs at least 30 s
apart). The output before the loss was lost except its last failures,
`test_conv_grouped_weight_grad[4-128-128-16-2-1-1]` in float16 and then
`test_conv_float64`. That weight gradient runs `gwgrp8.slang`, not M272's
kernel, and passed alone on the HD 530 and llvmpipe. So it's one more loss
with no failing kernel named, in a run that had been going for some
minutes; `gpu.sh` now keeps a failing run's output for the next one. See
M272's open questions.
