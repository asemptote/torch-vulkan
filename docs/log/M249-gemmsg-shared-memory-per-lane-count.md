# M249: gemmsg's shared memory per lane count, and tiles for few columns

`gemmsg.slang` was built once for 8, 16 and 32 lanes and picked its path
by `WaveGetLaneCount()` at run time, so it declared the block of the
largest, 32 lanes' 16 KiB (`BS_MAX 4096` floats), everywhere. On Intel,
where float32 runs 16 lanes and uses 4 KiB of it, a subslice's 64 KiB of
shared memory then held 4 workgroups: 32 of its 56 hardware threads. It is
now built once per subgroup size (axis `L`: `gemmsg_f32_l16` and so on),
each instance declaring only its own block: 1 KiB with 8 lanes, 4 KiB with
16, 16 KiB with 32 (float64: 2, 8 and 16 KiB), and 7 workgroups fit.
csrc chooses the instance by the lanes it already chooses (`gemmsg_f32`'s
preference), and vkcore creates each with exactly its lanes.

The first plan, one array per lane count in one module and letting the
driver drop the two a pipeline doesn't use, would have declared 21 KiB in
every pipeline: whether a driver drops them is its business (the AMD
Windows driver reports no shader statistics here to check), the validation
layer counts every array (M248's count too), and a device with 16 KiB
would be past its limit. Instances per lane count leave nothing to the
driver. The 32-lane instances, the Radeon 680M's, declare the same 16 KiB
as before; `workgroup_bytes_of_large_tiles` checks every instance's size.

## Where the time went

On the HD 530 (Mesa 26.0.8, float32), products ran at 126-153 GFLOP/s,
against about 441 (24 EUs x 16 flops x 1.15 GHz; no clean measured
ceiling: a multiply-add-only ablation got simplified by NIR's algebra).
Removing parts of the kernel, the time saved: B's global loads 14%, A's
12%, both 28%; the shared-memory stores 27%; the barriers 8%; the
broadcasts nothing. Tile shapes that halve the shared-memory reads per
multiply-add (64 x 32) or run 8 lanes were no faster, so it waited on
latency rather than bandwidth, and Mesa compiled every variant "scheduled
with mode none" (no reordering to hide it). More threads per subslice was
the lever that was left.

## Tiles for few columns

With 16 lanes the tile is one of three (spec constant `TILE`): 32 x 64 (MR
4, NR 4, as before), 64 x 32 (8, 2) or 128 x 16 (16, 1). csrc's `sg_tile`
takes the one whose padded m x n is least, if it is under 0.8 of 32 x 64's
(`TORCH_VK_GEMMSG_TILE` forces one). None is best throughout: on
MobileNetV2's 1 x 1 convolutions (batch 8), the weight gradients, whose
products have as many columns as input channels, went 16 -> 96 at 112^2
from 11.7 to 4.5 ms on 128 x 16 and 24 -> 144 at 56^2 from 3.9 to 2.9 on
64 x 32, while the forward and input-gradient products, with thousands of
columns, were fastest on 32 x 64. Over the model's 1 x 1 convolutions the
rule came within 1.5% of the best tile per product (134.6 against
132.8 ms), against 146.0 on 32 x 64 alone. It leaves ResNet-18's 3 x 3
products on 32 x 64.

## Results

HD 530, against main at 4c9f950 built the same way, alternating, quiet
(1-minute load under 0.6):

| | main | M249 | |
|---|---|---|---|
| 3 x 3 products (ResNet-18, batch 8: 8 shapes, fwd and dw) | 12.1-14.7 ms | 9.4-11.6 ms | -19 to -23% |
| 2048^2 float32 | 115.6 ms | 90.4 ms | -22% |
| MobileNetV2's 1 x 1 convolutions, float32 (fwd + dx + dw) | 185 ms | 139 ms | -25% |
| same, bfloat16 | 197 ms | 144 ms | -27% |
| ResNet-18 training step, float32 | 895 ms | 809 ms | -9.6% |
| same, bfloat16 | 925 ms | 839 ms | -9.3% |
| MobileNetV2 training step, float32 | 371 ms | 327 ms | -12% |
| same, bfloat16 | 338 ms | 286 ms | -16% |

(Training steps: batch 8, 224^2, best of 5 after warming up; three rounds,
all within 0.5%. The 1 x 1 sums weight each convolution by its count in
the model.)

Without the tiles (`TORCH_VK_GEMMSG_TILE=0`) every product gave main's
bits, float32 and bfloat16. With them, a product whose tile changes keeps
each element's sum over k in the same order, and its bits with k unsplit
(`test_subgroup_gemm_tiles` checks the three tiles against each other);
but k's split is sized by the workgroups, which the tile changes, so split
products may round differently (of ten products compared, one, a 1 x 1
convolution's weight gradient split along its 12544 positions, did, in
both types), within the same tolerances.

## Left

Products run at about 42% of the HD 530's peak. Tried and dropped: B's
layout (`b_sk == 1`, KM) as a spec constant instead of a run-time branch.
Each pipeline then holds one path: Mesa's float32 shader went from 1907
instructions "scheduled with mode none" to 877 scheduled "non-lifo" (row
layout) or 1047, still unscheduled (KM). It was no faster: 2048^2 took
92.8 ms against 90.6, a 64 x 576 x 25088 product 10.5 against 10.3, and
KM products the same within 1% (three alternating rounds each, 1-minute
load 2.4-3.0).
