# M262: depthwise strips and exact phases by default on AMD

Part of #161. M234's exact phases (3 × 3 stride-2 input gradients) and
M235–M237's depthwise kernels (`dw2d`, `dw2dw`, `dw2dx`) were turned on by
default only on Intel, where they were measured. This note times them on
an AMD integrated GPU (Radeon 680M, RDNA2) and turns them on there too, by
the same rules: `dw2d_wanted()` and `exact_phases_wanted()` now take
vendor 0x1002 as well as 0x8086. `TORCH_VK_DW2D` and `TORCH_VK_CONVT_EXACT`
still override both ways; other vendors are unchanged.

Every figure below is from a quiet run (no build running, under 10% CPU
load), best of 7 groups of 10 calls, batch 8.

## Exact phases (ResNet's stride-2 3 × 3 input gradients)

Input gradient alone, best of two runs, ms:

| layer | float32 off | float32 on | bfloat16 off | bfloat16 on |
|---|--:|--:|--:|--:|
| 64 ← 128 @ 56 | 3.25 | 2.93 | 3.21 | 2.45 |
| 128 ← 256 @ 28 | 3.52 | 2.75 | 3.39 | 2.74 |
| 256 ← 512 @ 14 | 4.71 | 3.34 | 4.39 | 2.89 |
| 128 ← 128 @ 56 | 5.97 | 4.68 | 5.63 | 3.77 |
| 256 ← 256 @ 28 | 6.30 | 4.43 | 5.97 | 3.94 |
| 512 ← 512 @ 14 | 8.56 | 5.84 | 8.42 | 5.06 |

Faster on all six, 1.06 to 1.7 times; the errors against float64 are the
same either way.

## Depthwise strips (MobileNetV2's 3 × 3 depthwise layers, 224²)

Summed over the network's depthwise layers (each counted as often as it
appears), ms, two or three runs:

| | float32 off | float32 on | bfloat16 off | bfloat16 on |
|---|--:|--:|--:|--:|
| forward | 7.92, 7.55 | 5.07, 4.98 | 10.15, 9.91, 10.06 | 8.83, 7.85, 8.61 |
| input gradient | 10.44, 10.44 | 5.41, 5.24 | 12.03, 12.31, 12.59 | 6.42, 6.42, 6.62 |
| weight gradient | 7.98, 7.75 | 5.23, 5.21 | 11.04, 11.49 | 7.23, 6.28 |

The input gradient's gain is mostly at stride 2, where `dw2dx` replaces
the zero-inserting route (float32, ms):

| layer | off | on |
|---|--:|--:|
| 96 @ 112, stride 2 | 2.41 | 0.96 |
| 144 @ 56, stride 2 | 0.98 | 0.45 |
| 192 @ 28, stride 2 | 0.40 | 0.17 |
| 576 @ 14, stride 2 | 0.30 | 0.15 |

The bfloat16 per-layer times vary more between runs on this GPU (the
plain copy timed beside them varied by up to 2 times as well), so only
the sums are given for it.

## MobileNetV2 training step

Batch 8 at 224², SGD, best of 5 groups of 3 steps, two runs each:

| | before (both off) | after (defaults) |
|---|--:|--:|
| float32 | 108.0, 108.2 ms | 100.3, 99.8 ms |
| bfloat16 | 89.1, 89.5 ms | 79.7, 79.7 ms |

7.5% faster in float32, 11% in bfloat16.

## Unchanged

- M233's rows rule for the stride-1 weight gradient (`TORCH_VK_GW_ROWS_S1`)
  was re-timed on the same GPU and stays as it is: it helps 128 channels at
  28² and costs at 512 at 7² and 32 at 112², the same split as on Intel.
- The kernels' results are the same as on Intel: the outputs' and input
  gradients' bits do not depend on the route, and the weight gradients are
  summed in another order (M235, M236).
