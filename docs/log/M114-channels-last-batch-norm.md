# M114: Channels-last batch norm on the normalisation kernels

Issues #161 and #75. Training ResNet with the model and input channels last
took about 5 times as long as contiguous on the L40S (M113: ResNet-50's
bfloat16 step at batch 32, 168 ms against 34). One cause: batch norm took
its dedicated kernels (`normgrad.slang`, M88) only for contiguous inputs.

- **Forward, channels last.** The input was converted to float32 and went
  through element-wise launches: a mean, a variance over (x − mean)², and
  the affine, in nine launches. A small block's bfloat16 batch norm at
  [4, 64, 28, 28] took 0.537 ms on the AMD test GPU, against 0.075
  contiguous.
- **Backward, channels last.** x and g were copied contiguous and the
  input's gradient copied back channels last: 0.183 ms against 0.071.

## Change

A channels-last [N, C, H, W] tensor is a contiguous [N H W, C]. The
kernels' [K, O, L] view with L = 1 is exactly that: slice o is channel o,
its values C apart. `batch_norm_impl` and `native_batch_norm_backward` now
pass channels-last inputs (and, for the backward, a channels-last g) as
[N H W, C, 1], with no copies. The output and the input's gradient come
back channels last.

With L = 1, the slice walks (`NORMGRAD_MOMENTS`, `NORMGRAD_STATS` and their
`_PART` forms) have a workgroup per channel and neighbouring threads C
values apart. Two new launches handle that case instead:
`NORMGRAD_MOMENTS_COLS` and `NORMGRAD_STATS_COLS`.

- Each workgroup takes 64 channels and a part of the rows. Thread t takes
  channel t mod 64 and every fourth row from t / 64, so a subgroup reads
  consecutive channels of a row.
- The four threads of a channel are combined in shared memory, into the
  `_PART` launches' per-part results.
- The existing `_MERGE` launches combine the parts (Chan et al. for the
  moments; FINISH for the backward's coefficients).
- Parts are at least 64 rows, enough for about 512 workgroups
  (`cols_parts`). Any L = 1 tensor takes this route, including batch
  norm 1-D on [N, C].

The element-wise arithmetic (`NORMGRAD_AFFINE`, `NORMGRAD_APPLY_BN`) was
already a flat walk with the channel taken from the index, so it is
coalesced for L = 1 unchanged.

## Results

AMD test GPU (no cooperative matrices), bfloat16, ms, 10 launches at a time
(best of 5):

| | contiguous | channels last, before | channels last, after |
|---|--:|--:|--:|
| [4, 64, 28, 28] forward | 0.084 | 0.537 | 0.100 |
| [4, 64, 28, 28] backward | 0.083 | 0.183 | 0.116 |
| [8, 256, 14, 14] forward | 0.118 | — | 0.122 |
| [8, 256, 14, 14] backward | 0.109 | — | 0.141 |

Both GPUs again after merging main (13 Dec), channels last, ms, 10 launches
at a time (best of 5), main → this change:

| | AMD test GPU | Intel HD 530 |
|---|--:|--:|
| bfloat16 [4, 64, 28, 28] forward | 2.146 → 0.104 | 1.011 → 0.568 |
| bfloat16 [4, 64, 28, 28] backward | 0.641 → 0.121 | 0.718 → 0.449 |
| bfloat16 [8, 64, 56, 56] forward | 2.962 → 0.459 | 10.61 → 1.884 |
| bfloat16 [8, 64, 56, 56] backward | 1.043 → 0.395 | 5.354 → 1.699 |
| bfloat16 [8, 256, 28, 28] forward | 1.563 → 0.521 | 6.538 → 1.686 |
| bfloat16 [8, 256, 28, 28] backward | 1.476 → 0.551 | 5.381 → 1.644 |
| bfloat16 [8, 2048, 7, 7] forward | 1.196 → 0.161 | 3.301 → 0.902 |
| bfloat16 [8, 2048, 7, 7] backward | 0.775 → 0.192 | 3.949 → 0.799 |
| float32 [8, 64, 56, 56] forward | 2.715 → 0.454 | 9.278 → 1.857 |
| float32 [8, 256, 28, 28] backward | 2.907 → 0.755 | 5.804 → 1.783 |
| float32 [8, 2048, 7, 7] forward | 0.702 → 0.201 | 2.612 → 0.850 |

Every channels-last shape measured, in both dtypes, is faster on both GPUs.
Contiguous inputs take the same launches as before; their differences
between runs are noise. (The AMD GPU's channels-last figures before the
change are higher than in the table above, measured on another day.)

Intel HD 530 (Mesa, no cooperative matrices), ms, 10 launches at a time
(best of 5), main against this change. Contiguous inputs take the same
launches as before; their differences are run-to-run noise.

| | dtype | channels last, before | channels last, after | contiguous |
|---|---|--:|--:|--:|
| [4, 64, 28, 28] forward | bfloat16 | 1.011 | 0.568 | 0.550 |
| [4, 64, 28, 28] backward | bfloat16 | 0.718 | 0.449 | 0.471 |
| [8, 64, 56, 56] forward | bfloat16 | 10.61 | 1.884 | 1.555 |
| [8, 64, 56, 56] backward | bfloat16 | 5.354 | 1.699 | 1.502 |
| [8, 256, 28, 28] forward | bfloat16 | 6.538 | 1.686 | 1.597 |
| [8, 256, 28, 28] backward | bfloat16 | 5.381 | 1.644 | 1.594 |
| [8, 2048, 7, 7] forward | bfloat16 | 3.301 | 0.902 | 2.119 |
| [8, 2048, 7, 7] backward | bfloat16 | 3.949 | 0.799 | 2.142 |
| [8, 64, 56, 56] forward | float32 | 9.278 | 1.857 | 1.511 |
| [8, 64, 56, 56] backward | float32 | 5.968 | 1.862 | 1.699 |
| [8, 2048, 7, 7] forward | float32 | 2.612 | 0.850 | 2.073 |
| [8, 2048, 7, 7] backward | float32 | 3.991 | 0.806 | 2.131 |

Every channels-last shape measured is faster, by 1.6 to 5.6 times; with
few, long rows ([8, 2048, 7, 7]) channels last is now faster than
contiguous.

The L40S timing is a follow-up for when the cluster is reachable again.

## Tests

`test_batch_norm_channels_last` covers training and evaluation; float32,
bfloat16 (with bfloat16 or float32 parameters) and float16; 3 to 96
channels; and 300 × 300 planes (parts of the rows). The output and the
input's gradient must be channels last, the forward at most 4 launches.
Results are compared with a contiguous input's (the order of the float32
sums aside: 2 ulps of the format, 1e-5 for float32) and, in float32, with
the CPU's.
