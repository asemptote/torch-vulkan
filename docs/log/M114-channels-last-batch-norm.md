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

L40S: see below once measured.

## Tests

`test_batch_norm_channels_last` covers training and evaluation; float32,
bfloat16 (with bfloat16 or float32 parameters) and float16; 3 to 96
channels; and 300 × 300 planes (parts of the rows). The output and the
input's gradient must be channels last, the forward at most 4 launches.
Results are compared with a contiguous input's (the order of the float32
sums aside: 2 ulps of the format, 1e-5 for float32) and, in float32, with
the CPU's.
