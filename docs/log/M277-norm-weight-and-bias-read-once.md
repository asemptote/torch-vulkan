# M277: layer and RMS norm weight and bias read once per thread on Intel

Issue #75. With M275's register path, the thread `tid` of a row's 256-thread
workgroup holds the row's values `j = tid + k·256` in registers. It still
read `w[j]` and `b[j]` (and widened them, for 16-bit parameters) on every
row, in the output pass and in the backward sums. Each workgroup took one
row: up to 65,535 workgroups, one a row. A bound where the output pass cost
nothing (found while measuring float16 arithmetic, see #75) took 29% off
float16 layer norm at rows of 4096, mostly those reads rather than the
arithmetic.

## Change

`PARAMS` (specialisation constant 4 of `_layernorm.slang`): each thread reads
its values of `w` and `b` once, before its rows, into registers, and the
passes use them there. They are the same values in the same arithmetic, so
the results are the same bits. So that the reads are shared, the host then
launches 256 workgroups, each taking many rows (with one row a workgroup,
keeping them saves nothing: the first measurement gave from 17% faster to
7% slower; capping the grid without keeping them changed little).

`PARAMS` is on wherever the register path keeps up to 8 values a thread:
rows of up to 2048 values, forward and backward. At 16 values a thread
(forward, rows of 2049 to 4096) the registers are too few: twice as slow. The
kept values are sized for 8, so those rows' kernel is unchanged. It follows
`TORCH_VK_NORM_ROWS` (on by default on Intel), with no switch of its own.

## Results

HD 530, 16M values (rows of `n`), best of 3×8 runs, two alternated rounds on a
quiet machine (agreeing within 1.3%), M276 → M277, ms:

| n | dtype | layer norm fwd | backward | RMS norm fwd | backward |
|---|---|---|---|---|---|
| 256 | float16 | 39.6 → 34.3 (−13%) | 43.5 → 39.0 (−10%) | 24.6 → 20.4 (−17%) | 28.7 → 23.3 (−19%) |
| 256 | float32 | 37.5 → 33.3 (−11%) | 40.6 → 37.4 (−8%) | 23.2 → 19.3 (−17%) | 25.4 → 22.4 (−12%) |
| 512 | float16 | 24.7 → 19.9 (−19%) | 27.2 → 22.1 (−19%) | 16.0 → 12.8 (−20%) | 19.6 → 15.0 (−24%) |
| 512 | float32 | 21.1 → 18.1 (−14%) | 23.2 → 20.4 (−12%) | 13.5 → 10.9 (−19%) | 15.9 → 13.3 (−16%) |
| 1024 | float16 | 18.0 → 13.0 (−28%) | 19.4 → 14.2 (−27%) | 12.5 → 9.3 (−26%) | 15.9 → 10.8 (−32%) |
| 1024 | float32 | 13.0 → 10.6 (−19%) | 15.0 → 12.4 (−17%) | 8.9 → 7.0 (−22%) | 11.8 → 10.1 (−15%) |
| 1536 | float16 | 16.2 → 11.2 (−30%) | 17.5 → 12.1 (−31%) | 11.5 → 8.5 (−27%) | 15.1 → 10.2 (−33%) |
| 1536 | float32 | 10.9 → 8.6 (−21%) | 12.8 → 10.5 (−18%) | 7.8 → 6.1 (−21%) | 10.7 → 9.4 (−12%) |
| 2048 | float16 | 14.3 → 9.8 (−31%) | 16.0 → 10.8 (−33%) | 10.5 → 7.7 (−27%) | 14.2 → 9.4 (−34%) |
| 2048 | float32 | 9.5 → 7.6 (−19%) | 11.4 → 9.6 (−16%) | 7.1 → 6.1 (−14%) | 9.9 → 8.9 (−10%) |
| 3000, 4096 | both | unchanged (within 0.8%) | | | |

float16 gains most: its parameters were read one 16-bit value at a time
and widened on every row. It is still slower than float32 at the same
rows (M275: its one-value 16-bit reads of x).

## Tests

M275's and M276's same-bits test (`test_norm_rows_in_registers_and_subgroup_sums_same_bits`)
now also runs 777 rows of 100, 600 of 1000 and 300 of 2048 values, so that
each of the 256 workgroups takes several rows, in every dtype and parameter
case, forward and backward, under `TORCH_VK_NORM_ROWS` 0 and 1, and checks
the digests agree. Passed on the HD 530 and, under `TORCH_VK_VALIDATE=1`, on
llvmpipe; the HD 530's `test_nn`, `test_fusion` and `test_fallback_ops` and
the strict OpInfo runs of `layer_norm` and `rms_norm` pass.
