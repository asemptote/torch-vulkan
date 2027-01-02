# M276: layer and RMS norm row sums by subgroup shuffles on Intel

Issue #75. `layernorm.slang` sums each row over its 256-thread workgroup with
a tree in shared memory: `shared_[t] += shared_[t + s]` for `t < s`,
`s = 128, 64, ..., 1`, with a barrier after each of the eight steps, and
layer norm takes two or three such sums a row (forward: the mean, then the
squared deviations; backward: two more). At rows of 256 values a thread has
one value, so the sums, not the reads, set the time: on the HD 530, in 16
bits, layer norm over 16M values took 49 ms at rows of 256 against 12.5 ms at
rows of 4096 (after M275).

## Change

`layernormsg.slang`, the same kernel (`_layernorm.slang`, now an include of
both) with `SUBGROUP_TAIL`: the tree's steps down to the subgroup size as
before, then the last steps, those within one subgroup of `L` lanes, by
shuffles instead of shared memory. Each subgroup takes `shared_[0..L)` into
its lanes, and at each step every lane `l` adds lane `l ^ s`'s value. For
`l < s` that is the tree's `r[l] + r[l + s]`; the lanes above compute the same
sums with the operands the other way round, exact, so every lane ends with
the total without a broadcast. Lane 0's sums are the tree's pairs in the
tree's order, so the results are the same bits (the other lanes' can differ
from lane 0's only in a NaN's payload). vkcore creates it with a fixed
subgroup size, every subgroup full (`kernels.rs`'s `SUBGROUP_KERNELS`,
preferring 16; any of 8, 16 or 32 works), and the host uses it only where the
device runs it so.

On by default on Intel, for rows of up to 3072 values; `TORCH_VK_NORM_SG=1`
(`0`) turns it on (off) on every GPU that runs it. Longer rows keep the
shared-memory kernel: at 4096 float32 layer norm forward took 0.6% longer
(the other cells there were faster). AMD and the other GPUs are unchanged
until it is timed there.

A first version took the last steps by predicated shuffles (`if (l < s)
r += shuffle(r, l + s)`), then broadcast lane 0's total: 17-19% faster at rows
of 256, but up to 1.8% slower at rows of 2048 to 4096. The butterfly, without
the predicate or the broadcast, is faster everywhere than that. A ceiling
measured first (`WaveActiveSum` for the last 16 values, a different order,
not the same bits) took 28% off at rows of 256: the shuffles still cost
about a third of what ending the barriers saves.

## Results

HD 530, 16M values (rows of `n`), best of 3×8 runs, two alternated rounds on a
quiet machine (agreeing within 0.5%), M275 → M276 (`TORCH_VK_NORM_SG` 0 → 1),
ms:

| n | dtype | layer norm fwd | backward | RMS norm fwd | backward |
|---|---|---|---|---|---|
| 256 | float16 | 49.0 → 39.6 (−19%) | 54.2 → 43.5 (−20%) | 29.4 → 24.6 (−16%) | 33.4 → 28.7 (−14%) |
| 256 | float32 | 47.8 → 37.5 (−22%) | 50.8 → 40.6 (−20%) | 27.9 → 23.2 (−17%) | 30.1 → 25.4 (−16%) |
| 512 | float16 | 28.7 → 24.7 (−14%) | 32.1 → 27.2 (−15%) | 18.0 → 16.0 (−11%) | 21.8 → 19.6 (−10%) |
| 512 | float32 | 26.3 → 21.1 (−20%) | 28.6 → 23.1 (−19%) | 16.0 → 13.6 (−15%) | 18.1 → 15.9 (−12%) |
| 1024 | float16 | 19.1 → 18.0 (−6%) | 21.2 → 19.5 (−8%) | 12.9 → 12.5 (−4%) | 16.4 → 15.9 (−3%) |
| 1024 | float32 | 15.5 → 13.0 (−16%) | 17.6 → 14.9 (−15%) | 10.1 → 9.0 (−11%) | 12.4 → 11.8 (−5%) |
| 1536 | float16 | 16.6 → 16.2 (−3%) | 18.2 → 17.5 (−4%) | 11.7 → 11.5 (−2%) | 15.3 → 15.2 (−1%) |
| 1536 | float32 | 12.3 → 10.9 (−12%) | 14.5 → 12.7 (−12%) | 8.5 → 7.8 (−8%) | 11.0 → 10.7 (−3%) |
| 2048 | float16 | 14.6 → 14.3 (−2%) | 16.3 → 16.0 (−2%) | 10.6 → 10.5 (−1%) | 14.3 → 14.2 (−1%) |
| 2048 | float32 | 10.4 → 9.5 (−9%) | 12.4 → 11.4 (−8%) | 7.6 → 7.1 (−7%) | 10.3 → 9.8 (−4%) |
| 3000 | float16 | 14.0 → 13.8 (−1%) | 16.6 → 16.3 (−2%) | 10.2 → 10.2 | 14.9 → 14.9 |
| 3000 | float32 | 9.3 → 9.2 (−1%) | 12.2 → 11.5 (−6%) | 7.2 → 7.0 (−3%) | 10.6 → 10.2 (−3%) |
| 4096 | | (unchanged: the shared-memory kernel) | | | |

float16 gains less than float32 past rows of 512: its time there is more the
16-bit reads (one value an access, M275) than the sums.

Compiling the six new variants takes about 8 s of slangc, serially, against
several hundred kernels in all.

## Tests

`test_norm_rows_in_registers_and_subgroup_sums_same_bits` (was M275's
`test_norm_rows_in_registers_same_bits`) runs M275's cases, row lengths
around each `ROWS` step up to 5000 values, float32, float16, bfloat16 (and
float64), with and without parameters, forward and backward, layer and RMS
norm, under `TORCH_VK_NORM_ROWS` and `TORCH_VK_NORM_SG` 0/0, 1/0, 0/1 and 1/1,
and checks every digest against 0/0's, and that the subgroup kernels launch
where the device runs them. Skipped on AMD, where it is not forced. Passed on
the HD 530 (subgroups of 16) and on llvmpipe (8) under `TORCH_VK_VALIDATE=1`.
