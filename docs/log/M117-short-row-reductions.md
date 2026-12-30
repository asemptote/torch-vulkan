# M117: Short-row reductions, a few threads per output

Issue #161. ResNet's global average pool is a mean over 7 × 7 for each of
N × C outputs (PyTorch's `adaptive_avg_pool2d` takes a mean for output 1).
On the AMD test GPU it took 0.85–0.94 ms for [32, 512, 7, 7] and 1.5–2.0 ms
for MobileNetV2's [32, 1280, 7, 7], longer than the matrix products around
it.

## Cause

`reduce.slang` had two ways to spread a reduction:
- a workgroup of 256 threads per output (and chunk);
- for many outputs of at most 32 elements, or strided reduced dims with
  adjacent outputs, a thread per output (`PER_THREAD`).

A mean over 49 took the first: 49 of each workgroup's 256 lanes loaded an
element, and all of them went through the tree's 8 barrier steps, for each
of 16,384 outputs. Every reduction of many rows of a few dozen to a few
hundred elements was in the same position, e.g. a sum over a last dim of
100.

## Change

A third mode, `ROW_LANES` (specialisation constant 4): L threads per output
and 256 / L outputs per workgroup. L is about a quarter of the row length,
rounded up to a power of 2, so each thread loads about 4 elements and the
tree has log2 L steps. `run_reduce` takes it for single-pass reductions of
at least 2 outputs whose L comes out below 256. That is rows of up to about
1000 elements, and more than 32 where there are 256 or more outputs (those
still go a thread each). The threads' Kahan-compensated running sums and
the tree's combining are as before, over fewer threads.

## 16-bit results written as 16-bit

A float16 or bfloat16 reduction read its input as it is but wrote a float32
result, which a copy then narrowed: two launches where float32 took one
(sum, mean, amax and amin, vector norms; var and std three). `reduce.slang`'s
16-bit variants gain `OUT16` (specialisation constant 5), which writes the
result as T (`_store16.slang`'s rounding, as the casts). `reduce_into` takes
it for a 16-bit result of a 16-bit input that the reduction can write in
place (`direct_out`). A reduction in several passes still narrows after its
last pass, because that pass reads float32 partials with the float32 kernel.
The values are unchanged: the float32 result rounded once, as before.

## Results

AMD test GPU, ms (10 launches at a time, best of 7):

| | float32 | bfloat16 |
|---|--:|--:|
| mean over H, W of [32, 512, 7, 7] | 0.873 → 0.074 | 0.846 → 0.062 |
| mean over H, W of [8, 2048, 7, 7] | 0.884 → 0.077 | 0.938 → 0.062 |
| mean over H, W of [32, 1280, 7, 7] | 1.985 → 0.153 | 1.482 → 0.134 |
| mean over H, W of [32, 256, 14, 14] | 0.351 → 0.135 | 0.360 → 0.126 |
| sum over the last dim of [65536, 100] | 2.222 → 0.467 | 2.127 → 0.405 |
| sum over the last dim of [16384, 500] | 0.798 → 0.571 | 0.763 → 0.517 |
| amax over the last dim of [16384, 64] | 0.529 → 0.140 | 0.557 → 0.073 |
| ResNet-18's global pool, forward and backward | | 1.164 → 0.454 |

(bfloat16 with both changes. Without the 16-bit result the bfloat16 figures
were about those of float32, e.g. 0.082 for the first row and 0.115 for
amax.) Channels-last global pooling, forward and backward, went from 0.68
to 0.47 ms; its mean mostly goes a thread per output already.

## Tests

`test_16bit_reductions_write_their_16bit_result`: float16 and bfloat16 sum,
mean, amax, vector norm, var and std over rows, columns and long rows. It
checks the launch counts (one; two for var and std; one more for each
extra pass) and the values against the CPU's float32 reductions rounded
once.


`test_short_rows_a_few_threads_each`: rows of 1 to 1023 elements in
float32, bfloat16, int64 and bool. It covers sum, mean, amax and amin,
any and all, prod, var and std, vector norms, a row-strided input, a
channels-last mean over H and W, and a sum over two dims, against the CPU.
777 outputs, so the last workgroup ends part-way.
