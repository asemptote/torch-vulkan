# M232: reductions over several dims, and column sums with few columns

Issue #293, found while measuring batch norm for #161 (M230). A 4-D
tensor's per-channel sums, `x.sum((0, 2, 3))`, as bias gradients, many
losses and hand-written normalisations need, ran far below the GPU's
bandwidth:

- **NCHW, on the HD 530:** 4–5 GB/s, against about 18–22 GB/s for a
  clone. AMD was close to bandwidth.
- **Channels-last with 8 to 144 channels, on both GPUs:** 2–20 times slower
  than NCHW. On AMD an 8 × 96 × 112² tensor took 11.7 ms, where NCHW took
  0.6 ms.

The two have different causes in `reduce.slang` and `reduce.cpp`.

## Several reduced dims: a division per element

The kernel finds each reduced element's address with `offset()`, a
remainder and a division by each reduced dim's size. NCHW's (0, 2, 3) is
two reduced dims after merging (H × W, then N), so every element paid for
two integer divisions. On Intel GPUs an integer division takes tens of
instructions, and the loop was bound by them, not by memory.

`Walk` replaces `offset()` in all three loops (a thread per output and
chunk, a few threads per output, a workgroup per output). It finds the
first element's digits in the dims' mixed radix once, with the divisions,
and the step's (1, the lanes, or the workgroup's 256) likewise. Each
following element adds the step's digits with a carry: since each of the
step's digits is below its dim's size, one subtraction per dim resolves
it. When the step is shorter than the innermost dim, most steps move only
that digit, and `next()` takes a shortcut for them: one comparison and two
additions. A single reduced dim keeps the plain `i * stride` loop.

The elements are visited in the same order as before, so the results are
the same bits as main's: checked on both GPUs over 2430 reductions (sum,
mean, var, amax, vector norms and sums of squares; float32, bfloat16 and
float16; contiguous, channels-last, permuted and sliced views; one to five
dims reduced).

## Few columns: a workgroup per strided column

A channels-last tensor's per-channel sum reduces one merged dim of
N × H × W elements at a stride of C, keeping C adjacent outputs: a column
sum. With at least 256 outputs, `run_reduce` takes a thread per output and
chunk of 64 elements, where neighbouring threads read neighbouring
addresses. With fewer it took a workgroup per output, whose 256 threads
read one column at a stride of C × 4 bytes, so each cache line was fetched
once for each of the C workgroups that needed a value from it.

The thread-per-column path now starts at `min_columns()` outputs: 2 on
Intel, 6 on AMD, 256 elsewhere (no other GPU measured yet).
`TORCH_VK_REDUCE_COLS=n` overrides it. Below 256 columns the columns must
be longer than 4096 elements: shorter ones are a single launch with a
workgroup per column, where a thread per chunk takes a second launch for
the partials. With fewer than 32 columns the chunks are at least 16
elements rather than 64, so that a per-channel sum of 8 to 16 channels
still fills an AMD GPU (up to 1.4 times faster there than with 64,
unchanged on the HD 530). Chunks of a column are summed in
turn and their partials in a second pass, so the order changes; the new
test checks the results against float64 with every column count
(`TORCH_VK_REDUCE_COLS=1` in a subprocess).

## Results

Milliseconds, float32, best of 6 × 10 calls, main against this change, in
the same session (`x * 1.5`, which reads and writes the tensor, for scale).

| | HD 530 main | HD 530 now | AMD main | AMD now |
|---|--:|--:|--:|--:|
| NCHW 4 × 64 × 56², sum (0, 2, 3) | 0.77 | 0.61 | 0.076 | 0.071 |
| NCHW 4 × 256 × 56² | 2.73 | 1.26 | 0.233 | 0.207 |
| NCHW 8 × 96 × 112² | 7.66 | 2.67 | 0.604 | 0.598 |
| NCHW 16 × 2048 × 7² | 1.73 | 1.47 | 0.162 | 0.163 |
| channels-last 4 × 64 × 56² | 1.06 | 0.50 | 0.165 | 0.090 |
| channels-last 4 × 128 × 56² | 2.22 | 0.61 | 0.963 | 0.137 |
| channels-last 8 × 32 × 112² | 7.10 | 0.85 | 4.97 | 0.234 |
| channels-last 8 × 96 × 112² | 21.40 | 2.31 | 11.52 | 0.636 |
| channels-last 8 × 144 × 56² | 5.20 | 0.96 | 1.38 | 0.241 |
| 64⁴, sum (0, 2) | 13.30 | 3.78 | 1.25 | 1.14 |
| 64⁴, sum (1, 3) | 14.28 | 7.21 | 1.12 | 1.05 |
| column sums of 2²¹ / 16 × 16 | 3.56 | 0.65 | 1.72 | 0.178 |
| column sums of 2²¹ / 48 × 48 | 3.14 | 0.62 | 2.46 | 0.154 |

- **NCHW on the HD 530:** 1.2 to 2.9 times faster, now at about the
  speed of `x * 1.5` (3.55 ms at 8 × 96 × 112²), where it took twice as
  long. Half the bandwidth is still left: the walk's shortcut is a
  comparison and two additions per element on a GPU that reads about one
  float per instruction.
- **Channels-last:** 2 to 9 times faster on the HD 530 and 5 to 21 times
  on AMD, so channels-last is now as fast as NCHW or faster.
- **Column sums with few columns** (`x.sum(0)` of a tall matrix, as a
  bias gradient takes): 5 to 6 times faster on the HD 530, 10 to 16 times
  on AMD.
- **bfloat16** gains as much as float32 throughout.
- **NCHW on AMD:** within 10 % either way (it was near bandwidth already),
  bfloat16 up to 1.4 times faster.
- **Slower:** a float32 per-channel sum of 8 channels of 4 × 112² on AMD,
  0.073 ms against main's 0.054 (bfloat16: 0.039 against 0.040). Reductions whose step crosses the innermost dim (64⁴ over (1, 3) on the
  HD 530 with a workgroup's 256 against 64) pay for the shortcut's
  comparison without using it: 4 % slower than the walk without it, still
  twice as fast as main.
- **Noise:** a channels-last per-channel sum at 16 × 2048 × 7² on the HD 530
  sometimes takes 1.0–1.3 ms instead of 0.6, on main as on this change
  (the same kernel and path): it depends on where the tensor lands, as
  M230's backward statistics did.

The thresholds come from sweeps of 1 to 128 columns (a channels-last
4 × C × 112², and column sums of 2²¹ elements) on both GPUs: from 2
columns every count gained on the HD 530; on AMD 2 to 4 columns were up to
1.7 times slower than a workgroup per column, 6 and more faster.

Other GPUs keep 256 until measured; on them only the walk changes, which
leaves the bits as they were.

## Tests

- `test_sums_over_dims_that_dont_merge`: eleven views (NCHW and
  channels-last per-channel sums, sliced and permuted views, four of five
  dims reduced, column sums of 3 and 20 columns, short rows over two
  dims) with sum, amax, mean, var, vector norm, a bfloat16 sum and a count,
  against float64: sums within 80 eps of the sum of |x|, amax and the
  count exact.
- `test_column_sums_with_few_columns_switched`: that test and the existing
  column test with `TORCH_VK_REDUCE_COLS=1`, in a subprocess.
- The bits against main: 2430 reductions identical on both GPUs with the
  thresholds at 256 (the walk alone).
- Full suite on the HD 530 and AMD: see the pull request.
