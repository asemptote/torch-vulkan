# gemmsg: B stored along k, even split-k pieces, gemv4 for 2–8 vectors (M121)

Issue #51. Three changes to float32 and float64 products on GPUs that run
`gemmsg.slang`: NVIDIA, AMD, and Intel's subgroup GPUs. These products
don't use cooperative matrices.

## B stored along k

gemmsg stages a block of B, S rows of k by CN columns, in shared memory.
Consecutive threads loaded consecutive columns of a row. That is coalesced
when B is row-major. For `x @ W.t()`, though, W is [n, k] row-major, so B
has `b_sk = 1`, and consecutive columns sit k elements apart. This is a
Linear layer's forward, and the weight gradient `rows @ g.t()` has the same
layout. Each load then used 4 bytes of a 32-byte sector.

B with `b_sk = 1` is now staged k-first: consecutive threads load
consecutive k of one column, which are contiguous in memory. The kernel
picks this per launch from the strides (`KM` in `run<S, NR, KM>`). The
block's layout in shared memory is swizzled: row kk's column c goes to
c ^ kk. With S ≤ 32 lanes and CN a multiple of S, that keeps both sides
free of bank conflicts:
- the k-first stores, where a warp's lanes have different kk and the same c;
- the compute loop's reads of one row, where the lanes have the same kk and
  consecutive c.

Row-major B keeps the old staging, without the swizzle.

## Split-k pieces

gemmsg's split-k pieces were rounded to multiples of 256 of k. That is
gemmcm's block, not gemmsg's: gemmsg's block is S ≤ 32 values of k. With
k = 1568 in three pieces, the rounding gave pieces of 768, 768 and 32 of k,
so the third piece did almost nothing. gemmsg's pieces are now multiples
of 32. `fill_splits` also aims to fill twice gemmsg's slots
(`kSgOccupancy` × compute units) rather than once, because gemmsg's
workgroups are a quarter of gemmcm's size and gain from more pieces.
gemmcm is unchanged.

## gemv4 for two to eight float32 vectors

On NVIDIA and AMD GPUs, a float32 product with one to eight vectors (m ≤ 8
or n ≤ 8) took two routes:
- one vector: `gemv.slang`, which reads near the memory bandwidth;
- two to eight vectors: gemmsg's tiles, a few workgroups each reading the
  whole matrix.

Two to eight vectors now take `gemv4.slang`, as they already did for 16-bit
weights and on other GPUs. One vector stays on gemv.slang, which was as
fast or slightly faster. Two to eight 16-bit vectors stay on the tensor
cores on NVIDIA and AMD GPUs, as before.

## Measurements

L40S, float32, best of 3 or 4. "Before" is main with this change's files
reverted.

`x @ W.t()`, W [2048, 2048], ms, against the same product with W stored
row-major:

| m | before | after | row-major W |
|--:|--:|--:|--:|
| 8 | 0.040 | 0.030 | 0.033 |
| 128 | 0.107 | 0.073 | 0.071 |
| 512 | 0.380 | 0.225 | 0.221 |

ResNet-18's weight gradients at batch 32, rows [m, k] @ g.t() [k, n], ms:

| m, k, n | before | after |
|---|--:|--:|
| 147, 401408, 64 | 1.077 | 0.862 |
| 576, 100352, 64 | 0.974 | 0.756 |
| 576, 25088, 128 | 0.547 | 0.221 |
| 1152, 25088, 128 | 1.049 | 0.422 |
| 1152, 6272, 256 | 0.379 | 0.211 |
| 2304, 6272, 256 | 0.737 | 0.402 |
| 2304, 1568, 512 | 0.433 | 0.220 |
| 4608, 1568, 512 | 0.642 | 0.421 |

Most of that gain comes from the k-first staging. Even pieces at twice the
fill take [2304, 1568] × [1568, 512] from 0.289 to 0.220 ms, and
[1152, 25088] × [25088, 128] from 0.499 to 0.422.

x [m, k] @ W.t(), with m vectors, µs:

| m × k × n | before | after |
|---|--:|--:|
| 1 × 4096 × 4096 | 20.3 | 20.1 |
| 2 × 4096 × 4096 | 107.2 | 27.4 |
| 8 × 4096 × 4096 | 107.9 | 52.9 |
| 8 × 4096 × 11008 | 845.3 | 297.8 |
| 4 × 256 × 768 | 34.3 | 8.9 |
| 3 × 512 × 2048 | 62.4 | 11.5 |

A TransformerEncoderLayer training step (d 512, 8 heads, sequence 128,
batch 32, SGD) went from 6.95 to 6.00 ms.

On an AMD integrated GPU (Windows), `x @ W.t()` with m = 512, k = n = 2048
went from 19.3 to 7.1 ms. [8, 4096] × [4096, 4096] went from 28 ms in
gemmsg's tiles (staged row by row) to 1.2 ms in gemv4.
