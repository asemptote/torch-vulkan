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

See PR #214 for the tables: L40S before and after, and an AMD integrated
GPU.
