# M188: Triangular solves in fewer launches

#52, item 2. M131 gave triangular solves with up to 64 right-hand sides one
dispatch per 64-row diagonal block (`shaders/trsv.slang`). Two follow-ups
were left: substitution over larger diagonal blocks (256 rows), to cut the
launches further for few right-hand sides, and the general route for more
than 64 right-hand sides, which still took four operations per block: the
block's inverse (`factor.slang` TRI_INV), its rows times that inverse (a
product), a copy back into y, and the update of the rows below (or above)
by a product. `lu_solve` runs two such solves, so at n = 1024 it took 131
launches.

## The general route: two launches per block

`triangular_solve_inplace` (`csrc/dense.cpp`) now, for matrices of more than
one block:

1. forms every diagonal block's inverse in one dispatch, `trsv.slang`'s OP 0
   (four blocks to a workgroup). These are the inverses `factor.slang`'s
   TRI_INV forms, entry for entry (M131).
2. For each block, writes x_j = inv_j y_j into a second tensor x with one
   product (`bmm_out` into x's rows) instead of a product into a new tensor
   and a copy over y_j, and updates the remaining rows of y from x_j.
3. Copies x into y once at the end.

That is two launches per block instead of four (n = 1024: 36 instead of 66
for one solve, 71 instead of 131 for `lu_solve`). The arithmetic is the same
operations in the same order, so the results are the same bit for bit (checked
over float32, float64, complex64 and complex128; n of 65 to 1024 with partial
last blocks; batches of 1 to 3; k from 1 to 64; both triangles, unit
diagonals, both layouts; `lu_solve`), with one exception: complex batched
solves with one right-hand side. There the old route's update read x_j from
y itself, a view of the tensor being updated, and `complex_gemm` could not
prove the two views disjoint (a [B, 64, 1] and a [B, r, 1] box of one tensor)
so it went through temporaries; the new route reads x_j from its own tensor
and takes the direct route, as every other shape already did. The results
then differ in the last bit (relative 3e-7 for complex64, 2e-15 for
complex128), both being equally accurate. Needs float32 or 32 KiB of shared
memory (as `trsv.slang`); otherwise, for one block, or with
`TORCH_VK_TRSM_FUSED=0`, the old route.

`lu_solve` and one upper solve (`solve_triangular`), best of 5, ms (old:
`TORCH_VK_TRSM_FUSED=0`):

| n x k | dtype | AMD old | AMD new | HD 530 old | HD 530 new |
|---|---|--:|--:|--:|--:|
| 512 x 512 | f32 | 5.64 | 3.76 | 17.9 | 8.43 |
| 512 x 512 | f64 | 10.2 | 7.11 | 32.3 | 22.4 |
| 1024 x 128 | f32 | 11.3 | 6.45 | 35.6 | 16.0 |
| 1024 x 128 | f64 | 17.1 | 10.8 | 50.4 | 29.3 |
| 1024 x 1024 | f32 | 16.3 | 11.5 | 64.0 | 44.3 |
| 1024 x 1024 | f64 | 41.5 | 35.7 | 152 | 131 |
| 2048 x 256 | f32 | 29.2 | 17.9 | 108 | 67.9 |
| 2048 x 256 | f64 | 84.8 | 71.8 | 191 | 148 |
| 2048 x 2048 | f32 | 63.5 | 52.7 | | |
| 2048 x 2048 | f64 | 281 | 268 | | |
| solve_triangular 1024 x 1024 | f32 | 8.58 | 6.10 | 33.1 | 23.0 |

The saving is largest where the arithmetic is small next to the launches
(few columns, small n): the inverses were one launch per block, each a few
tens of microseconds on AMD and about 0.3 ms on the HD 530, and the copies
another. Large k stays bound by the update products.

## Where substitution stops

With the general route cheaper, `TORCH_VK_TRSV_COLS` (the most right-hand
sides that take `trsv.slang`) was measured again, `lu_solve` at n = 1024, ms
(f32 / f64):

| k | AMD products | AMD `trsv` | HD 530 products | HD 530 `trsv` |
|--:|--:|--:|--:|--:|
| 16 | 5.01 / 10.5 | 2.46 / 3.60 | 13.0 / 20.2 | 7.05 / 9.94 |
| 32 | 6.00 / 9.05 | 3.20 / 4.22 | 13.5 / 21.4 | 9.94 / 14.8 |
| 64 | 6.18 / 10.7 | 3.91 / 6.63 | 14.5 / 23.9 | 15.7 / 24.6 |
| 128 | 6.49 / 10.7 | 4.48 / 10.1 | 16.0 / 29.2 | 27.4 / 44.1 |
| 256 | 7.09 / 14.3 | 7.94 / 17.6 | 19.2 / 41.3 | 50.6 / 83.4 |

At n = 2048 and k = 128 AMD's `trsv` took 12.1 / 32.7 ms against 16.3 / 59.0,
and at n = 512 2.27 / 4.69 against 3.39 / 4.96. So the limit is now 128 on
AMD. On the HD 530 the two are even at 64 (n = 512: `trsv` slightly faster;
n = 2048, k = 64: 53.9 / 88.2 against 49.2 / 76.8), so it stays 64 there and
elsewhere (the L40S's choice in M131, not measured again: the cluster was
out of reach).

## Tried: four blocks per dispatch

For few right-hand sides, `trsv.slang` was given a step over up to four
consecutive 64-row blocks (256 rows) per dispatch: each workgroup solved
the four blocks in turn (each block's residual less the earlier blocks'
products, then its inverse times that), kept their x in shared memory, then
updated its own rows outside block by block. The sums were the same as four
single steps, so the results were bit for bit the same (complex128 with more
than two columns excepted, where fewer columns per workgroup would have
changed the order of the sums), and n = 1024 took 15 launches instead of 39.

It was slower on both GPUs measured, `lu_solve` at n = 1024, ms:

| | AMD f32 k=1 | AMD f32 k=64 | AMD f64 k=64 | HD 530 f32 k=1 | HD 530 f32 k=64 | HD 530 f64 k=64 |
|---|--:|--:|--:|--:|--:|--:|
| a block per dispatch | 2.25 | 3.10 | 6.25 | 4.49 | 15.8 | 24.6 |
| four per dispatch | 2.78 | 5.12 | 11.8 | 5.04 | 32.2 | 45.3 |

From the timings over n, a step on AMD costs about 21 microseconds, of which
the launch is only a few; the rest is the two products, each a chain of
global loads and barriers in one workgroup (about 9 microseconds). Four blocks
in one dispatch run 14 such products one after another in every workgroup
(four inverses, six products between the blocks, four updates) against 8 for
four steps, and with fewer columns per workgroup there are more workgroups
doing the same chain again. Fewer launches only pay where a launch costs more
than a product, which neither GPU here shows; it was not kept.

Also tried and not kept: the general route in outer blocks of 256 rows
(substitution on the 64-row blocks inside, then one product of depth 256 for
the rows beyond). On AMD it was within 5% either way (n = 2048, k = 2048, f32:
48.2 against 52.7 ms; n = 1024, k = 128: 7.1 against 6.5 ms) and changed the
order of the sums.

## Costs

No shader changed: the general route uses `trsv.slang`'s existing inverse
step (OP 0), so there is nothing new to compile; a process whose first solve
takes the general route compiles that variant of `trsv` (one entry point,
under a second; M131) instead of `factor`'s TRI_INV. Memory: the inverses of
all blocks at once, B n 64 entries (n = 1024, f32: 256 KiB), and a second
B n k tensor for x.

## Tests

`test_linalg.py`: `test_solve_triangular_shapes_and_layouts` gains shapes
with 100 and 130 right-hand sides (substitution on AMD only, and the general
route everywhere) and a batch of three with one column (the complex aliasing
case above); `test_solve_triangular_routes` runs the solve tests with
products for every solve (fused and unfused) and with substitution for
every solve.
