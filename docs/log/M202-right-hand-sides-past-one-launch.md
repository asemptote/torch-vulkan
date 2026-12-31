# M202: Right-hand sides past one launch

#52. A solve whose right-hand sides held more than 2^30 elements in all
(`dense_fits`) ran on the CPU, against the project's rule that work on "vk"
tensors runs on the GPU. That covered `solve`, `lu_solve`,
`solve_triangular`, `triangular_solve`, `cholesky_solve`, `ldl_solve` and
`lstsq`. The dense kernels offset matrices in 32 bits (M56), so one launch
takes at most 2^30 elements.

## Where the limit can be reached

A single tensor of more than 2^30 float32 elements is more than 4 GiB. Both
GPUs here refuse it before any solve: the HD 530's `maxBufferSize` is
4 GiB, and allocating 2^30 + 512 float32 elements failed at `.to("vk")`;
the AMD iGPU's is 2 GiB. So the CPU route was reachable only on GPUs with
larger buffers (NVIDIA's, for one), which we cannot run here. On the
HD 530, with right-hand sides just under the limit (8 x 8 matrices,
8 x 134217600 float32), the solves ran on the GPU: `solve` 14.3 s,
`lu_solve` 12.6 s, `solve_triangular` 8.9 s, `triangular_solve` 13.7 s.
`cholesky_solve` ran out of device memory (a 4 GiB copy), and `ldl_solve`
lost the device (below).

## Pieces

- Every solve now runs in pieces (`solve_in_pieces`). Where one matrix's
  columns are more than a launch takes (2^30 / n), they go in slabs of at
  most that many, as equal as can be, each copied to a contiguous tensor,
  solved, and copied back. In each slab, the matrices go in pieces of at
  most one launch's, and M201's work bound.
- `solve_triangular` and `triangular_solve` (`tri_solve`), `lu_solve` (and
  `solve`, `inv`, ...) and `ldl_solve` use it; `cholesky_solve` goes
  through `solve_triangular`. `dense_fits` is gone, and the triangular and
  LDL solves take any number of matrices (`gpu_matrices_any`), as M200's
  LU family does.
- `lstsq` drops the check too: its right-hand sides go through matrix
  products, which already run in pieces of at most 524032 rows or columns
  (`gemm`, #131). Its factorisation (an SVD) still takes one launch's
  matrices.

A matrix has at most 2^30 elements (n at most 32768), so a slab has at
least 16384 columns (half of 2^30 / n), and takes the route all its
columns would:
products of block inverses, not `trsv` (at most 128 columns, M188), nor
LU_SOLVE (at most two workgroups of columns). Each column of a solve is
computed on its own, so each result is that of a smaller solve.

The work bound (M201) applies to the matrices of a piece, not to the
columns: products of many columns are fast (on the AMD iGPU, slabs of
2048 columns made a solve of 4096 columns 10 to 25% slower, with no long
dispatch before), and LDL_SOLVE's dispatch time does not shrink with fewer
columns (below).

## LDL_SOLVE

LDL_SOLVE gave each matrix one workgroup, a thread per column. With one
matrix and 134 million columns, one workgroup looped 524288 times, and
on the HD 530 the device was lost: probably that one long dispatch (i915
cancels work after 20 s), or memory pressure after `cholesky_solve`'s
failed 4 GiB allocation just before. We could not read the kernel log.
Now the columns of a matrix spread over as many workgroups as they need, at
most 65535 (a second grid dimension), with each column's arithmetic
unchanged. The same solve then took 6.2 s on the HD 530, with no dispatch
of 0.5 s or more and the device kept.

LDL_SOLVE stays unblocked: each column's thread walks all of L, so for
large matrices a dispatch takes as long however few its columns. On the
AMD iGPU, one matrix of 1024 x 1024 with 4096 right-hand sides took 0.56 s
in one dispatch in float32, and 1.0 to 1.5 s in float64 (half as many
columns: 0.53 s and 0.95 s). A blocked LDL solve (LAPACK's `sytrs2` form,
triangular solves by blocks) would fix that; it is not part of this note.

## Bits

`test_solves_in_pieces_match` runs the solves in subprocesses, whole and
in pieces, and compares the bytes. It uses `TORCH_VK_DENSE_ELEMENTS=n`, a
new switch that can only lower the 2^30 limit, so slabs and pieces happen
at small sizes:

- 4 matrices of 40 x 40 with 1200 right-hand sides, and 2 of 100 x 100 with
  700, at 32768 elements a launch: slabs of 600 and of 233 columns;
- 120 matrices of 8 x 8 with 4 right-hand sides, at 1024 elements a launch
  (pieces of 15 matrices), and under the work bound (`TORCH_VK_LU_WORK=20000`,
  pieces of 24).

All four dtypes are covered: `solve`, `lu_solve` (also adjoint),
`solve_triangular` left and right, `triangular_solve`, `cholesky_solve`
(also with one factor broadcast over a batch of right-hand sides) and
`ldl_solve`. The test passed on the AMD iGPU, the HD 530 and lavapipe (with
the validation layer). An earlier version of the same comparison, with
larger sizes (3000 and 2000 columns, a slab bound from the work bound too),
matched on the AMD iGPU in 100 of 100 outputs.

## Timings

The triangular and LDL solves now take M201's bound on their matrices too
(before, only the LU family's did). AMD iGPU, `TORCH_VK_LU_WORK=0` → the
bound, best of 10 after 3 warm-ups, median of three alternated runs, ms:

| dtype | B | n | k | lu_solve | solve_triangular | ldl_solve |
|--|--:|--:|--:|--|--|--|
| float32 | 4096 | 64 | 1 | 11.5 → 10.8 | 14.9 → 14.9 | 30.0 → 30.9 |
| float32 | 4096 | 64 | 64 | 53.4 → 54.6 | 28.0 → 27.8 | 138 → 143 |
| float32 | 1024 | 64 | 256 | 27.4 → 27.1 | 17.2 → 17.3 | 107 → 111 |
| float32 | 4096 | 32 | 8 | 4.59 → 4.62 | 4.25 → 4.29 | 7.48 → 7.37 |
| float32 | 64 | 256 | 64 | 25.3 → 25.3 | 13.6 → 13.7 | 59.5 → 59.7 |
| float32 | 1 | 64 | 200000 | 14.2 → 14.4 | 9.56 → 9.37 | 51.9 → 51.8 |
| float64 | 4096 | 64 | 1 | 18.7 → 18.2 | 31.6 → 30.3 | 47.4 → 51.7 |
| float64 | 4096 | 64 | 64 | 125 → 127 | 67.2 → 68.4 | 280 → 288 |
| float64 | 1024 | 64 | 256 | 82.4 → 83.1 | 47.2 → 47.5 | 236 → 230 |
| float64 | 1 | 64 | 200000 | 51.6 → 51.6 | 30.7 → 30.7 | 166 → 166 |

All but one are within 4%; `ldl_solve` in float64 with 4096 matrices and
one right-hand side is 9% slower.
