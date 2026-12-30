# M198: The LU family on more matrices than one launch takes

`lu_factor` and `solve` on 70000 matrices of 6 x 6 had no GPU route ("no
Vulkan kernel"). A launch takes at most 65535
workgroups a grid dimension, and the dense kernels offset matrices in 32
bits, so `gpu_matrices` refused a batch of more than `chunk_matrices` (65535
matrices, or 2^30 elements in all). Cholesky already ran in pieces of that
many (`gpu_matrices_chunked`); the LU family did not.

Now `lu_factor` runs in pieces: the factors, pivots and info are allocated
whole, and each piece factors its own rows of them, as one launch's batch
would. `lu_solve` does the same (the right-hand sides copied once, then
solved in place, a piece at a time: at most `chunk_matrices` of the
matrices and of the right-hand sides), and `apply_pivots` (`lu_unpack`'s
permutations) steps by one launch's matrices of its size rather than by
65535. Everything built on them takes any number of matrices:
`lu_factor(_ex)`, `lu`, `lu_unpack`, `solve(_ex)`, `inv(_ex)`, `det`,
`slogdet` and `lu_solve`.

The pieces are as equal as can be (70000 matrices: two of 35000, not 65535
and 4465). Every LU route that depends on the batch changes at 4 matrices
(M185, M197), and a piece of more than one launch's batch has at least
32768,
so each matrix takes the route, and gets the results, it would in a batch
of 10000.

## Bits

`lubig_check` (not in the repository): 70000 random matrices (A + 2I) and
two right-hand sides; each op's outputs against the same matrices in
batches of 10000, byte for byte. AMD iGPU, all identical:

| dtype | n |
|--|--|
| float32 | 8, 24, 40, 70 |
| float64 | 8, 24, 40 |
| complex64 | 8, 24, 40 |
| complex128 | 8, 24 |

At 70 x 70 in float32 the inputs are 1.4 GB, and `lu_unpack`, `lu` and
`inv`, which hold five more tensors of that size, were left out: the iGPU
has 8 GB. HD 530: see the PR.

`test_lu_family_more_matrices_than_a_launch` (float32, complex64): 70000
matrices of 6 x 6, every op whole against pieces of 20000, byte for byte,
and the inverse against the CPU's.

## Not changed

- `qr`, `eigh`, `svd`, `ldl_factor`, `lstsq` and the rest still take at
  most one launch's matrices, and above that run on the CPU.
- A right-hand side of more than 2^30 elements in all (`dense_fits`) still
  runs on the CPU, whatever the batch.
