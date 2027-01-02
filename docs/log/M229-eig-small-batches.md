# M229: eig of many small matrices, four a workgroup

#52 item 3, after M227 and M228. Below 256 rows `eig` reduces each
matrix to Hessenberg form in one kernel (HESSENBERG) and iterates
single-shift QR sweeps on it (QR, 8 sweeps a dispatch), both a workgroup of
256 threads a matrix. At 64 rows and fewer most of those threads have
nothing to do: HESSENBERG's sums cover n - k - 2 rows, QR's rotations 2 rows
and n + k + 3 columns. Traced on the HD 530, QR was 60 to 88% of `eig`
(float32, 1024 matrices of 32 rows: 902 of 1253 ms).

## Packed kernels

HESS_PACKED and QR_PACKED (`eig.slang`, ops 13 and 14) give each matrix 64
lanes and put four matrices in a workgroup.

- HESS_PACKED is HESSENBERG with the workgroup's 256 threads replaced by a
  matrix's 64 lanes. Each lane takes the rows, columns and sums the thread
  of the same index took (at most n <= 64 of each, or 2n rows for the
  right update, two a lane), and each sum is a tree over the 64 lanes.
  HESSENBERG's tree over 256 threads only adds zeros in its first two
  levels (threads past n hold none), so the sums, and everything else, come
  out the same, bit for bit. A matrix whose reflector is the identity skips
  the step's work but not its barriers.
- QR_PACKED runs QR's sweeps in lockstep across the four matrices, so that
  the workgroup's barriers stay uniform while each matrix deflates and
  sweeps on its own schedule. Each step is either a deflation scan or one
  Givens rotation of a sweep, in three stages separated by barriers:
  (1) reads: the scan for the lowest negligible subdiagonal, or the
  rotation's f, g and its (c, s); (2) the deflation's zero and hi, or the
  rotation of rows k, k + 1; (3) a new sweep's Wilkinson shift, or the
  rotation of columns k, k + 1 of H and Z, and the bulge's zero. The steps
  continue while any matrix of the workgroup has one to take (its budget of
  8 scans a dispatch, as QR's). Each matrix does QR's operations in QR's
  order, so again the same bits.

Checked: `test_eig_packed_matches_one_kernel` compares `eig` and `eigvals`
by either route byte for byte, over float32, float64, complex64 and
complex128, 2 to 64 rows, 70 matrices over 18 workgroups. It passed on the
HD 530 and on lavapipe (validated).

The packed route is taken from 2 to 64 rows and for batches of at least
four. A single matrix was up to about a third slower packed (32 rows,
float32: 27 to 29 ms → 34 to 38), as it has 64 lanes instead of 256 and
five barriers a step instead of three. `TORCH_VK_EIG_PACKED=0` keeps a
workgroup a matrix. The routes by columns and the multishift QR (from 256
and 512 rows, or forced by `TORCH_VK_EIG_COLUMNS=1`,
`TORCH_VK_EIG_MULTISHIFT=1`) are unchanged.

## Timings

HD 530, `eig` with vectors, best of 5 (ms), x mode, 1-minute load under 4,
two rounds (ranges):

| dtype | batch | n | one a workgroup | packed |
|---|--:|--:|--:|--:|
| float32 | 1024 | 32 | 1110 | 538 to 545 |
| float32 | 1024 | 16 | 290 | 128 to 130 |
| float32 | 1024 | 8 | 80 | 37 to 38 |
| float32 | 256 | 64 | 1187 to 1188 | 772 to 774 |
| float32 | 64 | 64 | 298 to 299 | 188 to 194 |
| float32 | 64 | 32 | 80 | 45 to 47 |
| float64 | 1024 | 32 | 4994 to 4998 | 1869 to 1870 |
| float64 | 1024 | 16 | 1312 to 1313 | 483 to 484 |
| float64 | 1024 | 8 | 350 to 351 | 138 |
| float64 | 256 | 64 | 5068 to 5080 | 2326 to 2327 |
| float64 | 64 | 64 | 1275 to 1279 | 596 to 598 |
| float64 | 64 | 32 | 322 to 324 | 135 |

Traced, QR's kernel: float32 1024 x 32, 902 → 413 ms; float64 1024 x 32,
4620 → 1634 ms; float64 256 x 64, 4661 → 2016 ms. HESSENBERG: float32
1024 x 32, 168 → 72 ms. QR remains the largest part (53 to 77%): the
sweeps themselves, a rotation at a time, are what a faster route would
have to change (a double-shift or multishift sweep for small matrices;
not done here).

AMD iGPU (680M): validation, tests and timings still to come.
