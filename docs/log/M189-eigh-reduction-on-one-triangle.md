# M189: eigh's reduction on one triangle (not adopted)

#52, items 4 and 5. A negative result: where `eigh`'s time goes at n = 1024,
and two attempts to cut the tridiagonal reduction, neither of which is on
main. Measured on the AMD integrated Radeon (Windows) and the Intel HD 530
(Mesa), 2026-12-30.

## Where the time goes

`tridiag_eigh` (`csrc/dense.cpp`) runs three phases: the reduction to
tridiagonal form (`latrd`: per column a SYMV launch and a FIN launch, and a
trailing update of the matrix after each 32-column panel), divide and
conquer (`stedc`, QL leaves of at most 32), and the back-transformation by
the reflectors (`apply_q`). Phase times at n = 1024, one warm call, with a
synchronisation after each phase (ms):

| GPU, dtype | eigh | reduction | divide and conquer | back-transformation |
|---|--:|--:|--:|--:|
| AMD, float32 | 102 | 72 (70%) | ~14 | 17.5 |
| AMD, float64 | 195 | 110 (56%) | ~36 | 49 |
| HD 530, float32 | 339 | 230 (68%) | ~100 | 57 |
| HD 530, float64 | 652 | 380 (58%) | ~145 | 144 |

AMD runs 2661 launches per call, 2234 of them in the reduction and 256 in
the back-transformation.

Divide and conquer, by step (float32 / float64, ms):

| step | AMD | HD 530 |
|---|--:|--:|
| QL leaves | 2.4 / 2.7 | 8.5 / 17 |
| deflation (PREP) | 1.55 / 2.5 | 8.6 / 8.2 |
| rotations (ROT) | 0.49 / 0.43 | |
| secular equation | 0.99 / 4.94 | 13 / 25 |
| z-hat (ZHAT) | 0.73 / 1.01 | |
| eigenvectors (VEC) | 1.09 / 2.35 | 8.2 / 7.5 |
| sort and gather (45 launches) | 1.82 / 2.06 | 12 / 8.5 |
| building QM | 1.3 / 1.5 | 10.5 / 6.8 |
| QM · U products | 3.7 / 17.5 | 34 / 63 |

(The HD 530's per-step figures carry a larger synchronisation cost, about
130 µs per launch against AMD's 76 µs, so they overstate the small steps.)

So item 5, a parallel deflation, would save at most 1.3–2.5% of `eigh` on
either GPU: the single-thread deflation is not where the time goes. The
reduction is.

### The reduction

Each column's SYMV reads the whole trailing matrix (full rows, eight rows
per workgroup), so over n columns it reads about n³/3 elements, twice what
a symmetric product needs. Measured against a plain matrix-vector sweep over
the same shrinking matrices (float32 / float64, ms):

| | AMD | HD 530 |
|---|--:|--:|
| reduction | 72 / 110 | 230 / 380 |
| the same matrix-vector sweep | 37.5 / 51.5 | 77 / 142 |
| reading the full rows at copy bandwidth | 27 / 53 | 60 / 119 |
| trailing updates alone | 6.5 / 22 | 24 / 70 |

The AMD split, net of synchronisation: SYMV about 36 / 56 ms, FIN about
15 / 18 ms. On top of the bandwidth, each SYMV workgroup first recomputes the
column's reflector (the norm of the column below the diagonal), and each
column pays two launches and the gap between them.

## Attempt 1: SYMV and the trailing update on one triangle

Reads half the matrix per column, as LAPACK's `dsymv` does:

- SYMV tiles the lower triangle in 32 × 32 tiles, four tiles to a workgroup
  on a 2D grid (row blocks × column chunks, early exit above the diagonal).
  Each tile contributes A_ij v_j to its rows and A_ijᵀ v_i to its columns;
  the shares go to a buffer of per-chunk partial vectors, which FIN sums in
  a fixed order (eight loads at a time), so the result does not depend on
  scheduling.
- A new trailing update (`LATRD_SYR2K`) updates only the lower triangle,
  one 32 × 32 tile per workgroup, four columns of V and W staged in shared
  memory.
- FIN stays one launch per column.

Times before → after (eigh / reduction, ms):

| | AMD eigh | AMD reduction | HD 530 eigh | HD 530 reduction |
|---|--:|--:|--:|--:|
| float32, n = 256 | 13.3 → 13.7 | 7.3 → 7.6 | 37.9 → 40.4 | 24.7 → 29.7 |
| float32, n = 512 | 34.0 → 31.6 | 19.9 → 19.4 | 92.8 → 111 | 54.8 → 73.4 |
| float32, n = 1024 | 101.7 → 94.7 | 72.1 → 64.4 | 339 → 520 | 229 → 411 |
| float64, n = 256 | 18.0 → 19.1 | 8.6 → 9.9 | 54.9 → 57.6 | 30.0 → 29.4 |
| float64, n = 512 | 50.5 → 51.1 | 25.5 → 26.9 | 153 → 177 | 79.6 → 104 |
| float64, n = 1024 | 195.6 → 186.5 | 110.3 → 99.5 | 652 → 879 | 381 → 606 |

On AMD that is 5–7% at n = 1024 and nothing, or a small loss, below it; on
the HD 530 it is 6–53% slower everywhere.

Where the AMD time went, per phase with a synchronisation after each launch
(float32 / float64, ms):

| | before | after |
|---|--:|--:|
| SYMV | 114 / 133.5 | 102 / 132 |
| FIN | 93 / 96 | 97 / 103 |
| trailing updates | 10.4 / 22.4 | 4.6 / 11.0 |

The trailing updates halved, as expected. SYMV barely moved: with the tile
loop removed (each workgroup only forming the reflector and writing its
shares) the lower-triangle SYMV still took 86 / 99 ms, which is about
8 / 21 ms of fixed cost over the launches' synchronisation, against
16 / 33 ms for the tile work itself. Halving the reads halves only the second
part. FIN, which now sums more partial vectors, got 4–7 ms slower.

The HD 530 slows down in SYMV (1014 → 1571 ms with per-launch
synchronisation, float32) and FIN (529 → 600). The likely causes, not
separated: register pressure from preloading 16 values per thread on its
narrower SIMD, and half of the 2D grid's workgroups exiting at once (the
tiles above the diagonal), which still cost a dispatch slot each on that
GPU.

Accuracy matched main's (residual ‖A V − V Λ‖ / ‖A‖, orthogonality
‖Vᴴ V − I‖; n = 1024 unbatched, real dtypes):

| | main residual | new residual | new orthogonality |
|---|--:|--:|--:|
| AMD, float32 | 7.9e-6 | 7.4e-6 | 4.3e-6 |
| AMD, float64 | 1.8e-14 | 1.4e-14 | 4.8e-15 |
| HD 530, float32 | 8.8e-6 | 8.2e-6 | 2.5e-6 |
| HD 530, float64 | 2.5e-14 | 1.8e-14 | 3.3e-15 |

Batched and small cases (n = 5 to 512, batches of 4 to 16, all four dtypes)
were of the same order as main's, for example B = 8, n = 100 on the HD 530:
float32 1.8e-6, float64 4.8e-15, complex64 2.1e-6, complex128 3.3e-15. The
results are not bit-identical to main's, since the products are summed in a
different order.

Not adopted: a few percent on AMD at n = 1024 only, a clear loss on the
HD 530, and an extra kernel to maintain.

## Attempt 2: the reflector's norm from FIN's partials

Aimed at the fixed cost found above, with the existing full-row SYMV: FIN,
which already writes the next column, also writes per workgroup the largest
magnitude of that column below its diagonal and the sum of squares scaled by
it; the next SYMV combines these partials (as LAPACK's `dnrm2` combines
scaled sums) instead of reading the column twice to form its norm. One more
small buffer, no extra launches.

The accuracy was unchanged (float32, n = 1024: residual 7.1e-6; float64:
1.7e-14). The time was too (AMD, ms):

| | main | with the partials |
|---|--:|--:|
| float32, n = 256 / 512 / 1024 | 13.3 / 34.0 / 101.7 | 13.0 / 32.2 / 101.9 |
| float64, n = 256 / 512 / 1024 | 18.0 / 50.5 / 195.6 | 18.0 / 50.9 / 194.8 |

So the norm is not the fixed cost: reading one column is cheap next to the
matrix, and what each SYMV pays up front is more likely the launch and the
wait for the previous FIN. With no gain on AMD (the threshold was 5 ms at
n = 1024) it was not measured on the HD 530.

## What is left

The reduction's cost is the per-column launch pair and the dependency
between them, not the reads alone. What would remove that is the two-stage
reduction (dense to band by blocked products, then band to tridiagonal),
which moves most of the work into large products; it is a much larger
change (weeks) with an uncertain gain on these GPUs, and is not started.
The back-transformation (`apply_q`, 17.5 / 49 ms on AMD) and divide and
conquer's QM · U products (3.7 / 17.5 ms) are already products.
