# M197: Small LU pivots by subgroup reductions on Intel GPUs

#52, item 3. Batches of LU factorisations of 17 to 32 rows were slow on the
HD 530: `lu_factor` of 4096 matrices of 32 x 32 took 110 ms in float32 and
155 ms in float64, 30 times what 16 x 16 takes. M185's SMALL (rows in
registers, several matrices to a workgroup) takes at most 16 rows and
columns for 4 or more matrices, and PANEL (`getrf.slang`: one workgroup of
256 threads per matrix, the panel in global memory) the rest.

## Where PANEL's time goes

Measured with temporary switches that skip parts of the kernel (the results
then wrong, only the time counted): m1 skips the elimination's update, m2
the pivot search and its reduction, m3 both. 4096 matrices, best of 10, ms.

| PANEL | n = 24 | 32 | 48 | 64 |
|--|--:|--:|--:|--:|
| float32 | 78 | 110 | 231 | 349 |
| float32, m1 (no update) | 65 | 89 | 160 | 222 |
| float32, m2 (no pivot search) | 36 | 54 | 128 | 214 |
| float32, m3 (neither) | 23 | 32 | 64 | 93 |
| float64 | 110 | 155 | 337 | 512 |
| float64, m2 | 51 | 76 | 179 | 315 |
| float64, m3 | 34 | 47 | 97 | 145 |

At n = 32 in float32, the pivot search and its tree in shared memory are
57 ms (52%), the update through global memory 21 ms (19%), and the rest
32 ms: barriers, the memory fence and the pivot's global load at every
column. The global-memory traffic is not the limit (about 3 GB/s). ANV
compiles PANEL as SIMD16 with no spills, so about 9 matrices are in flight
on the GPU, and each column is about 8 dependent barriers and memory round
trips. It is latency, and too little of it overlaps.

SMALL forced on these matrices (C columns per thread, `L = 32 / C` threads
per row), same switches:

| SMALL, n = 32 | full | m1 | m2 | m3 |
|--|--:|--:|--:|--:|
| float32, C = 4 | 91 | 79 | 39 | 25 |
| float32, C = 8 (SMALL's choice) | 59 | 49 | 31 | 21 |
| float32, C = 16 | 102 | 74 | 61 | 33 |
| float64, C = 4 | 116 | 94 | 57 | 31 |
| float64, C = 8 (SMALL's choice) | 167 | 59 | 48 | 27 |
| float64, C = 16 | 114 | 79 | 73 | 38 |

SMALL as it is already beats PANEL at n = 24 and 32, given the right C.
ANV compiles C = 16, and float64 at C = 8, as SIMD8, which halves the
threads in flight; M185's mixed results at these sizes were that choice of
C in float64. And SMALL's tree (log2 of the rows' barriers a column) is
half its time.

## The kernel

`getrf_small.slang` is SMALL with each step's pivot found by subgroup
reductions:

1. The lane holding column j of each row puts the row's candidate and
   `a[r, j]` in shared memory.
2. Barrier.
3. Every subgroup reduces its matrix's candidates alike: each lane takes
   rows / lanes of them, then `WaveActiveMax` of the best value's bits and
   `WaveActiveMin` of the position among the lanes holding that value.
   Every thread then knows the pivot without another barrier.
4. The pivot row's lanes put it in shared memory.
5. Barrier.
6. The elimination.

The shared arrays are double-buffered by the step's parity, so no barrier
ends a step: two barriers a column, against SMALL's 3 + log2(rows), 8 at
n = 32.

The results are SMALL's, and PANEL's, bit for bit:

- **Pivots.** The preference (largest |a[., j]|, izamax's |re| + |im| for
  complex; NaN first; then the lowest position) is a strict total order,
  since positions are unique. The order the candidates are compared in
  cannot change the winner.
  - Non-negative values order as their bits, so the reduction compares
    those: plus one, with -1 (not a candidate) as 0 and every NaN as the
    largest key.
  - float64 takes two reductions, high word then low.
  - The position and the row travel as one key, `position × 256 + row`.
- **Arithmetic.** It is SMALL's, in SMALL's order: `l = a[r, j] / pivot`,
  then `a[r, c] -= l pivot[c]` for each later column.

Square and tall matrices only. For wider ones, PANEL's route updates the
columns right of its panel by products after the panel, which round
differently from getf2's elimination of the whole width, which SMALL does.
So wider ones keep PANEL.

Details:

- **Shared memory.** 14 KiB in float64: the candidates' values and keys,
  column j and the pivot rows, 256 of each, double-buffered. The HD 530
  rounds a workgroup's shared memory up to a power of two. A first version
  also kept the rows separately, plus a 4-byte flag: just over 16 KiB, so
  32 KiB, and two workgroups a subslice rather than three. That took SMALL's
  float64 from 116 to 174 ms at n = 32. The rows now travel in the keys, and
  the flag lives in a key slot written later.
- **Subgroups.** The pipeline requires subgroups of 16 lanes, full
  (`kernels.rs`, as `getrf_tall`'s), and the device must have subgroup
  votes and arithmetic. Which threads form a subgroup is not assumed. Once
  per workgroup, `WaveActiveAllEqual` checks that every subgroup's threads
  are of one matrix; if one is not, each step's pivot comes from SMALL's
  tree, with the same pivot. `TORCH_VK_LU_SMALL_SG=tree` forces that
  fallback, for the tests.
- **The shuffle version.** A butterfly of shuffles (`WaveReadLaneAt`,
  `lane ^ offset`) in place of the max and min reductions was slower on the
  HD 530: float32 n = 32 in 45.6 ms against 37.5, float64 111 against 80.
  ANV turns a shuffle by a varying lane into indirect register moves.
- **C, the columns per thread.** 8 in float32 and 4 in the wider types.

## Timings

HD 530, `lu_factor`, best of 10 after 3 warm-ups, ms; random normal
matrices. Before is the route without the kernel (`TORCH_VK_LU_SMALL_SG=0`:
PANEL), after the default.

| dtype | B | n = 17 | 24 | 32 |
|--|--:|--|--|--|
| float32 | 4096 | 51.4 → 17.6 | 77.9 → 25.8 | 110 → 37.4 |
| float32 | 256 | 4.54 → 2.73 | 5.28 → 3.30 | 7.24 → 4.38 |
| float32 | 4 | 0.71 → 0.65 | 1.00 → 0.72 | 1.15 → 0.93 |
| float64 | 4096 | 72.3 → 40.0 | 110 → 57.4 | 155 → 80.3 |
| float64 | 256 | 4.92 → 4.27 | 7.70 → 4.89 | 10.3 → 5.46 |
| float64 | 4 | 1.01 → 0.64 | 1.21 → 0.77 | 1.54 → 1.26 |
| complex64 | 4096 | 54.1 → 28.4 | 82.4 → 40.5 | 117 → 56.9 |
| complex64 | 256 | 4.74 → 3.83 | 5.52 → 4.44 | 7.66 → 4.58 |
| complex64 | 4 | 0.81 → 0.64 | 0.96 → 0.69 | 1.27 → 0.72 |
| complex128 | 4096 | 168 → 82.8 | 251 → 119 | 354 → 168 |
| complex128 | 256 | 10.8 → 5.47 | 16.1 → 7.77 | 22.6 → 10.9 |
| complex128 | 4 | 1.30 → 0.90 | 1.70 → 1.01 | 2.11 → 1.26 |

At n = 32 that is 0.34 of the time in float32, 0.52 in float64, 0.49 in
complex64 and 0.47 in complex128.

With SMALL's tree in place of the reductions (`=tree`), 4096 matrices of
32 x 32 take 57.2 ms in float32, 114 in float64, 93.1 in complex64 and 231
in complex128.

## Bits

On the HD 530 and on the AMD iGPU, the outputs (LU, pivots, info) of the
route without the kernel and of the kernel, with the reductions (`=1`) and
with the tree (`=tree`), are identical. The 306 cases:

- **Dtypes:** float32, float64, complex64 and complex128.
- **Shapes:** 17, 20, 24, 31 and 32 square, plus 32 x 20, 32 x 8 and
  24 x 1.
- **Batches:** 4, 256 and 4096; float32 also 65535 at n = 17 and 32.
  `lu_factor` takes at most 65535 matrices in a launch, and none of its
  callers splits a larger batch: on main and here, 70000 raise "no Vulkan
  kernel".
- **Inputs:** random normal; with a NaN, a column of infinities, a zero row
  and a zero column; integers in [-2, 2] (exact ties); Hadamard matrices
  (every candidate tied).

`test_lu_small_subgroups_match` runs a smaller set, plus wider matrices
and 48 and 64 columns against SMALL, in every dtype the device has, for `0`,
`1` and `tree`. `test_lu_panel_routes` runs the LU tests with each.

On the AMD iGPU the default route is unchanged (the kernel is for Intel GPUs
only). `lu_factor` of 4096 matrices of 17, 24 and 32 columns: 3.1, 6.0 and
10.4 ms in float32 and 6.3, 9.8 and 15.8 in float64, the same with the
switch off. Forced there (`=1`), it took 1.6, 5.7 and 4.5 ms and 4.8, 7.8
and 12.0. AMD's routes are M196's business, so it is not a default there.

## 33 to 64 rows: not yet

With 33 to 64 rows, four threads per row hold 16 columns each. ANV spills
that at SIMD16, which the pipeline requires: 17 spills in float32, 45 in
float64. Forced on 4096 matrices (`=1`), against PANEL:

| dtype | n = 40 | 48 | 64 |
|--|--|--|--|
| float32 | 176 | 218 (PANEL 231) | 310 (PANEL 349) |
| float64 | 342 | 442 (PANEL 337) | 680 (PANEL 512) |
| complex64 | 423 | 540 | 808 |
| complex128 | � | 1489 | 2084 |

So it stays at 32 rows. The next thing to measure for 33 to 64 is a layout
with two rows of 8 columns per thread, rather than one of 16.
