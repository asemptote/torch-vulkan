# M227: eigh of many small matrices, the reduction in one dispatch and QL a lane a matrix

#52 item 3, after M226's profile of batched small matrices: `eigh` of
1024 matrices of 64 rows took 104 ms on the AMD iGPU and 984 ms on the
HD 530 (float32). Two parts of it scaled badly with the batch:

- the tridiagonal reduction (`latrd.slang`, zhetrd's panels): two
  dispatches a column and a product a panel, so about 190 launches for
  64 rows whatever the batch, each a handful of workgroups a matrix;
- implicit QL (`tridiag.slang`'s QL, below 64 rows and on divide and
  conquer's leaves of 32): a workgroup of 256 a matrix with only its
  thread 0 iterating, so the GPU holds few matrices at a time. On the
  HD 530 it was 30 to 65% of `eigh` (traced).

## The reduction in one dispatch (SMALL)

`latrd.slang`'s SMALL reduces matrices of at most 64 rows whole in one
dispatch, unblocked as LAPACK's zhetd2 (lower): for each column k, the
reflector (zlarfg, the same arithmetic as SYMV's), x = tau A22 v,
x += -1/2 tau (x^H v) v, then A22 -= v x^H + x v^H over both triangles.
64 lanes a matrix, a lane a row of A22 for the product and a column for
the update, four matrices a workgroup; the norms and x^H v are sums over
the 64 lanes by a fixed tree in shared memory, about 25 barriers a column.
A dispatch takes at most about 2^26 / n^3 matrices (256 of 64 rows; about
45 ms on the HD 530), so the batch is split into dispatches that stay
short.

A first version ran the blocked kernels' steps (SYMV, FIN) one after the
other inside one workgroup a matrix, giving the same bits as today's
route up to 32 rows. It was faster on the AMD iGPU but two to three times
slower on the HD 530 (the reduction of 64 matrices of 64 rows: 100 ms,
against 11 ms for SMALL), as a workgroup a matrix with a barrier between
every stage left the HD 530's EUs idle.

SMALL sums in another order than the blocked route, so the two round
differently: eigenvalues and vectors are not bit for bit the same as
before. Accuracy is the same: over float32, float64, complex64 and
complex128, n from 4 to 65, against float64 eigenvalues on the CPU, the
largest eigenvalue error was 0.17 to 1.5 n eps |A|, the residual
|A V - V W| 0.2 to 1.06 n eps |A| and the orthogonality |V^H V - I| 0.12 to
1.8 n eps, by either route (lavapipe, validated). The tests' tolerances
are unchanged. `TORCH_VK_EIGH_REDUCE_SMALL=0` keeps the blocked
reduction.

## QL a lane a matrix (PACKED)

`tridiag.slang`'s PACKED runs QL with a lane a matrix: L = min(256,
QL_SHARED / n) matrices a workgroup (QL_SHARED: 1024 float32 entries, 512
float64), their d and e interleaved in the same shared memory as QL's
(entry i of lane j at i L + j, so a warp's reads fall in different banks),
copied in and out by the whole workgroup. Each lane runs QL's thread 0's
code (`ql_run`, now shared by both): the same operations in the same
order, so the same results bit for bit. Checked over the four dtypes,
n = 4 to 100 (QL and divide and conquer's leaves), batches of 5, 70 and
300, with and without vectors: 56 of 56 cases identical on the HD 530
and on lavapipe (validated). Lanes of a warp whose matrices take
different numbers of iterations wait for each other, but on the HD 530
that cost far less than the idle threads. A pass's budget (at most cap
rotations a matrix) is unchanged, so a dispatch is no longer than
before. `TORCH_VK_EIGH_QL_PACKED=0` keeps a workgroup a matrix; PACKED is
taken whenever two matrices fit a workgroup's shared memory (n <= 512
float32, 256 float64), that is always below 64 rows and for the leaves,
except on AMD GPUs (below).

## Timings

HD 530, `eigh` with vectors, best of 5 (ms), x mode, 1-minute load under 4;
before (main) → SMALL → SMALL and PACKED (the default), two rounds each,
the round ranges given:

| dtype | batch | n | main | SMALL | SMALL + PACKED |
|---|--:|--:|--:|--:|--:|
| float32 | 1024 | 64 | 984 to 999 | 602 to 603 | 327 to 341 |
| float32 | 1024 | 32 | 330 to 337 | 222 to 224 | 81 to 85 |
| float32 | 1024 | 16 | 96 to 97 | 66 to 68 | 25 to 27 |
| float32 | 1024 | 8 | 32 to 34 | 23 to 24 | 13 |
| float32 | 1024 | 4 | 15 to 17 | 10 to 15 | 7 to 13 |
| float32 | 64 | 64 | 70 | 42 to 45 | 25 to 28 |
| float32 | 64 | 32 | 27 | 18 to 19 | 11 to 12 |
| float64 | 1024 | 64 | 2053 to 2138 | 1478 | 824 to 852 |
| float64 | 1024 | 32 | 698 to 714 | 533 | 194 to 195 |
| float64 | 1024 | 16 | 206 to 208 | 163 | 63 to 65 |
| float64 | 64 | 64 | 137 to 138 | 99 to 102 | 58 to 60 |
| float64 | 64 | 32 | 51 to 53 | 40 to 43 | 19 |

Single matrices (batch 1, n = 8, 32, 64) were 4 to 23 ms by every route,
the differences within the rounds' noise. Float64 at 64 matrices of 8 rows
was slower with SMALL (7 to 13 ms → 17) and back to 13 to 14 with PACKED.

Traced on the HD 530 (each launch waited for), 1024 matrices of 64 rows:
float32 1110 → 689 (SMALL) → 413 ms (PACKED), QL's kernel 297 → 0 ms
(PACKED: not in the top five); float64 2337 → 1605 → 963 ms, QL 751 →
93 ms. The largest pieces left are divide and conquer's merge (stedc),
the rotations' application (ROT) and the products.

## PACKED off on AMD GPUs

On the AMD iGPU (680M) `every_kernel_builds` passed with validation, but the
eigh tests lost the device. pytest's progress against its collected order
puts the loss in `test_eigh_reduce_small` for 5 matrices of 17 rows in
float32 (the parent process's first failure; every test after it failed
too): the four dtypes of 6 matrices of 4 rows just before it passed, after
`test_eigh_small_route`'s subprocess (the eigh tests again with
`TORCH_VK_EIGH_SMALL=0`) had itself failed, its output too short to show
where. The same reduction in one dispatch (SMALL) had passed these tests
on that GPU as a prototype, when QL still ran a workgroup a matrix; PACKED
had not run there before. So PACKED is off by default on AMD GPUs until the
loss is understood (`TORCH_VK_EIGH_QL_PACKED=1` takes it there), and SMALL
stays on. Reading the kernels found no access out of range (every load and
store of a lane without a matrix is guarded, and QL's indices stay within
0..n - 1), and lavapipe with GPU-assisted validation reported nothing for
batches that leave workgroups partly filled (1, 5, 13, 257 and 300
matrices of 4 to 64 rows). One load in SMALL, the column's row for a lane
past the matrix, is now kept in range as a precaution (Slang emits it
under a branch, so it did not run), and `test_eigh_reduce_small` adds
batches of 13, 257 and 301.

The cause, confirmed: one run of `eigh` of 5 matrices of 17 rows in
float32 on the 680M, traced (`TORCH_VK_TRACE=1`), with PACKED forced on
and SMALL off (`TORCH_VK_EIGH_QL_PACKED=1 TORCH_VK_EIGH_REDUCE_SMALL=0`),
lost the device in its first QL dispatch: the reduction by panels
(`latrd`) and its copies ran, and the last kernel recorded was
`tridiag_f32 [2, 1] grid 1x1x1`, op 2 being PACKED, one workgroup for
the five matrices. SMALL took no part in it. The run with SMALL alone
was not made, to spare the GPU a second loss.

What in PACKED could do it, looked for off that GPU (the lab's HD 530,
lavapipe, and the kernel's SPIR-V), with no cause found:

- The loss is in PACKED's own dispatch: with `TORCH_VK_TRACE=1` the
  runtime waits for each kernel before queuing the next, and the wait
  after `tridiag_f32 [2, 1]` is what failed.
- Nothing assumes a subgroup size: the kernel has no subgroup operations
  (none in its SPIR-V), and a lane's matrix is `z0 + t` whatever the
  width of a wave, 32 or 64.
- Barriers: PACKED's two are in uniform control flow (after the
  copy-in loop, and after the lanes' QL), reached by every invocation of
  the workgroup; `ql_run` has none.
- Shared memory: 8 KiB (two arrays of 1024 float32, or 512 float64), and
  entry i of lane j at i L + j stays below QL_SHARED (at n = 17, L = 60:
  at most 16 x 60 + 4 = 964).
- Global memory: every address is for a matrix below the batch
  (k = min(L, B - z0) lanes live, B the push constant `pad`, which the
  host sets and whose offset, 68, matches the shader's); the log is
  written at most `cap` entries a matrix (a pass's budget counts the
  rotations it logs).
- The loops end: a pass stops after `cap` rotations' worth of
  iterations, or 60 iterations of one eigenvalue (then it reports no
  convergence), so a lane does at most a few tens of thousands of
  operations at n = 17, far too few to reach a watchdog.
- The SPIR-V passes `spirv-val`, and lavapipe with GPU-assisted
  validation reported nothing for batches that leave lanes idle.

What is left is how the AMD driver compiles this specialisation: `ql_run`
inlined with its shared-or-global branches, taken by a few lanes of a
wave in loops of different lengths, where QL takes it on one thread.
Without that GPU to run variants on, or AMD's offline compiler to read
its ISA (Radeon GPU Analyzer), this stays open, and PACKED stays off
on AMD GPUs.

AMD iGPU (680M), PACKED off: `every_kernel_builds` under validation and
the eigh tests pass (98 passed, 12 skipped). Timings, quiet, two rounds,
1024 matrices of 64 rows: float64, a fresh process each, 306 to 310 ms
by panels, 272 to 273 with SMALL. float32 was timed only earlier, in one
process with the other sizes while that GPU's fast memory had run out
(M266): 119 to 121 by panels, 92 with SMALL; float64 in that run, 650
against 850, is not counted.

## Tests

`test_eigh_reduce_small` (four dtypes, 4 to 64 rows, and 300 matrices of
64 rows, two dispatches); `test_forced_routes` runs the eigh tests again
with `TORCH_VK_EIGH_REDUCE_SMALL=0` and with `TORCH_VK_EIGH_QL_PACKED=0`;
whole against pieces (`test_factorisations_in_pieces_match`) now takes
SMALL for its 40-row eigh.
