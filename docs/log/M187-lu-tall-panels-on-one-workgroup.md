# M187: Tall LU panels on one workgroup

#52, item 1. `lu_factor` (and so `solve`, `inv`, `det`, ...) factors each
64-column panel with PANEL (M133), one workgroup per matrix, when the panel
has at most 128 rows (256 for 4 or more matrices), and otherwise with
START and a STEP per column over several workgroups (M30, M137): 65
dependent dispatches per panel. At n = 1024 the first 14 panels are taller
than 128 rows, so 924 of `lu_factor`'s 995 launches were STEPs; on the AMD
iGPU that was about 24 of its 26 ms.

PANEL itself does not scale to taller panels: it reads and writes the
panel in global memory at every column, with a device-scope barrier, and
at 256 rows it took 5.7 ms for a 256 x 64 panel on the AMD iGPU against
0.84 at 128 (M133's cut-off).

## getrf_tall

`shaders/getrf_tall.slang` factors a panel of up to 1024 rows on one
workgroup of 256 threads per matrix, a thread per row and ROWQ = 1, 2 or
4 rows a thread (a specialisation constant, the panel's height
rounded up). The panel goes through a strip of C columns at a time (16
for float32, 8 for the wider types), held in registers:

- **A strip's steps run in registers.** At step j each thread finds its
  best candidate among its rows. The rule is STEP's: largest |a| as izamax
  measures it, then the lowest position, NaN first. A butterfly of
  shuffles finds each subgroup's best. The lane holding that row then puts
  the candidate and the row's strip in a slot taken from a counter in
  shared memory. After the step's one barrier, every thread reduces the
  slots the same way to the pivot and eliminates its rows' strip against
  the pivot row. The slots and their counter are kept by step % 3, so one
  barrier a step is enough: a buffer is reused three steps later, and the
  counter is cleared, before the barrier, for the step after.
- **Then the trailing columns are updated once.** The strip goes back to
  memory, and the panel's columns right of it are updated in one pass:
  - U12, the strip's pivot rows there less their multipliers times the
    U12 rows above, is formed a column per thread in shared memory;
  - then every row not yet a pivot subtracts its multipliers (still in
    registers) times U12, 8 columns at a time with their loads issued
    together.

  A load after a store to the same buffer otherwise waited for it. Issuing
  the loads together took a 1024 x 64 panel from 1.0 to 0.93 ms in float32.

Rows stay where they are, with their positions in registers, as in PANEL,
and SWAP applies the interchanges after the panel. So the pivots are
chosen by STEP's rule over the same candidates. The columns right of a
strip are updated a strip at a time, as in LAPACK's blocked getrf2, rather
than a column at a time, so their values can differ from the STEP route's
in the last bits.

Subgroups: the kernel uses shuffles and broadcasts. vkcore creates it
with a required subgroup size (it is in `kernels.rs`'s SUBGROUP_KERNELS,
as gemmsg is), so every subgroup is full. The host routes to it only where
`vkt_kernel_subgroup_size` says it can run. A first version gave each
subgroup the slot t / S, which assumes which threads form a subgroup. A
counter does not assume that.

Two earlier designs were slower:
- **Barriers in place of subgroups.** The same strips with the pivot found
  by a 256-thread tree in shared memory take about 10 barriers a step. A
  1024 x 64 panel took 1.0 ms on the AMD iGPU (now 0.87), and about 30 µs
  a step on the HD 530.
- **A 1024-thread workgroup**, a row per thread: 1.08 ms against 0.87.

## Compile cost

slangc, one kernel per run, in a job object capped at 2 GB and 60 s
(main's `getrf.slang`, float32: 419 MB, 2.3 s):

| version | peak | time |
|---|--:|--:|
| first, in `getrf.slang`: the strip's steps fully unrolled, strip widths 4, 8 and 16 x ROWQ 1, 2, 4 and 8 | over 2 GB (stopped at the cap after 33 s) | - |
| the same with ROWQ 4 and C 16 only | 1467 MB | 56 s |
| `getrf_tall.slang`: only the loops over a thread's rows and strip unrolled, the step's column picked by comparison; float32 | 1053 MB | 8.2 s |
| the same, float64 / complex64 / complex128 | 590 / 745 / 718 MB | 4.4 / 7.1 / 6.7 s |

The first version's four dtypes, compiled at once by a build, used about
60 GB and stopped other builds on the machine. `getrf.slang` is unchanged:
the new kernel is its own module, so getrf's pipelines don't carry its code.

The driver compiles a pipeline on first use. Measured on the AMD iGPU, with
no torch-vulkan pipeline cache and the driver's cache cold for the new
module, the first `lu_factor` at n = 1024 (getrf_tall's three ROWQ
variants) took:

| | float32 | float64 | complex64 | complex128 |
|---|--:|--:|--:|--:|
| first call | 1.88 s | 1.07 s | 1.37 s | 1.69 s |
| next call | 18 ms | 31 ms | 35 ms | 79 ms |

The old route's first call took 46 to 91 ms, with the driver's cache warm
for main's getrf. A build where getrf.slang itself had changed took 1.6 to
3.0 s for the old route's first call.

## Timings

Best of five. "Old" is `TORCH_VK_LU_TALL=0` in the same build.

AMD iGPU:

| `lu_factor` | old, f32 | new, f32 | old, f64 | new, f64 |
|---|--:|--:|--:|--:|
| 1024 x 1024 | 26.0 ms | 17.3 | 37.7 | 31.8 |
| 4 x 1024 x 1024 | 87.0 | 26.9 | 182 | 64.0 |
| 512 x 512 | 8.76 | 6.07 | 10.7 | 9.01 |
| 2048 x 2048 (panels taller than 1024 rows: STEP) | 90.8 | 85.2 | 197 | 190 |
| one panel, 1024 x 64 | 1.00 | 0.87 | 1.63 | 2.33 |
| 16 panels, 16 x 1024 x 64 | 8.50 | 1.71 | 17.6 | 5.02 |

At n = 1024, `lu_factor` went from 995 launches to 99. complex64 went from
42 to 35 ms, and complex128 stayed at 78 to 79.

For float64, capping getrf_tall's panels (`TORCH_VK_LU_TALL_ROWS`, a
developer switch) at 512 or 768 rows was slower at n = 1024: 39.1 and
35.2 ms, against 32.5 with no cap and 42.9 for the old route. A single
1024-row float64 panel is slower on one workgroup, but the shorter panels
after it gain more.

HD 530, with getrf_tall forced on (`TORCH_VK_LU_TALL=1`):

| `lu_factor` | old, f32 | new, f32 | old, f64 | new, f64 |
|---|--:|--:|--:|--:|
| 1024 x 1024 | 45.1 ms | 62.4 | 81.8 | 133 |
| 512 x 512 | 17.1 | 19.1 | 24.4 | 35.2 |
| one panel, 1024 x 64 | 5.09 | 6.13 | 5.39 | 9.05 |

So getrf_tall is the default on AMD GPUs only. `TORCH_VK_LU_TALL=0`
turns it off and `=1` turns it on wherever it can run. NVIDIA and other
GPUs are not measured yet: the cluster has been unreachable. They keep
the STEP route until they are.

## One workgroup per matrix

A panel on one workgroup uses one compute unit for a single matrix. The
STEP route spreads each column over up to max(units, 16) workgroups, at the
cost of 65 dependent dispatches per panel. Which wins depends on the GPU:

- **AMD iGPU.** A dispatch with its barrier costs about 20 µs, so a tall
  panel's 65 launches take about 1.3 ms. One compute unit does the same
  panel in 0.87 ms (float32), even with the rest of the GPU idle. With
  several matrices, the one-workgroup panels fill the GPU: 16 panels of
  1024 x 64 took 1.71 ms against 8.50 (5x), and 4 matrices of 1024²
  took 3.2x less time.
- **HD 530.** One workgroup runs on one of its three subslices, and float64
  runs at a quarter of float32's rate. The STEPs' several workgroups win
  despite about 45 µs per launch.
- **Large discrete GPUs** (an L40S has 142 SMs). One workgroup leaves
  almost all of the GPU idle for a single matrix. Against that, launches
  there cost a few µs, so a panel's 65 launches take a few hundred µs. The
  one-workgroup panel would need to stay under that. To measure, with
  `TORCH_VK_LU_TALL=1`.

## Pivots and LAPACK

The tests compare pivots with the CPU's LAPACK. On the HD 530, 2 of the
random cases differed from LAPACK, with both routes:
- a batch of two float32 matrices of 1024²;
- a 600 x 600 matrix of integers from -3 to 3.

The GPU wasn't the cause:
- **The two GPUs agree.** The HD 530's pivots equal the AMD iGPU's.
- **The two CPUs don't.** The CPUs' pivots (MKL, the same torch build)
  differ between the two machines. The lab machine's MKL takes a different
  path.
- **It is a near-tie.** In the integer matrix, rows 86, 90, 131 and 349
  tie exactly at |29/6| at step 3. 29/6 is not representable, so which row
  is largest after rounding depends on the order of each row's operations.
  The GPU takes row 86, as exact arithmetic would; the lab's MKL takes
  row 90.

`test_lu_exact_ties` uses Sylvester-Hadamard matrices (entries ±1). Every
step's pivot column has exact ties, and the elimination stays exact:
multipliers are 0 or ±1 and entries are powers of two. So the pivots, info
and factors must equal LAPACK's bit for bit, on every GPU and every route.
They do on the HD 530 (both routes) and the AMD iGPU, for float32,
float64, complex64 and complex128 at n = 16 to 1024, plain and with the
rows permuted.
