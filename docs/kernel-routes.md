# Kernel routes

Ops with more than one GPU route: the kernels (`crates/vkcore/shaders`) each
op chooses between, the rule that chooses (from the code in
`crates/pyvk/csrc`, which is the reference when this page and the code
disagree), the switch that forces a route, and the devices the rule was
measured on. Switches are the developer switches in
[api.md](api.md#developer-and-tuning-switches-unstable-may-change-without-notice);
"shape" means a route follows from the arguments alone and has no switch.
A new route needs a benchmark, a switch or test hook, and its thresholds in
its design note: see [CONTRIBUTING.md](../CONTRIBUTING.md#adding-a-new-kernel-route).

Device features that decide many routes: 16-lane subgroups with shuffles
(Intel's GPUs and Mali's Valhall GPUs; `TORCH_VK_DISABLE=subgroups` hides
them), cooperative matrices with 32-lane subgroups (NVIDIA; hidden by
`TORCH_VK_DISABLE=coopmat`, bfloat16 ones by `bfloat16`), and the compute-unit
count (from the driver on NVIDIA, AMD and Arm, a table of Intel's discrete
GPUs, otherwise 0, unknown; `TORCH_VK_COMPUTE_UNITS` overrides it). CI runs
lavapipe, whose subgroup width follows its vector width (8 lanes at its
default 256 bits, so the 16-lane kernels run only in a pass at 512 bits);
no CPU driver has cooperative matrices, which are tested on hardware runs.

float16 and bfloat16 ops whose kernels decline them run in float32 on the
GPU and are rounded once (`half_via_float`, `backend.cpp`); for matrix
products and convolutions that is the float32 route below.

## Matrix products

`mm`, `bmm`, `addmm`, `baddbmm`, `addmv`, `matmul`, `linear`
(`linalg.cpp`, `gemm()`), tried in this order:

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| Matrix-vector, 16-byte loads | `gemv4` | m or n at most 8, one matrix (not inside `eigh`, `svd` and `lstsq`, M203), float32/float16/bfloat16, the matrix's k contiguous; by default everywhere except float32 weights on NVIDIA and AMD; float16 and bfloat16 with 2 to 8 vectors stay on cooperative matrices where those run float32's `gemv` | `TORCH_VK_GEMV=vector` / `scalar` | Mali-G57, HD 530, lavapipe (M38); the NVIDIA and AMD exception not measured |
| Cooperative matrices | `gemmcm_f16`, `gemmcm_bf16`, tiles `l` (128 x 256), `m` (128 x 128), `s` (64 x 128) | float16 and bfloat16 where the device has cooperative matrices of the type and `TORCH_VK_GEMM` is unset; not for one row or column, k = 0, or grids beyond 65535. Tile: `l` when the compute units are unknown; with at least as many large tiles as units, `l`, or `m` if that fills its last round of units 10 points better; with fewer, `l` if they fill more than two thirds of the units, else `l` with k split to fill them (k >= 2048, up to 8 ways), else (k < 2048) `s` | `TORCH_VK_GEMM_TILE`, `TORCH_VK_SPLIT_K`, `TORCH_VK_GEMM_GROUP` (launch order), `TORCH_VK_COMPUTE_UNITS` | H100 NVL, L40S (M22, M27, M35; tiles and splits on the L40S) |
| float32 in bfloat16 parts | `bf16parts`, then `gemmcm_bf16` | float32 products with `torch.set_float32_matmul_precision("medium")` (1 part) or `"high"` (3 parts) where bfloat16 cooperative matrices run, outside `NoTF32Guard` (convolutions) | the precision setting | L40S (M41); H100 not measured |
| 16-lane register tiles, A by shuffles | `gemm4s` (`gemm4s_f16h` with float16 arithmetic) | float32, and float16/bfloat16 (computed in float32), on Arm GPUs with 16-lane subgroups; float16 with `set_fp16_arithmetic(True)` on any GPU with them (Intel too); declines when the copies it would need cost more than 1/16 of the work | `TORCH_VK_GEMM=float4`, `TORCH_VK_FP16_ARITHMETIC` | Mali-G57 (M39), HD 530 for float16 arithmetic (M47) |
| One row or column | `gemv` | m or n is 1 (after `gemv4` declined) and the grid fits | shape; `TORCH_VK_GEMV=scalar` | not stated |
| Subgroup tiles | `gemmsg_f32` (16 lanes), `gemmsg_f64` (8 lanes) | float32 and float64 on GPUs with subgroup size control, except Arm; k split (k >= 1024, up to 16 ways) when the tiles fill at most two thirds of 8 workgroups per compute unit | `TORCH_VK_GEMM=subgroup`, `TORCH_VK_SUBGROUP`, `TORCH_VK_SPLIT_K` | UHD 620 (M20); the split on the L40S (M35) |
| float4 register tiles | `gemm4` | float32 and int32 on Arm GPUs (`gemm4s` first); operands copied into its layout when that costs at most 1/16 of the work, else the plain tiles | `TORCH_VK_GEMM=float4` with `TORCH_VK_DISABLE=subgroups` | Mali-G57 (M17; 2.5x slower on the UHD 620) |
| Register tiles | `gemm` | everything else: int64, int32 off Arm, float64 without `gemmsg` | `TORCH_VK_GEMM=tiled` | — |

A split k adds its pieces' sums in a fixed order (`splitk`), so results do
not depend on the split. Complex products run as four real products. A
`bmm` whose batch is broadcast runs as one `mm`; more than 65535 matrices run
in chunks.

## Quantised products

| Op | Routes | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| `_weight_int8pack_mm` | `gemv4` (`q8`); `qmm8` rows mode; `qmm8` 64 x 64 tiles | up to 8 rows: `gemv4` where `use_gemv4` (as above), else `qmm8` rows; more rows: tiles | `TORCH_VK_GEMV=scalar`; shape | Mali-G57 (M38) |
| `_weight_int4pack_mm` | `gemv4` (`q4`); dequantise to float32 and a matrix product | up to 8 rows: `gemv4` (whatever `TORCH_VK_GEMV` says) unless it declines (alignment, int16 storage); more rows: dequantise | shape | Mali-G57 (M38) |

## Convolution

`convolution`, `conv1d`/`2d`/`3d`, their transposes and backward
(`convolution.cpp`). The forward, in order:

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| Direct | `conv4s` (`conv4s_f16h` with float16 arithmetic); tile `r4n2` on Mali, else `r8n2` with float16 arithmetic, `r4n1` for float16/bfloat16 storage on Intel, `r8n1` otherwise; at stride 2 `conv4s_<T>_s2` (`r4n1` grouped) | GPUs with 16-lane subgroups; on Mali only for float16 arithmetic, or float16/bfloat16 with 5 or more inner taps. Stride 1, inner dilation 1, 2, 3 or 5; or, on Intel, 2-D stride 2 with dilation 1, grouped with at least 8 outputs a group in float32 (4 in float16/bfloat16), or ungrouped with up to 32 input channels (M205); at least 3 inner taps, not depthwise, 2-D/3-D outputs at least 8 wide, at least 2048 output positions over the batch, sizes within 32-bit offsets and 65535 workgroups | `TORCH_VK_CONV=direct` / `im2col`, `TORCH_VK_FP16_ARITHMETIC`, `TORCH_VK_CONV4S_TILE`, `TORCH_VK_CONV4S_S2` | HD 530, Mali-G57 (M47; the 2048 and width rules on both; M193 the 16-bit tile on Intel; M205 stride 2 on Intel) |
| Implicit (cooperative matrices) | `convcm` (tiles `l`, `m`, `s` as `gemmcm`'s) | float16/bfloat16 where 16-bit products run on cooperative matrices: 2-D, one group or groups of a multiple of 8 channels (each group's product in its own workgroups, M113), more than one tap, element offsets within 32 bits; where the matrix products would split k for want of tiles (e.g. 512 channels at 7 x 7 on the L40S), the small tile with k split too, the pieces added up by `splitk` (M112). The input read in place: channels last with 16-byte loads (a copy for outputs narrower than 16), channels first with one load per value, or channels first with each value's own tap where C is not a multiple of 8 | `TORCH_VK_CONV=im2col` (off); `TORCH_VK_CONVCM=last` (always the channels-last copy), `TORCH_VK_CONVCM=nosplit` (no split: the columns) | L40S (M110, M112, M113) |
| float16/bfloat16 in float32 | the float32 routes below | 16-bit inputs `conv4s` did not take: computed in float32, rounded once; except where 16-bit products run on cooperative matrices (`gemmcm`, the matrix products' route) and the rows layout applies: its columns in 16 bits (positions padded to a multiple of 8) and the product on `gemmcm`, accumulated in float32 with the bias, rounded once (M62); and where they run on `gemmsg`'s 16-bit instances (by default on AMD, and on Intel for 1 x 1 convolutions with one group only, M239), wherever float32 would take the columns (not `conv4s`), its columns, gradients and products in 16 bits, with the bits of the float32 route (M190), and so the 1 x 1 pointwise products and their weight gradients, the latter as float32 sums of 16-bit products (`gemmsg_bmm_sum`, M192) | shape; `TORCH_VK_GEMM` (any value turns `gemmcm` off); `TORCH_VK_CONV16` (`widen` the gemmsg case off, `widen1x1` its pointwise part off, `gemmsg` on where it runs, `gemmsg1x1` on for 1 x 1 convolutions only) | L40S (M62); AMD integrated GPU, HD 530 (M190, M192, M239) |
| Depthwise | `dwconv` | one input channel per group (any taps, stride, dilation, multiplier; float32, float64, int32, int64, and float16/bfloat16 storage), element offsets within 32 bits: one invocation per output | `TORCH_VK_DWCONV=0` (the products below) | HD 530, Mali-G57, lavapipe, L40S (M49) |
| Rows layout | im2col columns and `bmm` | one group, or one sample: W [Cout, Cin K] @ columns, bias as the product's beta | shape | Mali-G57, HD 530, lavapipe (M39) |
| Columns layout | im2col columns and `bmm` | groups > 1 and a batch: columns [G, N L, Cin K] @ W^T | shape | — |

Transposed convolutions (and the input gradient of a convolution) run by
phases, one stride-1 convolution per output phase (sub-pixel), unless no
stride exceeds 1 or a dilation of at least the stride leaves the phases as
many taps as the kernel; then by zero insertion: the input with zeros
inserted, convolved with the flipped weight. Either way the convolutions
take the forward routes above. Phases were measured on the Mali-G57,
HD 530, lavapipe and L40S (M46). Strided depthwise convolutions' input
gradients are instead gathered in one `dwconv` launch: an invocation per
input element (M96), or on AMD and Intel per block of stride-many elements
(M191); so are grouped convolutions' with up to 16 input channels a group
on AMD and 4 on Intel (M191). `TORCH_VK_DW_INPUT_GRAD` (`0` off, `elem`,
`block`) and `TORCH_VK_GRP_INPUT_GRAD` (the grouped limit; 0 off) switch
them. The weight gradient is im2col columns
and `bmm`, or `dwconv`'s weight-gradient mode for a depthwise convolution
(`TORCH_VK_DWCONV=0`: the columns); in float16 and bfloat16 where `convcm`
runs, `convcmw`: the same implicit product with the sum over positions in
pieces, added up in float32 and rounded once, for OH OW a multiple of 8 or
at least 64, or fewer with Co a multiple of 8 (g copied channels last, M113;
`TORCH_VK_CONVCMW=noat`: not so; `=glast`, off by default until measured on
the L40S: also wherever g is channels last already, read in place), and either stride 1 with C a multiple of
8 or C not one (each value read on its own, e.g. ResNet's stem) (M110,
M112). Grouped, with groups of 8 channels or more, it runs at any stride
and before `dwconv`'s grouped weight-gradient mode (M92), which keeps
groups of fewer (M113). Elsewhere, on AMD and Intel, 2-D grouped convolutions with more
than 8 and up to 32 channels a group (input and output) take `gwgrp`: a product
per group with the columns built in shared memory, pieces of the positions
summed in float32 and rounded once (M194; `TORCH_VK_GWG=0` off, `=1` on
wherever it runs,
`TORCH_VK_GWG_PER` the positions a piece, 256). Groups of 8 input and 8
output channels take `gwgrp8`, the same with 8 × 72 tiles, before
`dwconv`'s mode (M204; `TORCH_VK_GWG_SMALL=0` off, `=1` on wherever `gwgrp`
runs). Convolution products stay
in float32 at every `float32_matmul_precision`.

## FFT

`fft_fft`, `fft_ifft`, `fft_rfft`, `fft_irfft` and the n-dimensional ones
(`fft.cpp`), per row of length n. No switch: tests reach the routes by
size (`tests/python/test_complex_fft.py`).

| Route | Kernels | Selected when | Tuned on |
|---|---|---|---|
| One radix pass | `fft_radix` | power-of-two n up to 1024 (complex64) or 512 (complex128) | UHD 620 (M21), H100, L40S (M31) |
| Shared-memory row | `fft` (`FFT_LOCAL`) | power-of-two n up to twice that | UHD 620 (M21) |
| Register passes | `fft_reg` (`e16`: 16 values per thread, complex64 up to 2^20; `e8` otherwise) | power-of-two n from 2^14 to 2^30 where the GPU has 32 KiB of shared memory (complex64 with `e8` needs 16 KiB); two passes up to 2^20, three beyond; not complex128 on integrated Intel GPUs under Windows | H100 NVL, L40S (M32); the Windows exception on the UHD 620 (driver 101.2134; code comment only) |
| Radix passes | `fft_radix` | other power-of-two n: ceil(log2 n / 7) passes of radix up to 128 | H100, L40S (M31) |
| Bluestein | chirp, a power-of-two FFT of length at least 2n - 1 | n not a power of two | — |

Real transforms of even length run as a complex transform of half the
length, with the real-to-complex split (or the complex-to-real fold) fused
into the register passes' last (or first) pass where those run, else as a
pass of its own; odd lengths run as full complex transforms. float16 and
complex32 run in float32 and complex64.

## Dense linear algebra

(`dense.cpp`.) `TORCH_VK_LINALG=cpu` sends all of it to LAPACK on the CPU,
as a reference for tests; it is not a route.

| Op | Routes | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| `eigh`, `eigvalsh` | Jacobi, its sweeps in one kernel (`factor` EIG_SMALL) or a dispatch per half round (`factor` EIG_COLS, EIG_ROWS); tridiagonal reduction (`latrd`: a dispatch a step, or every step in one dispatch, 64 lanes a matrix, up to 64 rows, SMALL) then implicit QL (`tridiag`: a lane a matrix, PACKED, or a workgroup a matrix) or divide and conquer (`stedc`, leaves of at most 32 by QL) | n < 4: Jacobi (in one kernel for n = 3); 4 <= n < 64: reduction and QL; n >= 64: reduction and divide and conquer. Jacobi again if QL does not converge (in one kernel up to n = 32) | `TORCH_VK_EIGH_QL=1`: QL from n = 4 up; `TORCH_VK_EIGH_SMALL=0`: Jacobi by half rounds; `TORCH_VK_EIGH_REDUCE_SMALL=0`: the reduction a dispatch a step; `TORCH_VK_EIGH_QL_PACKED=0`: QL a workgroup a matrix (the default on AMD GPUs; `=1`: a lane a matrix there too) | n < 4 on the UHD 620 (M19); EIG_SMALL on the HD 530 and AMD iGPU (M183); 64 and 32 not stated (M26 measured the H100 NVL, L40S and UHD 620 at larger sizes); the reduction in one dispatch up to 64 rows, and QL a lane a matrix, on the HD 530 and lavapipe (M227) |
| `svd` | one-sided Jacobi, its sweeps in one kernel (`factor` SVD_SMALL) or a dispatch per round (`factor` SVD_ROUND); bidiagonalisation, divide and conquer on the Golub-Kahan tridiagonal, then orthonormalisation (Newton-Schulz, or Householder QR when far from orthonormal; each matrix on its own, M203) | the smaller dim 3 to 64 and at most 2^15 entries: Jacobi in one kernel; else the smaller dim < 32: Jacobi by rounds; else bidiagonalisation, Jacobi if it fails | `TORCH_VK_SVD_JACOBI=1`, `TORCH_VK_SVD_SMALL=0` | HD 530 and AMD iGPU (M182); 32 not stated (M28 measured the H100 NVL and L40S at n = 1024 and 4096) |
| `lstsq` | by the SVD (`svd`'s routes): the least-norm solution, singular values below rcond dropped (drivers `gelsy`, `gelsd`, `gelss`, and none); by QR, full rank assumed (`gels`: `geqrf`, then Q^H b by `ormqr`, then the triangular solve; for fewer rows than columns, the least-norm solution from the QR of A^H) | the driver; none given: `gelsy` (`kLstsqDefaultDriver` in `dense.cpp`, the CPU's default; CUDA's is `gels`) | `driver=` | HD 530 (M230) |
| Triangular solves (`solve_triangular`, `lu_solve`, `solve`, `cholesky_solve`, ...) | one dispatch per 64 x 64 diagonal block (`trsv`); block inverses (`trsv`'s, all in one launch; for one block `trinv`, or `factor` TRI_INV) and products | n > 64 and at most 64 right-hand sides (128 on AMD): `trsv`; else inverses and products. One block's inverse (also those of blocked LU and Cholesky) by `trinv`, columns in shared memory, for blocks of at most 32 rows, and on AMD GPUs of at most 64, where it fits: 16 KiB, or 32 KiB for 64 x 64 float64 and complex64 and complex128 above 44 rows (not complex128 64 x 64); else TRI_INV | `TORCH_VK_TRSV_COLS=n` (`0`: inverses and products always), `TORCH_VK_TRSM_FUSED=0` (an inverse and a copy per block, as before M188), `TORCH_VK_TRI_INV_SHARED=0` (TRI_INV always) | L40S, HD 530 (M131); AMD, HD 530 (M188); AMD iGPU, HD 530 (M195) |
| `lu_solve` (and `solve`, `inv`, ...) of at most 64 rows | interchanges and both substitutions in one dispatch (`factor` LU_SOLVE; with `adjoint=True`, as in solve's backward, its adjoint mode: both substitutions, then the interchanges in reverse); the interchanges (`factor` LASWP), then block inverses and products per triangle | at most two workgroups of columns (256 / the rows' next power of two each; 8 right-hand sides for 64 rows), and not one right-hand side with at most 16 rows except on AMD GPUs: LU_SOLVE | `TORCH_VK_LU_SOLVE_SMALL=0`, `TORCH_VK_LU_SOLVE_ADJOINT=0` (the adjoint by the triangles) | HD 530 and AMD iGPU (M184); HD 530 (M231) |
| `ldl_factor` | a workgroup per matrix (`factor` LDL, as `sytf2`); blocked, as `sytrf` (lower): panels of 32 columns (`factor` LDL_PANEL, Bunch-Kaufman pivoting with the panel's updates delayed), the trailing matrix's lower triangle by matrix products | at least 256 rows: blocked; else LDL | `TORCH_VK_LDL_BLOCKED=0` / `=1` | HD 530, AMD iGPU (M221) |
| `ldl_solve` | a thread per right-hand-side column walking L (`factor` LDL_SOLVE, as `sytrs`); blocked, as `sytrs2`: L unit lower with the interchanges moved to the right-hand sides (`factor` LDL_CONV), the triangular solves by blocks, D's blocks (`factor` LDL_DIAG) | at least 256 rows: blocked; else LDL_SOLVE | `TORCH_VK_LDL_BLOCKED=0` / `=1` | HD 530, AMD iGPU (M220) |
| `lu_factor` (and `solve`, `inv`, `det`, ...) panels | the whole factorisation in one dispatch, 64 lanes a matrix and four matrices a workgroup, with `solve`'s right-hand sides (at most 8) solved in the same dispatch (`getrf` LANES); the whole factorisation in one dispatch, several matrices to a workgroup (`getrf` SMALL); a dispatch per column over many workgroups (`getrf` STEP); the whole panel on one workgroup per matrix (`getrf` PANEL); a taller panel on one workgroup per matrix, a strip of columns at a time in registers (`getrf_tall`); SMALL with each pivot from subgroup reductions (`getrf_small`) | except on AMD GPUs, 33 to 64 rows, at most as many columns, and at least 2^12 columns in the batch: LANES; on AMD GPUs (with subgroup size control) more than 32 rows or columns, at most 64: `getrf_small`; else at most 16 rows and columns, or 64 with fewer than 4 matrices or on AMD GPUs: SMALL; else on Intel GPUs (with subgroup size control) 4 or more matrices of at most 32 rows and no more columns than rows: `getrf_small`; else panels of at most 128 rows, or 256 with 4 or more matrices: PANEL; else on AMD GPUs (with subgroup size control) panels of at most 1024 rows: `getrf_tall`; else STEP, on at most the GPU's compute units (at least 16) workgroups per matrix for fewer than 4 matrices, or 8 shared by the batch where the count is unknown | `TORCH_VK_LU_SMALL=0`, `TORCH_VK_LU_PANEL_ROWS=n` (`0`: STEP always), `TORCH_VK_LU_GROUPS=n`, `TORCH_VK_LU_TALL=0` / `=1`, `TORCH_VK_LU_SMALL_SG=0` / `=1` / `=tree`, `TORCH_VK_LU_LANES=0` / `=1`, `TORCH_VK_LU_FUSED=0` | HD 530 (M133); HD 530 and AMD iGPU (M137, M185, M187); AMD iGPU (M196); HD 530, AMD iGPU (M197); HD 530, lavapipe and AMD iGPU (M291) |
| `eig`, `eigvals` | Hessenberg reduction in one kernel a matrix (`eig` HESSENBERG; up to 64 rows and from four matrices, four a workgroup, HESS_PACKED) or by columns over workgroups (`eig` REFLECT, then LEFT_SPREAD and RIGHT_SPREAD, each column's or row's sum over 16 or 32 lanes of a workgroup in a fixed order; or LEFT and RIGHT, a thread a column and a row, HESSENBERG's arithmetic: `gehd2`'s steps); shifted QR to the complex Schur form: single shifts on one workgroup a matrix (`eig` QR, 8 sweeps a dispatch; up to 64 rows four matrices a workgroup in lockstep, QR_PACKED), or chains of up to 32 shifts after aggressive early deflation of the trailing run (QR on a window of 3 m / 2 rows; the shifts its undeflated eigenvalues) moved down in windows of 4 m + 4 rows (`eig` CHASE, one workgroup), each window's rotations applied to the rest of H and Z over workgroups (`eig` APPLY), blocks under 48 rows by single shifts; eigenvectors by back substitution, a thread a column (`eig` VECTORS) or by blocks of rows over workgroups with the columns (`eig` VECTOR_ROWS, clamp(2^17 / n, 32, 256) rows a dispatch, the same sums in the same order) | at least 256 rows: by columns and blocks of rows; else one kernel each. At least 512 rows: multishift | `TORCH_VK_EIG_COLUMNS=0` / `=1`, `TORCH_VK_EIG_SPREAD=0` / `=1`; `TORCH_VK_EIG_MULTISHIFT=0` / `=1`, `TORCH_VK_EIG_SHIFTS`; `TORCH_VK_EIG_PACKED=0` | HD 530 (M222, M223, M224, M225); spread: HD 530 and AMD iGPU (M226); packed: HD 530 and lavapipe (M229) |
| `geqrf` (and `qr`, `lstsq`, ...) small | the whole factorisation in one dispatch, 64 lanes a matrix, four matrices a workgroup (`geqrf` SMALL) | up to 64 rows and 64 columns; on AMD GPUs not for 48 columns or more when the batch has at least 2^15 columns in all (M290) | `TORCH_VK_QR_SMALL=0` (the panels below), `=1` (SMALL for every batch) | HD 530, lavapipe and the AMD iGPU (M228, M290) |
| `geqrf` (and `qr`, `lstsq`, ...) panels | a dispatch per column (`geqrf` START, then STEP); two (DOT, UPD) | STEP always, on at most as many workgroups per matrix as LU's STEP, each taking several chunks of 256 rows | `TORCH_VK_QR_STEP=0` (DOT and UPD), `TORCH_VK_QR_GROUPS=n` | HD 530 and AMD iGPU (M180, M181) |

Cholesky has one route. More matrices than one launch takes
(65535, or 2^30 elements) run in pieces of at most that many: Cholesky's
(and `cholesky_solve`'s), and the LU family's (`lu_factor`, `lu`, `lu_unpack`,
`solve`, `inv`, `det`, `slogdet`, `lu_solve`; pieces as equal as can be, so
each matrix takes the route, and gets the results, of a batch of one launch).
The LU family's pieces are also of at most 2^28 units of work (M201), so
that no dispatch takes long enough to trip a GPU watchdog on a slow GPU;
GPUs with more float32 lanes than 96 take that many 96ths more (at most 64
times, and 8 for float64 and complex128, M206).
Solves (`solve_triangular`, `triangular_solve`, `cholesky_solve`, the LU
family's, `ldl_solve`) take any number of matrices and right-hand sides: more
columns of one matrix than a launch takes (2^30 elements) run in slabs of
columns, each solved as on its own (M202). The QR family (`geqrf`, `qr`,
`householder_product`, `ormqr`), `eigh`, `svd`, `lstsq`, `ldl_factor`, `eig`
and `eigvals` run in pieces likewise, by launch and by work (eigh n^2 min(n,
64) a matrix, svd max(m, n) k min(k, 64), LDL n^3 / 3, QR as LU, eig 40 n^3 / 3
in one kernel and max(2 r n^2, 96 n^2) by columns, r the rows of a block),
and each matrix's results are those it gets alone (M203, M206, M222, M223;
but for products split by occupancy, M203).

## Attention

`scaled_dot_product_attention` (`attention.cpp`, `fused_sdp_choice`), as
PyTorch's `SDPBackend` values:

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| Fused (`overrideable`) | `attention` (forward; grad_q; grad_k and grad_v), `attention_aux` (the backward's stats) | float32, float16 and bfloat16; head dims up to 256; 4-d inputs with one batch size, key heads dividing query heads; any mask that needs no gradient, `is_causal`, dropout, GQA; 32-bit offsets, at most 65535 batches, heads and 64-row blocks; 32 KiB of shared memory; not nested, no forward-mode gradients | `sdpa_kernel([SDPBackend.OVERRIDEABLE])` (raises where it does not apply), `TORCH_VK_SDPA=flash` | H100 NVL, lavapipe (M54) |
| Math | PyTorch's composite: matrix products, softmax, dropout | everything else (float64 among it), and where `sdpa_kernel` disables the fused route | `sdpa_kernel([SDPBackend.MATH])`, `TORCH_VK_SDPA=math` | — |

## Sorting

`sort_rows` (`sorting.cpp`), under `sort`, `argsort`, `topk`, `kthvalue`,
`median`, `unique`, accumulation into repeated indices, `randperm` and others:

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| Radix | `sort_keys`, `radix` (8-bit digits; tiles of 2048 entries, 4096 on AMD) | rows of at least 65536 | `TORCH_VK_RADIX_MIN=n`, `TORCH_VK_RADIX_TILE=2048` / `4096` | L40S, an integrated AMD Radeon, HD 530 (M130) |
| Bitonic | `sort_keys`, `sort` | shorter rows | `TORCH_VK_RADIX_MIN` larger than the rows | — |

`topk`, `kthvalue`, `median` and `nanmedian` take their entries without
sorting whole rows where that is faster:

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| Radix select | `sort_keys`, `select` (the k-th entry's key and index an 8-bit digit at a time; `topk` then sorts its k entries) | rows of at least 4096 and 2^14 entries in all, at most 65535 rows; `topk` of at most a quarter of the row | `TORCH_VK_SELECT_MIN=n` (`1`: every length) | an integrated AMD Radeon, HD 530 (M135) |
| Sort | `sort_rows` as above | otherwise | `TORCH_VK_SELECT_MIN` larger than the rows | — |

`cummax` and `cummin` (`sorting.cpp`):

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| Segmented scan | `cumbest` (all rows as one sequence, each row a segment, in tiles of 1024 and levels of tiles) | rows of 8 or more | `TORCH_VK_CUMBEST=0` turns it off | HD 530, an integrated AMD Radeon (M186) |
| By rows | `rowscan` (a thread per row) | shorter rows | `TORCH_VK_CUMBEST=0` | — |

## Sparse @ dense

`addmm` and `mm` of a sparse matrix (COO or CSR) and a dense one
(`sparse.cpp`), and dense @ sparse computed transposed:

| Route | Kernels | Selected when | Force with | Tuned on |
|---|---|---|---|---|
| By rows | `spmm`: a thread per output element over its row's entries (CSR: its row pointers; COO: a stable sort of the rows first when uncoalesced) | float32, float64 | `TORCH_VK_SPMM=0` turns it off | HD 530, an integrated AMD Radeon (M134) |
| Gathered rows | each entry's scaled row of the dense matrix, the rows summed per output row in entry order (`segreduce`) | other dtypes | `TORCH_VK_SPMM=0` | — |

## Other ops

These choose by shape or layout only, with no switch; the project's tests
cover each route by shape.

| Op | Routes |
|---|---|
| Reductions (`reduce.cpp`) | one thread per output where there are at least 256 outputs and the reduced dim is strided with contiguous outputs, or at most 32 long (lavapipe); else workgroups per output, with the reduced dim split in chunks of at least 2048 elements over up to 1024 workgroups and further passes; 1-D `max`/`min` of 2^31 or more elements in rows of 65536 |
| `index_add`, `scatter_reduce`, `index_put` with accumulation (`indexing.cpp`) | whole rows by `segreduce` when dim 0 is contiguous and the index expanded; for `scatter_add`/`scatter_reduce` with an index expanded along other dims than the scattered one, its distinct rows sorted once and the expanded dims as the rows' width (out copied with them last, and back); else per element; indices beyond 2^26 elements in slices |
| `bincount`, `histc` (`indexing.cpp`) | counted in shared memory by `bincount` (unweighted counts of up to 4096 bins; `histc` where its counts are exact in its dtype: up to 2^24 float32 values, 2^53 float64); else accumulated by `segreduce` (M132) |
| Sparse @ sparse (`sparse.cpp`) | `spgemm` without dense dims, else densified; compressed layouts through COO |
| Copies (`launch.cpp`), and `flip` as a copy that reads the flipped dims backwards (a bit per dim) | `copy8` for 5 to 8 dims after merging, else the strided kernels with a dispatch per outer index |
| Interpolation, grid sampling (`python/torch_vulkan/_kernels.py`) | uint8 bilinear/bicubic/antialiased resizes in fixed point; float resizes by `resample` or by products, bicubic ones by `gridsample` (its upsample mode, as the backward's per-dim matrices); `grid_sample` by `gridsample` (bicubic: the composite of gathers for an input extent of 2^31 or more, which only an expanded view has) |
| Every kernel (`crates/vkcore/src/lib.rs`, `wide_address.rs`) | with its addresses computed in 64-bit integers where an address in its push constants has more than 4 GiB of its tensor's allocation after it (NVIDIA wraps 32-bit offsets there; refused without `shaderInt64`), else as compiled (M56). Forced by `TORCH_VK_WIDE_ADDRESSES=1` (`test_addressing.py`) |
| `col2im` (`fold`), `_kernels.py` | `col2im` for real dtypes (16-bit ones in float32), PyTorch's decomposition for complex |
| Reflection and replication padding's backward (`_kernels.py`) | `padgrad` for float32 and float64; other dtypes the decomposition (reflection) or an `index_add` per padded dim (replication) |

## Tests that force routes

`tests/python` forces the switchable routes in subprocesses:
`test_matmul.py` (`TORCH_VK_GEMM`, `TORCH_VK_SUBGROUP`, `TORCH_VK_SPLIT_K`,
`TORCH_VK_GEMM_TILE`, `TORCH_VK_GEMM_GROUP`, `TORCH_VK_COMPUTE_UNITS`,
`float32_matmul_precision`), `test_gemv4.py` (`TORCH_VK_GEMV`), `test_nn.py`
(`TORCH_VK_CONV`, `TORCH_VK_DWCONV`), `test_attention.py` (`sdpa_kernel`,
`TORCH_VK_SDPA`), `test_linalg_gpu.py` (`TORCH_VK_DENSE_ELEMENTS`, `TORCH_VK_LU_WORK`, `TORCH_VK_LU_SMALL`, `TORCH_VK_LU_PANEL_ROWS`, `TORCH_VK_LU_GROUPS`, `TORCH_VK_LU_TALL`, `TORCH_VK_LU_SMALL_SG`, `TORCH_VK_QR_GROUPS`, `TORCH_VK_QR_STEP`, `TORCH_VK_EIGH_QL`, `TORCH_VK_EIGH_SMALL`,
`TORCH_VK_SVD_JACOBI`, `TORCH_VK_SVD_SMALL`), `test_linalg.py` (`TORCH_VK_TRSV_COLS`, `TORCH_VK_TRSM_FUSED`, `TORCH_VK_TRI_INV_SHARED`, `TORCH_VK_LU_SOLVE_SMALL`, `TORCH_VK_LU_SOLVE_ADJOINT`), `test_sparse.py` (`TORCH_VK_SPMM`), `test_addressing.py`
(`TORCH_VK_WIDE_ADDRESSES`), `test_fp16_arithmetic.py` and `test_sorting.py`
(`TORCH_VK_RADIX_MIN`, `TORCH_VK_RADIX_TILE`, `TORCH_VK_SELECT_MIN`, `TORCH_VK_CUMBEST`). A forced route still
runs only where the device can run its kernel (16-lane subgroups,
cooperative matrices), and the tests skip elsewhere. The routes chosen by
shape alone are covered by the shapes in the tests: the gemv grid limit,
the `gemm4` copies, the two im2col layouts, phases and zero
insertion, and the FFT routes the device's shared memory allows (radix
passes beyond 2^14 only where the register passes do not fit). The Jacobi
fallbacks of `eigh` and `svd` depend on the data and are not forced.
