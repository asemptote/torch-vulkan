# M240: gemmsg reads B through registers, in fours

`gemmsg.slang` (float32 products without cooperative matrices, and the
float16 and bfloat16 ones where those don't run) reached 30-40% of the
float32 peak on both test GPUs: 0.69 TFLOP/s of 1.66 on the Radeon 680M,
0.12 of 0.40 on the Intel HD 530 (M207's peaks, #51).

## Where the time went

A scratch build of main (79c3ee4) whose spec constant skipped one part of
the kernel at a time (results wrong, timing only), 2048² float32 products,
with main's own rate timed at the start and the end of each series (they
agreed to 1%):

| TFLOP/s | 680M a@b | 680M a@b.T | HD 530 a@b | HD 530 a@b.T |
|---|---|---|---|---|
| main | 0.69 | 0.65 | 0.116 | 0.097 |
| B's block not loaded | 1.21 | 1.09 | 0.155 | 0.127 |
| A's values not loaded | 0.69 | 0.68 | 0.132 | 0.111 |
| neither, no barriers | 1.29 | 1.04 | 0.190 | 0.148 |
| neither, no barriers or broadcasts | 1.42 | 1.14 | 0.181 | 0.143 |
| neither, no barriers or shared-memory reads | 1.17 | 1.10 | 0.238 | 0.218 |

- **The 680M:** staging B's block took about 43% of the time. Each thread
  loaded 32 values one at a time per block of k, each with its own division,
  modulo, two stride multiplications and bounds check, then waited at the
  barrier with nothing else in flight. A's loads cost nothing measurable,
  and the broadcasts about 9%.
- **The HD 530:** loads took about 35% of the time. Mesa compiled the 16-lane
  kernel with 98:165 spills:fills (`INTEL_DEBUG=cs`), with reloads from
  scratch inside the multiply-add loop. With 8 lanes forced it compiled
  without spills, and the loop alone reached 74% of peak, but 8 lanes' 128 x 32
  tile made A's loads dear and the product slower (0.105).

## The change

- **Hoisted addresses.** Thread t's values of B's block keep one row (or, for
  the `x @ W.t()` layout, KM, one column) and step by a fixed number of
  columns (rows), because the workgroup's 128 threads are a whole number of
  rows (columns) of the block. So their addresses are one offset per thread,
  computed once, plus k0's offset and constants.
- **Fours (`VEC`).** Where B's address and other strides are multiples of 4
  values and n (KM: k) is a multiple of 4, a thread reads 4 values along the
  direction B is contiguous in with one load: a `float4`, or two 32-bit words
  of 16-bit values, read as a cast pointer and then offset (M207's AMD
  driver bug). Every four then starts aligned and lies wholly inside or
  outside the product, so one bounds check covers it. `linalg.cpp`'s
  `gemmsg_vec` decides; float64 reads one value at a time.
- **Prefetch (`PREFETCH`).** Block k0 + S is loaded into registers before
  block k0's multiply-adds and stored to shared memory after them, so its
  loads are in flight while the lanes compute. Shared memory stays at
  16 KiB. On Intel GPUs this is off (below).
- **The same bits.** Shared memory holds the same values as before, zeros
  past k and n, and the multiply-adds run in the same order. So the results
  are the same bits as main's, with fours or without.

`TORCH_VK_GEMMSG_VEC=0` and `TORCH_VK_GEMMSG_PREFETCH=0`/`1` set the two
spec constants for testing.

## Same bits

A script of 122 products compared byte for byte against main 3bcb37d, on
both GPUs, with the branch's defaults and with `TORCH_VK_GEMMSG_VEC=0`:
float32, float16, bfloat16 and float64; `a @ b` and `a @ b.t()`; B aligned
and 1, 2, 4 and 8 elements past alignment; n or k not a multiple of 4
(1001), tails of n with fours on; a strided B; batches, with B broadcast;
split k (k 8192 and 8190); `addmm` with alpha and beta; `linear` with a
bias; and 16-bit pointwise convolution gradients. All 122 were identical
in all four comparisons, and again for the HD 530's default without
prefetch, fours on and off. `TORCH_VK_TRACE` showed both values of `VEC` for
every type but float64, and split k with `VEC` on, on the 680M.

`test_subgroup_gemm_fours` checks the same in CI: the same product with B
aligned and one element off, at 8, 16 and 32 lanes, for float32 and the
16-bit types.

## Results

Rates in TFLOP/s, `TORCH_VK_GEMM=subgroup`, products of 2048² and below
(each under 0.15 s).

**Radeon 680M**: other agents share this GPU, and single rounds varied by
up to 40%. So the builds ran in alternating rounds (main, branch with fours,
branch with `TORCH_VK_GEMMSG_VEC=0`, main again), and the table gives each
build's best over all its rounds (6-8 of main and the branch, 3 with fours
off; single rounds of fours off at 2048 a@b.T came out below main):

| | main | fours off | branch | x |
|---|---|---|---|---|
| float32 a@b 1024 | 0.71 | 0.93 | 1.03 | 1.46 |
| float32 a@b.T 1024 | 0.67 | 0.79 | 0.89 | 1.33 |
| float32 a@b 2048 | 0.69 | 0.80 | 1.02 | 1.48 |
| float32 a@b.T 2048 | 0.65 | 0.55 | 0.82 | 1.26 |
| float32 Linear 2048 x 1024 -> 4096 | 0.65 | 0.80 | 0.84 | 1.30 |
| float32 bmm 8 x 512 | 0.82 | 0.94 | 1.07 | 1.30 |
| float32 a@b, n = 1001 (no fours) | 0.68 | 0.88 | 0.87 | 1.28 |
| bfloat16 a@b 1024 | 0.49 | 0.50 | 0.79 | 1.62 |
| bfloat16 a@b 2048 | 0.67 | 0.70 | 1.00 | 1.48 |
| bfloat16 a@b.T 2048 | 0.65 | 0.66 | 0.82 | 1.27 |
| bfloat16 Linear | 0.66 | 0.67 | 0.88 | 1.33 |
| bfloat16 bmm 8 x 512 | 0.70 | 0.73 | 0.91 | 1.29 |
| bfloat16 a@b, n = 1001 (no fours) | 0.68 | 0.70 | 0.70 | 1.03 |

So 1.3-1.6x where B can be read in fours, and up to 1.3x for float32
without them. That is short of the 1.2 TFLOP/s the profile gave with no B
staging at all: the loads still cost issue slots, and the registers the
prefetch holds.

**HD 530** (timings steady to 1%): with prefetch the kernel spilled more
(189:273 spills:fills against main's 98:165), and float32 products were
10-20% slower than main's, 16-bit ones 0-5%. Without prefetch (113:216),
alternating rounds, best of two:

| | main | fours off | branch | x |
|---|---|---|---|---|
| float32 a@b 1024 | 0.120 | 0.133 | 0.138 | 1.15 |
| float32 a@b.T 1024 | 0.100 | 0.112 | 0.106 | 1.06 |
| float32 a@b 2048 | 0.117 | 0.136 | 0.140 | 1.20 |
| float32 a@b.T 2048 | 0.098 | 0.113 | 0.107 | 1.09 |
| float32 Linear | 0.098 | 0.113 | 0.108 | 1.10 |
| float32 bmm 8 x 512 | 0.119 | 0.132 | 0.136 | 1.14 |
| float32 a@b, n = 1001 (no fours) | 0.114 | 0.129 | 0.129 | 1.13 |
| bfloat16 a@b 2048 | 0.107 | 0.109 | 0.126 | 1.18 |
| bfloat16 a@b.T 2048 | 0.090 | 0.093 | 0.102 | 1.13 |
| bfloat16 Linear | 0.094 | 0.096 | 0.106 | 1.13 |
| bfloat16 bmm 8 x 512 | 0.107 | 0.109 | 0.124 | 1.16 |

So `PREFETCH` is off on Intel GPUs (`gemmsg_spec`, by vendor). 1.06-1.20x.

**NVIDIA: pending.** The cluster's GPUs were unreachable, so `PREFETCH` is
on there untimed, as on AMD.

## Tried and dropped: shared-memory read offsets

The multiply-add loop reads B's row kk at `(lane + j S) ^ kk` (KM), which
Mesa computed as an xor, a shift and an add for each of the 4 reads. Since
lane and kk are below S, that is `(lane ^ kk) + j S`: one xor per kk, then
constants. On the HD 530 that cut the spills (95:198 from 113:216) and the
instructions (4551 from 4824), but Mesa's cycle estimate rose (361k from
306k), and in alternating rounds products ran at 0.84-1.03x main's, against
1.03-1.20x without it. So it is not in.

## Suites

`tests/python`: 3855 passed, 217 skipped on the 680M; 3889 passed, 183
skipped on the HD 530 (without prefetch, its default). The new test ran
(not skipped) on both.
