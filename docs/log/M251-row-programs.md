# M251: Row programs, a reduction and its element-wise ops in one launch

#28. A normalisation fuses into three kernels today (M152, M154): the
element-wise run that ends in the row reduction (`fused_reduce`), the
short run on the reduced value's shape (`fused_elementwise` over one
element a row: RMSNorm's `+ eps` and `rsqrt`), and the run over the full
shape that reads both broadcast (`x * r * w`). The middle launch does
almost nothing, and the last one reads back what the first just read.
`fused_row` runs all three as one program in three phases, one row a
workgroup. It is on by default on Intel's and AMD's GPUs, where it was
timed, and off elsewhere until it is (`TORCH_VK_FUSED_ROW=1` or `0`
either way).

## Same bits as the three kernels

The row program must give the separate kernels' bits, forward and
backward, so that turning it on changes speed and nothing else. Three
things decide that.

The order of the reduction. `fused_reduce` gives each row 64 threads;
thread t accumulates elements t, t+64, ... in order, then a fixed
shared-memory tree halves the 64 partial results (32, 16, ..., 1). It
has no subgroup path and no short-row path: a row shorter than 64 leaves
the other threads' partials at the identity and runs the same tree.
`fused_row`'s prologue is the same loop and the same tree, so for any
row length the reduced value is the same float, and the mean divides it
by the length as `fused_reduce` does.

Rounding where the separate kernels store. Between kernels a value goes
through memory in the dtype; inside one kernel it stays in a float32
register. The row program rounds (`LOAD(STORE(v))`, a new op kind,
ROUND, in `_fused.slang`) exactly where a separate kernel would have
stored and the next loaded:

- the reduced value, before the scalar phase reads it;
- each scalar-phase value the epilogue reads (the `S_ROUND` register
  mask);
- each prologue value the epilogue reads. If the prologue stores it
  anyway (softmax's `exp`, saved for the backward), the epilogue reads
  it back from that output: the same thread stored that element in the
  prologue, so program order makes the store visible without a barrier,
  and the load rounds it as the separate kernels' did. Otherwise
  (RMSNorm's backward reads `g * w * x` from the reducing run, which
  nothing else keeps) the epilogue recomputes it from the inputs with
  the prologue's own ops, then rounds it: the same ops on the same
  loaded inputs give the value the prologue had, and a few ops an
  element cost less than storing and loading a full-shape tensor.

The first version recomputed in both cases, and softmax's forward took
1.18 to 1.23 times as long with row programs as without on the HD 530:
a correctly rounded `exp` an element costs more than the load it saves.

The ops themselves are the separate kernels' ops (the same slots, the
same functions), in the same order.

So for float32 the rounding is a no-op and the result is the separate
kernels' whatever the device; for float16 and bfloat16 it is too, as
long as the device has 16-bit storage. Without it, vkcore runs the
float32 kernel on widened copies (M5) and the separate kernels' stores
round where the row program's would not: the pass does not make row
programs for 16-bit dtypes there.

## The kernel

`shaders/fused_row.slang`, a slots kernel (M250) only, over
`T: f32 f16 bf16`. It shares `_fused.slang`'s program words, inputs and
slots, and adds three specialisation constants:

- `S_ROW` (10): where the scalar phase starts and ends in the op list,
  the reduced register, the reduction's kind and the register the
  reduced value goes to;
- `S_ROWIO` (11): which inputs each phase loads (the scalar phase loads
  one element a row, the others one an element), and where each output
  is written: per element by the prologue, per element by the epilogue,
  or per row (by thread 0, after the scalar phase);
- `S_ROUND` (12): the registers rounded after the scalar phase.

Each workgroup takes rows in turn: the prologue loop and the tree, the
scalar phase (every thread computes it, from registers), the epilogue
loop. M250's pass specialises it as it does the others, so the driver
sees only the slots a program uses; `specialise.rs`'s test covers the
row kernels with the M58 rewrites and spirv-val.

## The pass

`_fusion.py` finds a run ending in a row reduction (A), the run on the
reduced shape after it if any (S), and the next run over A's shape (E),
and makes one `torch_vulkan::fused_row` call of them when

- E reads something of the row (the reduced value, an S value or an A
  value): otherwise there is nothing to gain;
- S reads only the reduced value, its own values and inputs of one
  element a row (or one in all);
- the program fits the kernel's registers, inputs, outputs and ops;
- no reader of its outputs comes before E's last op.

A run is now split around an op whose value, of another dtype than the
run's, is read outside it: softmax's forward ends its last run with the
`eq` mask that amax's backward saves, and before this the whole run
failed `_emit`'s dtype check and its halves were too short to fuse. The
pieces either side fuse; the mask stays an aten op. A row program takes
E up to that op, and the rest of E fuses on its own.

Otherwise A, S and E fuse as before. Values of A or S read outside the
row program are its outputs too (RMSNorm's forward saves `rsqrt` for
the backward).

A value of the prologue's that nothing outside keeps and only the
epilogue reads is recomputed only if it takes cheap ops (add, subtract,
multiply, divide, negate, abs, minimum, maximum, clamps, comparisons);
otherwise the prologue stores it to a scratch output of the row
program's own and the epilogue reads it back, as above. Inference's
softmax is the case: nothing saves `exp` without a backward.

## Tests

`test_fusion.py`: RMSNorm, layer norm and softmax, written out, forward
and backward, in float32, float16 and bfloat16, rows of 48 (shorter than
a workgroup), 128 and 1000 elements: the same bits, signed zeros
included, with and without row programs, and at least one row program
when on; a NaN in a row; softmax and layer norm without grad (the
scratch output, the recomputed value); the default by vendor. The other
fusion tests pin `TORCH_VK_FUSED_ROW=0`, as they count the separate
kernels. All pass on the HD 530 and AMD. `specialise.rs`'s test covers
the row kernels with M250's pass, M58's rewrites and spirv-val.

The run split is covered by softmax's tests (its forward's last run
ends in the mask), with and without row programs, and by the whole of
`test_fusion.py`.

## Timings

The HD 530 (Mesa), `torch.compile(backend="vk")` of the three written
out over (rows, row length), one process each with row programs off and
on, alternating, three rounds; each figure the median of the rounds'
medians of seven timings of 20 calls, in ms, off -> on. Forward without
grad; forward and backward as one training step's share.

| | | float32 fwd | float32 fwd+bwd | bfloat16 fwd | bfloat16 fwd+bwd |
|---|---|--:|--:|--:|--:|
| RMSNorm | 4096 x 768 | 3.07 -> 1.81 | 13.59 -> 11.21 | 3.20 -> 1.91 | 14.13 -> 11.23 |
| | 2048 x 2048 | 3.86 -> 1.90 | 18.06 -> 13.10 | 4.00 -> 2.11 | 18.31 -> 14.17 |
| | 512 x 4096 | 2.06 -> 1.07 | 9.10 -> 6.84 | 1.97 -> 1.16 | 9.20 -> 7.20 |
| layer norm | 4096 x 768 | 6.50 -> 6.12 | 19.33 -> 19.17 | 6.71 -> 6.32 | 20.19 -> 19.94 |
| | 2048 x 2048 | 7.16 -> 6.71 | 24.06 -> 23.72 | 7.36 -> 6.91 | 24.81 -> 24.61 |
| | 512 x 4096 | 3.35 -> 3.21 | 12.02 -> 11.90 | 3.47 -> 3.28 | 12.25 -> 12.20 |
| softmax | 4096 x 768 | 9.34 -> 7.92 | 29.10 -> 27.70 | 9.72 -> 8.29 | 30.38 -> 29.00 |
| | 2048 x 2048 | 10.95 -> 9.09 | 35.69 -> 33.84 | 11.42 -> 9.54 | 37.15 -> 35.28 |
| | 512 x 4096 | 5.36 -> 4.53 | 17.73 -> 16.80 | 5.57 -> 4.72 | 18.28 -> 17.35 |

RMSNorm gains most: its middle kernel and the epilogue's reread of `x`
were most of its time. Layer norm and softmax keep a reduction of the
input itself (its mean, its maximum) as an aten op, as fusion leaves a
reduction with no element-wise op before it (M152), so less of their
time is in what the row program joins. A second round of layer norm
timings gave the same figures to within 1%; none of the 18 cases is
slower with row programs.

An AMD iGPU (680M, Windows), the same way, each process alone on the GPU
with no builds running and the CPU nearly idle (0 to 12%, median 3%),
three rounds:

| | | float32 fwd | float32 fwd+bwd | bfloat16 fwd | bfloat16 fwd+bwd |
|---|---|--:|--:|--:|--:|
| RMSNorm | 4096 x 768 | 0.77 -> 0.53 | 3.78 -> 3.13 | 0.68 -> 0.42 | 2.74 -> 2.12 |
| | 2048 x 2048 | 0.95 -> 0.91 | 4.98 -> 4.57 | 0.85 -> 0.55 | 3.52 -> 2.84 |
| | 512 x 4096 | 0.58 -> 0.52 | 2.71 -> 2.49 | 0.53 -> 0.34 | 2.05 -> 1.74 |
| layer norm | 4096 x 768 | 1.32 -> 1.04 | 5.16 -> 4.86 | 1.16 -> 0.96 | 3.70 -> 3.73 (a) |
| | 2048 x 2048 | 1.68 -> 1.28 | 6.81 -> 6.51 | 1.38 -> 1.08 | 4.79 -> 4.71 |
| | 512 x 4096 | 0.96 -> 0.74 | 3.67 -> 3.56 | 0.83 -> 0.67 | 2.71 -> 2.69 |
| softmax | 4096 x 768 | 1.50 -> 1.26 | 6.54 -> 6.28 | 1.50 -> 1.26 | 5.32 -> 5.08 |
| | 2048 x 2048 | 1.93 -> 1.59 | 8.52 -> 8.20 | 1.86 -> 1.50 | 6.76 -> 6.45 |
| | 512 x 4096 | 1.09 -> 0.96 | 4.60 -> 4.45 | 1.08 -> 0.90 | 3.69 -> 3.56 |

(a) The one case slower with row programs: 0.03 to 0.06 ms in each of
four rounds (an earlier, partial round included), about 1%, in a
training step whose forward share is 20% faster. Accepted: leaving out
layer norm alone would need the pass to recognise it, which the row
programs otherwise do not do.

So the default is on for Intel and AMD; NVIDIA, Mali and lavapipe stay
off until timed. The bits are the same either way on both GPUs timed.
