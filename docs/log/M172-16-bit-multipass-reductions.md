# 16-bit results from multi-pass reductions (M172)

Issue #75. Since M117, a float16 or bfloat16 reduction with a 16-bit
result writes that result from the reduction kernel itself (`reduce.slang`'s
`OUT16`). It did so only in a single pass. A reduction the host splits into
chunks reduces the float32 partials in a further pass, and that last pass
ran the float32 kernel into a float32 tensor, followed by a narrowing copy.
Column sums take that route, and so does a Linear layer's bias gradient,
`grad.sum(0)`, as do long rows and whole-tensor sums.

A launch trace of a bfloat16 training step of a two-layer transformer
encoder on an AMD integrated GPU, after M171, found these copies as most
of the step's remaining launches against float32: 502 against 481.

## Change

- **Kernel.** `reduce.slang`'s f16 and bf16 instances read their input as
  the float32 partials of the pass before (`fetch`) when `LEVEL0 = 0`.
  With `OUT16` they write the 16-bit result, rounded once by
  `_store16.slang`'s store.
- **Host.** `run_reduce` runs a multi-pass reduction's last pass on the
  input's 16-bit kernel when the result is 16-bit. The partials, the
  accumulation and the scaling are those of the float32 pass it replaces,
  and the store rounds as the narrowing copy did, so the bits are
  unchanged, in one launch fewer.
- **Layer norm.** Its bias gradient for a 16-bit bias of grad_output's
  dtype now sums straight into a 16-bit result (`g.sum(0)`), rather than a
  float32 sum and a narrowing copy (M129). Both accumulate in float32 in
  the same order.

## Tests

- `test_16bit_multipass_reductions_bits` (float16, bfloat16) covers
  multi-pass column sums (4096 x 256 and 3000 x 300), long-row sums and
  means, a column amax and a vector norm. Each has the bits of the float32
  reduction of the widened tensor, rounded, in no more launches than
  float32's.
- `test_16bit_reductions_write_their_16bit_result` (M117) now bounds a
  multi-pass reduction at one launch per pass, with no copy.
- `test_16bit_norm_parameters_and_gradients` (M129) still checks layer
  norm's bias gradient bit for bit.

## Measured

AMD integrated GPU (Radeon, Windows), ms per call, median of five
alternating runs; launches in brackets.

| reduction | dtype | main | this change |
|---|---|--:|--:|
| `sum(0)`, 2048 x 256 | float32 | 0.053 (2) | 0.055 (2) |
| | bfloat16 | 0.045 (3) | 0.041 (2) |
| | float16 | 0.047 (3) | 0.046 (2) |
| `sum(0)`, 16384 x 1024 | float32 | 1.018 (2) | 1.020 (2) |
| | bfloat16 | 0.717 (3) | 0.709 (2) |
| | float16 | 0.742 (3) | 0.733 (2) |
| `sum(1)`, 4 x 2^20 | float32 | 0.278 (2) | 0.279 (2) |
| | bfloat16 | 0.222 (3) | 0.218 (2) |
| | float16 | 0.231 (3) | 0.213 (2) |
| `sum()`, 2^22 | float32 | 0.278 (2) | 0.278 (2) |
| | bfloat16 | 0.222 (3) | 0.218 (2) |
| | float16 | 0.232 (3) | 0.224 (2) |

The saved copy is of the result only, which is small, so the time gained is
a few per cent: mostly the launch. The bfloat16 and float16 training step
above goes from 502 to 488 launches (float32: 481). Its time could not be
measured cleanly here: other work on the machine moved single runs of the
step by up to a factor of two for every dtype and both builds.
