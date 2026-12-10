# cumsum and cumprod in 16 bits (M70)

Issue #161, the 16-bit follow-ups; the scans' half of "16-bit `argreduce.slang`
and `scan.slang`" (M68 did argreduce). A float16 or bfloat16 `cumsum` was
four launches: the input widened to a float32 copy, the scan, a copy of the
scan's flat result into a float32 tensor, and a cast of that into the 16-bit
output.

## Change

`scan.slang` gains `f16` and `bf16` variants for its first phase, which reads
the input: they load 16 bits (`load16`) and scan in float32, as the CPU
accumulates. The scan's own output and chunk totals were float32 already
(`accumulator`), so the second phase and the recursive scan of the totals
are unchanged, and the host's final copy into `out` rounds each result to 16
bits once. The bits are those of the widening route, which devices without
16-bit storage still take. Two launches remain for a row of up to 1024
values (the scan and the copy into `out`), four for longer ones.

`widen_half` is now used only by vector norms of orders other than 1, 2 and
±inf.

## Measured

AMD integrated GPU (Windows), shared with other work, so noisy; best of five
runs of 30 calls; before is `x.float().cumsum(d).to(dtype)`, the old route's
launches (ms):

| dtype | shape | dim | before | after |
|---|---|--:|--:|--:|
| bfloat16 | 32 × 1000 | 1 | 0.051 | 0.025 |
| bfloat16 | 8 × 32000 | 1 | 0.308 | 0.147 |
| bfloat16 | 2^22 | 0 | 2.60 | 1.47 |
| bfloat16 | 4096 × 1024 | 1 | 2.05 | 0.86 |
| bfloat16 | 1024 × 4096 | 0 | 10.9 | 5.7 |
| float16 | 8 × 32000 | 1 | 0.629 | 0.270 |
| float16 | 4096 × 1024 | 1 | 2.84 | 1.23 |

## Tests

`test_16bit_cumsum_and_cumprod_read_their_input_as_it_is`
(`test_reductions.py`): float16 and bfloat16, one and several chunks, along
the first and last dims, the same bits as the widening route and at most two
launches for a single chunk.
