# M275: layer and RMS norm rows kept in registers on Intel

Issue #75. `layernorm.slang` gives each row a 256-thread workgroup, thread
`tid` taking the row's values `j = tid + k·256`. Each pass over the row
(layer norm forward: the sum, the squared deviations, the output; RMS norm:
the squares, the output; backward: the sums, the gradient) read those values
from memory again. On the HD 530, 16M values, in 16 bits, layer norm took
16.4 ms at rows of 4096 against 2.5 ms for a copy of the same tensor.

## Change

`ROWS` (specialisation constant 3, 0 = off): each thread reads its values of
the row once into registers (and, backward, those of the gradient `g`), and
every pass after uses them there. A thread has the same values as before, in
the same order, with the same arithmetic and the same reduction tree, so the
results are the same bits. `ROWS` is the values a thread keeps, rounded up to
a power of two: up to 16 forward (rows of up to 4096 values) and 8 backward
(2048), which keeps `g`'s too. At 16 each, 32 values a thread, backward took
twice as long as without, presumably from the registers it needs; at 8 it is
faster. Longer rows take the passes over memory, as before.

On by default on Intel, where measured; `TORCH_VK_NORM_ROWS=1` (`0`) turns it
on (off) on every GPU. AMD and the other GPUs are unchanged until it is timed
there.

## Results

HD 530, 16M values (rows of `n`), best of 3×8 runs, off → on:

| n | layer norm fwd | backward | RMS norm fwd | backward |
|--:|--:|--:|--:|--:|
| float16 256 | 53.4 → 49.0 | 55.3 → 54.2 | 30.5 → 29.4 | 34.4 → 33.4 |
| 512 | 33.0 → 28.7 | 33.8 → 32.1 | 19.2 → 18.0 | 23.2 → 21.8 |
| 1024 | 23.3 → 19.1 | 23.2 → 21.3 | 14.1 → 12.9 | 18.1 → 16.4 |
| 2048 | 18.6 → 14.7 | 18.1 → 16.3 | 11.6 → 10.5 | 15.4 → 14.3 |
| 4096 | 16.4 → 12.5 | 15.5 → 15.5 | 10.4 → 9.4 | 14.3 → 14.4 |
| float32 256 | 50.9 → 47.7 | 52.8 → 50.8 | 29.1 → 28.0 | 31.7 → 30.1 |
| 1024 | 19.2 → 15.5 | 19.5 → 17.6 | 11.6 → 10.1 | 13.6 → 12.4 |
| 2048 | 14.1 → 10.3 | 13.7 → 12.4 | 8.9 → 7.6 | 10.8 → 10.3 |
| 4096 | 11.3 → 7.9 | 10.9 → 10.9 | 7.5 → 6.6 | 9.7 → 9.6 |

(ms; layer norm backward is the input gradient, RMS norm's through
autograd.) Layer norm forward is 8–30% faster, the most for long rows; RMS
norm and the backward passes 3–14%. Backward at 4096 is as before (off there).

The proposal expected layer norm at rows of 4096 to go from 16.4 to 6–8 ms;
it reached 12.5. The re-reads were not most of the time. The rest:

- **The sums across the row.** Each is a tree over the 256 threads in shared
  memory, a barrier at each of its 8 steps, and layer norm forward makes two.
  Their cost is per row: at 16M values, rows of 256 (65536 rows) take 49 ms
  and rows of 4096 (4096 rows) 12.5. Sums by subgroup shuffles for the
  steps within a subgroup, in the same pairs and order (the same bits), are
  a possible follow-up; on Intel they need the kernel pinned to one subgroup
  size.
- **The first read.** Thread `tid`'s values are 256 apart, so each access is
  one 2-byte (or 4-byte) value; float16 rows are slower than float32 ones at
  half the bytes. Reading several neighbouring values per access would give
  each thread other values, and the sums other bits.

## Tests

`test_norm_rows_in_registers_same_bits` (`test_nn.py`) runs
`native_layer_norm` and its backward (input, weight and bias gradients), and
RMS norm with its input gradient, with `TORCH_VK_NORM_ROWS=0` and `=1`, and
compares the bits of every output:

- row lengths 1, 3, 255–257, 511–513, 777, 1023–1025, 2047–2049, 3001,
  4095–4097 and 5000: each `ROWS` step, odd lengths, and past both cut-offs;
- float32, float16, bfloat16, and float64 where the device has it;
- no weight or bias, parameters of x's type, and float32 parameters for
  16-bit x.

Not forced on AMD. On the HD 530 the test and the layer and RMS norm tests
in `test_nn.py`, `test_fusion.py` and `test_fallback_ops.py` pass (64), as
does the OpInfo sweep (`--strict`) for `layer_norm` and `rms_norm` in
float16, bfloat16 and float32; the new test also passes on llvmpipe under
`TORCH_VK_VALIDATE=1`.
