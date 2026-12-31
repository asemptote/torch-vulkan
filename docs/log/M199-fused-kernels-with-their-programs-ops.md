# M199: Fused kernels with only their program's ops

#28. Between 11 and 30 December the fused kernels of backend "vk" (M151,
M152) became slower on the AMD iGPU, though they had not changed: the sum
of squares of a 4096 x 4096 float32 tensor (M152's reduction) went from
1.37 to 2.14 ms, `x * m * w` from 3.62 to 4.00 ms. Timing main just
before the first correctly rounded function (#220, M141) against main
now, in one session, confirmed it (table below). The kernels compile in
every unary and binary op the pass can make (`_fused.slang`'s switches),
and #220, #273 and the rest of #54 made several of them correctly rounded,
with longer bodies and more registers. A kernel gets the registers its
most demanding path needs, so every program paid for the correctly rounded
functions, even one with only a multiply (the AMD driver does not report
register counts here; the evidence is the timing: with the switch cut to
six cheap ops, an experiment, the sum of squares took 1.04 ms).

## The change

Each case of `fused_unary` and `fused_binary` now runs only if its bit is
set in the specialisation constants `U_OPS0..2` (unary codes 0..95) and
`B_OPS0..2` (binary codes), and `csrc/fusion.cpp` sets those bits from the
program's ops (`op_set`). The driver specialises the pipeline and removes
the other cases, so each program gets a kernel with the registers and the
size of its own ops. Pipelines are cached by kernel and constants (as all
specialised kernels are), so a model compiles one per distinct set of ops,
the first time it runs. Unset, every bit is on: the kernel as before.
Compare and where (KIND 2 and 3) are always compiled in: they are a few
instructions.

On the HD 530 the element-wise kernel of a program with one multiply went
from a SIMD8 shader of 25486 instructions to one of 950 (`INTEL_DEBUG=cs`),
which shows the specialisation removes the cases.

## Timings

AMD iGPU, float32, best of 5 after 3 warm-ups, ms; pre-#220 (`2de2c48^`),
main (`f8021b7`) and this branch built with the same flags and run
alternately in one session, two rounds (the rounds agreed within 2%; the
second round shown).

| | pre-#220 | main | this |
|--|--:|--:|--:|
| `(x * x).sum(-1)`, 4096 x 4096 | 1.37 | 2.14 | 1.04 |
| `x * m * w` (m per row, w per column) | 3.62 | 4.00 | 2.86 |
| `relu(x * w + m)` | 3.91 | 4.31 | 3.12 |
| `tanh(x) * w` | 3.81 | 5.48 | 5.30 |
| GPT-2's GELU, 4096 x 3072, forward | 4.95 | 6.25 | 6.18 |
| the same, forward and backward | 11.5 | 13.5 | 10.2 |
| RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`), 4096 x 4096, forward | 5.01 | 6.14 | 3.92 |
| the same, forward and backward | 27.1 | 31.0 | 23.4 |

Programs without the correctly rounded functions are now faster than
before #220. Those with them (`tanh`, the GELU forward's `tanh` and
`pow`) are slower than before #220 because those functions are: eager
`tanh(x) * w` went from 4.84 to 6.19 ms over the same commits.

On the HD 530 the change helps less (GELU forward 117 → 99 ms, RMSNorm
forward 124 → 107, against 32 and 37 eagerly), and backend "vk" runs
eagerly there anyway (M198).

## Cost

The first launch of each op set creates its pipeline. On the AMD iGPU,
with torch-vulkan's disk cache off (`TORCH_VK_CACHE_DIR=`), the first
launches of five one-op programs took 6.1 to 7.2 ms each, against 8.7 ms
for main's one pipeline and 0.2 to 0.4 ms for later ones (the driver may
keep a cache of its own). A model has a few op sets, so this is a few
tens of milliseconds once, next to torch.compile's own seconds.

## Tests

`test_each_op_alone` runs every unary and binary op the kernel has as a
one-op program, whose pipeline has only that op: an op `op_set` left out
would return its operand unchanged. `test_fusion.py` passed on the AMD iGPU
and the HD 530 (69 tests), and so did the rest of the suite, file by file.
