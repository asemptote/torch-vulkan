# M208: Fused kernels specialised to their whole program (AMD)

#28. M151's fused kernels interpret their program: per element, each op
reads its words from shared memory and dispatches through a switch, and
the registers are an array indexed by numbers from the program. M199 cut
the switch to the program's set of ops. This goes further on AMD GPUs: a
pipeline per program, with the program's structure as specialisation
constants, so the driver compiles straight-line code for it.

## The kernel

`fused.slang` and `fused_reduce.slang` gain an axis, `PROG: interp spec`.
`PROG=spec` reads its program's structure from specialisation constants
(`_fused.slang`; `program_spec` in `csrc/fusion.cpp`):

- 0 to 5: M199's op set, as before;
- 6: the inputs, ops, outputs and constants (`NIN | NOPS << 4 | NOUT << 10 |
  NCONST << 13`); 7: each input's mode, 2 bits each; 8: each output's
  register, 4 bits each; 9: `fused_reduce`'s reduced register;
- 16 + k: op k's kind, code and registers (`KIND | CODE << 3 | DST << 10 |
  A << 14 | B << 18 | C << 22`).

The words in memory still give the ops' scalars (alpha, beta, gamma, the
constants' values) and the broadcast inputs' sizes, so programs that differ
only in those share a pipeline. Each op calls the same `fused_unary`,
`fused_binary` and `compare` as the interpreter, so a program gives the
interpreter's bits (below).

The op loop is a plain loop from `NCONST` to `NOPS`, both constants after
specialisation. AMD's compiler unrolls it and folds each op's dispatch and
register numbers. The first version unrolled it in Slang over all 32 op
slots instead. That ran as fast, but each slot cost pipeline-creation time
whether the program used it or not (one-op programs the driver had not seen,
`vkCreateComputePipelines` alone, seconds):

| op slots unrolled in Slang | AMD iGPU (Windows) | Intel HD 530 (Mesa) |
|--|--:|--:|
| 1 | 0.8 to 1.0 | 0.19 to 0.29 |
| 4 | 2.7 to 2.9 | 0.68 to 0.79 |
| 32 | 23.4 to 23.8 | 5.6 to 5.8 |
| none: the plain loop | 1.5 to 2.0 | 0.20 to 0.39 |
| (the interpreter, one op set) | 1.5 to 2.0 | 0.25 |

About 0.7 s a slot on AMD and 0.18 s on the HD 530: the driver inlines the
three op functions, every op case included, into each slot before it folds
the constants. Inlining them in Slang instead (no `[noinline]`) costs the
drivers the same, and slangc more memory (2.5 GB at one slot; over 4 GB at
four, where it was stopped), so they stay `[noinline]` in this variant. With
`[noinline]`, slangc peaks at 1.6 GB for a `PROG=spec` variant (2.6 GB for
the interpreter's).

## Where it runs

`fused_elementwise` and `fused_reduce` take `kernel`: 1 the interpreter, 2
the specialised kernel, 0 (the default) the device's choice:
`TORCH_VK_FUSED_SPEC=0` interprets, `=1` specialises everywhere, and
otherwise AMD GPUs (PCI vendor 0x1002) specialise and the rest interpret.
The pass passes `_fusion.KERNEL` (0; the tests set it).

Only AMD is measured. The AMD iGPU (Windows), best of 5 after
warm-ups, ms, two runs each:

| | interpreter (M199) | specialised |
|--|--:|--:|
| `(x * x).sum(-1)`, 4096 x 4096 | 1.04 to 1.17 | 0.95 to 0.98 |
| `x * m * w` | 2.89 | 2.26 to 2.31 |
| `relu(x * w + m)` | 3.12 to 3.24 | 2.23 to 2.31 |
| `tanh(x) * w` | 5.33 to 5.54 | 4.19 to 4.20 |
| GPT-2's GELU, 4096 x 3072, forward | 6.10 to 6.52 | 3.23 to 3.29 |
| the same, forward and backward | 10.2 to 10.6 | 6.42 to 6.52 |
| RMSNorm, 4096 x 4096, forward | 3.87 to 3.89 | 3.20 to 3.21 |
| the same, forward and backward | 23.4 | 21.4 |

The Intel HD 530 (Mesa 26.0.8) leaves the plain loop rolled: GELU forward
109 ms and forward and backward 207, against 99 and 233 interpreted and 32
and 65 eagerly (M198). With Slang's `[unroll]` hint instead (SPIR-V's
`Unroll` loop control), Mesa unrolled programs of up to three ops (RMSNorm
forward 13.9 ms against 36.6 eagerly; the 32-slot version's speed) but not
GELU's 8 and 13 or RMSNorm backward's 4 (114, 136 ms), and on AMD the hint
made pipeline creation slower (2.3 to 8 s). Unrolling in Slang to each
program's exact length would cost about 0.18 s an op on Intel (1.5 s for
GELU's forward). So Intel GPUs keep the interpreter, and backend "vk" runs
eagerly there by default (M198). NVIDIA, Mali and lavapipe have not been
timed and keep the interpreter until they are; `TORCH_VK_FUSED_SPEC=1`
tries it.

## First use

Each program is now a pipeline of its own, compiled at its first launch: on
the AMD iGPU 1.4 to 2.1 s for a program the driver has not seen, the
interpreter's own cost for an op set it has not seen. A GPT-2 GELU training
step makes 2 programs and an RMSNorm one 7 (2 and about 4 op sets), so the
first step took 5.2 and 11.9 s (2.6 and 0.9 s with the interpreter, its op
sets already in the driver's cache). Later processes find them in the driver's cache.
Compiling in the background while the interpreter runs was considered and
left out: the cost matches what a new op set already costs.

Two corrections to the notes before:

- M199's cost paragraph ("6.1 to 7.2 ms" for the first launch of an op set
  on AMD with torch-vulkan's disk cache off) measured the AMD driver's own
  shader cache, which keeps pipelines across processes and was already warm
  for those op sets. An op set it has not seen takes 1.5 to 4 s.
- The disk cache (M53) keeps the pipeline cache's data across processes.
  Mesa honours it: with Mesa's own cache off, a pipeline that took 5.98 s
  took 0.5 ms from it. The AMD driver's data is 2 to 14 KB a pipeline, and a
  second process found the same pipelines in 0.1 ms through the driver's own
  cache, so whether AMD honours ours could not be told apart. Once, a second
  process started right after the first still took 49 s for the 32-slot
  version's GELU programs, and a third 1.6 s: the driver had not yet written
  its cache.

## Tests

`test_fusion.py` forces each kernel in turn on every device, CI's lavapipe
included: GELU (times a weight) and RMSNorm forward and backward in float32
and bfloat16 compiled once per kernel, ten ops alone with a multiply and an
add after them (the correctly rounded functions among them), and the three
reductions. The outputs and gradients have the same bits through both
kernels on the AMD iGPU and the HD 530. The rest of the file runs the
device's default.
