# Element-wise fusion for torch.compile (M151)

Issue #28, after M80 (`backend="vk_graphs"`, which replays graphs but runs
every op as its own kernel). Inductor has no code generator for "vk", so a
model written as many small element-wise ops, such as GPT-2's GELU in
Hugging Face's `NewGELUActivation` (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x +
0.044715 * x^3)))`, seven ops), reads and writes memory once per op, forward
and backward.

## Change

`torch.compile(model, backend="vk")` (`python/torch_vulkan/_fusion.py`,
registered as an entry point next to `vk_graphs`) runs AOTAutograd with
Inductor's min-cut partition, then, in the forward and backward aten graphs,
replaces each run of element-wise ops over one shape and float dtype with
one call of `torch_vulkan::fused_elementwise` (`csrc/fusion.cpp`), which
launches `shaders/fused.slang`.

- **What fuses.** Adjacent nodes in graph order whose aten op is in the
  pass's table (65: arithmetic, the unary maths and activations, their
  backward ops, comparisons, `where`, `clamp`), whose result has the run's
  shape, dtype and device, and whose tensor operands are either of that
  shape and contiguous, a scalar (one element), or a vector broadcast along
  one dimension with unit stride (a bias, a per-channel scale). Comparison
  results (bool) may only be used inside the run. A `detach` between a run's
  ops does not end it. Runs are split in halves until each fits the
  kernel's limits: 8 inputs, 4 outputs, 32 ops, 16 registers.
- **The kernel interprets a program.** The pass writes the run as words
  (inputs and their modes, then per op its kind, code, registers and up to
  three scalar parameters); the op uploads them once per program and
  device, and each workgroup copies them to shared memory. Each thread runs
  the program on its elements with registers in an array.
- **The ops are the eager kernels' own.** `unary.slang` and `binary.slang`
  now take their op switches from `_unary_op.slang` and `_binary_op.slang`
  (`unary_op(code, x)`, `binary_op(code, a, b)`), and the fused kernel calls
  those with each code it supports as a constant, so a fused op is its
  eager kernel's formula. Everything between the ops of a run is float32:
  float16 and bfloat16 inputs are widened on load and the outputs rounded
  once, as Inductor's fusion does on CUDA, rather than after every op.
- **Constants** (the scalar operands of `mul(x, 0.5)` and the like) get
  registers of their own and are set once per thread, not per element.
- `_native.opcodes()` reads `opcodes.txt` (compiled into the module), so the
  pass and the kernels share the codes.

## Why an interpreter

The first version specialised a kernel per program: the program as
specialization constants, the op slots unrolled, so the driver would fold
each slot's switch to the one op used and keep the registers in registers.
slangc took minutes on 32 inlined copies of the op switches, and with the
step function left un-inlined (`[noinline]`, 450 KB of SPIR-V) AMD's
Windows driver took over 160 s and 1.9 GB to create one pipeline: it inlines
the 32 calls before folding the constants. A real code generator would
emit only the ops used, as SPIR-V at run time; that is a project of its
own. The interpreter is one pipeline for all programs, built with the rest.

Where an interpreted op's time goes (AMD Radeon integrated GPU, 12.6 M
float32 elements, a program of k multiplies; one eager multiply is 1.6 ms):

| program | ms |
|---|--:|
| no ops (load, store) | 1.7 |
| 16 multiplies, registers indexed from the program | 6.6 |
| 16 multiplies, registers fixed in the kernel (an experiment) | 3.3 |

So about two thirds of an op's cost is register traffic: an array indexed by
numbers read from memory lives in scratch memory. Switches over 16 named
registers and registers in shared memory measured no faster (6.7 and
9.3 ms). Vectors of two or four elements per thread, to share the decoding,
did not help either, nor did an accumulator for values only the next op
reads (Tesla M4: 10.8 ms against 10.5 for the GELU). Compiling in only the ops the pass makes (49 of the
eager kernels' 110 or so) took the GELU from 8.5 to 7.1 ms; reading all three
operand registers without branching on the op kind, and the constants set
once, to 5.5 ms.

## Measurements

AMD Radeon integrated GPU (Windows), 4096 × 3072 float32, the fastest of 3
blocks of 20 calls, ms; `F.gelu(approximate="tanh")` is the one eager
kernel for the same function, the bound a code generator would approach:

| | eager (7 ops) | `backend="vk"` | `F.gelu` tanh |
|---|--:|--:|--:|
| forward | 15.2 | 5.5 | 1.8 |
| forward and backward | 38.2 | 12.5 | 4.5 |

Tesla M4 (Linux, NVIDIA 580), the same sizes:

| | eager (7 ops) | `backend="vk"` | `F.gelu` tanh |
|---|--:|--:|--:|
| forward | 16.4 | 10.5 | 3.0 |
| forward and backward | 37.2 | 24.9 | 6.2 |

The forward is one kernel; the backward, which recomputes the GELU's
intermediate values from x (min-cut partition) and applies the chain rule,
is one more.

In a whole GPT-2 MLP block (layer norm, 768 → 3072, the GELU, 3072 → 768,
residual; 2048 tokens, float32) the matrix products dominate: on the M4
the forward took 77 ms either way and a training step 132 ms eagerly
against 129 ms compiled.

## Limits

- Only element-wise runs fuse; reductions, normalisations and matrix
  products run as their own kernels, and nothing fuses into them.
- Inputs of another dtype (float32 into a bfloat16 run), integer and bool
  inputs from outside a run, non-contiguous inputs, and broadcasts along
  more than one dimension end or split a run.
- An op costs register traffic on top of its arithmetic, so a long chain
  runs slower than memory speed (above). The next step is generating each
  program's SPIR-V at run time.
- `vk_graphs`' replay and this fusion are separate backends; combining them
  (fused graphs replayed) is not done.
