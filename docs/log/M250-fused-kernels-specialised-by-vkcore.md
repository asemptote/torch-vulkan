# M250: Fused kernels specialised by vkcore, not the driver

#28. M208 specialised the fused kernels to their whole program with
Vulkan specialisation constants, and found that drivers inline every
op call before they fold the constants: 32 unrolled op slots cost
pipeline creation time whether the program used them or not (about
0.7 s each on AMD, 0.18 s on the HD 530). M208 settled for a plain loop
over the program's ops, which AMD's compiler unrolls itself and Mesa
leaves rolled (so Intel kept the interpreter). Offline, spirv-opt's
freezing and dead-branch passes took a 32-slot module down to 20 to 40 ms
of pipeline creation for one-op programs (M208's item 3). This does the
same in vkcore, before the driver sees the module.

## The kernel

`fused.slang` and `fused_reduce.slang`'s axis gains a third value,
`PROG: interp spec slots`. PROG=slots (`_fused.slang`) has M208's
specialisation constants and unrolls the program into 32 slots, each
slot's decisions `static const` expressions of them, which slang emits as
`OpSpecConstantOp`s: whether the slot is live, its kind, op and
registers; likewise each input's mode and each output's register. A
slot switches over its kind, then over its op, and each op is a small
`[noinline]` function of its own (`u_UNARY_TANH`, `b_BINARY_MUL`,
`c_COMPARE_GT`, from X-macro lists that the interpreter's switches now
share): once the switches are decided, the slot is one call, and the
functions no slot calls can go. (slang inlines four one-instruction ops,
abs, floor, ceil and trunc, regardless.)

Handed to the driver as it is, this module is the slow case above.

## The pass

`crates/vkcore/src/specialise.rs`, std only, beside M58's
`push_pointers.rs` and `wide_address.rs` and in their style (parsed
instruction words, a rewritten module or nothing). Given the pipeline's
(SpecId, value) pairs it

- freezes `OpSpecConstant`, `OpSpecConstantTrue/False` and composites
  into constants (ids not given keep their defaults, as the driver
  would), and evaluates `OpSpecConstantOp`s of the integer and logical
  operations (arithmetic, shifts, bitwise, comparisons, select,
  conversions); one it cannot evaluate stays an `OpSpecConstantOp` of
  constants, which the driver folds;
- folds the same operations in function bodies when their operands are
  known, and phis whose live predecessors agree, to a fixed point with
  the edges that can still run (optimistic reachability, refined as
  conditions become known);
- gives each selection whose selector or condition is known one target:
  `OpSwitch %sel %chosen`, keeping its `OpSelectionMerge`, so the
  structured-control-flow rules still hold (an `if` becomes such a
  switch); a conditional break or continue becomes an `OpBranch`; a
  loop's own condition is left to the driver;
- removes the blocks no longer reachable (a merge block a live header
  still names stays, as `OpUnreachable`), the phi entries from them, and
  the functions no longer called;
- removes the names and decorations of what it removed, and the SpecId
  decorations of what it froze.

On anything it does not handle (an opcode whose result it cannot place,
decoration groups, a phi missing a live predecessor, a loop whose continue
target dies, 64-bit switch literals) it returns None and the driver gets
the module as it was. `KernelCache::get` applies it to `*_slots` kernels
only, last, after the other rewrites (M58's integer pointers on AMD,
wide addresses, the float modes) and with F16_HW / F16_NARROW's values.
`TORCH_VK_FUSED_PRUNE=0` turns it off, to compare with the unpruned
module (slow to build).

The pass takes 17 to 59 ms per program on the Windows PC (a release
build; 16 ms for GELU's on the lab machine), mostly reading the
377k-word module; the result is 15k to 199k words (GELU's: 50k).

## Where it runs

The fused ops' `kernel` argument gains 3 (PROG=slots), and
`TORCH_VK_FUSED_SPEC=2` chooses it everywhere (0 the interpreter, 1
M208's plain loop). The default is unchanged: M208's plain loop on AMD
GPUs, the interpreter elsewhere, and Intel GPUs keep #284's eager
fallback (below).

## AMD (Radeon iGPU, Windows)

Pipeline creation for programs never compiled before (one op, then
times the same launch again; no disk cache):

| program | plain loop (M208) | slots, pruned |
|---|--:|--:|
| mul | 2745 ms | 122, 130 ms |
| tanh | 3660 ms | 749, 546 ms |
| erf | 3426 ms | 115, 75 ms |
| pow | 2664 ms | 175, 146 ms |
| relu | 2760 ms | 109, 78 ms |

Steady state is the same as the plain loop's (ms, second of two
alternating runs after a filling pass; the first had more noise):

| | plain loop | slots |
|---|--:|--:|
| sum of squares | 0.96 | 0.96 |
| x\*m\*w | 2.23 | 2.23 |
| x\*w+m relu | 2.20 | 2.21 |
| tanh(x)\*w | 4.22 | 4.10 |
| GELU 4096×3072 forward | 3.25 | 3.20 |
| GELU forward and backward | 6.46 | 6.42 |
| RMSNorm 4096² forward | 3.21 | 3.20 |
| RMSNorm forward and backward | 18.9 | 19.0 |

First step of a small training step (`first_use.py`: 256×1024, tracing
included): GELU 1.64 s with nothing compiled before, 1.24 s with the
driver's cache (plain loop 1.15 s cached; M208 measured 5.2 s cold);
RMSNorm 1.33 s and 1.19 s (plain loop 1.03 s cached). Eager's first
step, its kernels in the driver's cache, is 0.17 s and 0.15 s: most of
the fused first step is AOTAutograd's tracing and the min-cut partition
(about 0.8 to 1 s, in any fused kernel), not pipelines.

## Intel HD 530 (Mesa)

Under the lab machine's exclusive GPU lock; first step with the Mesa
and vkcore caches off (cold) and filled (warm), small step as above:

| | eager | interpreter | slots, pruned |
|---|--:|--:|--:|
| GELU first step, cold | 735 ms | 1620 ms | 1346 ms |
| GELU first step, warm | 111 ms | 888 ms | 949 ms |
| GELU later steps | 6.30 | 11.7 | 4.02 |
| RMSNorm first step, cold | 558 ms | 2090 ms | 1039 ms |
| RMSNorm first step, warm | 109 ms | 790 ms | 892 ms |
| RMSNorm later steps | 6.67 | 9.43 | 4.57 |

SPEED_TABLE

#284's condition for fusing on Intel GPUs again was a first step no
dearer than eager's and a steady state faster than eager's on GELU and
RMSNorm, forward and backward. The steady state holds; the first step
does not (1.35 s against 0.74 s cold for GELU, 1.04 s against 0.56 s for
RMSNorm), though the pruned pipelines themselves cost less than eager's
(cold minus warm: 0.40 s and 0.15 s against eager's 0.62 s and 0.45 s):
the difference is the tracing above. So Intel GPUs still run the graph
eagerly by default; `TORCH_VK_FUSION=1 TORCH_VK_FUSED_SPEC=2` fuses with
the pruned kernel.

NVIDIA, Mali and lavapipe have not been timed.

## Tests

- Rust (`specialise.rs`): each of the six slots kernels specialised to
  twelve programs (every fused op at least once, in chains of up to 14;
  GPT-2's GELU with its constants; where, a compare, a scalar input,
  eight inputs and four outputs; one op; 32 ops), as compiled and after
  M58's integer-pointer rewrite: the pass handles every one, keeps exactly
  the program's op functions and no specialisation constant, and
  `spirv-val` (Vulkan 1.1, SPIR-V 1.4 rules, scalar block layout)
  accepts every module, pruned or not. `spirv-val` comes from
  `SPIRV_VAL`, the Vulkan SDK or PATH; without one the modules are not
  validated (said on stderr). Also the pass's arithmetic, signed and
  unsigned.
- Python (`test_fusion.py`): every fused op through kernels 1 (the
  interpreter) and 3 (pruned slots), ten of them also through 2 (M208's
  loop), GELU and RMSNorm forward and backward in float32 and bfloat16,
  and the three reductions, through all three: the same bits on AMD and
  the HD 530, signed zeros, NaN and infinities included. CI's lavapipe
  runs them too.
- `test_fusion.py`: 139 passed on AMD and on the HD 530; under
  `TORCH_VK_VALIDATE=1` on AMD its 113 specialised and single-op tests
  pass with no validation message (the layer also checks each pruned
  module as it is created).
