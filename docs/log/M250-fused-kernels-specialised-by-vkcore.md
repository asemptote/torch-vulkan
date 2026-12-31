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
- puts a decision back (for the driver to fold) where taking it would
  leave a live header's merge block unreachable: an `if` whose chosen
  side leaves through an outer construct's merge, as slang compiles an
  early return (`_store16.slang`'s float16 widening with F16_HW set).
  That is valid SPIR-V, an `OpUnreachable` merge, and spirv-val accepts
  it, but Mesa's compiler fails such a pipeline (VK_ERROR_UNKNOWN on the
  HD 530, every float16 program);
- removes the blocks no longer reachable, the phi entries from them, and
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

The pass takes 17 to 31 ms per program on the Windows PC (a release
build, the test programs below), mostly reading the 377k- to 382k-word
module; the result is 28k to 155k words.

## Where it runs

The fused ops' `kernel` argument gains 3 (PROG=slots), and
`TORCH_VK_FUSED_SPEC=2` chooses it everywhere (0 the interpreter, 1
M208's plain loop). It is now the default on AMD GPUs, replacing M208's
plain loop, and on Intel GPUs, where backend "vk" fuses again (#284's
eager fallback, M198, lifted: below); `TORCH_VK_FUSION=0` still runs any
graph eagerly. NVIDIA, Mali and lavapipe keep the interpreter until they
are timed. CI (lavapipe) runs the pruned kernel through the bit-identity
tests below.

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
step, its kernels in the driver's cache, is 0.17 s and 0.15 s. (AMD's
driver cache cannot be turned off, so eager's own cold first step was
not measured.)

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

Steady state, ms (the better of two passes after a filling pass; eager
is the same graph unfused, timed in the same process):

| | eager | interpreter | slots, pruned |
|---|--:|--:|--:|
| sum of squares 4096² | 12.1 | 35.4 | 3.57 |
| x\*m\*w | 18.8 | 71.3 | 10.1 |
| x\*w+m relu | 25.3 | 98.9 | 10.0 |
| tanh(x)\*w | 38.1 | 94.8 | 28.5 |
| GELU 2048×3072 forward | 32.2 | 99.4 | 13.9 |
| GELU forward and backward | 65.0 | 233 | 19.0 |
| RMSNorm 4096² forward | 36.6 | 107 | 13.9 |
| RMSNorm forward and backward | 130 | 461 | 62.8 |

These are the figures of M208's 32-slot prototype (13.9, 18.9, 13.8 and
64.9 ms), without its 0.18 s per slot of pipeline creation.

## The first step

A fused first step is tracing plus pipelines. The tracing (dynamo's,
then AOTAutograd's joint graph, the min-cut partition and the fusion
pass; with pruned slots also specialise.rs, 20 to 60 ms a program) is
the warm first step less eager's warm one, which has dynamo's alone:
on the HD 530 0.84 s for GELU and 0.78 s for RMSNorm, on AMD about
1.07 s and 1.04 s. Any `torch.compile` backend that partitions the
backward pays it. The pipelines are the cold first step less the warm
one:

| | eager | interpreter | slots, pruned | plain loop |
|---|--:|--:|--:|--:|
| HD 530, GELU | 0.62 s | 0.73 s | 0.40 s | |
| HD 530, RMSNorm | 0.45 s | 1.30 s | 0.15 s | |
| AMD, GELU (cold less driver-cached) | | | 0.40 s | about 4 s (M208) |
| AMD, RMSNorm | | | 0.14 s | |

So the pruned pipelines cost less than eager's own; what a fused first
step costs beyond eager's is the tracing.

## Lifting #284 on Intel

#284 (M198) made backend "vk" run graphs eagerly on Intel GPUs, where the
interpreter was slower than the ops it replaced. The condition for fusing
there again, as revised for this note: after compilation, the fused
kernel beats both the interpreter and eager on GELU and RMSNorm, forward
and backward, and its pipelines cost no more than eager's (the tracing
above being the price of `torch.compile` itself). On the HD 530 the
pruned kernel runs GELU forward and backward 3.4 times as fast as eager
(19.0 against 65.0 ms) and 12 times as fast as the interpreter; RMSNorm
2.1 times as fast as eager (62.8 against 130 ms); forward alone 2.3 and
2.6 times. So Intel GPUs fuse again, with pruned slots; `TORCH_VK_FUSION=0`
runs graphs eagerly.

Only Gen9 (the HD 530, Mesa) has been measured; the default applies to
every Intel GPU, as #284's fallback did. Arc and Xe timings are asked for
on #28.

NVIDIA, Mali and lavapipe have not been timed: the interpreter stays
their default.

## Parsed once, rewritten after (follow-up)

Timing the first compiled step in parts showed that, once a process has
compiled one graph (AOTAutograd warms up once, 0.6 to 0.9 s, PyTorch's
own), most of each new graph's compile was this pass's and vkcore's: a
new RMSNorm graph's first step took 279 ms on AMD against 37 ms eagerly,
177 ms of it creating its seven pipelines (the pass 123 ms, AMD's
integer-pointer rewrite 53 ms), the driver's own work about nothing with
its caches warm. Half of the pass was parsing the 380k-word module, the
same for every program; and the rewrites ran on the full module before
the pass, not on the program's code after it.

So `specialise::Module` is parsed once per slots kernel (the kernel cache
keeps it, immutable) and specialised to each program from that parse,
the instructions the pass does not change borrowed rather than copied;
and the per-device rewrites (integer pointers, wide addresses, the float
modes) run after the pass, on the pruned module (7 to 40 per cent of the
size). Other kernels keep their order. A program's first launch with the
caches warm (pipeline creation; median of six runs, alternating with
main's build, five one-op programs, the first one the kernel's parse):

| | before | after |
|---|--:|--:|
| AMD, first program of the kernel | 29.9 ms | 11.2 ms |
| AMD, later programs | 25.2 to 26.3 ms | 6.9 to 7.4 ms |
| HD 530, first program | 25.2 ms | 13.7 ms |
| HD 530, later programs | 18.4 to 20.9 ms | 7.5 to 8.9 ms |

(This PC was loaded by other builds throughout: the medians come from
runs that alternate, so both builds met the same load.)

The rewrites see a different module now, so the Rust test checks the
order kernels.rs uses: every pruned module (each slots kernel, each
program, with and without the float16 modes) through the integer-pointer
rewrite and then the wide-address one, each handling everything it finds,
with no cast of an offset pointer (push_pointers.rs's
`no_cast_after_an_offset`: AMD's driver drops the offset, M207), and
`spirv-val` accepting each result. On AMD, where the integer pointers are
live, the fused kernels still give the interpreter's bits
(`test_fusion.py`, 142 passed; under `TORCH_VK_VALIDATE=1` its 115
specialised and single-op tests).

## Tests

- Rust (`specialise.rs`): each of the six slots kernels specialised to
  twelve programs (every fused op at least once, in chains of up to 14;
  GPT-2's GELU with its constants; where, a compare, a scalar input,
  eight inputs and four outputs; one op; 32 ops), with and without
  F16_HW and F16_NARROW set (the float16 conversions most devices with
  float16 arithmetic get), each kernel parsed once: the pass handles
  every one, keeps exactly the program's op functions and no
  specialisation constant, and leaves no block unreachable that was not
  already; M58's integer-pointer rewrite and the wide-address one then
  handle each pruned module, with no cast after an offset; and
  `spirv-val` (Vulkan 1.1, SPIR-V 1.4 rules, scalar block layout)
  accepts every module, pruned, rewritten or not. `spirv-val` comes from
  `SPIRV_VAL`, the Vulkan SDK or PATH; without one the modules are not
  validated (said on stderr). Also the pass's arithmetic, signed and
  unsigned.
- Python (`test_fusion.py`): every fused op through kernels 1 (the
  interpreter) and 3 (pruned slots), ten of them also through 2 (M208's
  loop), GELU and RMSNorm forward and backward in float32, float16 and
  bfloat16,
  and the three reductions, through all three: the same bits on AMD and
  the HD 530, signed zeros, NaN and infinities included. CI's lavapipe
  runs them too.
- `test_fusion.py`: 139 passed on AMD and on the HD 530; under
  `TORCH_VK_VALIDATE=1` on AMD its 113 specialised and single-op tests
  pass with no validation message (the layer also checks each pruned
  module as it is created).
