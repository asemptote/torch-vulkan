# What slangc costs to compile the shaders (M175)

The build runs slangc once per shader variant: 529 variants on main at
`6f582f3`, one process per logical CPU at a time (`build.rs`). Most
variants are cheap, at a mean of about 430 MB and well under a second
each. A few got much heavier over the correctly rounded series (#54:
#220–#245 for float32, #251/#267 for float64, #273 for sinh, cosh and
tanh) and the float16 conversions (M173, M174). On main, one `unary_*`
compile peaked at 5.5 GB. The build starts the four float `unary`
variants together, so it needed about 20 GB at that point.

This change makes the build cheaper and nothing else. The SPIR-V is
laid out differently but computes the same thing: every output tested
is bit-identical to main's (below).

## Where the memory went

Peak working set of one slangc process, one compile at a time, with
`-O2`. Main is `6f582f3`; the branch is this change on top of it. Times
are wall time with nothing else compiling. Measured again after
rebasing onto `466634f` (#276), every variant here peaks within 35 MB of
these figures, on both sides. After #275 (correctly rounded float64
sinh, cosh and tanh), main `f628e45` peaks at 5100 MB for `unary_f32`,
3465 MB for `unary_f64` and 3850 MB for `fused_f32`; the branch, merged
with it, at 740, 1124 and 708 MB:

| variant | main | | branch | |
|---|--:|--:|--:|--:|
| `unary_f32` (and f16, bf16) | 5517 MB | 17.3 s | 740 MB | 3.1 s |
| `gemmsg_f16` | 4581 MB | 29.2 s | 2465 MB | 23.3 s |
| `special_f64_gam` | 3465 MB | 12.5 s | 323 MB | 0.6 s |
| `unary_f64` | 3273 MB | 12.6 s | 1092 MB | 4.1 s |
| `fused_*` (six variants) | 2521–2567 MB | 8–18 s | 675 MB | 2.1–2.7 s |
| `special_f32_gam` | 2358 MB | 9.2 s | 323 MB | 0.6 s |
| `rnn_f16` | 1188 MB | 3.8 s | 419 MB | 1.3 s |
| `attention_f16_d128` | 1521 MB | 9.1 s | 656 MB | 2.1 s |

The heaviest variant on the branch is now `gemmsg_f16`, at 2465 MB.
After it come `cunary_c128` at 2086 MB and `fft_reg_c64_e16` at
1780 MB, which this change doesn't touch. The other 40 variants measured
are within ±30 MB of main.

The SPIR-V shrinks with it. `unary_f32` goes from 2.0 MB to 1.2 MB, and
`special_f64_gam` from 1.0 MB to 0.25 MB. All 529 kernels together go
from 49.1 MB to 37.7 MB, and the native module that embeds them from
53.3 MB to 41.9 MB (Windows, release).

How the cost grew, from the same measurement at earlier commits:
- `unary_f32`: 611–643 MB before #220, 3818 MB before #251, 4214 MB at
  `577661a`, and 5517 MB after #273's sinh, cosh and tanh.
- `unary_f64`: 643 MB before #251, 3273 MB after.
- `gemmsg_f16`: 3587 MB before M173, 4165 MB after it, 4581 MB after
  M174.
- `special_*_gam` were already heavy before #220.

## Cause

slangc inlines every function call. `_unary_op.slang` puts every unary
op's code in one module, with the op chosen by specialization constant
0. The correctly rounded functions (`exp_cr32`, `log1p_cr32` and the
rest, and their float64 versions) are long, with a fast path, a slow
path and tables. They are reached from many places: the ops themselves,
and also sigmoid, silu, mish, softplus, elu, logit, gelu's tanh form
and the RNN cells. Each call site got its own inlined copy of the slow
path, and slangc's optimiser then worked over all of the copies.

`special.slang`'s gamma family is the same: `calc_igamma`,
`calc_igammac`, their helpers, `zeta`, `trigamma` and `calc_ndtri` call
one another, and each call site was inlined.

`gemmsg_f16` unrolls its 16-bit loads and stores. Each one inlined
`f16_bits_rne` or `f32_from_f16_bits` with their branches.

## Change

`[noinline]` on the functions that are inlined many times, so slangc
emits each once as a SPIR-V function and calls it:
- `_fmath.slang`: the `m_*_cr` wrappers, for float32 and float64 (exp,
  log, exp2, log2, log10, expm1, log1p, and float32 sinh, cosh, tanh).
  `m_sigmoid` now calls `m_exp_cr` instead of `exp_cr32` directly, so it
  shares the one copy. `m_hyp_cr` (#275's one call site for the sinh,
  cosh and tanh ops) calls the float32 wrappers. In float64, `m_hyp_cr`
  is the call, and `m_sinh_cr`, `m_cosh_cr` and `m_tanh_cr` call it, so
  there is one copy of `hyp_cr64`.
- `_special.slang`: `zeta`, `trigamma`, `calc_ndtri`, `calc_igamma`,
  `calc_igammac`, and the `_igam*`, `_igamc*` and `_calc_igamma*`
  helpers. `_special.slang` is generated: `tools/port_special.py` adds
  the attribute.
- `_half.slang`: `f16_bits_rne` and `f32_from_f16_bits`.

Nothing else changes: the arithmetic, its order and the float-controls
decorations are the same. A Rust test (`shared_functions_stay_calls`
in `kernels.rs`) checks that the compiled unary, gamma and `gemmsg_f16`
kernels still hold these functions as calls.

## Results are unchanged

`[noinline]` changes how the code is laid out in SPIR-V, not what it
computes. It is checked on the outputs anyway, since an optimiser that
sees a call instead of inlined code may contract or reorder differently:

- **Hashes of the outputs**, on the AMD GPU, main `6f582f3` against the
  branch. The ops are float32 and float64 exp, log, exp2, log2, log10,
  expm1, log1p, sigmoid, silu, softplus, logit, logsigmoid, elu and
  mish, each over 2^22 random bit patterns and 2^22 values in
  [-20, 40); the gamma family (igamma, igammac, zeta, polygamma, ndtri,
  digamma, lgamma); sinh, cosh, tanh, gelu's tanh form and softsign; the
  LSTM and GRU cells; and for float16 and bfloat16, unary ops and casts
  over all 65536 values, three matrix-product shapes, softmax and
  layer_norm. All 128 hashes are the same, before #275 and again after
  it (main `f628e45` against this change merged with it). On the Intel
  HD 530 (Mesa), checked before #275, they are the same too.
- **Against mpmath**, float64 exp, exp2, expm1, log, log2, log10, log1p,
  sinh, cosh and tanh, and the activations built from them (softplus,
  elu, mish). Each reference is rounded once to double, subnormals
  included. Each function is checked on 50000 random bit patterns
  (those in its domain) and 50000 values. Main and the branch give the
  same counts, function by function. Before #275 there were no wrong
  results for the seven correctly rounded functions, softplus or elu,
  in either build. After #275 (main `f628e45` and this change merged
  with it) there are none for any of the thirteen functions.
- **The SPIR-V's float64 arithmetic** in `unary_f64`: every float64
  add, subtract, divide and negate is `NoContraction` in both builds,
  and the same 32 float64 multiplies are undecorated in both.
- **Test suites** of the branch: 3720 passed and 186 skipped on the AMD
  GPU; 3723 passed and 183 skipped on the HD 530; none failed.

## Speed

The calls cost nothing measurable at run time. On the AMD GPU, over 1M
elements, cache warm, median of four runs alternating between the
builds:

- **Float64:** every op is within ±2% of main, including exp, log,
  log1p, expm1, exp2, sigmoid, silu, mish and tanh, and the gamma
  family at 9–48 ms a call.
- **Float32 and 16-bit:** within the run-to-run noise at 0.2–2.5 ms a
  call, which is ±30%. None is consistently slower.

On the Intel HD 530, where timings repeat to within 1%, two runs each:

- **Within 1% of main:** every float32 and float64 op timed, the
  16-bit products and exp, apart from two.
- **Float64 igamma:** 24% faster (264 → 202 ms).
- **Float64 igammac:** 15–19% slower (306 → 348–364 ms).

Both look like differences in how slangc optimises the code around the
calls, not the cost of calls at run time. Clearing the `DontInline` hint
at load time, which leaves Mesa free to inline, changed nothing (352
against 348–355 ms). Marking only the entry points `[noinline]` (1 GB
slangc peak rather than 323 MB), or every helper except `calc_igammac`,
left igammac at 358 ms. So this change keeps them all.

## First use

The driver compiles each pipeline from SPIR-V the first time it is
used. Both vkcore's disk cache and the AMD driver's own cache normally
hide this after the first run. To time it, a local measurement patch
(not part of this change) added an `OpModuleProcessed` string unique to
each run to every module. That forces the driver's cache to miss while
leaving the code the same. vkcore's cache was off
(`TORCH_VK_CACHE_DIR=`). Running again with the same string then hit
the cache: 2–70 ms where the first run took up to 15 s, which
confirms the misses.

First call with a cold cache, AMD GPU, mean of two runs:

| op | main | branch |
|---|--:|--:|
| float32 exp, log, exp2, expm1, log1p, sigmoid, tanh, silu | 1.7–2.1 s | 1.2–1.4 s |
| float32 mish | 2.2 s | 1.6 s |
| float64 exp, exp2, expm1 | 1.4–1.5 s | 1.1 s |
| float64 igamma | 14.1 s | 5.0 s |
| float64 igammac | 5.9 s | 3.5 s |
| float16 and bfloat16 exp | 1.6–1.8 s | 1.2 s |
| float16 512² product | 1.4 s | 1.0 s |
| all 34 ops timed | 70 s | 45 s |

Each unary op is its own pipeline, as the op is a specialization
constant, so each op a program uses pays this once per cold cache.
