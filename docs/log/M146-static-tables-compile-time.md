# Run-time-indexed tables as `static`, not `static const` (M146)

Issue #54. The first use of a correctly rounded function compiles its
pipeline, and on the AMD Radeon (Windows) that took a minute for float64
`log` (M144) and 4 to 9 s for each float32 function (M141 to M143). The
tables were the cause, or rather how Slang emits them.

## What Slang does with a `static const` array

A `static const` array indexed by a run-time value has no SPIR-V form that
can be indexed in place: SPIR-V constants are values, not memory. So Slang
gives each indexing expression a function-local copy, an `OpVariable` of
`Function` storage initialised with an `OpStore` of the whole constant
array, and indexes that. Every lookup is its own copy:
`CR64_LOG_T1[4 * i]`, `[4 * i + 1]` and so on are four copies of the
512-entry table, twice over once ln's fast and slow paths are inlined.
`unary_f64.spv` held 8 copies of the 512-entry ln table and several of the
1028-entry second one; `unary_f32.spv` held 92 copies of the float32
tables. The driver then has to see that all of these are the same
read-only data before it can do anything sensible with them, and the AMD
compiler's time grows much faster than the number of copies.

A `static` array (without `const`) is a single module-level variable: Slang
emits one `Function` variable for it, stored once when the invocation
starts, and every lookup indexes that one variable. Nothing writes to it,
so it is still constant data to the driver. The two generators
(`tools/dev/cr32_tables.py`, `tools/dev/cr64_tables.py`) now declare the
tables indexed at run time (`CR32_EXP_T`, `CR32_LOG_T`, `CR64_EXP_T1`,
`CR64_EXP_T2`, `CR64_LOG_T1`, `CR64_LOG_T2`) as `static`; the small arrays
indexed only by constants (after unrolling) stay `static const`, since
those fold to plain constants. The values are unchanged, and so are the
results.

After the change each table appears once in each shader (one `Function`
variable apiece). Other small `static const` arrays are still copied per
lookup elsewhere (27 copies of a 25-entry float64 array and 12 of a 9-entry
float32 one in the unary shaders); they are small enough not to matter here.

## First use

Pipeline compile on first use, with the disk cache off
(`TORCH_VK_CACHE_DIR=`), s. On the AMD Radeon the baseline is main with one
table entry's lowest bit changed, so that the driver's own shader cache
misses; on the HD 530 Mesa's cache is off (`MESA_SHADER_CACHE_DISABLE`).

| function | AMD Radeon, before | after | HD 530, before | after |
|---|--:|--:|--:|--:|
| float32 exp | 5.3 | 1.5 | 1.1 | 0.3 |
| float32 exp2 | 4.5 | 1.4 | 0.9 | 0.2 |
| float32 expm1 | 4.3 | 1.5 | 0.9 | 0.2 |
| float32 log | 7.6 | 1.5 | 1.1 | 0.3 |
| float32 log2 | 8.6 | 1.4 | 1.1 | 0.3 |
| float32 log10 | 6.8 | 1.4 | 1.1 | 0.3 |
| float32 log1p | 6.3 | 1.4 | 1.1 | 0.3 |
| float64 exp | 2.9 | 1.0 | 1.0 | 0.3 |
| float64 log | 60.4 | 0.6 | 2.2 | 0.5 |

(float32 exp and float64 exp, each first in its process, also include the
first launch's setup.) Mesa copes with the copies far better than the AMD driver, but
the change helps there too.

## Steady state

2^22 elements, ms, best of 6 rounds of 5, three alternations of the two
builds on the AMD Radeon:

| | f32 exp | exp2 | expm1 | log | log2 | log10 | log1p | f64 exp | log |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| before | 0.85 | 0.83 | 0.96 | 1.14 | 1.20 | 1.20 | 1.33 | 4.65 | 5.84 |
| after | 0.84 | 0.84 | 0.98 | 1.14 | 1.22 | 1.18 | 1.33 | 4.65 | 5.84 |

(Best of the three alternations each.) No change: the compiled code runs
the same either way; only the time to compile it changed.

## Checks

- `tools/dev/cr64_check.py`: 10^6 random inputs each for float64 exp and
  log, 0 wrong; and 4 x 10^5 each with every input forced down the slow
  path (the rounding-test bounds set to 1 in a local build), 0 wrong.
- `test_cr32.py`, `test_cr64.py`, `test_cpu_rounding.py`, `test_math.py`,
  `test_math64.py`, `test_special.py`, `test_elementwise.py` and
  `test_complex_math.py` on the AMD Radeon: 573 passed.
