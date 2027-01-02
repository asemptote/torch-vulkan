# M274: 16-bit ternary ops and casts at copy speed on Intel

Issue #75, after M243 and M264. Those made 16-bit unary and binary ops read
and write four, then eight, values per access. Two families were left out:
the ternary kernels (`ternary.slang`: `lerp`, `addcmul`, `addcdiv` and
`clamp` with tensor bounds), which optimisers run for every parameter, and
casts between float16 or bfloat16 and float32 (`cast.slang`), which autocast
and mixed-precision code run for every weight and activation. Both still did
one 2- or 4-byte access per value.

On the HD 530, 16M values, the best of 3×10 runs (two runs agree within 1%):

| op | float16 | bfloat16 | bytes per value |
|---|--:|--:|--:|
| copy (`move_b16`) | 2.5 ms, 27 GB/s | 2.5 ms, 27 GB/s | 4 |
| add (`binary_*w`, M264) | 3.8 ms, 27 GB/s | 3.8 ms, 27 GB/s | 6 |
| addcmul | 10.2 ms, 13 GB/s | 8.5 ms, 16 GB/s | 8 |
| addcdiv | 10.4 ms, 13 GB/s | 8.6 ms, 16 GB/s | 8 |
| lerp, scalar weight | 13.1 ms, 8 GB/s | 11.7 ms, 9 GB/s | 6 |
| lerp, tensor weight | 10.6 ms, 13 GB/s | 8.9 ms, 15 GB/s | 8 |
| clamp, tensor bounds | 11.1 ms, 12 GB/s | 9.5 ms, 14 GB/s | 8 |
| to float32 | 7.0 ms, 15 GB/s | 5.7 ms, 18 GB/s | 6 |
| from float32 | 6.6 ms, 15 GB/s | 6.6 ms, 15 GB/s | 6 |

## Change

Intel by default, under M264's switch `TORCH_VK_VEC16W` (and
`TORCH_VK_VEC16`, which it depends on); no new switch:

- **`ternary_f16w`, `ternary_bf16w`** (`ternary.slang`): the 16-bit kernels
  on `uint4`, eight values per 16-byte access, two to a word, as
  `binary_f16w`. The host picks them in `launch.cpp`'s `vector_suffix` where
  the operands, after merging dimensions, are one contiguous run of a
  multiple of 8 values, every operand present 16-byte aligned and none
  broadcast. An absent operand (a scalar weight for `lerp`, a one-sided
  `clamp`) is not read, as in the one-value kernel. Each value goes through
  the same `apply` in a loop, one copy of it (unrolled copies of its op
  switch make slangc slow, as M264 found for `unary.slang`).
- **`castw_h2f`, `castw_b2f`, `castw_f2h`, `castw_f2b`** (new `castw.slang`):
  the four conversions on one contiguous run, picked in `launch.cpp`'s
  `cast_wide`. To float32, four values a thread: a `uint2` in (8-byte
  aligned) and one `float4` out (16-byte aligned). From float32, eight: two
  `float4`s in and one `uint4` out (both 16-byte aligned). The conversions
  themselves moved unchanged from `cast.slang` into `_cast.slang`, which both
  kernels include, so they give the same bits, NaN payloads, denormals and
  ties to even included.

Everything else (other lengths, unaligned starts, strided or broadcast
operands, other GPUs) runs the one-value kernels, as before.

Not on AMD: as with M264, the new vector paths stay off there while M246's
lost devices on the 680M are not understood, and the tests do not force them
on there.

## Results

The same runs on this branch:

| op | float16 | bfloat16 |
|---|--:|--:|
| addcmul | 10.2 → 5.0 ms (27 GB/s) | 8.5 → 5.1 ms (26 GB/s) |
| addcdiv | 10.4 → 5.0 ms | 8.6 → 5.1 ms |
| lerp, scalar weight | 13.1 → 3.8 ms | 11.7 → 3.8 ms |
| lerp, tensor weight | 10.6 → 5.1 ms | 8.9 → 5.1 ms |
| clamp, tensor bounds | 11.1 → 5.1 ms | 9.5 → 5.1 ms |
| to float32 | 7.0 → 3.8 ms (27 GB/s) | 5.7 → 3.8 ms |
| from float32 | 6.6 → 3.7 ms (27 GB/s) | 6.6 → 3.9 ms |

All seven now run at the copy's bandwidth. A first version of the casts to
float32 took eight values a thread, with two `float4` stores 32 bytes apart
from one thread to the next: 6.2 ms in both types, bfloat16 slower than
before. One 16-byte store a thread, as a copy makes, reached 3.8 ms.

An optimiser step over ResNet-18's parameters (10.0M, 16-bit parameters,
gradients and state), the best of 3×5 steps after 3, two runs:

| step | bfloat16 | float16 |
|---|--:|--:|
| AdamW | 37.5 → 22.9 ms (−39%) | 40.4–42.0 → 25.1 ms (−39%) |
| AdamW, `foreach=True` | 33.9 → 23.8 ms (−30%) | 37.3 → 23.9 ms (−36%) |
| SGD with momentum | 5.3 → 5.3 ms | 5.9 → 5.9 ms |

SGD's step uses no ternary op. Element-wise ops already at copy speed (add,
relu) and `sum` are unchanged.

`sum` was in the plan, but reading several 16-bit values per access changes
which thread adds which values, so its results would differ from today's in
the last bits; it is left as it is.

## Tests

`test_16bit_ternary_and_casts_eight_values_agree` (`test_elementwise.py`):
with `TORCH_VK_VEC16=1 TORCH_VK_VEC16W=1` (skipped on AMD, as M264's test),
`lerp` (scalar weights on both sides of 0.5, tensor weight), `addcmul`,
`addcdiv`, `clamp` (both bounds, one of each) and casts both ways give the
same bits as the one-value kernels on strided copies of their operands, at
lengths 8, 12, 1001, 4096, 4104 and 65536, contiguous, offset by 8 values,
unaligned (offset by 1) and with one operand unaligned. Inputs include
±0, ±infinity, NaN (a payload on the float32 side), 65504, float16 and
float32 denormals, values that overflow float16, and float16 and bfloat16
ties. The trace must show both the new kernels and the one-value ones.

On the HD 530: `test_elementwise.py` and `test_optim.py` pass, and the OpInfo
sweep (`tools/opinfo_coverage.py --strict`) passes for `lerp`, `addcmul`,
`addcdiv` and `clamp` in float16, bfloat16 and float32. The new test passes
on llvmpipe under `TORCH_VK_VALIDATE=1`.
