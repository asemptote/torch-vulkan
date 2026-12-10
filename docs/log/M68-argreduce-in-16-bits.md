# max, min, argmax and argmin in 16 bits (M68)

Issue #161, the 16-bit follow-ups. M61 gave `reduce.slang` float16 and
bfloat16 variants, but `argreduce.slang`, the kernel behind `max(dim)`,
`min(dim)`, `argmax` and `argmin`, still had none: `widen_half` copied a
16-bit input to float32 first. For a language model's greedy decoding that is
the whole cost of picking the next token: a widening copy of the logits, then
the reduction over a tensor twice the size.

## Change

`argreduce.slang` gains `f16` and `bf16` variants in the pattern of
`normgrad.slang` and `layernorm.slang`: the values are loaded as 16 bits
(`load16`), compared and carried in float32, and the winning value is stored
back as 16 bits (`store16`). The comparison is exact either way, since every
float16 and bfloat16 value is exactly a float32, and the stored value is one
of the inputs, so narrowing it back is exact too: the results are the same
bits as before, NaN propagation and first-index ties included.

`run_argreduce` picks the variant with `storage_label`, and `arg_reducible`
admits 16-bit floats where the device has 16-bit storage. Devices without it
fall back as before. `widen_half` is now used only by the scans.

## Measured

AMD integrated GPU (Windows), shared with other work, so noisy; best of five
runs of 50 calls. "Before" is `x.float().argmax(d)`, the same launches as the
old widening path.

| dtype | shape | dim | argmax, ms | max, ms |
|---|---|--:|--:|--:|
| bfloat16 | 1 × 151936 | 1 | 0.088 → 0.029 | 0.068 → 0.030 |
| bfloat16 | 32 × 32000 | 1 | 0.274 → 0.081 | 0.247 → 0.079 |
| bfloat16 | 256 × 1000 | 1 | 0.084 → 0.035 | 0.082 → 0.034 |
| bfloat16 | 4096 × 4096 | 1 | 3.85 → 1.10 | 3.89 → 1.27 |
| float16 | 32 × 32000 | 1 | 0.502 → 0.317 | 0.738 → 0.555 |
| float16 | 4096 × 4096 | 1 | 3.05 → 0.90 | 2.85 → 0.66 |

On the L40S, the same comparison:

| dtype | shape | dim | argmax, ms | max, ms |
|---|---|--:|--:|--:|
| bfloat16 | 1 × 151936 | 1 | 0.019 → 0.014 | 0.022 → 0.016 |
| bfloat16 | 32 × 32000 | 1 | 0.028 → 0.015 | 0.030 → 0.017 |
| bfloat16 | 4096 × 4096 | 0 | 0.309 → 0.143 | 0.312 → 0.147 |
| bfloat16 | 4096 × 4096 | 1 | 0.078 → 0.034 | 0.081 → 0.036 |
| float16 | 4096 × 4096 | 0 | 0.305 → 0.142 | 0.307 → 0.145 |
| float16 | 4096 × 4096 | 1 | 0.086 → 0.040 | 0.089 → 0.042 |

`max(dim)` still takes three launches, not one: `store` copies the
reduction's values and indices into the caller's outputs. Writing them in
place is a separate change.

Not changed here, and worth a look: reducing a 4096 × 4096 tensor over its
first dimension takes about 30 ms on the AMD GPU in either precision,
against about 1 ms over its last (on the L40S, 0.14 against 0.04 ms).
