# 16-bit layer norm parameters and gradients (M129)

Issue #75. float16 and bfloat16 layer norm and RMS norm ran in one kernel
since #134, reading x and grad_output as 16-bit tensors. Their weight and
bias stayed float32 inside the kernel, so every call copied 16-bit
parameters to float32 first: two extra launches per forward, and two more
per backward. The backward also copied all of x and grad_output to float32
to compute the weight and bias gradients: two copies of the whole
activation. A launch trace of a bfloat16 training step of a small
transformer counted these among the step's extra launches against float32.

## Change

`layernorm.slang` gains `f16w` and `bf16w` instances. They are the `f16`
and `bf16` kernels, except that `w` and `b` are 16-bit tensors of x's type,
read through `_store16.slang`'s loads. The loaded values are those of the
float32 copies they replace, so the results have the same bits.
`layernorm.cpp` uses them (`params16`) when x takes the 16-bit kernels and
every parameter given has x's dtype. Mixed cases, such as a float32 weight
on a bfloat16 input under autocast, keep the float32 kernels as before.
This covers the layer norm forward and backward and the RMS norm forward
and backward.

The backward's weight and bias gradients no longer copy x and grad_output.
`x - mean` and `g * xhat` are products of a 16-bit and a float32 tensor,
one launch each with the bits of the widened copies (#134). The bias
gradient sums g with a float32 accumulator (`sum(0, dtype=float32)`),
which is what summing the float32 copy did.

## Tests

`test_16bit_norm_parameters_and_gradients` (layer norm and RMS norm,
float16 and bfloat16) checks three things:

- the forward is one launch;
- forward and backward take fewer launches than with float32 parameters;
- y and the gradients of x, the weight and the bias have the bits of the
  float32-parameter route.

## Measured

AMD integrated GPU (Radeon, Windows). Layer norm over 1024 elements, 4096
rows, with weight and bias; ms per call and launches per call. Main and
this change alternated, three runs each.

| dtype | | main | this change |
|---|---|--:|--:|
| float32 | forward | 0.563, 0.541, 0.533 (1) | 0.535, 0.534, 0.531 (1) |
| | forward + backward | 3.91, 3.91, 3.95 (9) | 3.92, 3.95, 3.92 (9) |
| bfloat16 | forward | 0.395, 0.356, 0.351 (3) | 0.364, 0.361, 0.350 (1) |
| | forward + backward | 4.23, 4.30, 4.41 (17) | 3.24, 3.24, 3.18 (11) |
| float16 | forward | 0.453, 0.469, 0.406 (3) | 0.520, 0.517, 0.511 (1) |
| | forward + backward | 4.39, 4.44, 4.43 (17) | 3.48, 3.53, 3.48 (11) |

Forward and backward are 21 to 25% faster in both dtypes, and the
bfloat16 forward is level. The float16 forward alone is about 10 to 20%
slower at this size. It now widens three float16 values per element (x, w
and b) with the exact software widening (`f32_from_f16_bits`, for
denormals) where it widened one, and the widening costs more than the two
small copies it saves. M128 found the same for float16 matrix products.
Reading w and b as raw bits instead of `half` made no difference. At
smaller sizes, where launches weigh more, the saved launches come first:
in the training step below, float16 also gained.

A training step of a two-layer transformer encoder (d = 256, 16 x 128
tokens, AdamW, five layer norms), median of five pairs of steps, two runs
each, alternating:

| dtype | main | this change |
|---|--:|--:|
| float32 | 61.1, 61.2 ms (481 launches) | 61.0, 60.7 ms (481) |
| bfloat16 | 71.5, 71.4 ms (673) | 70.9, 71.0 ms (643) |
| float16 | 73.2, 73.8 ms (673) | 72.8, 72.9 ms (643) |

The step loses 30 launches, but layer norm is a small part of it, so the
time gains less than 1%.
