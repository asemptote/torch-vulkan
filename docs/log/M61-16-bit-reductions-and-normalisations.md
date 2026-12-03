# 16-bit reductions and normalisations (M61)

The second step of #134 (16-bit inference slower than float32 on vk), after
the element-wise ops (M60). The L40S profile that M60 ended with put most of
what remained of the 16-bit gap, apart from convolution, on batch norm
(mobilenetv2 26.4 ms in bfloat16 against 11.5 in float32), on
`linalg_vector_norm` (convnextv2's global response normalisation, 30.4 ms
against 5.3) and on layer norm.

## The cause

As with the element-wise ops: the reduction kernel (`reduce.slang`) and the
normalisation kernels (`normgrad.slang` for batch and group norm,
`layernorm.slang` for layer and RMS norm) had float32 and float64 variants
only. A float16 or bfloat16 input was first widened to a float32 copy, and
the result cast back: two extra passes over the whole tensor (four in a
backward pass, with grad_output and grad_input), and a float32 copy twice the
input's size, around a kernel that itself reads the input once or twice.

## 16-bit variants

The three shaders gain `f16` and `bf16` variants, which read the 16-bit
tensors as they are and convert each value to float32 as they load it
(`_store16.slang`, as M60's kernels):

- `reduce.slang`: the input `T` is the 16-bit type, the accumulator and the
  partial results float32, as the float32 variant's. The final cast of the
  (small) result to the output's dtype is unchanged.
- `normgrad.slang` and `layernorm.slang`: x, grad_output and the output (y
  or grad_input) are 16-bit; the parameters, the per-channel or per-row
  coefficients and statistics stay float32, and the output is rounded once
  as it is stored.

The arithmetic is the float32 kernel's, so the results are bit-identical to
the widening path's: 228 results (102 reductions; 126 outputs, saved
statistics, running statistics and input and parameter gradients of batch,
group, layer and RMS norm, with 16-bit and float32 parameters, contiguous and
channels-last), with NaN, infinities, ±0 and denormals among the inputs, were
identical before and after in float16 and bfloat16 on the AMD iGPU.

On the host (where the device has 16-bit storage, `storage_label`):

- `reduce.cpp`: sum, mean, prod, amax and amin, max and min of the whole
  tensor, var and std, any and all (which ran on the CPU for 16-bit inputs
  before), and `linalg_vector_norm` of orders 1, 2 and ±inf. Other orders
  still compute |x|^p in float32 with element-wise ops (it overflows 16
  bits); argmax, argmin and max/min along a dim (`argreduce.slang`) and the
  cumulative ops (`scan.slang`) still widen.
- `normalization.cpp`, `normgrad.cpp`: batch norm (every entry point) and its
  backward, group norm and its backward.
- `layernorm.cpp`: layer norm and RMS norm, forward and backward. 16-bit
  parameters are converted to float32 for the kernel, as before.

Launches per call on the AMD iGPU (float16 and bfloat16 alike; the
remaining ones are casts and arithmetic on per-channel or per-row vectors):

| op | before | after |
|---|---|---|
| `sum` over a dim | 3 | 2 |
| `var` over a dim | 4 | 3 |
| `linalg_vector_norm` | 3 | 2 |
| batch norm, eval | 15 | 13 |
| batch norm, training | 28 | 26 |
| batch norm, forward and backward | 39 | 34 |
| layer norm | 5 | 3 |
| layer norm, forward and backward | 11 | 7 |
| RMS norm | 4 | 2 |
| group norm | 15 | 13 |

## Results

On the AMD iGPU (RDNA2, Windows), 2^22 values ([32, 64, 56, 56] for batch
norm, [8192, 512] otherwise), best of 5 batches of 20 after a warm-up (ms);
"widening" is the same op on `x.float()` cast back, which is what the
16-bit op ran before:

| op | float32 | float16 widening → now | bfloat16 widening → now |
|---|---|---|---|
| `sum` over the last dim | 0.39 | 0.88 → 0.37 | 0.83 → 0.36 |
| `linalg_vector_norm` | 0.38 | 0.86 → 0.37 | 0.84 → 0.36 |
| `var` | 0.75 | 1.22 → 0.73 | 1.20 → 0.71 |
| batch norm, eval | 0.89 | 2.22 → 0.72 | 2.17 → 0.59 |
| batch norm, training | 1.61 | 2.91 → 1.38 | 2.87 → 1.09 |
| layer norm | 0.53 | 1.42 → 0.48 | 1.38 → 0.37 |
| RMS norm | 0.54 | 1.41 → 0.37 | 1.37 → 0.29 |

Each is now as fast as float32 or faster, where it was 1.6–3 times slower.

On the L40S (driver 615.71.09), `tools/dev/prof.py`, whole forward pass
(median, ms), `main` (with M60) → this change:

| model (batch) | float32 | bfloat16 | AMP |
|---|---|---|---|
| convnextv2_nano (128) | 236 → 237 | 269 → 238 | 375 → 347 |
| mobilenetv2_100 (128) | 44.4 → 44.4 | 60.9 → 42.9 | 61.8 → 44.2 |
| resnet18 (16) | 10.7 → 10.8 | 11.8 → 11.2 | 12.0 → 11.5 |

Batch norm in mobilenetv2 went from 26.4 to 8.2 ms in bfloat16 (11.4 in
float32), convnextv2's `linalg_vector_norm` from 30.5 to 3.7 ms (5.1) and
its layer norm from 11.6 to 7.3 ms (7.4). bfloat16 inference is now faster
than float32 in mobilenetv2 and as fast in the other two; what remains in
convnextv2 is convolution (134 ms against 101).

Under autocast, convnextv2's norms are float32 norms of float16 tensors
(`dtype=torch.float32`): those, and float32 sums and means of 16-bit
tensors, read the 16-bit input as it is too, rather than a float32 copy (the
same values; 31 → 4.1 ms). AMP's remaining cost over bfloat16 is in
mixed-dtype element-wise ops (`add(f16, f32)` 66.6 ms, `mul` 53.0, against
33.6 and 21.5 in bfloat16), which still widen their 16-bit operand first,
and in autocast's casts (37.6 ms), which CUDA makes too.

`test_nn.py`'s `test_16bit_norms_read_16_bits` checks, in float16 and
bfloat16, that each of these ops (and the normalisations' backward passes)
launches fewer kernels than the widening path and gives its bits;
`test_16bit_reductions_to_float32` the float32 sums and norms.

## Not done (#134)

- Batch norm's per-channel arithmetic (the scale and shift from the running
  or batch statistics, and the running-statistics update) is still a dozen
  small element-wise launches per call, in float32 as in 16 bits: one small
  kernel could do it.
- 16-bit variants of `argreduce.slang` and `scan.slang`.
- Element-wise ops with a 16-bit and a float32 operand (AMP's residual
  adds and scales) in one launch, reading the 16-bit operand as it is.
- Convolution: 16-bit through the cooperative-matrix kernels on NVIDIA, and
  faster convolution in general.
