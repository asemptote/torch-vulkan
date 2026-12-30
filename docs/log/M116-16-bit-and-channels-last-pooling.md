# M116: 16-bit and channels-last pooling

Issues #161 and #75. `max_pool` and `avg_pool` (2-D and 3-D) and their
gradients ran `shaders/pool.slang` on float32, float64 and int64 only, on
contiguous [planes, D, H, W] tensors. The Python side reshaped the input
into that and converted it:

- **16-bit floats** were widened to float32 and the result narrowed back,
  three launches each way where float32 took one.
- **Channels-last inputs** were copied to contiguous planes, and the result
  copied back to channels last, as the CPU returns it. On the AMD test GPU
  ResNet's stem max pool, 3 × 3 with stride 2 on bfloat16
  [32, 64, 112, 112], took 54 ms forward and 21 ms backward channels last,
  against 6.6 and 9.9 contiguous (and 3.1 and 6.9 in contiguous float32).

## Change

`pool.slang` gains f16 and bf16 variants, which read and write the 16-bit
values as they are and compute in float32 (`_store16.slang`), as the CPU's
kernels accumulate them. A maximum keeps its input's bits, NaN payloads
included. Devices without the 16-bit storage still widen to float32 inside
the op.

It also gains a channels-last layout. `isz.w`, unused until now, carries C:
0 for [planes, D, H, W], else the tensor is [N, D, H, W, C] with a plane per
(n, c). Thread t takes element t in memory order, so neighbouring threads
take neighbouring channels and read neighbouring addresses. Indices stay
within a plane, as the CPU's. The Python side passes a batched
channels-last tensor as its [N, D, H, W, C] view, which is the same memory,
so nothing is copied.

`avg_pool3d` is the one exception: the CPU returns contiguous results (and
gradients) for channels-last inputs, so those keep one copy.

## Results

AMD test GPU, ms (10 launches at a time, best of 7), before → after:

| | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| max 3/2/1 [32, 64, 112, 112], forward | 3.07 → 3.07 | 6.62 → 2.45 | 6.59 → 2.69 |
| same, backward | 6.86 → 7.01 | 9.88 → 6.17 | 9.70 → 6.91 |
| same, channels last, forward | 52.0 → 3.19 | 53.9 → 2.60 | 54.3 → 2.89 |
| same, channels last, backward | 20.9 → 6.40 | 20.8 → 5.95 | 20.4 → 6.71 |
| avg 2/2 [32, 256, 28, 28], forward | 0.60 → 0.61 | 1.47 → 0.40 | 1.67 → 0.50 |
| same, channels last, forward | 4.92 → 0.56 | 3.62 → 0.43 | 3.63 → 0.67 |
| same, channels last, backward | 3.19 → 1.71 | 3.51 → 1.90 | 3.59 → 2.81 |
| max3d 2 [4, 32, 16, 32, 32], channels last, forward | 1.58 → 0.29 | 1.08 → 0.22 | 1.15 → 0.23 |

(The float32 contiguous rows are unchanged in code; their differences are
noise. The before figures include M115, which made the channels-last
copies cheaper than they were.)

## Not changed

Adaptive average pooling multiplies by per-dim averaging matrices
(`_apply_dims`). Its common case, output 1 (ResNet's global pool), never
reaches it: PyTorch's `adaptive_avg_pool2d` takes a mean for that. Upsampling
(`resample.slang`) still converts 16-bit values to float32.

## Tests

`test_pooling_16bit_and_channels_last`: max and average pooling, 2-D and
3-D, with padding, dilation, ceil mode, `count_include_pad=False` and
`divisor_override`, in float32, bfloat16 and float16, contiguous and
channels last.

- Values and gradients must equal the CPU's float32 kernel's, rounded once,
  bit for bit (NaN for NaN); indices must equal the CPU's.
- Result and gradient strides must be the CPU's.
- One launch each way (two for channels-last `avg_pool3d`), where the
  device has the 16-bit storage.

## Follow-up: correctly rounded averages

On the Intel HD 530 (Mesa), 12 of these tests failed: some averages and
their gradients were 1 ulp off the CPU's in float32, and so, after
rounding, sometimes 1 ulp off in 16-bit. Vulkan allows OpFDiv an error of
2.5 ulp (M24), and that driver uses it. The AMD test GPU's division happens
to be exact on these values. Average pooling's forward and backward now
divide with `_fmath.slang`'s `m_div` (`m_div32` for float32 and the 16-bit
types, which compute in float32), correctly rounded as the CPU's; the
integer variant still truncates. The test's bit-for-bit comparison is
unchanged.

The exact quotient costs some time. On the HD 530, [32, 256, 28, 28] with
a 2 × 2 window went from 2.09 to 2.61 ms forward and from 9.78 to 10.58 ms
backward (float32, contiguous; the other dtypes and layouts alike). On the
AMD test GPU it is about 10% forward and up to 25% backward, measured in
different sessions. Max pooling and the integer variant are unchanged.
