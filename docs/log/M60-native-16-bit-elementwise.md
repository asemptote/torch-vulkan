# 16-bit element-wise ops in one launch (M60)

The model benchmarks (#128, #130) found 16-bit inference slower than
float32 on vk in most models (#134): bfloat16 1.15× and AMP 1.22× float32's
time (geomean, L40S), where CUDA's 16-bit is 0.6–0.7×. An H100 profile put
the largest share on element-wise ops and activations: mobilenetv2's
`hardtanh_` 3.9 → 44.5 ms in bfloat16, convnextv2's `gelu` 16 → 70 ms,
`addcmul` 18 → 66 ms.

## The cause

The unary, binary and ternary kernels (`unary.slang`, `binary.slang`,
`ternary.slang`) had float32, float64 and integer variants only. A float16 or
bfloat16 op widened each operand to a float32 copy, ran the float32 kernel
into a float32 temporary and cast that back: three or four launches, and
three or four passes over memory, for what is one pass of half the bytes.

## One 16-bit kernel

Those three shaders gain `f16` and `bf16` variants of their `T` axis. They
define `T_f32` as well, so their arithmetic is the float32 kernel's code
unchanged; only the loads and stores differ (`_store16.slang`): a load
converts to float32, a store rounds to nearest even with `cast.slang`'s
conversions (float16 on its bits, denormals included; bfloat16 NaN as
0x7fc0). A 16-bit op therefore gives exactly the bits the widening path
gave: the float32 result rounded once, as CUDA computes most 16-bit ops.
All 170 results of a set of 16-bit unary, parameterised (gelu, hardtanh,
softplus, elu, silu, ...), binary (tensor, scalar, broadcast, in place) and
ternary (addcmul, addcdiv, lerp, clamp) ops, with NaN, infinities, ±0,
denormals and values near the format's limit as inputs, were bit-identical
before and after on the AMD iGPU.

The host (`ops.cpp`'s binary and unary ops, `elementwise.cpp`'s
parameterised unary ops, `ternary_gpu` and tensor-bound `clamp`) launches
the 16-bit kernel when the result and every tensor operand are one 16-bit
dtype and the device has its storage (`storage_label`); mixed dtypes keep the
widening path. Parameters are float32 bits, as for the float32 kernels.

## Results

On the AMD iGPU (RDNA2, Windows), 2^22 values, best of 5 batches of 20 after
a warm-up (ms):

| op | float32 | float16 before → after | bfloat16 before → after |
|---|---|---|---|
| `add` | 0.75 | 2.07 → 0.93 | 2.06 → 0.68 |
| `mul` by a scalar | 0.52 | 1.43 → 0.48 | 1.38 → 0.43 |
| `gelu` | 1.38 | 3.12 → 1.47 | 3.05 → 1.39 |
| `hardtanh_` | 0.53 | 3.46 → 0.51 | 3.23 → 0.44 |
| `silu` | 0.54 | 1.45 → 0.61 | 1.39 → 0.53 |
| `addcmul` | 0.74 | 3.42 → 0.56 | 3.32 → 0.46 |

16-bit is now as fast as float32 or faster on each, where it was 2–7 times
slower. (A first measurement with one warm-up call showed 16-bit `add` slow:
this iGPU ramps its clocks, and fresh memory costs more the first time it is
written; the benchmark warms up properly now.)

`test_elementwise.py`'s `test_16bit_elementwise_one_launch` checks one
launch per op and the widening path's bits, in float16 and bfloat16.

## Not done (#134)

- Normalisation (batch norm: 9 → 15 launches per call in 16 bits) and
  reductions still widen.
- 16-bit convolution through the cooperative-matrix kernels on NVIDIA, and
  faster convolution in general.
- The models' numbers on the L40S after this change.
