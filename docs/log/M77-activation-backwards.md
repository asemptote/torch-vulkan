# threshold_backward, and 16-bit activation backwards in one launch (M77)

Issue #161. A per-op profile of a bfloat16 training step on the L40S
(ResNet-18, batch 32) put `threshold_backward`, ReLU's backward, third after
convolution: 10.3 ms over 17 calls, 136 launches, against 0.8 ms for the
forward ReLUs. It had no vk kernel, so the fallback composed it from
element-wise ops, each 16-bit operand widened first. `hardtanh_backward`
(MobileNetV2's ReLU6) and the other parameterised activation backwards
(`act_param_gpu`: softplus, ELU, leaky ReLU, hardtanh, the smooth L1 and
Huber losses' backward) had a kernel but widened 16-bit operands to float32
and narrowed the result: four launches.

## Change

- `BINARY_THRESHOLD_BACKWARD` in `binary.slang` (`self <= threshold ? 0 :
  grad`), registered for `threshold_backward` and its `grad_input` overload.
  As on the CPU, the comparison is in float32 for float32 and 16-bit inputs,
  with the threshold not rounded to the dtype, and a NaN self keeps the
  gradient.
- `act_param_gpu` runs `binary.slang`'s f16 and bf16 variants when both
  operands and the output are 16-bit: they load 16 bits and compute as the
  float32 kernel does, so the bits are those of the widening route, in one
  launch.

(`hardtanh_backward` of a NaN input: the CPU's vectorised loop gives 0, its
scalar loop, which strided and small tensors take, the gradient. vk gives
the gradient, as before; the test leaves NaN out for hardtanh.)

## Measured

L40S, a training step (forward, backward of the outputs' sum; no
optimiser), same build with the 16-bit route switched off → on (ms). (The
"off" side already has the threshold kernel, in float32 with widening, so
the gain over `main` is somewhat larger.)

| model (batch) | float32 | bfloat16 | float16 |
|---|--:|--:|--:|
| resnet18 (32) | 59.4 → 59.2 | 51.4 → 49.4 | 54.8 → 52.8 |
| resnext50_32x4d (16) | 85.3 → 84.9 | 84.3 → 79.6 | 88.3 → 83.5 |
| mobilenet_v2 (32) | 49.9 → 49.9 | 53.4 → 47.3 | 61.7 → 55.8 |

In the profile, `threshold_backward` went from 10.3 ms (136 launches) to
1.1 ms (17).

## Tests

`test_activation_backward_kernels` (`test_elementwise.py`): threshold and
hardtanh backward in float32, float16 and bfloat16, with values on the
thresholds, NaN (threshold only), infinities, a threshold the dtype does
not represent, and transposed and strided operands: the CPU's bits, in one launch.
