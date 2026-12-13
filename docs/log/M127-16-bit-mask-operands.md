# 16-bit ops with a bool or 8-bit integer operand (M127)

Issue #75. The 16-bit binary kernels (#134) take operands of the result's
dtype. A float16 or bfloat16 tensor combined with a bool tensor, such as
`x * mask`, has a 16-bit result, but its second operand is not 16-bit. So it
took the widening path: both operands copied to float32, the float32
kernel, and the result narrowed back, 4 launches, two of them over the
whole tensor. Dropout's forward and backward are exactly this product
(`input * mask * scale`, `grad * mask * scale`), so 16-bit dropout took 2
launches more than float32's. A launch trace of common ops found it there.

## Change

In `binary_gpu`, where the result is float16 or bfloat16 and one tensor
operand has that dtype while the other is bool, uint8 or int8, the other is
cast to the dtype first. Every value of those dtypes is exact in both 16-bit
dtypes: bfloat16's 8 significant bits hold every integer up to 256. So the
cast loses nothing, and it is the conversion the CPU makes. The op then
runs in the 16-bit kernel. That is 2 launches, and the cast reads a byte and
writes 2 per value. The results are the bits the widening path gave.
Dropout needs no change of its own.

int16 and wider integers are left as they were, since float16 cannot hold
all of them.

## Tests

`test_16bit_with_bool_or_8bit_operand` covers float16 and bfloat16. It
multiplies by a bool mask from either side, adds a bool (with `alpha` too),
multiplies by int8, divides uint8 by the tensor and takes `maximum` with
int8. Each must be 2 launches and give the CPU's bits, NaN aside.
`test_dropout_launches_and_values` checks that 16-bit `native_dropout`
takes float32's launches. It also checks that its output and
`native_dropout_backward`'s are the CPU's `x * mask * scale` for the mask it
drew.

## Measured

AMD integrated GPU (Radeon, Windows), 4096 x 1024, ms per call, median of
five batches of 10:

Two runs of main's code and three of this change, ms per call:

| op | dtype | before | after |
|---|---|--:|--:|
| `x * mask` | float32 | 2.42, 3.47 | 1.36, 1.19, 1.21 |
| | float16 | 2.76, 6.50 | 1.02, 1.04, 0.99 |
| | bfloat16 | 2.71, 3.01 | 0.88, 0.92, 0.92 |
| dropout | float32 | 4.82, 6.47 | 4.49, 3.83, 3.84 |
| | float16 | 5.66, 8.00 | 3.64, 3.65, 3.65 |
| | bfloat16 | 5.61, 6.93 | 3.40, 3.45, 3.45 |
| dropout backward | float32 | 2.22, 3.60 | 1.73, 1.71, 1.71 |
| | float16 | 3.30, 4.03 | 1.50, 1.53, 1.52 |
| | bfloat16 | 3.17, 3.17 | 1.28, 1.32, 1.32 |

The runs of main's code varied, float32 included, which this change does
not touch: the GPU was in different states between builds. So the
before-and-after differences are larger than the change alone. The three
runs of the change agree with one another. In them, 16-bit `x * mask` takes
0.65 to 0.87 of float32's time and dropout's backward 0.74 to 0.89, about
what halved traffic allows. In main's runs, 16-bit took up to 1.9 and 1.5
times float32's. Launch counts are the firmer measure: 16-bit `x * mask`
went from 4 launches to 2, and 16-bit dropout now takes float32's count,
where it took 2 more. The rest of dropout's time is drawing the mask, the
same in every dtype.
