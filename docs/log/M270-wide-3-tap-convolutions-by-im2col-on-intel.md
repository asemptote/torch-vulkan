# M270: wide 3-tap convolutions by im2col on Intel

On Intel, stride-1 convolutions took the direct kernel (`conv4s.slang`,
M47) wherever it applied, having been measured faster there than im2col
columns and a product. Since gemmsg's product got 19-23% faster (M249),
that no longer holds for 3 inner taps and many channels. 1-D and 2-D
stride-1 convolutions with 3 inner taps and 64 or more input channels,
ungrouped, now take im2col columns and gemmsg on Intel. Everything else
the direct kernel ran stays with it, and `TORCH_VK_CONV=direct` keeps
these direct too.

## Measurements

HD 530 (Mesa 26.0.8), built with M249, the direct kernel against
`TORCH_VK_CONV=im2col`, forward and input gradient, best of 5, two
alternating rounds (1-minute load 0.15-0.54; the rounds agreed within 2%
except three shapes, up to 7.6%). Batch 8 for 2-D, 1 for 1-D. Times in
ms, direct -> im2col:

| shape | float32 fwd | float32 dx | bfloat16 fwd | bfloat16 dx |
|---|---|---|---|---|
| 2-D 16 -> 16, 3 x 3, 112^2 | 6.4 -> 10.9 | 6.5 -> 11.7 | 7.6 -> 12.3 | 9.1 -> 13.7 |
| 2-D 32 -> 32, 3 x 3, 56^2 | 5.7 -> 6.6 | 5.9 -> 6.7 | 6.2 -> 6.8 | 7.3 -> 7.4 |
| 2-D 48 -> 48, 3 x 3, 56^2 | 10.6 -> 12.8 | 10.9 -> 12.9 | 12.1 -> 13.1 | 12.8 -> 14.5 |
| **2-D 64 -> 64, 3 x 3, 56^2** | 17.2 -> 16.5 | 17.6 -> 17.0 | 20.3 -> 17.6 | 20.0 -> 19.1 |
| **2-D 64 -> 64, 3 x 3, 28^2** | 5.1 -> 5.3 | 5.1 -> 5.4 | 5.7 -> 5.1 | 5.9 -> 5.8 |
| **2-D 96 -> 96, 3 x 3, 28^2** | 9.9 -> 9.2 | 10.3 -> 9.4 | 11.7 -> 9.4 | 11.6 -> 10.0 |
| **2-D 128 -> 128, 3 x 3, 28^2** | 16.7 -> 14.0 | 17.4 -> 14.7 | 20.1 -> 14.8 | 18.8 -> 16.2 |
| **2-D 64 -> 128, 3 x 3, 28^2** | 8.6 -> 8.1 | 9.9 -> 9.0 | 10.3 -> 8.2 | 11.2 -> 9.9 |
| **2-D 128 -> 64, 3 x 3, 28^2** | 9.5 -> 8.8 | 8.8 -> 8.0 | 11.0 -> 9.4 | 10.2 -> 8.8 |
| **2-D 64 -> 64, 3 x 3, dilation 2, 28^2** | 6.3 -> 5.4 | 6.6 -> 5.6 | 6.2 -> 5.2 | 7.3 -> 5.7 |
| **2-D 64 -> 64, 3 x 3, 30 x 40** | 7.1 -> 7.1 | 7.2 -> 7.4 | 8.2 -> 7.3 | 8.6 -> 8.4 |
| 2-D 64 -> 64, 5 x 5, 28^2 | 11.4 -> 11.9 | 12.0 -> 12.6 | 14.0 -> 12.3 | 12.9 -> 13.6 |
| 2-D 32 -> 32, 7 x 7, 56^2 | 15.1 -> 26.6 | 15.7 -> 27.1 | 19.6 -> 27.6 | 17.0 -> 28.5 |
| 2-D 3 -> 32, 3 x 3, 224^2 | 9.6 -> 18.7 | 46 -> 78 | 11.1 -> 24.2 | 52 -> 84 |
| **1-D 128 -> 128, k 3, L 29041** | 32.8 -> 21.5 | 33.1 -> 22.2 | 33.6 -> 24.8 | 38.3 -> 27.1 |
| **1-D 256 -> 256, k 3, L 4840** | 20.2 -> 12.8 | 20.8 -> 13.6 | 21.1 -> 13.6 | 22.8 -> 15.3 |
| 1-D 128 -> 128, k 7, L 29041 | 44.9 -> 50.0 | 45.2 -> 50.1 | 50.9 -> 53.5 | 50.5 -> 55.6 |
| 1-D 128 -> 128, k 11, L 29041 | 57 -> 78 | 58 -> 78 | 68 -> 81 | 63 -> 85 |
| 1-D 128 -> 128, k 11, dilation 3 | 90 -> 79 | 90 -> 80 | 85 -> 83 | 95 -> 85 |
| 1-D 256 -> 256, k 11, L 4840 | 37.7 -> 44.6 | 38.6 -> 45.2 | 45.1 -> 45.6 | 41.0 -> 47.4 |
| 3-D 32 -> 32, 3^3, 16^3 (batch 2) | 5.7 -> 17.9 | 5.9 -> 18.3 | 6.6 -> 18.1 | 6.5 -> 18.9 |

The rows in bold are the ones the rule moves. Among them, only float32
64 -> 64 at 28^2 is slower by im2col (3-6%), and ResNet-18 has no
convolution of that shape. The direct kernel keeps what it wins: fewer
than 64 channels, more taps, 3-D and networks' stems. 1-D with 11 taps at
dilation 3 is faster by im2col too (up to 12%), but it isn't moved, to keep
the rule to 3 taps. Stride 2 and grouped convolutions keep their own rules
(M205), and so does float16 arithmetic, which wasn't measured.

## Bits

The two routes give the same bits on every moved shape measured: float32
and bfloat16, forward and input gradient, 3 x 3 with 64 to 128 channels,
dilation 2, odd sizes and 1-D. The direct kernel sums each output over
(c, kh, kw) in the same order as the columns' product, with the same
fused multiply-adds. `test_direct_conv_wide` checks it.

## Training steps

HD 530, batch 8, 224^2, best of 5 after warm-up; three alternating
rounds, all within 0.1%:

| | before (M249) | after | |
|---|---|---|---|
| ResNet-18, float32 | 809.6 ms | 785.6 ms | -3.0% |
| ResNet-18, bfloat16 | 841.7 ms | 803.4 ms | -4.6% |
| MobileNetV2, float32 | 327.1 ms | 327.1 ms | level |
| MobileNetV2, bfloat16 | 286.0 ms | 286.3 ms | level |

MobileNetV2 has no convolution the rule moves. Its 3 x 3 convolutions are
depthwise or stride 2.

Even by im2col a 3 x 3 convolution with 64-128 channels takes 30-40%
longer than its bare product (ResNet-18's 128 -> 128 at 28^2, float32:
14.0 ms against 10.3). That gap is where an implicit product might help
(M271).
