# M98: More pieces of long k for float32 products with few workgroups

#51 (split-k). M84 splits products with few workgroups and k in the tens
of thousands into up to 48 pieces, chosen on bfloat16 weight gradients in
gemmcm.slang's tiles. float32 products without cooperative matrices run in
gemmsg.slang, whose workgroups are a quarter of the size, and with very few
of them 48 pieces still left most of the GPU idle. ResNet-18's stem weight
gradient in float32 at batch 32 is the product rows [147, 401408] ×
g^T [401408, 64]: 5 of gemmsg's workgroups, 240 with 48 pieces.

On the L40S, that product alone in ms, by the number of pieces
(`TORCH_VK_SPLIT_K`; the pieces are rounded to multiples of 256 of k):

| pieces | 48 | 96 | 144 | 192 | 288 |
|---|--:|--:|--:|--:|--:|
| ms | 1.20 | 1.02 | 0.84 | 0.99 | 0.87 |

But more pieces everywhere made a product with 10 workgroups, the stride-1
3 × 3 weight gradient [64, 100352] × [100352, 576], slower (1.16 → 1.23 ms
in 113 pieces). So gemmsg's products now take up to 144 pieces while all
their workgroups' pieces stay within 720 (`long_k_pieces_sg`: 144 for 5
workgroups, 72 for 10, M84's 48 from 15 up). `TORCH_VK_LONG_K_PIECES_SG=n`
sets the 720 for testing (0: M84's 48 throughout).

L40S, one build, `TORCH_VK_LONG_K_PIECES_SG=0` against the default,
alternately, float32, ms:

| | old | new |
|---|--:|--:|
| ResNet-18 stem weight gradient (b32) | 2.32 | 1.93 |
| 64 → 64, 3 × 3 at 56² weight gradient | 1.16 | 1.11 |
| resnet18 b32 training step | 42.49 | 42.07 |
| mobilenet_v2 b32 training step | 32.18 | 31.52 |
| resnext50_32x4d b16 training step | 53.40 | 53.31 |

(T = 480, 144 pieces only up to 3 workgroups, gave the stem 2.09 ms and
nothing at 10 workgroups.) The other ResNet-18 weight gradients have 15
workgroups or more and are unchanged. The split-k test gained a product
[37, 50000] × [50000, 20], which takes more than 48 pieces where
`TORCH_VK_COMPUTE_UNITS=300` makes the device look large.
