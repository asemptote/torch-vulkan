# M198: Backend "vk" runs eagerly on Intel GPUs

#28. M151's fused kernels had only been measured on AMD and NVIDIA. On
the Intel HD 530 (Mesa 26.0.8, Linux) they are much slower than the ops
they replace:

| HD 530, ms | eager | backend "vk" | `F.gelu` (one kernel) |
|--|--:|--:|--:|
| GPT-2's GELU, 2048 x 3072 float32, forward | 31.8 | 117 | 11.2 |
| the same, forward and backward | 65.0 | 279 | 18.2 |
| RMSNorm, 4096 x 4096 float32, forward | 36.6 | 124 | |
| the same, forward and backward | 131 | 500 | |

(RMSNorm with M152's fused reduction; `bench_gelu`-style timings, best of
5 after 3 warm-ups, timed with no other work on the GPU. The RMSNorm
rows first read 133 and 530 ms fused and 122 ms eager forward and
backward, from runs that may have shared the GPU.)

So `backend="vk"` now returns the graph Dynamo gives it unchanged on Intel
GPUs (PCI vendor 0x8086), as `backend="eager"` does: no AOTAutograd, no
fused kernels, and no recomputation in the backward (the min-cut partition
recomputes element-wise values in the backward on the assumption that they
are fused there, which would only add ops). The choice is per device: the
graph's first "vk" input's device, else the current one.
`TORCH_VK_FUSION=1` fuses on every device and `TORCH_VK_FUSION=0` on none;
`test_fusion.py` sets `1`, so the fused kernels stay tested on Intel.

## Why

The kernels interpret a program: per element, each op reads its words from
shared memory, dispatches through a switch over every op the kernels know,
and reads and writes registers held in an array indexed by register numbers
from the program. Intel's compiler (`INTEL_DEBUG=cs`) makes the element-wise
kernel a SIMD8 shader of 25486 instructions (240 KB), with no spills; it
compiles no SIMD16 version.

- The register array is not the main cost. Registers in shared memory
  instead (a variant tried here) gave a SIMD8 shader of 25071 instructions,
  and the GELU forward took 89 ms instead of 117 (forward and backward 210
  instead of 279): still nearly three times eager.
- The switch's size matters, but is not all of it. With the switch cut to
  the six ops the GELU forward needs (an experiment, not a usable kernel),
  the kernel with registers in shared memory became a SIMD16 shader of 2987
  instructions, and the forward took 66 ms: still twice eager. With the
  register array it stayed SIMD8 (3353 instructions).

What remains is the interpreting itself: for GPT-2's GELU, seven ops per
element, each with its program reads, dispatch and register traffic. On
the HD 530, with far less arithmetic throughput per byte of memory
bandwidth than the AMD and NVIDIA GPUs M151 measured, that costs more than
the eager ops' extra memory traffic saves. Fused kernels that win there
would have to be specialised to their program (for example, the program as
specialisation constants, so that the driver removes the dispatch and the
register indexing), which is a larger change; until then, eager ops are
faster.
