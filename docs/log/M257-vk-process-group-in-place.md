# M257: The vk process group's sums in place

#252, after M255. For each bucket, the `"vk"` process group's all-reduce
copied every rank's bytes to the device, stacked them, reduced them
(widening 16-bit floats to float32) and copied the result back into the
bucket: three or four device passes over the bucket, plus one per peer.
This note removes most of them where it gives the same bits.

## The change

Ranks 0 and 1 now reduce straight into their own tensor: `t op= p[other]`,
then `t op= p2, p3, ...` in rank order, one device pass per peer and no
copy back. The result is `((p0 op p1) op p2) op ...`, as before, because
the first operation is commutative in IEEE arithmetic: `p0 + p1` and
`p1 + p0` round to the same bits, and so do products and the bitwise
operations. Ranks 2 and up keep the old route (their own values are not
the first two operands), and so give the same bits as ranks 0 and 1.

The old route stays for:

- 16-bit floats, which accumulate in float32 and round once at the end;
- bool (or and and over the stacked values);
- MIN and MAX, whose choice between -0 and +0 (and between NaN payloads)
  may depend on the order of the arguments;
- PREMUL_SUM.

AVG adds in place, then divides by the world size on the device, as before.

## Checks

`tests/python/test_distributed.py` unchanged (every collective bit for bit
against a reference summed in rank order, and DDP against one process),
with validation on: lab llvmpipe and HD 530, 6 passed each; the 680M,
plain and validated.

## Time

HD 530, two ranks sharing the GPU, the M255 model (eight 1024-wide linear
layers, 32 MiB of gradients in nine 4 MiB buckets), medians of 8 steps,
two runs each, old and new alternating:

| | before | in place |
|---|--:|--:|
| all-reduces alone, synchronous | 87.0–93.1 ms | 74.4–76.4 ms |
| all-reduces alone, communication thread | 59.0–61.7 ms | 48.6–48.9 ms |
| DDP step, synchronous | 217.2–218.1 ms | 215.4–217.1 ms |
| DDP step, communication thread | 210.9–211.5 ms | 203.6–204.9 ms |
| step under `no_sync()` | 127.9–128.2 ms | 128.0–128.3 ms |

Exposed communication (the step minus the `no_sync()` step): about 89 ms
synchronous either way; with the communication thread 83 ms before and
76 ms now. So about 14 % of it is hidden, against 7 % before. The
synchronous DDP step does not change: there each bucket's all-reduce
waits for both ranks' queued backward work on the shared GPU, and that
wait, not the sum, sets its length.
