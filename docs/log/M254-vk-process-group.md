# M254: A `torch.distributed` backend for vk tensors (#252, stages 0 and 1)

Stages 0 and 1 of the design in M253: `dist.init_process_group("vk")` and
`DistributedDataParallel` over vk devices, one process per device, with
every reduction computed on the device and host memory used only to carry
bytes. Synchronous: each collective finishes before it returns; overlap with
the backward pass is stage 2.

## What landed

`python/torch_vulkan/distributed.py`, imported by `import torch_vulkan`:

- `VkProcessGroup`, a Python `dist.ProcessGroup` (the pybind trampoline that
  torch's threaded test group uses), registered as `"vk"` for the `cpu` and
  `vk` devices. A creator that returns a `ProcessGroup` replaces the whole
  group in c10d, so `"cpu:gloo,vk:vk"` cannot split the devices between two
  backends as M253 proposed; instead the group sends CPU tensors to a Gloo
  group of its own, and `init_process_group("vk")` covers both.
  (A Python subclass of c10d's `Backend` would have allowed the split, but
  has no trampoline: c10d's flight-recorder hook overflowed the stack on
  one.)
- Collectives on vk tensors: all-reduce (and coalesced), broadcast,
  all-gather (list, tensor and coalesced forms, under both the old and the
  2.15 method names: `_allgather_base` and `all_gather_single`), reduce,
  reduce-scatter (list, tensor and coalesced forms), gather (list and
  single), scatter, barrier. Reduce ops `SUM`, `AVG`, `PRODUCT`, `MIN`,
  `MAX`, `BAND`, `BOR`, `BXOR`; bool as Gloo and NCCL treat it (SUM and MAX
  are "or", PRODUCT and MIN "and"). Complex tensors arrive as their real
  views (torch.distributed does that for every backend), so their average
  divides each component. Not yet: `PREMUL_SUM`, all-to-all, `send`/`recv`.
- Each `Work` is made from an already completed `torch.futures.Future`
  (`_create_work_from_future`), whose value is the output tensors, which is
  what DDP's reducer and comm hooks read.

## The arithmetic is on the device, in rank order

All-reduce is stage 1 of M253: every rank sends its tensor to every other;
each rank copies the W - 1 tensors it receives onto its device and reduces
the W tensors there, left to right in rank order 0, 1, ..., W - 1, with the
existing element-wise kernels (`add`, `mul`, `minimum`, ...). Every rank
therefore computes the same operations on the same values in the same
order: the same bits on every rank, and the bits one device gets adding
the same tensors in that order (the tests check both, bit for bit). float16
and bfloat16 accumulate in float32 (one widening per rank's tensor, float32
adds, one rounding at the end), as M253 specified for the sum kernel; `AVG`
divides by W on the device after the sum. Reduce-scatter does the same for
chunk r on rank r; reduce does it on the root only.

M253 planned a dedicated W-input sum kernel for stage 1. It is deferred:
the existing kernels give the same bits (the widening, the float32 adds and
the final rounding are the same operations in the same order), and a new
kernel would have needed a round of device checks on the 680M, which lost
its device three times in two days while this was written. The dedicated
kernel saves memory passes (one read of each input and one write, against
W widenings, W - 1 adds and a narrowing), and belongs with the speed work
of stages 3 and 4, once the transport is not the bottleneck (below).

Denormals (M253's cross-vendor caveat) are not yet negotiated: every rank
uses its device's float32 denormal mode. Ranks on one kind of device, the
only case tested, agree; a mixed-vendor group, where one device flushes and
another preserves, could disagree in the last bits of a denormal result.
The all-gather of the capability bits at construction is still to do.

## Transport

Two, behind one interface (`allgather`, `broadcast`, `scatter`, `gather`,
`barrier` of CPU `uint8` tensors), chosen at construction:
`TORCH_VK_DIST_TRANSPORT=shm` or `gloo`, or by default shm when every
rank's host name is the same, Gloo otherwise.

- **Shared memory.** Each rank owns one segment (`multiprocessing.
  shared_memory`: POSIX shm, or a named file mapping on Windows), grown
  by replacement when a message outgrows it. Per collective a rank copies
  its bytes into its segment and publishes "segment, size" under a
  sequence-numbered key in the group's store; readers copy out the part
  they need (reduce-scatter and scatter read only their chunk) and
  acknowledge; an owner writes its next message only after every peer has
  acknowledged its last. Each owner unlinks its own segment at shutdown.
  Python before 3.13 registers every segment a process opens with
  `multiprocessing`'s resource tracker, which unlinks it when that process
  exits (under an owner still using it), and processes started by one
  parent (`mp.spawn`) share one tracker, where one rank's bookkeeping
  undoes another's; the group keeps its segments out of the tracker
  (`track=False` from 3.13). A crashed rank can leave its segment in
  `/dev/shm`.
- **Gloo.** A Gloo group on `uint8` CPU tensors: all-gather, broadcast,
  scatter and gather move the bytes; Gloo never reduces vk data. M253
  proposed point-to-point `send`/`recv`; the collectives were simpler and
  are byte movers all the same.

Both copy through the host: the device copy to a CPU tensor (`.cpu()`), a
host copy into the segment, a host copy out, and a copy onto the device.
Stage 4 (M253) removes the host copies where drivers allow.

## Tests

`tests/python/test_distributed.py`: two processes (`mp.spawn`, a file
store) on one device for each transport, and three on shm; in each, every
collective against values computed on the device in rank order by a
reference written out separately from the backend, compared bit for bit:
float32, float16, bfloat16, float64 where the device has it, int32, int64,
uint8, bool, complex64; every supported reduce op; one element, 1025
elements, a non-contiguous tensor, a 0-dim and an empty one. Then DDP: a
small MLP, several buckets, three SGD steps, against one process that
computes the W ranks' gradients, divides each by W and adds them in rank
order (what DDP's reducer does), bit for bit; and DDP with batch norm
(`broadcast_buffers`) and uneven inputs under `join()`, whose ranks must
end with identical parameters. CPU tensors through the same group
(all-reduce, `all_gather_object`).

Results (main 9da250d plus this change):

| device | runs | result |
|---|---|---|
| llvmpipe (lab), `TORCH_VK_DEVICE=1` | plain; `TORCH_VK_VALIDATE=1` twice | 4 passed each, no validation messages, no segments left in `/dev/shm` |
| Intel HD 530 (lab) | `TORCH_VK_VALIDATE=1` | 4 passed |
| AMD Radeon 680M (Windows: a named file mapping for shm, Gloo over libuv) | plain; `TORCH_VK_VALIDATE=1` | 4 passed each |

Also by hand on llvmpipe: `torchrun --nproc-per-node 2` (separate
processes, a TCP store, one resource tracker each) with 20 chained 4 MiB
all-reduces and 5 Adam steps of DDP on a model with batch norm: the
expected sums, identical parameters, nothing left in `/dev/shm`.

## First timings (indicative only)

float32 all-reduce, two ranks on the lab's HD 530 (one GPU shared by both
ranks; load average 0.8 to 1.1), median of five, per call:

| size | shm | Gloo |
|---|---|---|
| 4 KiB | 0.67 to 0.78 ms | 0.63 to 0.71 ms |
| 1 MiB | 2.4 to 2.8 ms | 3.2 to 3.4 ms |
| 24 MiB | 57 ms (0.41 GiB/s) | 75 to 82 ms (0.29 to 0.31 GiB/s) |

The pieces of a 24 MiB all-reduce take about 15 ms on that GPU when timed
alone (device to host 2.6 ms, host copy 2.6, host to device 2.0, add 3.4,
device copy 2.3); in the two-rank loop a profile of rank 0 shows the rest
as waiting: `.cpu()` waits for the previous call's sum, and each rank waits
in the store for the other, the two processes taking turns on one GPU. So
these numbers say little about two GPUs; the measurements M253 lists (bus
bandwidth against NCCL, DDP throughput on 2 to 8 GPUs) need the cluster.

## Left for later stages

- Stage 2: asynchronous `Work`, a communication thread, overlap with the
  backward.
- Stage 3: chunked reduce-scatter then all-gather for W > 2 (reduce-scatter
  here sends every chunk to every rank over Gloo; shm readers copy only
  their chunk).
- Stage 4: fewer copies; the dedicated sum kernel; reusing receive buffers.
- Denormal-mode agreement across mixed devices; `PREMUL_SUM`; all-to-all;
  `send`/`recv`.

## Later: a failed collective under DDP

An asynchronous collective's `Work` wraps a `torch.futures.Future` that
the communication thread completes. `Future.set_exception` keeps the
error on the Python side only: it stores the exception object as the
future's value and raises it when Python calls `wait()` or `value()`. To
C++ the future has completed successfully. Two things read it from C++:

- The `Work` that `_create_work_from_future` makes returned True from
  `wait()` with the error unseen, so a lost peer left tensors quietly
  unreduced (introduced with the communication thread, #366). The group's
  own `_FutureWork` now waits on the future from Python, which raises.
- DDP's reducer (PyTorch 2.15) waits on each bucket's future and passes
  its value to `parseCppCommHookResult`, which took the exception object
  for the bucket's tensors and crashed the process (a segmentation fault
  on the autograd thread when a peer exited mid-backward). Gloo's `Work`
  fails its future in C++, and the same case raises `RuntimeError`.
  `_FutureWork.get_future()` therefore hands out a `then()` of the future:
  a `then()` callback that raises fails the new future in C++, so the
  reducer's `value()` raises the collective's error, naming the lost peer
  or the timeout, and backward raises it.

Tests: a peer that exits before an all-reduce, a late peer, a peer that
exits mid-backward under DDP, and DDP on CPU tensors over a group whose
all-reduce fails (no GPU needed).
