# M253: Data-parallel training across vk devices (design)

#252. A design only, for review before any code: a `torch.distributed`
backend for `"vk"` tensors, so that `DistributedDataParallel` (DDP)
trains one model on several Vulkan devices, in one machine or across
several, whatever their vendors.

#252 proposed running the collectives with Gloo on host copies. That
would sum gradients on the CPU, and all numerical work on vk tensors
runs on the GPU in this project's kernels (CONTRIBUTING.md). So host
memory is transport only here: bytes go through it, and every sum,
maximum or average is computed by our kernels on the device that holds
the result, in one fixed order, so that every rank gets the same bits.

## What DDP needs of a backend

DDP calls its process group for more than the gradients' all-reduce:

| when | collective | on |
|---|---|---|
| construction | `allgather` (`_verify_param_shape_across_processes`: each rank's parameter shapes) | vk |
| construction | `broadcast` (`_sync_module_states` via `_broadcast_coalesced`: rank 0's parameters and buffers) | vk |
| each forward, with `broadcast_buffers=True` | `broadcast` (buffers: batch norm's running statistics) | vk |
| each backward | `allreduce`, one per gradient bucket, asynchronous | vk |
| uneven inputs (`join`), `find_unused_parameters` | `allreduce` of small integer tensors | vk |
| `init_process_group`, `barrier()` | `barrier` | any |

ZeRO and FSDP would add `allgather_into_tensor` and
`reduce_scatter_tensor`; stage 1 includes both, since all-reduce is
built from them (below), but FSDP itself is not a goal here. Sparse
gradients (`sparse=True` embeddings) and `all_to_all` are out of scope.

## The backend's shape

A process group implemented in Python, registered for the `vk` device:

```python
class VkProcessGroup(dist.ProcessGroup):   # pybind trampoline, as torch's own
    def allreduce(self, tensors, opts): ...    #  threaded test group uses
    def broadcast(self, tensors, opts): ...
    def allgather(self, outputs, inputs, opts): ...
    def _allgather_base(self, output, input, opts): ...
    def _reduce_scatter_base(self, output, input, opts): ...
    def barrier(self, opts): ...
    def getBackendName(self): return "vk"

dist.Backend.register_backend("vk", _create_vk_pg, devices=["vk"])
# dist.init_process_group(backend="cpu:gloo,vk:vk"), then
# DistributedDataParallel(model.to(f"vk:{i}"), device_ids=[i])
```

Each collective returns a `Work` made from a `torch.futures.Future`
(`_create_work_from_future`), as torch's threaded test group does; DDP's
C++ reducer calls a Python group through the same trampoline, so a
Python first version needs no C++ c10d code. If measurement shows the
Python overhead matters (it is per bucket, not per tensor: tens of calls
a step), the same design moves to a `c10d::Backend` in `csrc`.

`gloo` stays registered for CPU tensors (`"cpu:gloo,vk:vk"`), so CPU
collectives (object lists, `monitored_barrier`) keep working. It may
also carry our bytes across machines (below): as a transport, on `uint8`
views, never reducing.

## Transport

Two kinds, behind one interface: `exchange(send: bytes per peer) ->
received bytes per peer`, plus a blocking `barrier`.

**Across processes on one machine** (the usual case: one process per
GPU, `torchrun --nproc-per-node`): a shared-memory segment per group
(POSIX shm on Linux, a named file mapping on Windows), created at
rendezvous through the group's store, with one slot per rank and a
sequence number per collective for readiness.

- Device to shared memory: most vk memory is host-visible and
  persistently mapped (M55), so after the bucket's producing kernels
  complete, the CPU copies from the mapped allocation into the slot
  (`memcpy`: transport). Unmapped device-local memory is copied first by
  a device copy into a mapped staging buffer.
- Shared memory to device: the reverse, into a device buffer per peer
  (or a staging buffer, then a device copy).
- Later, `VK_EXT_external_memory_host` can import the slot itself as a
  Vulkan buffer on drivers that have it, so the GPU's copy kernels read
  and write shared memory directly and the CPU copies vanish. Optional,
  per driver.

**Across machines:** TCP. Rendezvous uses torch's store as usual; bytes
go over Gloo's point-to-point `send`/`recv` of CPU `uint8` tensors (the
transport Gloo already tunes), or over plain sockets if that is simpler
to overlap. Either way the CPU only moves bytes.

**Within one process** (`TORCH_VK_DEVICE=0,1`, M150): DDP wants one
process per device, as with CUDA; torch's multi-device-per-process DDP
is gone. So within a process the backend serves only tests (threads as
ranks, below) and `DataParallel`-style use, and its transport is a host
buffer shared by the threads. A device-to-device path
(`VK_KHR_external_memory` between two devices on one driver) is a later
optimisation for both, as M150 left it.

## The collectives

All-reduce of a bucket of S bytes across W ranks:

1. **Stage 1, all-gather then sum.** Each rank sends its whole bucket to
   every peer; each rank receives W - 1 buckets onto its device and sums
   all W in rank order 0, 1, ..., W - 1 with one kernel (below). Every
   rank computes the same sums in the same order, so the same bits.
   Traffic per rank: (W - 1) x S in and out; fine for W = 2 to 4 in one
   machine.
2. **Stage 2, reduce-scatter then all-gather.** The bucket splits into W
   chunks; rank r receives chunk r from every peer, sums it in rank order
   on its device, and sends the sum back to all. Traffic per rank
   2 (W - 1) / W x S, the bandwidth-optimal volume, and still one sum per
   element computed once, in a fixed order, then copied: every rank gets
   identical bits. The chunks pipeline through the transport, so the
   first chunk's sum overlaps the last chunk's transfer.

`broadcast` and `allgather` move bytes only. `reduce_scatter` is stage
2's first half. `barrier` is the transport's.

**The sum kernel.** `out[i] = in_0[i] + in_1[i] + ... + in_{W-1}[i]`,
left to right, over W buffers (W up to a kernel limit, say 16; beyond,
chunks of 16 in order). Float16 and bfloat16 accumulate in float32 and
round once; float32 in float32; float64 in float64; integers exactly;
complex per component. Other reduce ops (`MAX`, `MIN`, `PRODUCT`, the
bitwise ones, `PREMUL_SUM`) are the same loop with another operation;
`AVG` is the sum and then one division by W on the device (DDP itself
divides by W, on the device, before it reduces). Stage 1 may start with
W - 1 calls of the existing `add` kernel in rank order (deterministic,
but 16-bit dtypes would round after each add); the dedicated kernel
comes with it or soon after.

## Determinism

- One order per element, the same on every rank: stage 1 sums rank 0
  to W - 1 everywhere; stage 2 sums each chunk once and distributes the
  result.
- The same result as one device would give: a reference computes the
  same left-to-right sum of the ranks' gradients on one device, so tests
  compare bits, not tolerances.
- Across GPUs of different vendors, IEEE addition and division are
  correctly rounded on every conforming device, with one caveat:
  denormals. Vulkan lets a driver flush float32 denormals unless the
  shader asks to preserve them (`shaderDenormPreserveFloat32`), and
  vkcore already handles per-device denormal modes. The sum kernel asks
  for preservation where the device has it; a group whose devices differ
  in that capability falls back to flushing on every rank, decided once
  at construction from an all-gather of the capability bits. Stage 2
  avoids the issue for the summed values themselves (each is computed on
  one device and copied), but not for what the ranks compute from them.
- Bucket order: DDP fixes it after the first iteration; the collectives
  are issued in the same order on every rank, as any backend requires.

## Overlap with the backward

DDP launches a bucket's all-reduce as soon as its last gradient is
ready, and waits on all of them before the optimiser step. To overlap:

- `allreduce` enqueues, on the bucket's device, the copy that makes the
  bucket host-readable (nothing for mapped memory), records a fence, and
  returns a `Work` at once. It must submit the device's pending batch
  promptly (M59's queue otherwise holds work back), without waiting for
  it.
- A communication thread per group waits on the fence, runs the
  transport, writes the peers' data to the device and enqueues the sum
  kernel on the device's queue, then completes the `Work`'s future.
- The device has one in-order queue, so anything enqueued after the sum
  runs after it. `Work.wait()` therefore only has to wait until the sum
  is enqueued, not finished, which is what CUDA's stream semantics give
  DDP.
- The runtime's submission path must accept work from the communication
  thread while the training thread enqueues the rest of the backward:
  M150 made the current device per thread, and the queue is behind a
  lock; this needs a test of its own.

Stage 1 may start synchronous (each `allreduce` completes before it
returns), which is correct and lets DDP work before overlap is done.

## Tests (one GPU, or none)

- **Two processes on one GPU.** Each process opens its own Vulkan device
  on the same GPU; two ranks through `torch.multiprocessing` with a file
  store. On CI's lavapipe too. Every collective, against expected values
  computed the same way on one device: dtypes float32, float16,
  bfloat16, float64, integer, bool where allowed, complex; every reduce
  op; sizes from one element to several buckets, odd sizes, and
  non-contiguous inputs.
- **DDP on a small model** (two processes, one GPU): after k steps the
  parameters equal, bit for bit, those of one process that averages the
  two ranks' gradients in the same order. With batch norm and
  `broadcast_buffers`, and with uneven inputs (`join`).
- **Threads as ranks** (`TORCH_VK_DEVICE=0,0`, one process): the
  in-process transport and the submission path under a second thread.
- **World size 3 and 4** on one GPU, for stage 2's chunking.
- **A manual pass** on two real GPUs, then on two machines.

## How it would be measured (once the cluster is back)

- An all-reduce microbenchmark, as NCCL's tests do: bus bandwidth for
  1 KiB to 256 MiB, world size 2, 4 and 8, on one node and on two; with
  NCCL on the same GPUs beside it.
- DDP training throughput (images or tokens a second) for ResNet-50 and
  GPT-2 small on 1, 2, 4 and 8 GPUs of one node, and 2 nodes: scaling
  efficiency, and against NCCL's on the same GPUs.
- The overlap: how much of the all-reduce time is hidden behind the
  backward, from a trace of one step.
- A mixed pair (an NVIDIA and an AMD GPU in one machine, or two
  machines) for the cross-vendor case, checking identical parameters
  after training.

## Stages and effort

| stage | what | estimate |
|---|---|---|
| 0 | spike: a Python `vk` group with a synchronous all-gather-then-sum `allreduce`, under DDP, two processes on one GPU | 1 day |
| 1 | the collectives DDP needs (table above), synchronous, with the shared-memory transport in one machine and Gloo's `send`/`recv` across machines; the sum kernel; tests; docs | 5 to 7 days |
| 2 | asynchronous `Work` and the communication thread: overlap with the backward, the submission path under two threads | 3 to 5 days |
| 3 | reduce-scatter then all-gather, chunked and pipelined, for W > 2 | 2 to 3 days |
| 4 | fewer copies: importing shared memory (`VK_EXT_external_memory_host`); device-to-device within a process where a driver allows | 3 to 5 days, per driver |
| 5 | a C++ `c10d::Backend`, only if the Python group's overhead shows in measurements | 4 to 6 days |
| - | measurements on the cluster | 1 to 2 days |

Stages 0 to 2 make DDP usable and overlapped in one machine and across
machines; 3 and 4 are for speed once it is measured. The README's
limitations should say, until stage 1 lands, that several devices work
but training across them does not.
