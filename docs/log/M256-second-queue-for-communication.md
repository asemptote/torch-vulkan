# M256: A second queue for the vk process group's copies and sums (design)

#252. A proposal only, for review before any code. M255 found that on one
device the `"vk"` process group's communication hardly overlaps the
backward (about 7 %, 14 % with the in-place add of M257):
every copy to or from the host and every sum goes on the device's one
in-order queue, behind whatever the backward queued before it, and each
copy to the host waits for the whole queue to drain. This note proposes a
second queue for that work.

## What a second queue would change

Vulkan exposes queue families: most GPUs have a graphics-and-compute
family with several queues, or a separate compute family (AMD: async
compute, 4 or 8 queues), and a transfer-only family (DMA engines: NVIDIA,
AMD; Intel and most integrated GPUs have none). vkcore opens one queue
today (M02) and puts everything on it.

With a second queue for the communication thread:

- **The copy of a bucket to the host** waits only for the kernels that
  produced the bucket (a timeline semaphore value recorded on the main
  queue when DDP calls all-reduce), not for the rest of the backward queued
  since. Today's `.cpu()` synchronises the whole queue.
- **The peers' bytes and the sum** run on the second queue while the main
  queue goes on with the backward; the main queue waits on the second
  queue's timeline only where it next touches the bucket (DDP's copy of
  the reduced bucket back into the gradients, after `wait()`).
- On GPUs with asynchronous compute (AMD, NVIDIA), the sum's kernels can
  run beside the backward's; on a transfer queue, the copies run on the DMA
  engine. On one-queue GPUs (the HD 530, llvmpipe), nothing changes: the
  second "queue" is the same one.

## What it needs in vkcore

1. **Queue selection** at device creation: a second queue from a compute
   family (preferring one other than the main queue's family, or a second
   queue of the same family), and optionally a transfer queue. Fall back to
   the one queue.
2. **A second `Stream`** per runtime, with its own command pool, timeline
   semaphore and recycling: `Runtime::stream` becomes an array, and a
   thread-local (or per-call) choice of stream. The communication thread
   would select the second stream for its work.
3. **Cross-stream ordering.** Today every ordering problem is solved by
   one queue's barriers (M09's declared accesses, M59's batching). With
   two streams, a buffer written on one and read on the other needs a
   semaphore wait at submission. Proposal: keep it narrow. Only the
   process group uses the second stream, and only for (a) reading a bucket
   after a recorded main-stream value, (b) writing its own staging and
   result buffers, and (c) one explicit "main waits for comm value v"
   before `Work.wait()` returns. No general cross-stream tracking.
4. **Memory pool.** Pool reuse is stream-ordered (M55): a block freed on
   one stream may be reused at once by later work on the same stream. A
   block freed by the communication thread's stream must not be reused by
   the main stream until the second stream's work on it is done. Proposal:
   the process group keeps its own buffers (one staging buffer and one
   receive buffer per bucket size, reused every step), allocated once and
   never freed during training, so the pool never sees a cross-stream free.
5. **Queue family ownership.** Buffers created with exclusive sharing mode
   need ownership transfers between families; vkcore's buffers would need
   `VK_SHARING_MODE_CONCURRENT` across the two families, or the second
   queue taken from the main queue's family (no transfer needed).
   Concurrent sharing can cost bandwidth on some drivers: to measure.
6. **Device loss and watchdogs** (M59, the 680M's recent losses): a second
   queue means two submission streams to bound and to report.

## Risks

- The single in-order queue is an invariant most of vkcore relies on;
  items 3 and 4 keep the second stream's reach small, but any bug there is
  a data race visible only under load.
- Graph capture (M80) records one stream; the process group must not run
  during capture (as NCCL's default does not).
- The win depends on the hardware: nothing on one-queue GPUs, possibly
  large on discrete GPUs with async compute. It needs two GPUs of that kind
  to measure meaningfully (cluster).

## Cheaper steps first

Before a second queue, two smaller changes would show how much is at
stake, on the current single queue:

- **Record a point, not a full sync, for the copy to the host**: a native
  `read_after(tensor, value)` that waits for the timeline value recorded
  when all-reduce was called, then copies from the mapping. The backward
  queued since no longer delays the copy. (M255 found that waiting without
  the stream lock let the backward run ahead of the sums; this is narrower:
  it waits for less, and does not change the lock.)
- **Persistent staging and receive buffers** per bucket (item 4 above),
  so that the copy onto the device does not synchronise the queue
  (`Runtime::write` synchronises because a fresh allocation may still be in
  use by queued work).

## Estimate

| step | what | estimate |
|---|---|---|
| a | `read_after` and persistent buffers, single queue; measure on the HD 530 | 1 to 2 days |
| b | second queue: selection, second stream, the narrow ordering of item 3 | 3 to 5 days |
| c | tests under load (two threads, validation with synchronisation checks), llvmpipe and HD 530 (one queue: the fallback), then 680M | 1 to 2 days |
| d | measurements on discrete GPUs (cluster) | 1 day |

I would do (a) first and decide on (b) from its numbers and from the
cluster once it is back.
