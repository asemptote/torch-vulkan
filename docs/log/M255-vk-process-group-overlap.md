# M255: Overlapping the vk process group's communication with the backward (#252, stage 2)

Stage 2 of M253. M254's `"vk"` process group ran each collective on the
calling thread, finished before it returned; DDP's reducer calls all-reduce
from the backward as each gradient bucket fills, so the backward stopped at
each bucket until its bytes had travelled and its sum was queued.

## What changed

Collectives on vk tensors now run on a communication thread, one per group:
each call puts a job on the thread's queue and returns a `Work` at once,
made from a `torch.futures.Future` that the thread completes when the
result has been queued on the device (or fails, with the job's exception).
The jobs run one at a time in the order they were issued, the same order on
every rank, as any process group requires. Anything the caller queues on
the device after `Work.wait()` returns runs after the result is written,
because the device has one in-order queue: what CUDA's stream semantics
give DDP, as M253 planned.

- Every vk collective goes through the thread, barrier included (so a
  barrier comes after the collectives issued before it). CPU tensors still
  go straight to the group's Gloo group.
- The Gloo transport now has a Gloo group of its own, separate from the one
  CPU tensors use: the two are used from different threads at once, and
  each Gloo group's operations must come in the same order on every rank.
- `TORCH_VK_DIST_ASYNC=0` runs collectives on the calling thread as in
  M254 (for comparison, and as a fallback); `repr(group)` and
  `group.asynchronous` say which.
- Results are unchanged, bit for bit: the same operations in the same
  order, on another thread.

## The runtime under two threads

The communication thread queues device work (copies to and from the host,
the sums) while the training thread queues the backward. vkcore's runtime
already serialises its stream, pool and kernel cache behind mutexes (M150),
and PyTorch's autograd already runs vk backward on a thread of its own; a
new test (`test_two_threads_queue_work`) runs a chain of matrix products on
one thread while another copies tensors to the device, computes on them and
reads them back, and checks both against the results of running alone.

One change was tried and dropped. `Runtime::synchronize` (behind every
read to the host and every write from it) holds the stream's lock while it
waits for the GPU, so a reader blocks the other thread's kernel launches
for as long as the GPU takes to drain. Waiting with the lock released
(flush and take the timeline value under the lock, wait without it,
retire under it again) removed the reader's cost in a microbenchmark (a
chain of 300 512x512 products with a second thread reading a small tensor
every 2 ms: 1.03x the chain's time alone with the lock held, 1.00x without;
HD 530, two rounds each, alternated). But it made DDP slower: with the
training thread free to queue the whole backward at once, each bucket's
copies and sum land on the in-order queue after all of it, and nothing
overlaps (below). Holding the lock interleaves them. It stays held.

## Tests

`tests/python/test_distributed.py`, as in M254 (every collective bit for bit
against a rank-order reference; DDP bit for bit against one process
combining the ranks' gradients in the same order; DDP with batch norm and
`join()`), now also:

- in both modes: asynchronous (shm with 2 and 3 ranks, Gloo with 2) and
  synchronous (shm, 2 ranks);
- `async_op=True`: four all-reduces in flight while the same thread queues
  matrix products between them, then every result checked, and the
  products against the same chain run alone; a broadcast and an all-gather
  in flight together, waited in reverse order;
- the two-thread test above.

| device | runs | result |
|---|---|---|
| llvmpipe (lab) | `TORCH_VK_VALIDATE=1`, three times | 6 passed each, no validation messages, no shm segments left |
| Intel HD 530 (lab) | `TORCH_VK_VALIDATE=1`, three times | 6 passed each |

(The 680M was blocked after another agent's device loss; these were not
run there.)

## How much is hidden (indicative: one GPU shared by both ranks)

An 8-layer MLP, 1024 wide (32 MiB of float32 parameters, 9 buckets of at
most 4 MiB), batch 128 per rank, SGD; two ranks on the lab's HD 530 through
`torchrun`, shm transport, load average under 1. For each mode, medians of
8 steps in 3 rounds:

- T_compute: a step under `no_sync()` (no communication);
- T_step: a DDP step;
- the exposed communication, T_step - T_compute, and the fraction hidden:
  1 - (async's exposed) / (sync's exposed).

| | T_compute | T_step | exposed |
|---|---|---|---|
| synchronous (M254) | 127.7 to 128.1 ms | 217.5 to 217.8 ms | 89.5 to 90.1 ms |
| asynchronous | 128.2 to 128.4 ms | 210.5 to 211.5 ms | 82.1 to 83.3 ms |

About 7 % of the communication is hidden. A profile of rank 0's
communication thread per step (async) shows why so little: 83 ms waiting
in the copy to the host (for the GPU to finish the work queued before it),
38 ms in the transport (mostly waiting for the other rank, whose backward
shares the GPU), 57 ms in the copies of the peer's bytes onto the device
(each waits for the GPU too), 1.6 ms queueing the sums. On one GPU shared
by both ranks, the step is bound by the GPU: the communication's device
work (copies and sums, on the same in-order queue as the backward) cannot
run beside the backward, and each rank waits on the other's backward too.
What overlap can hide is the host's part (copying through shared memory,
the store round trips), which is small here. With one GPU per rank, the
waits on the other rank's backward go away; how much that hides needs the
cluster (M253's measurements).

## Left for later

- Measuring on two GPUs (cluster).
- Fewer device-side passes per bucket (stage 4): the peers' bytes copied
  to the device, then a widening, an add and a copy back; with two ranks,
  adding the peer's values into the bucket in place gives the same bits
  (IEEE addition is commutative) and saves a pass.
- A second queue (Vulkan transfer or compute queue) for the
  communication's copies and sums, so that they can run beside the
  backward on one GPU: a runtime change well beyond this stage.
