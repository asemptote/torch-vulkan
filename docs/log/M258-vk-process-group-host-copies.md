# M258: The vk process group's host copies wait for less

#252, step (a) of M256. Each all-reduce in the `"vk"` process group copies
the tensor to the host and the peers' values back to the device. Until now
both copies waited for all the work queued on the device: `.cpu()` and
`.to("vk")` synchronise the stream, and in DDP that work is the rest of the
backward. This note makes both copies wait only for the work they depend
on. The single queue stays, and the sums are unchanged, so the bits are
too.

## The change

- **Recording.** When an all-reduce is issued, the calling thread submits
  the work recorded so far (`Runtime::flush`) and keeps the timeline value
  that signals its end. Everything that wrote the tensor was queued before
  the call, so that batch contains it.
- **Copy to the host** (`Runtime::read_after`). The communication thread
  waits for that value without holding the stream lock
  (`Runtime::wait_for`; the main thread goes on queueing the backward),
  then copies the tensor out of the device's mapping. It also waits for
  the group's own earlier device work on any overlapping memory, such as
  an all-reduce of the same tensor issued before the last one's sums were
  queued. The group keeps (range, value) entries for that and drops the
  ones whose batch an issued value has passed.
- **Copy back to the device** (`Runtime::write_after`). The peers' values
  go into receive buffers kept from one call to the next: two per device,
  size and peer, used in turn. Each is written once the batch that ended
  the sums last reading it has finished. Commands queued after the write
  are submitted after it, and so see it. A new buffer first waits for all
  queued work, because the pool reuses memory in stream order (M55). After
  queueing the sums, the thread submits them and records the value.
- **The old copies stay** for unmapped memory (inside `read_after` and
  `write_after`, which fall back to `read` and `write`), for
  non-contiguous tensors, and for tensors on another device than the
  call's first.

This leans on the same contract as NCCL: a tensor handed to an
asynchronous collective is not written again until its `Work` is waited
for.

## Checks

`tests/python/test_distributed.py`, with a new case: the same tensor, and
then a view of it, all-reduced again before any wait; each call must read
the sums of the one before. With validation on, three runs each on the
lab's llvmpipe and HD 530: 6 passed, no validation messages. DDP stays
bit for bit equal to one process.

## Time

HD 530, two ranks sharing the GPU, M255's model (32 MiB of gradients in
nine 4 MiB buckets), medians of 8 steps, two runs each, the M257 version
(in place, plain copies) and this one alternating:

| | M257 | M258 |
|---|--:|--:|
| all-reduces alone, synchronous | 76.7–83.2 ms | 43.1–44.1 ms |
| all-reduces alone, communication thread | 49.2–51.4 ms | 44.0–44.5 ms |
| DDP step, synchronous | 215.2–215.9 ms | 207.9–208.0 ms |
| DDP step, communication thread | 201.4–203.4 ms | 185.6–187.1 ms |
| step under `no_sync()` | 128.0–128.5 ms | 127.9–128.3 ms |

Exposed communication (the step minus the `no_sync()` step), with the
communication thread, falls from about 74 ms to 58 ms. Against the
synchronous step of M255 (about 89 ms exposed), about 35 % of it is now
hidden, against 14 % after M257 and 7 % after M255. The synchronous step
gains 8 ms too: its copy back to the device no longer drains the queue
first, into a buffer allocated for each call.

## What is left

On this GPU, the communication thread still waits for the batches that
hold the backward up to each call. Only a second queue could run the
copies and sums beside the backward (M256, undecided). One GPU per rank
(the cluster) will show how much of the rest is the other rank's backward
on the shared GPU.
