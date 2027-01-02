# M256: A second queue for the vk process group (design, parked)

#252. The `"vk"` process group puts its copies and sums on the device's one
in-order queue, behind the backward. The cheaper single-queue steps are
done: copies that wait only for the work they depend on (M258) and the
host path (M259). With them, about 35 % of the exposed communication is
hidden on the HD 530. What is left is the sums and the waits for the
batches queued before each call, and only a second queue can run those
beside the backward. This note keeps the design for when that is worth
measuring: one GPU per rank, with asynchronous compute (discrete AMD or
NVIDIA). On one-queue GPUs (the HD 530, llvmpipe) it changes nothing.

## The design

- **Queue selection.** At device creation, take a second queue, preferably
  from the main queue's family (no ownership transfers) or a separate
  compute family, with concurrent sharing across the two (its bandwidth
  cost to be measured). Fall back to the one queue.
- **A second stream,** with its own command pool, timeline semaphore and
  recycling, used only by the process group's communication thread.
- **Narrow ordering, no general cross-stream tracking.** The second stream
  reads a bucket only after a timeline value recorded on the main stream
  when all-reduce was called. It writes only its own buffers. The main
  stream waits for one second-stream value before `Work.wait()` returns.
- **Persistent buffers.** The process group keeps its staging and receive
  buffers for the whole run (as M258's receive buffers already do), so the
  stream-ordered pool (M55) never sees a free from the second stream.
- **Bounded submissions** on both streams (M59), and no process-group work
  during graph capture (M80).

## Risks

The single in-order queue is an invariant most of vkcore relies on. A bug
in the narrow ordering would be a data race that only shows under load.
The gain depends on the hardware and cannot be measured with all ranks on
one GPU.

## Estimate, when picked up

Three to five days for the second stream and its ordering, one to two for
tests under load (validation with synchronisation checks; llvmpipe and the
HD 530 as the one-queue fallback), and one day of measurements on two
discrete GPUs. Go only if those measurements show the sums and waits are
still a large share of the step there.
