# M259: The vk process group's host path, fewer copies and no store round trips

#252, step 2 of the plan after M258: cut the largest host-side pieces of
an all-reduce on the communication thread, with the single queue kept
(the second queue of M256 stays undecided). The sums are unchanged, so
the bits are too.

## Where the time went

A profile of rank 0's communication thread (HD 530, two ranks sharing the
GPU, M255's model: 32 MiB of gradients in nine 4 MiB buckets, after
M258), per DDP step with the communication thread:

| piece | ms |
|---|--:|
| copies to the host (`read_after`, including the wait for the batch) | 61.6 |
| the shared-memory exchange | 40.1 |
| of which store round trips | about 18 |
| copies back to the device (`write_after`) | 17.8 |
| queueing the sums | 31.1 |
| flushes | 31.2 |
| idle | 30 |

Two host copies were pure staging. The device's bytes went to a CPU
tensor, then into this rank's shared-memory segment; the peer's bytes
came out of its segment into a CPU tensor, then to the device. And each
message cost several store round trips (posting its name and size,
waiting for the peers', acknowledging them), each a TCP request to rank
0's store.

## Step 1: copies straight to and from the segments

`allgather_with(nbytes, fill, use)` on the transports. On the
shared-memory transport `fill(buf)` is handed a view of this rank's
segment, and `read_after` copies the device's mapping straight into it;
`use(q, bytes)` is handed a view of rank q's segment (valid only during
the call), and `write_after` copies from it straight into the receive
buffer. The Gloo transport keeps its staging buffers behind the same
call.

## Step 2: control words in shared memory

Each rank has a small control segment of its own, `tvk{tag}_{rank}_c`,
of int64 words: 0 the sequence number + 1 of its last message, 1 the
message's size, 2 its data segment's generation (0: no message), and
3 + p rank p's acknowledgement of it. A rank posts by writing the size
and generation, then storing the sequence word with release ordering;
a reader waits for the word with acquire ordering, reads the size and
generation (and so the segment's name), reads the data, then stores its
acknowledgement with release ordering. Before posting the next message a
rank waits for every acknowledgement of the last one, so it never
overwrites a segment a peer is still reading.

- **Atomics.** `_native.shm_store_release(ptr, value)` and
  `shm_wait_acquire(ptr, value, timeout_s)` are `AtomicU64` stores and
  loads with Release and Acquire ordering on the mapped words (8-byte
  aligned; the mapping is shared between processes on the same host, where
  these atomics are address-free). The wait polls, then sleeps, growing to
  100 µs, and releases the GIL.
- **A peer that dies or stops.** The wait gives up after the group's
  timeout and raises `RuntimeError` naming the rank and message ("rank 1
  did not post message 12 within 6 s (did a rank exit or stop?)"); it
  never spins for ever.
- **Fallback.** The store signalling stays for the Gloo transport and
  with `TORCH_VK_DIST_SHM_FLAGS=0`. Rank 0 decides which one at set-up and
  puts it in the store, so all ranks agree.

## Checks

`tests/python/test_distributed.py` with two new cases, over both
signalling modes: a rank 2 s late to an all-reduce is waited for, and a
rank that exits before it makes the other's all-reduce raise within the
timeout. With validation on, three runs each on the lab's llvmpipe and
HD 530: all passed, no validation messages. DDP stays bit for bit equal
to one process.

## Time

HD 530, two ranks sharing the GPU, M255's model, medians of 8 steps, two
runs each, the three versions alternating:

| | M258 | step 1 | steps 1 and 2 |
|---|--:|--:|--:|
| DDP step, communication thread | 186.4, 186.6 ms | 173.9, 169.9 ms | 156.1, 160.0 ms |
| DDP step, synchronous | 209.5, 208.0 ms | 177.1, 176.2 ms | 169.6, 168.9 ms |
| all-reduces alone | 43.2 to 44.3 ms | 28.4 to 30.0 ms | 27.8 to 31.0 ms |

About 15 % off the step with the communication thread and 19 % off the
synchronous one. As in M258, both ranks share one GPU here, so these say
more about host overhead than about two GPUs.

## Three and four processes: stage 3 measured, deferred

M253's stage 3, a reduce-scatter then an all-gather for W >= 3 (each rank
sums only its 1/W chunk, in rank order, then the chunks are gathered),
was measured before being built. HD 530, this note's host path, one
4 MiB float32 bucket per synchronous all-reduce, 20 calls, two runs, all
ranks sharing the one GPU, per call in ms, mean over ranks:

| | W = 3 | W = 4 |
|---|--:|--:|
| all-reduce (median) | 6.2, 6.9 | 12.0, 13.2 |
| device to host | 0.77, 0.89 | 1.23, 1.42 |
| host to device (W - 1 whole buckets) | 1.64, 1.77 | 3.16, 3.68 |
| exchange, other than copies and waits | about 0.4 | about 0.8 |
| waiting for peers | 1.5, 1.4 | 1.6, 1.6 |
| the W - 1 adds, whole bucket (all ranks at once) | 2.8, 3.0 | 5.3, 5.2 |
| the W - 1 adds, a 1/W chunk | 1.22, 1.27 | 0.85, 0.84 |
| a device round trip | 0.14, 0.24 | 0.26, 0.21 |

The reduce-scatter saves the host-to-device copies of (W - 1) -
2(W - 1)/W buckets and the difference between the two rows of adds. It
costs a device round trip, a device-to-host copy of the summed chunk, and
a second exchange. Net: 0.8 to 1.4 ms of 6.5 at W = 3 (12 to 21 %), about
4.4 of 12.5 at W = 4 (about 35 %).

Most of that saving is the adds, and the adds are slow here only
because W ranks queue W(W - 1) whole-bucket adds on one shared GPU. On
separate GPUs each rank's adds take about 1/W as long, and at W = 3 the
gain is close to nothing. So stage 3 waits for a host with several GPUs
to measure on.
