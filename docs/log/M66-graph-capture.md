# M66: graph capture and replay

Issue #78. A training or inference step with fixed shapes records the same
kernels, with the same buffers, every time it runs. In eager mode each of
those dispatches costs host time: the aten call, the dispatcher, descriptor
set-up and command recording, a few microseconds each. A small model's step
can be hundreds of dispatches whose GPU work is shorter than their recording.
CUDA's answer is graphs: record the step once, then submit the recording.
This milestone adds the same thing for vk.

## The API

```python
g = torch_vulkan.VkGraph()          # also torch.vk.VkGraph
model(static_x)                     # warm up eagerly first
with torch_vulkan.graph(g):
    static_y = model(static_x)
for x in batches:
    static_x.copy_(x)               # update inputs in place
    g.replay()                      # the whole step, one submission
    use(static_y)
```

It mirrors `torch.cuda.CUDAGraph` and `torch.cuda.graph`, so code written for
CUDA graphs ports by changing the names. `is_current_stream_capturing()`
answers whether a capture is under way.

## How it works

**Recording.** `begin_capture` flushes the stream, then switches it into
capture mode. In capture mode, command buffers come from the pool fresh
(never from the recycled spares) and begin with `SIMULTANEOUS_USE`, so the
same buffers can be submitted again while an earlier replay is still running.
When a batch fills, or the capture ends, its command buffer is closed and
kept, not submitted. Pacing (M59) is off while capturing: there are no
timestamp queries and no isolated submissions, since none of it would mean
anything when the buffers are replayed later.

**Barriers at the edges.** Inside the graph, the stream's usual barrier
tracking applies, so the captured step has exactly the barriers eager mode
would have. At the edges nothing is known: the first command buffer starts
with a full compute-and-transfer barrier, so a replay waits for whatever ran
before it, and every captured command buffer ends with the same host barrier
a normal batch ends with. After a capture or a replay, the stream treats the
previous work as foreign: the next eager command gets a full barrier.

**Replay.** All of a graph's command buffers go in one `vkQueueSubmit`,
signalling the stream's timeline semaphore like any batch, so `synchronize`,
`.cpu()` and the error word work unchanged after it. The submission is
tracked like a batch but is never recycled: the graph's command buffers are
freed only when the graph is released.

**Memory.** A captured kernel writes the same addresses on every replay. If
memory the capture allocated went back to the pool when its tensor was freed,
eager work could take it, and the next replay would overwrite that work. So
every allocation made while capturing is pinned to the graph. Freeing a
pinned allocation moves it to the graph's held list instead of the free
lists; `VkGraph.reset()` (or the graph being garbage-collected) waits for the
last replay and returns it all. Temporaries freed during the capture are
therefore never reused by later eager work, as with CUDA graphs' private
memory pools.

**Waiting is an error.** A capture records work without running it, so
anything that needs results, `.item()`, `.cpu()`, a host-to-device copy or
`synchronize`, cannot work. The stream refuses to synchronise while
capturing, with an error that says so, and `torch_vulkan.graph` abandons the
capture when the block raises. The device error word is created before the
capture starts, because creating it needs a synchronise.

## Limitations

- **Random numbers repeat.** Random kernels take their seed and offset as
  push constants when they are recorded, so every replay draws the same
  numbers. `capture_end` warns when the generator moved during the capture.
  CUDA graphs solve this by reading the offset from device memory; that is
  the next step here (dropout in captured training steps needs it).
- **Inputs must stay put.** Replays read the captured tensors' memory: keep
  them alive and update them in place.
- **No data-dependent shapes or host round trips** inside the capture, as
  with CUDA graphs.
- **One submission per replay.** A graph longer than a driver's watchdog
  (i915's 20 s) would be cancelled. Steps worth capturing are short, but
  M59's per-submission bound does not split a replay.
- **One stream.** vk has one queue, so there is no capture on a side stream
  and no graph pools shared between graphs.

## Tests

`tests/python/test_graphs.py`: replays with new inputs against CPU eager
(an LSTM cell, a recurrence carried through replays, forward and backward
with gradient updates), the graph's memory surviving eager allocations
between replays, every way of waiting during a capture raising and leaving
the stream usable, the random-number warning, and capturing again after
`reset()`.
