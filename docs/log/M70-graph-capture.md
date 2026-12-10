# M70: graph capture and replay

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
capture mode. In capture mode, commands go into secondary command buffers,
allocated fresh and begun with `SIMULTANEOUS_USE`, so that one graph can be
executed several times in one batch or while an earlier replay still runs.
When one fills (256 commands, as a batch), or the capture ends, it is closed
and kept, not submitted. Pacing (M59) is off while capturing: there are no
timestamp queries and no isolated submissions. Instead the capture adds up
its kernels' estimated GPU times, from the cost table eager runs fill, and
notes the kernels not timed yet, so a replay can count toward the bounds.

**Barriers.** Inside the graph, the stream's usual barrier tracking applies,
starting from a clean slate: the captured step has the barriers eager mode
would give it if nothing came before. The capture also merges every
command's declared accesses into one list (or gives up, if a command was
undeclared or the list passes `MAX_UNSYNCED` ranges). When the capture ends,
the stream's tracking state from before it is restored: nothing captured has
run.

**Replay.** A replay is one command of the batch being recorded:
`vkCmdExecuteCommands` of the graph's secondary command buffers, placed by
the tracker like any other command, with the merged accesses as its
declaration. So a barrier goes before it only where the graph touches
memory that commands since the last barrier wrote, or writes memory they
read; after it, the graph's accesses are pending for the commands that
follow. Replays and eager commands share batches: a loop of replays costs
one submission per batch, not one per replay. The graph's estimated GPU
time, commands and workgroups count toward the batch's bounds and the
queue's back-pressure as its kernels would, so a batch of replays still
stays under the time bound per submission (TORCH_VK_MAX_BATCH_MS).

A first version submitted each replay's (primary) command buffers on their
own, with a full barrier at the start and the host barrier at the end. On
the L40S that made a replay of a two-kernel graph cost about 40 us against
about 33 us for the same kernels eagerly (the eager loop put several steps
in one submission), and lost the overlap between consecutive steps' kernels
that the tracked barriers allow, so a two-layer LSTM step at hidden size
1024 took 0.44 ms replayed against 0.23 ms eagerly.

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
- **A graph is not split.** A batch of replays is bounded like any batch,
  but one graph's commands always run in one submission: a graph longer
  than a driver's watchdog (i915's 20 s, Windows' 2 s) would be cancelled.
  Steps worth capturing are far shorter.
- **One stream.** vk has one queue, so there is no capture on a side stream
  and no graph pools shared between graphs.

## Tests

`tests/python/test_graphs.py`: replays with new inputs against CPU eager
(an LSTM cell, a recurrence carried through replays, forward and backward
with gradient updates), the graph's memory surviving eager allocations
between replays, every way of waiting during a capture raising and leaving
the stream usable, the random-number warning, and capturing again after
`reset()`.
