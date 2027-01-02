# M266: a fast-memory cliff on an AMD integrated GPU

A note, with no code change. On the Radeon 680M (RDNA2, integrated, under
Windows), whole training steps ran 3 to 8 times slower in the evening than the
same build had run in the morning, while small kernels timed alone looked
normal. The cause was the memory the driver gave out, not torch-vulkan: past a
certain amount held by the process, every new buffer ran about four times
slower. This note records what was measured, what is only a guess, and how to
check for it before trusting a timing on such a GPU.

## What was measured

All runs were quiet runs (no build running, CPU under 20% busy), one process at
a time, batch 8 at 224².

**The same build, morning and evening.** This morning's build timed a
MobileNetV2 float32 training step at 104.8 ms. Rebuilt from the same commit
and run again in the evening, alternating with the current build:

| build | float32 step, two runs | memory held |
|---|--:|--:|
| the morning's | 798.3, 798.4 ms | 704 MB in 11 blocks |
| current (with M265's route) | 614.0, 612.5 ms | 704 MB in 11 blocks |

Both builds hold the same memory, so nothing merged in between raised the
peak. What changed is how fast that memory is.

**Every op slowed, not one route.** A per-op replay of the evening's step put
every category 3 to 10 times below the morning's, element-wise ops included:
ReLU's forward at 6.0 GB/s against 46.6, batch norm's backward at 3.1 GB/s
against 34.1.

**Speed depends on what the process holds.** The probe holds 32 MB tensors one
after another and times an 8 MB copy into the newest one:

```python
src = torch.zeros(2 << 20, device="vk")           # 8 MB of float32
held = []
while len(held) < 16:
    held.append(torch.empty(8 << 20, device="vk"))  # 32 MB more held
    dst = held[-1][: src.numel()]
    torch_vulkan.synchronize(); t = time.perf_counter()
    for _ in range(10): dst.copy_(src)
    torch_vulkan.synchronize()
    print(32 * len(held), "MB held:", 2 * 8 * 10 / (time.perf_counter() - t) / 1e3, "GB/s")
```

In the evening, twice, 40 minutes apart:

| memory held | copy into the newest tensor |
|---|--:|
| up to 160 MB (three 64 MB blocks) | about 61 GB/s |
| 192 MB and beyond, to 1.3 GB | about 14 GB/s |

An earlier, similar test that evening stayed fast to about 370 MB of tensors,
so the fast amount was shrinking over the evening. ReLU and copy on
freshly allocated tensors fell from about 62 GB/s to 6 GB/s once the process
held a few hundred MB. A 16 MB tensor allocated after a 128 MB one was as slow
as the large one.

**The memory type does not matter.** Tensors normally go in memory that is
device-local and host-visible. With `TORCH_VK_UNMAPPED=1` they go in
device-local memory that the host does not see, and the cliff was the same. So
no choice among the device's Vulkan memory types avoids it.

**What the system reports.** Vulkan reports a device-local heap of 7.9 GiB on
this GPU, while Windows reports 512 MB of dedicated memory: the carve-out set
aside for the GPU at boot. No process showed large dedicated-memory use in
Windows' GPU counters at the time.

## What is a guess

- That the fast memory is the 512 MB carve-out and the rest of the
  device-local heap is ordinary system memory, which this GPU reaches about
  four times slower. It fits the numbers, but the driver does not report which
  memory a buffer got.
- That the driver lost the use of part of the carve-out during the day, for
  example in the resets after the day's device losses. The slowdown was
  already present before the evening's loss and after the early morning's, but
  nothing measured ties it to either.
- That a restart restores the full carve-out. To be checked with the probe
  above after one.

## What this means

- The allocator cannot fix this: the fast memory is not there to be chosen, in
  any memory type. An APU with a small carve-out runs a training step at full
  speed only while the step fits in it. A larger carve-out, set in the
  firmware (often called the "UMA frame buffer size"), would raise the limit.
- Timings of large workloads on an integrated GPU are comparable only when the
  probe gives the same fast amount before each run. Small kernels timed in a
  fresh process are unaffected while they fit.
- M265's comparison of whole steps waits for a restart. In the degraded state
  its route was still 23% faster on the step (614 against 798 ms), but that is
  not a fair measurement of it.

## After a restart

A restart brought the speed back. The probe copied at 54-64 GB/s with up to
768 MB held, past the 512 MB carve-out, so the first guess above is wrong as
stated: after the restart the fast memory is not limited to the carve-out,
and what shrank in the evening was not the carve-out alone. The same
morning's build ran MobileNetV2's float32 step in 108.0 and 108.1 ms again
(104.8 that morning), holding the same 704 MB. Another device loss an hour
after the restart did not shrink it: the probe gave 59-62 GB/s to 768 MB
just after, and again 10 minutes later. What shrank the fast memory during
the day is still unknown; the probe before a large timing remains the check.
