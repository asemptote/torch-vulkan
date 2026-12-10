# Queued work and GPU watchdogs (M59)

Two problems with how much work the stream sends ahead of the GPU (#100,
#88):

- **Queued too far.** An eager loop that never reads a result records and
  submits as fast as the host can, however far behind the GPU is: minutes
  of work can queue up, the next synchronise waits for all of it, and the
  host and driver memory the queued command buffers hold grows. Only Intel
  under Linux had a bound (2 submissions in flight, M34).
- **One submission too long.** A GPU watchdog resets a device whose work
  runs too long, and the batching sent each eager loop's work as long
  submissions: up to 256 commands, with no limit on their workgroups except
  on Intel GPUs (8192). On the AMD desktop (RDNA2 iGPU, Windows 11, driver
  26.1.1) `test_long_submissions.py` against `main` sent 20 float32
  products of 4096² as one submission; Windows reset the GPU (TDR,
  bugcheck 0x141), the driver failed to recover, and the whole machine
  reset, twice. (Those tests now run on Windows only with submissions
  capped: #155.)

## GPU watchdogs

| platform | default limit | what it measures |
|---|---|---|
| Windows (WDDM), every vendor | 2 s (`TdrDelay`) | a GPU task that neither completes nor is preempted within it. A GPU that preempts compute only between submissions (DMA granularity: dxdiag's "Compute Preemption: DMA", as on the AMD iGPU) must finish each whole submission within it |
| Linux amdgpu | 2 s for all queues in the latest docs (7.x); 10 s in 6.17; 10 s, compute 60 s in 6.13 (`lockup_timeout`) | a job not finished |
| Linux i915 | 20 s (`DRM_I915_REQUEST_TIMEOUT`); preemption 640 ms, compute 7.5 s | a request not finished since submission, queue time included |
| Linux xe | 5 s, fixed in the driver (`job_timeout_ms`, sysfs) | a job not finished |
| Linux panfrost (Mali Bifrost and older) | 0.5 s (`JOB_TIMEOUT_MS`) | a job not finished |
| Linux panthor (Mali Valhall CSF) | 5 s (`JOB_TIMEOUT_MS`), per queue | a queue making no progress |
| NVIDIA under Linux | none without a display; with an X screen the "Interactive" watchdog (a few seconds: forum reports, not documented) | |
| Metal (macOS) | exists, length undocumented (`MTLCommandBufferError.timeout`) | |

Sources: Microsoft's [timeout detection and recovery](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery)
and [TDR registry keys](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys);
the kernel's amdgpu [module parameters](https://docs.kernel.org/gpu/amdgpu/module-parameters.html)
([6.17](https://docs.kernel.org/6.17/gpu/amdgpu/module-parameters.html),
[6.13](https://docs.kernel.org/6.13/gpu/amdgpu/module-parameters.html)),
`drivers/gpu/drm/i915/Kconfig.profile`, `drivers/gpu/drm/xe/xe_hw_engine.c`,
`drivers/gpu/drm/panfrost/panfrost_job.c` and
`drivers/gpu/drm/panthor/panthor_sched.c` (master, December 2026).

So a limit of 2 s or less is now common, on Windows for every vendor and on
Linux for AMD and older Mali; only NVIDIA without a display has none.

Other compute stacks mostly leave it to the user (keep kernels short, raise
`TdrDelay`, run headless); D3D12 can disable the timeout per queue
(`D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT`), Vulkan cannot. llama.cpp's
Vulkan backend submits a model's graph in pieces of a number of nodes, and
a large submission on a slow AMD iGPU tripped amdgpu's watchdog there too
(ggml-org/llama.cpp#21724), fixed by smaller submissions.

## Bounding each submission

`crates/vkcore/src/pacing.rs`. Every kernel class (pipeline and workgroup
count, rounded up to a power of two) is timed with timestamp queries at its
1st, 2nd, 4th, ... 256th dispatch, then every 256th, and its estimated time
per workgroup kept (a measurement above the estimate replaces it, one below
moves it halfway). Then:

- **A time limit per submission, always.** A batch is submitted once its
  estimated time reaches `TORCH_VK_MAX_BATCH_MS` (default 200 ms, ten times
  under Windows' limit), or a quarter of the queue bound if less, whether
  the queue is bounded or not.
- **Untimed work alone.** A kernel whose class has not been timed yet goes
  in a submission of its own: the batch before it is submitted first, and it
  right after (`TORCH_VK_ISOLATE_UNTIMED`, on by default). Work of unknown
  cost thus never shares a submission, and the first runs of a large sort or
  product, before anything is known of their cost, are cut kernel by kernel.
- **No timestamps, a workgroup cap.** On a GPU whose queue has no timestamp
  queries the time limit cannot act, so batches are cut at 8192 workgroups
  there too, as on Intel GPUs.
- **A single dispatch cannot be cut.** The stream reports, once per kernel,
  a dispatch measured at 500 ms or more; splitting one (as matrix products
  already can be, M52) is the op's job.

## Bounding the queue

Before submitting a batch the stream waits while the work already
submitted and unfinished is too much, by two measures:

- **estimated GPU time** (`TORCH_VK_MAX_QUEUED_MS`, default 500 ms): the
  estimates of the submissions in flight plus the batch about to go (the
  oldest counted in full, though it may be half done; a batch goes at once
  when nothing is in flight, however long);
- **submissions** (`TORCH_VK_MAX_IN_FLIGHT`, default 16; 2 on Intel under
  Linux, M34): bounds the command buffers, and the host and driver memory
  they hold, whatever the estimates say.

On Intel GPUs under Linux, where i915's 20 s counts queued time too, a
kernel of unknown cost is also submitted only once earlier such batches
have finished (measure-first, `TORCH_VK_MEASURE_FIRST`).

## Measurements

On the AMD iGPU (Windows 11, driver 26.1.1):

- one float32 product of 4096² takes 200 ms (4096 workgroups, 0.69
  TFLOP/s); a pass of a float64 sort of 2^24 about 5 ms (16,384
  workgroups), so about 40 ms at 2^27. `test_many_queued_matmuls`' 20
  products are 4 s of work: as one submission (`main`), past the watchdog;
- `test_long_submissions.py`, one test at a time, on this branch: the
  products (6.6 s), the float64 sort of 2^27 (42 s) and two queued sorts
  (70 s) pass with the defaults alone, and with `TORCH_VK_MAX_BATCH_GROUPS`
  at 8192 too. (#155 skips them on Windows unless that cap is set.)

`benchmarks/eager_queue.py --seconds 10` on the AMD iGPU, `main` against
this branch (both with `TORCH_VK_MAX_BATCH_GROUPS=8192`, so that `main`'s
submissions stayed short):

| case | per op | final sync | sync mid-loop | peak memory |
|---|---|---|---|---|
| small element-wise ops, 2^16 values | 11.7 → 11.3 µs | 0.65 → 0.00 s | 0.55 → 0.00 s | 831 → 0 MB |
| 1024² float32 products | 3108 → 3096 µs | 5.21 → 0.46 s | 4.99 → 0.57 s | 0 → 0 MB |
| MLP training step | 24.1 → 24.1 ms | 3.23 → 0.00 s | 3.10 → 0.00 s | 565 → 0.3 MB |

The same throughput, a synchronise that waits for half a second of work at
most rather than seconds, and no host memory held by queued work. The
products case reaches the queue bound (500 ms estimated, 5 submissions in
flight); the small ops and training steps reach the 16 submissions in
flight first.

On the Intel HD 530 under Linux (Mesa 26.0.8 ANV, i915), where `main`
already kept 2 submissions in flight (M34):

- `tests/python` with the branch's defaults: 2111 passed, 25 skipped.
- `test_long_submissions.py` with the branch's defaults, one test per
  process: the 20 queued products (29.9 s), the float64 sort of 2^27
  (30.9 s) and two queued sorts (45.6 s) pass, with nothing cancelled.
  `test_cancellation_is_reported` needs one submission past i915's 20 s, so
  it now turns off the time limit, untimed kernels alone and measure-first
  as well as the workgroup cap (with the time limit on, the sort went in
  shorter submissions and nothing was cancelled); i915 then cancels it at
  21.5 s and the stream raises.
- One pass of that float64 sort (`sort_k64`, 65,535 workgroups) takes
  2.4 s as a single dispatch, which the stream reports. It is under i915's
  20 s but over Windows' 2 s: on an Intel GPU this slow under Windows,
  that sort needs its passes split (the op's job, as above).
- `benchmarks/eager_queue.py --seconds 10`, `main` against this branch,
  each with its defaults, two rounds alternating (ranges over the rounds):

| case | per op | final sync | sync mid-loop | peak memory |
|---|---|---|---|---|
| small element-wise ops, 2^16 values | 36.1 → 36.1–36.2 µs | 0.00 → 0.00 s | 0.00 → 0.00 s | 0 → 0 MB |
| 512² float32 products | 3000 → 2999 µs | 1.04 → 0.31–0.34 s | 1.04–1.05 → 0.25–0.37 s | 0 → 0 MB |
| MLP training step | 97.5 → 97.6 ms | 0.00 → 0.00 s | 0.00 → 0.00 s | 0.0–0.1 → 0.0–0.2 MB |

The same throughput. With 2 in flight, `main` already held no host
memory here. The products' synchronise waited for about a second of work,
and now waits for about a quarter of a second: two submissions of at most
125 ms each (a quarter of the 500 ms queue bound), 0.26 s estimated queued
at most.

Not yet measured: NVIDIA (the L40S) and Mali.
