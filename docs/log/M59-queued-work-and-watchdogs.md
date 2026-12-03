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

(The branch's design: estimated time queued, `TORCH_VK_MAX_QUEUED_MS`,
default 500 ms; submissions in flight, `TORCH_VK_MAX_IN_FLIGHT`, default 16,
2 on Intel under Linux; measure-first on Intel under Linux. To be completed
with the measurements.)

## Measurements

(To come: per-kernel times on the AMD iGPU; `benchmarks/eager_queue.py`
before and after on the AMD iGPU and the L40S; the long-submission tests,
capped.)
