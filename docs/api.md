# API reference

torch-vulkan adds a PyTorch device, `"vk"`. Tensors and modules move to it as
to any other device (`x.to("vk")`, `model.to("vk")`, `torch.zeros(3,
device="vk")`), and ops on `"vk"` tensors run as Vulkan compute kernels. This
page lists what the package adds on top of that.

## The `torch_vulkan` module

Importing `torch_vulkan` registers the device. It also registers
`torch.vk`, PyTorch's device-module interface for the backend (the same
functions, reached as `torch.vk.synchronize()` and so on), and the
`Tensor.vk()` method. A Termux build (a release's Android wheel, or
`tools/build-termux.sh`) records the PyTorch it was compiled against, and
importing it under any other PyTorch version raises an `ImportError` (after
a `python-torch` upgrade, install the matching build or rebuild).

| Function | Returns / does |
|---|---|
| `__version__` | The installed package's version, e.g. `"0.2.0"`. |
| `is_available()` | `True` if a Vulkan device that torch-vulkan can use was found. |
| `device_count()` | The devices `"vk:0"`, `"vk:1"`, ...: `1`, or the entries of `TORCH_VK_DEVICE` (`TORCH_VK_DEVICE=0,1` for two); `0` without a device. See [Several devices](#several-devices). |
| `current_device()`, `set_device(d)`, `device(d)` | This thread's current device's index (where tensors created on `"vk"` without an index go), making `d` current, and a context manager that makes `d` current inside it, as `torch.cuda`'s. `d`: an index, `"vk:i"` or a `torch.device`. |
| `device_name(device=None)` | The device's name, e.g. `"Intel(R) UHD Graphics 620"`. |
| `physical_devices()` | Every Vulkan device the loader finds, as `(name, kind)` pairs in its order, kind `"discrete"`, `"integrated"`, `"virtual"`, `"cpu"` or `"other"`, without starting torch-vulkan's device. `TORCH_VK_DEVICE` chooses among them. |
| `synchronize(device=None)` | Waits until the queued GPU work of `device`, or of every device (`None`), has finished. Reading a value back (`.item()`, `.cpu()`) synchronises by itself. |
| `memory_stats(device=None)` | `{"allocated_bytes", "reserved_bytes", "blocks", "unmapped_bytes"}`: memory held by live tensors, memory held by the caching allocator in total, the number of device memory blocks, and how much of the reserved memory is device memory the host does not map (see [Device memory](#device-memory)). |
| `empty_cache()` | Returns cached, unused device memory to the driver (every device's). |
| `fallback_counts()` | `{op: count}` of aten ops that ran on the CPU instead of the GPU since the process started; an op whose CPU call only raised an error appears as `"op (raised)"`, and one refused with the CPU fallback off as `"op (refused)"`. Empty in normal use. |
| `set_cpu_fallback(enabled)` | Lets ops with no Vulkan kernel for their arguments run on the CPU (`True`) or makes them raise `NotImplementedError` (`False`, the default), for the whole process. See [The CPU fallback](#the-cpu-fallback). |
| `cpu_fallback_enabled()` | Whether the CPU fallback is on. |
| `manual_seed(seed)` | Seeds the `"vk"` random generator. `torch.manual_seed` seeds it too. |
| `seed()` | Seeds the `"vk"` generator nondeterministically and returns the seed. |
| `initial_seed()` | The seed the generator started from. |
| `get_rng_state(device="vk")` / `set_rng_state(state, device="vk")` | The generator's state (seed and offset) as a `uint8` tensor, and restoring it. |
| `set_fp16_arithmetic(enabled)` / `get_fp16_arithmetic()` | Lets float16 matrix products and convolutions multiply and add in float16 instead of float32 (off by default; see [float16 arithmetic](#float16-arithmetic)). Applies to calls made after it. |
| `VkGraph()`, `graph(g)` | Captures a fixed-shape step once and replays it as one command, like `torch.cuda.CUDAGraph` and `torch.cuda.graph`; see [Graphs](#graphs). |
| `is_current_stream_capturing()` | Whether a graph capture is in progress. |

`torch.accelerator`'s memory functions work for `"vk"` too:
`memory_allocated()`, `memory_reserved()`, `max_memory_allocated()` (the
most bytes live tensors held at once since the start or the last
`reset_peak_memory_stats()`) and `empty_cache()`.

Random numbers come from a Philox generator on the GPU. They are
deterministic for a given seed, but not the same numbers as the CPU's
generator.

## Several devices

`TORCH_VK_DEVICE` with a comma-separated list gives one device for each
entry, `"vk:0"`, `"vk:1"`, ... in its order:

```python
# TORCH_VK_DEVICE=0,1 python train.py   (indices into physical_devices())
x = torch.randn(1024, 1024, device="vk:1")
y = (x @ x).to("vk:0")              # copies between devices go through the host
with torch.vk.device(1):
    z = torch.ones(3, device="vk")  # on vk:1
```

Each device has its own memory pool, queue and kernels. An op runs on the
device of its tensors, and tensors on two devices in one op are an error,
as on CUDA, except in copies. Tensors created on `"vk"` without an index
go to the current device, `vk:0` unless `set_device` or `device` says
otherwise (per thread). The random generator is shared by the devices.
Listing one GPU twice (`TORCH_VK_DEVICE=0,0`) gives two Vulkan devices on
it, which is how the tests check several devices on a machine with one.
Copies between devices go through the host's memory; `DataParallel` is
not supported. For training on several devices, use one process per device
and `DistributedDataParallel` (below).

## Training on several devices: `torch.distributed`

`import torch_vulkan` registers a `torch.distributed` backend, `"vk"`, for
one process per device, as NCCL is used with CUDA:

```python
# TORCH_VK_DEVICE=0,1 torchrun --nproc-per-node 2 train.py
import os, torch, torch.distributed as dist, torch_vulkan
torch.vk.set_device(int(os.environ["LOCAL_RANK"]))   # this process's device
dist.init_process_group("vk")
model = torch.nn.parallel.DistributedDataParallel(model.to("vk"))
```

Every sum, product, minimum, maximum or average of vk tensors is computed
on the device by torch-vulkan's kernels, adding the ranks' values in rank
order 0, 1, 2, ... on every rank: every rank gets the same bits, the bits
one device gets by adding the same tensors in that order. float16 and
bfloat16 accumulate in float32 and round once. Host memory only carries
bytes between processes: shared memory when every rank is on one machine,
Gloo's byte-moving collectives otherwise (`TORCH_VK_DIST_TRANSPORT=shm` or
`gloo` chooses). CPU tensors in the same group go to Gloo.

All-reduce, broadcast, all-gather (list and tensor forms), reduce,
reduce-scatter (both forms), gather, scatter and barrier are supported, with
the reduce ops `SUM`, `AVG`, `PRODUCT`, `MIN`, `MAX`, `BAND`, `BOR` and
`BXOR`; `PREMUL_SUM`, all-to-all, and `send`/`recv` of vk tensors are not yet.
Collectives on vk tensors run on a communication thread: each returns at
once (DDP's backward goes on while its gradients travel), and its `wait()`
returns once the result is queued on the device, so that work queued after
it sees the result (`TORCH_VK_DIST_ASYNC=0` runs them on the calling
thread instead; docs/log/M254, M255). Several processes may share one
device, which is how the tests run.

## Device memory

Tensors are sub-allocated from blocks of device memory (64 MiB, or one
block for a larger tensor) that a caching allocator keeps for reuse, as
CUDA's does; `empty_cache()` returns unused blocks to the driver.

- First, blocks are memory the host maps (host-visible and, where the GPU
  has it, device-local), so that `.cpu()`, `.item()` and copies from the
  CPU read and write it directly. On integrated GPUs that is all of the
  memory. On discrete GPUs it is the part the host reaches over PCIe,
  which drivers limit: 256 MiB without resizable BAR, 19 GiB of the L40S's
  45 GiB and 34.5 GiB of the H100 NVL's 94 GiB (NVIDIA driver 615).
- Past that limit, new blocks are device memory the host does not map
  (`memory_stats()["unmapped_bytes"]`): kernels use it as any other, and
  the host reads and writes it through copies to and from host memory
  (64 MiB at a time). Those reads and writes cost a copy more; nothing else
  changes.
- When the driver refuses a block, cached unused blocks are released and
  the block is tried again; when that fails too, the error names the
  request, what the allocator holds and why each kind of memory refused.
- One tensor's storage is one Vulkan buffer, so it can be at most the
  device's `maxBufferSize` (1 TiB on NVIDIA's drivers); larger requests are
  refused with an error naming both. Past `maxMemoryAllocationSize` (4 GiB
  on some older drivers) an allocation is still tried, and its error names
  that limit if it fails.

## Queued work

Ops on `"vk"` tensors are queued and return at once, as on CUDA: the host
records kernels into batches and submits them, and only a read of a value
(`.item()`, `.cpu()`) or `synchronize()` waits for the GPU. So that a loop
that never reads anything back does not queue minutes of work (which the
next read would wait for, holding the memory its batches use meanwhile),
the host waits before submitting a batch while the work already queued is
too much:

- more than about 0.5 s of GPU time, as estimated from earlier runs of the
  same kernels on similar sizes, timed on the GPU with timestamp queries
  (`TORCH_VK_MAX_QUEUED_MS`);
- or 16 batches (2 on Intel GPUs under Linux) (`TORCH_VK_MAX_IN_FLIGHT`).

A batch goes at once when nothing else is queued, however long it is. On
Intel GPUs under Linux, where the kernel driver cancels GPU work still
unfinished 20 s after it was submitted, a kernel not yet timed is also
submitted on its own, once earlier untimed kernels have finished
(`TORCH_VK_MEASURE_FIRST`); a batch the driver cancelled anyway (a single
kernel running for 20 s) is detected and raises an error, and every later
call fails as on a lost device. The variables are developer switches
(below); the defaults cost no measurable throughput (docs/log/M59).

## Graphs

A step that runs the same kernels on tensors of the same shapes every time
(an RNN's time step, a decoder's per-token step, a training step) can be
captured once and replayed, as with CUDA graphs: a replay submits the
recorded commands again, without the host's per-kernel cost.

```python
g = torch.vk.VkGraph()
step(static_x)                  # warm up eagerly first
with torch.vk.graph(g):
    static_y = step(static_x)
for x in inputs:
    static_x.copy_(x)           # update inputs in place
    g.replay()                  # static_y now holds step(x)
```

- Replays read and write the memory the capture used: keep inputs and
  outputs alive and update inputs in place. Memory allocated during the
  capture stays the graph's until `g.reset()` (or the graph is freed).
- Nothing inside the capture may wait for the GPU: `.item()`, `.cpu()`,
  copies from the CPU, ops with data-dependent output shapes and
  `synchronize()` raise, and the capture is abandoned.
- Random ops repeat the same numbers on every replay; a warning says so.
- A graph's commands always run in one submission: keep a graph well under
  a second of GPU time (Windows cancels a submission after 2 s).

Design and limitations: docs/log/M80.

## Dtypes

- float32, float64, complex64 and complex128 are computed natively; float64
  and complex128 need a GPU with `shaderFloat64`, and on one without it,
  creating such a tensor raises `TypeError` (as on Apple's MPS).
- float16 and bfloat16 are computed in float32 and rounded once (matrix
  products on tensor cores where the GPU has them); complex32 likewise.
  `set_fp16_arithmetic(True)` lets float16 matrix products and
  convolutions compute in float16 instead (below).
- 8- and 16-bit integers are computed in int32; int64 and the unsigned types
  are supported everywhere (int64 arithmetic is emulated with 32-bit words, so
  `shaderInt64` is not needed).
- float8 (e4m3fn, e5m2, the fnuz variants and e8m0fnu) converts exactly to
  and from the other types, as the CPU's conversions; the ops the CPU has for
  float8 (comparisons, `isnan`/`isinf`/`isfinite`, `abs`, `mul`, `where`,
  `any`/`all`) run on the GPU through float32, and `_scaled_mm` multiplies
  float8 matrices.
- Per-tensor affine quantised tensors (`quantize_per_tensor`, `dequantize`,
  `int_repr` and views) are supported; per-channel quantisation is not.

## Correctly rounded functions

These return the correctly rounded result (to nearest, ties to even) for
every input, so they agree with any correctly rounded CPU library and are
within half an ulp of the exact value; the other transcendental functions
are about 1 ulp, like the CPU's own:

- float32: `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`,
  `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`,
  `asinh`, `acosh`, `atanh`, `erf`, `erfc`, and division, `sqrt` and `rsqrt`. (float16 and bfloat16 evaluate
  these in float32 and round that result once more.)
- float64: `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sinh`,
  `cosh`, `tanh`, `erf`, and division.

Functions built from these are the CPU's formulas over vk's own ops, so
they give the same bits as composing the ops by hand: `silu`, `softplus`,
`elu`, `mish`, `gelu` (both forms), the LSTM and GRU cells and float32
`sigmoid` use the correctly rounded `exp`, `log1p`, `expm1`, `tanh` and `erf`
(docs/log/M69, M147, M148, M149, M210).

## The CPU fallback

Every op exercised by PyTorch's own test suites runs on the GPU. An op that
vk has no kernel for (with these arguments: a dtype or layout it does not
support, say) raises `NotImplementedError` naming the op, as PyTorch's MPS
backend does:

    NotImplementedError: torch_vulkan: aten::sort.values_stable has no Vulkan kernel for these arguments, and
    the CPU fallback is off. To run it on the CPU instead (slower), set TORCH_VK_CPU_FALLBACK=1 or call
    torch_vulkan.set_cpu_fallback(True). ...

With `TORCH_VK_CPU_FALLBACK=1` in the environment, or after
`torch_vulkan.set_cpu_fallback(True)`, such an op runs on the CPU instead:
its "vk" inputs are copied to the CPU and its results back, with a warning
the first time each op does so, and each call is counted in
`fallback_counts()`. Where the CPU would only raise an error for the
arguments (a dtype check, say), that error is raised either way.

`TORCH_VK_STRICT`, the switch before 0.3.0 (when the fallback was on by
default), still works but is deprecated: it warns once, at import
(`DeprecationWarning`), and will be removed in 0.4. `TORCH_VK_STRICT=1` is
the default, and `TORCH_VK_STRICT=0` turns the fallback on.
`TORCH_VK_CPU_FALLBACK` wins where both are set. `TORCH_VK_LINALG=cpu`
(below) turns the fallback on too.

Two uses of the CPU are not fallbacks and need no switch: an op's CPU call
that only raises its error (above), and, on GPUs without float64,
`torch.amp.GradScaler`'s unscaling, which takes the scale's reciprocal on a
CPU copy of the one-element scale.

## Autocast

`torch.autocast("vk", dtype=torch.float16)` (or `torch.bfloat16`; float16 is
PyTorch's default for the backend) applies the policy PyTorch uses for CUDA:
matrix products, convolutions, `linear` and the recurrent cells run in the
autocast dtype; ops that lose accuracy in 16 bits (`exp`, `log`, `pow`,
norms, losses, `softmax`, `sum`, `cumsum`, ...) run in float32; ops with
several inputs (`addcmul`, `atan2`, `dot`, `index_put`, ...) in the widest of
their dtypes. `torch.vk.get_amp_supported_dtype()` lists float16, bfloat16
and float32. Combine it with `torch.amp.GradScaler("vk")` for float16
training, as on CUDA.

## torchvision's ops

torchvision is not a dependency, but where it is installed its detection ops
`torchvision.ops.nms` (and so `batched_nms`) and `roi_align` (with its
gradient; `RoIAlign`, `MultiScaleRoIAlign`) run on `"vk"` tensors as kernels
of the package's own: nms keeps the boxes torchvision's CPU kernel keeps
(score ties in index order), and roi_align's results and gradients equal the
CPU's bit for bit. They take float32, and float64 where the device has it;
roi_align computes float16 and bfloat16 in float32, rounded once (the CPU
rejects bfloat16), and nms raises the CPU's error for them. torchvision's
other ops (`roi_pool`, `ps_roi_align`, `ps_roi_pool`, `deform_conv2d`) have
no Vulkan kernels yet: they run on the CPU with the fallback on, as any op
without one. A region's batch index outside the input's batch raises when
the device next synchronises (an `IndexError`), not at the call.

## float32 matrix products and `torch.set_float32_matmul_precision`

By default (`"highest"`) float32 matrix products are computed in float32.
On GPUs with bfloat16 cooperative matrices (tensor cores: NVIDIA's from
Ampere on, with a driver that has `VK_KHR_shader_bfloat16`),
`torch.set_float32_matmul_precision` trades precision for speed as it does
on CUDA, but with bfloat16 where CUDA uses TF32 (Vulkan has no TF32
cooperative matrices):

| Setting | float32 products on "vk" | Error of each product a b | L40S, 8192^3 |
|---|---|---|---|
| `"highest"` (default) | float32 | float32's | 17 TFLOP/s |
| `"high"` | each operand split into two bfloat16 parts, hi + lo; hi hi + hi lo + lo hi, three bfloat16 products summed in float32 | under 2^-14 \|a b\| (about 16 bits) | 49 TFLOP/s |
| `"medium"` | operands rounded to bfloat16, one bfloat16 product summed in float32 | about 2^-7 \|a b\| (8 bits) | 142 TFLOP/s |

- It applies to `mm`, `bmm`, `addmm`, `baddbmm`, `matmul`, `nn.Linear`,
  `einsum` and other ops made of those, forward and backward, and to the
  real and imaginary products of complex64 ones. Results are still the same
  from run to run.
- As on CUDA, it does not apply to convolutions, pooling and interpolation
  (written as products on "vk"), factorisations and solves, or the products
  inside quantised and sparse ops: those stay in float32.
- Matrix-vector products (one row or column) stay in float32: they are
  bound by memory, not arithmetic.
- Elsewhere (no bfloat16 cooperative matrices, `TORCH_VK_GEMM` set,
  `TORCH_VK_DISABLE=bfloat16` or `coopmat`) the setting changes nothing,
  as on a CUDA GPU without TF32.
- Infinities and NaN in the operands give the infinities and NaN of the
  float32 product; finite values beyond bfloat16's largest (3.39e38) are
  truncated, not rounded to infinity.
- The bfloat16 parts are written to temporary tensors first: 2 bytes per
  operand value for `"medium"`, 6 for `"high"`.

## float16 arithmetic

By default float16 results match the CPU's: products and sums in float32,
rounded once. `torch_vulkan.set_fp16_arithmetic(True)` (or
`TORCH_VK_FP16_ARITHMETIC=1` in the environment) lets float16 matrix
products (`mm`, `bmm`, `addmm`, `linear`, ...) and convolutions multiply and
add in float16, with packed half2 arithmetic, as PyTorch's
`torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` does for
CUDA. On GPUs with twice the float16 rate this runs them faster (on GPUs
whose kernels run 16-lane subgroups: Mali's Valhall GPUs and Intel's; elsewhere
the setting changes nothing). The cost is accuracy:

- sums are float16, so their rounding error grows with the reduction length
  (the inner dimension of a product, in channels x taps of a convolution):
  for 1408 terms (a 128-channel, 11-tap convolution) the error was 0.4% of
  the result's rms (3.6% at most), against at most 0.14% with float32 sums;
- partial sums overflow to inf past 65504, even when the final result would
  fit (scale inputs or weights down where that can happen).

bfloat16 and float32 are unaffected; so are matrix-vector products (decoding
steps), which are bound by memory bandwidth.

## Environment variables

Set them before importing `torch_vulkan`; most are read once, at first use.
For on/off flags, any value other than empty or `0` switches the flag on.

### Settings

These are the supported settings: they keep their meaning from release to
release, and a change to one is announced in the release notes.

| Variable | Effect |
|---|---|
| `TORCH_VK_CPU_FALLBACK=1` | Run an op that has no Vulkan kernel for its arguments on the CPU (with a one-time warning, counted in `fallback_counts()`) instead of raising `NotImplementedError`, the default. `0` keeps it off. See [The CPU fallback](#the-cpu-fallback). |
| `TORCH_VK_DEVICE=i` or `name` | The Vulkan device to run on: an index into `physical_devices()`, or a part of a device's name, case ignored (the first device that has it), such as `nvidia` or `llvmpipe`. A value that matches no device is an error that lists them. By default the first discrete GPU, else the first integrated one, else the first device. A comma-separated list makes several devices, `vk:0`, `vk:1`, ... in its order (`TORCH_VK_DEVICE=0,1`, `nvidia,llvmpipe`); see [Several devices](#several-devices). |
| `TORCH_VK_DIST_ASYNC=0` | Run the `"vk"` `torch.distributed` backend's collectives on the calling thread, each finished before it returns, instead of on its communication thread (`1`, the default). See [Training on several devices](#training-on-several-devices-torchdistributed). |
| `TORCH_VK_DIST_TRANSPORT=shm` or `gloo` | How the `"vk"` `torch.distributed` backend moves bytes between processes: shared memory (the default when every rank is on one machine) or Gloo (the default otherwise). See [Training on several devices](#training-on-several-devices-torchdistributed). |
| `TORCH_VK_FP16_ARITHMETIC=1` | Start with float16 arithmetic allowed (`set_fp16_arithmetic(True)`; see [float16 arithmetic](#float16-arithmetic)). |
| `TORCH_VK_CACHE_DIR=dir` | Directory for the compiled-pipeline cache (default `%LOCALAPPDATA%\torch-vulkan`, else `$XDG_CACHE_HOME/torch-vulkan`, else `~/.cache/torch-vulkan`); set but empty, nothing is kept on disk. It holds one `pipelines-<key>.bin` per build of the kernels and per GPU and driver. Files not used for 30 days, and other builds' or GPUs' files beyond 256 MB in all (least recently used first), are removed when torch-vulkan starts, as is the single `pipelines.bin` of releases up to 0.2. |
| `TORCH_VK_DISABLE=a,b,...` | Hide device features: `int64`, `float64`, `int16`, `float16`, `int8`, `storage16`, `storage8`, `denorm`, `subgroups`, `coopmat`, `bfloat16`. To work around a driver's bug in one feature, or to test a smaller GPU's code paths on a bigger one. |
| `TORCH_VK_VALIDATE=1` | Enable the Khronos validation layer with synchronisation and best-practices checks; every message is printed and counted. |
| `TORCH_VK_LINALG=cpu` | Send dense linear algebra to LAPACK on the CPU: a reference for testing and comparison, not a performance option. Turns the CPU fallback on (unless `TORCH_VK_CPU_FALLBACK=0`). |
| `TORCH_VK_STRICT=0` or `1` | Deprecated, to be removed in 0.4 (a `DeprecationWarning` at import): the switch before `TORCH_VK_CPU_FALLBACK`. `0` turns the CPU fallback on, `1` (the default) leaves it off; `TORCH_VK_CPU_FALLBACK` wins where both are set. |

### Developer and tuning switches (unstable, may change without notice)

For testing, tuning and debugging torch-vulkan itself: they choose between
kernels, override the measurements that defaults are chosen by, or trace
what the library does. Any of them may change or go in any release. The
kernels each op chooses between, and the rules that choose them, are listed
in [kernel-routes.md](kernel-routes.md).

| Variable | Kind | Effect |
|---|---|---|
| `TORCH_VK_GEMM=tiled`, `float4` or `subgroup` | kernel | The matrix-multiply kernel: `float4` is the default on Arm GPUs, `subgroup` on other GPUs with subgroup size control, `tiled` elsewhere. `float4` shares operands across subgroups where the GPU runs 16-lane subgroups (Mali's Valhall GPUs; `TORCH_VK_DISABLE=subgroups` turns that off), and there also runs float16 and bfloat16 products, computed in float32. By default float16 and bfloat16 products use cooperative matrices (tensor cores) where available; setting this variable runs them in float32 instead. |
| `TORCH_VK_CONV=im2col` or `direct` | kernel | Stride-1 convolutions: `im2col` runs them as im2col columns and a matrix product, `direct` with the direct convolution kernel (`conv4s.slang`) wherever the GPU can run it (16-lane subgroups: Intel, Mali). By default, direct wherever it runs except on Mali, where only float16 arithmetic and float16 and bfloat16 with 5 or more inner taps take it, and on Intel, where 1-D and 2-D ones with 3 inner taps and 64 or more input channels, ungrouped, take im2col (M270); im2col elsewhere and where the direct kernel does not apply. `im2col` also turns off the implicit 16-bit convolutions on cooperative matrices (`convcm.slang`, `convcmw.slang`). |
| `TORCH_VK_CONV_SEG=0` or `1` | kernel | Whether convolutions by im2col columns over a batch write their product straight into the output's [N, C, positions] layout (`gemmsg.slang`'s segmented columns) instead of a [C, N positions] product and a transposing copy. The same bits either way. By default on Intel only (M273). |
| `TORCH_VK_BCAST_BMM=0` or `1` | kernel | `bmm` with the first matrix broadcast over the batch (stride 0), as 1 x 1 convolutions' forwards and input gradients run: `1` as a batched product reading the second matrix and writing the result in place, `0` as one product of the batches side by side, which transposes the second matrix and the result. By default `1` on Intel GPUs for 48 or more columns, `0` elsewhere. The results are the same bits on the HD 530 (M244). |
| `TORCH_VK_CONV1X1_BMM=0` or `1` | kernel | 1 x 1 convolutions (stride 1, no padding, one group, 8 or more output channels) whose forward and input gradient would otherwise take the columns route: `1` as `bmm` with the weight repeated per sample, reading the input and writing the result in place, `0` not. By default on AMD GPUs from 14 x 14 positions (196), where the broadcast product does not run in place. The same bits (M265). |
| `TORCH_VK_GW_ROWS_S1=0` or `1` | kernel | 2-D weight gradients at stride 1 that would take im2col columns and one product (float32, and float16 and bfloat16 without cooperative matrices): `1` takes im2col rows and a product in the other order instead, `0` never. By default on Intel GPUs from 100 output positions, and on AMD GPUs from 100 positions with at least 128 input channels, where it was measured faster; elsewhere never (docs/log/M233). |
| `TORCH_VK_GW_ROWS_T=0` or `1` | kernel | 2-D weight gradients at stride 1 that take neither route above (so im2col columns and one product): `1` builds im2col rows instead and reads them transposed in that same product, at any size, `0` never. The same sums in the same order, so the same bits. By default on AMD GPUs from 100 output positions, where it was measured faster (docs/log/M267); elsewhere never. |
| `TORCH_VK_GWG=0` or `1`, `TORCH_VK_GWG_PER=n` | kernel | `0` turns off, `1` turns on wherever it runs (by default on AMD and Intel), the weight gradient of 2-D grouped convolutions with 9 to 32 channels a group by `gwgrp.slang` (then im2col columns and a batched product); `TORCH_VK_GWG_PER` sets the output positions each workgroup sums (default 256). For comparisons (docs/log/M194). |
| `TORCH_VK_GWG_SMALL=0` or `1` | kernel | `0` turns off, `1` turns on wherever `gwgrp` runs (by default on AMD and Intel), the weight gradient of 2-D grouped convolutions with 8 input and 8 output channels a group by `gwgrp8.slang` (then `dwconv.slang`'s direct sums). For comparisons (docs/log/M204). |
| `TORCH_VK_CONV4S_TILE=r8n1`, `r4n2` or `r4n1` | kernel | The direct convolution's tile: 8 rows × 4 columns per lane, 4 × 8, or 4 × 4 (float16 and bfloat16 storage only). The bits don't depend on the tile. By default `r4n2` on Mali, `r4n1` for float16 and bfloat16 storage on Intel, otherwise `r8n1` (8 × 8 for float16 arithmetic, which ignores this). For comparisons (docs/log/M193). |
| `TORCH_VK_CONV4S_S2=0` or `1` | kernel | Stride-2 2-D convolutions (dilation 1) by the direct convolution kernel's stride-2 variant: `0` never, `1` wherever the direct kernel runs with a tile of 4 columns a lane (not Mali). By default on Intel, grouped with at least 8 outputs a group in float32 (4 in float16 and bfloat16), and ungrouped with up to 32 input channels; otherwise im2col columns and a product. For comparisons (docs/log/M205). |
| `TORCH_VK_CONVT_EXACT=0` or `1` | kernel | Strided transposed convolutions (and so the input gradients of strided convolutions) whose kernel is not a multiple of the stride, with dilation 1 along the strided dims: `1` runs one convolution per phase with that phase's own taps, written into a strided slice of the output; `0` one convolution for all phases with each phase's taps padded to the longest (zeros included), then interleaved. By default `1` on Intel and AMD where the padded taps are at least 1.5 times the real ones (3 × 3 at stride 2) and there are at least 2^25 multiply-adds, `0` elsewhere. For comparisons (docs/log/M234, M262). |
| `TORCH_VK_CONV16=widen`, `gemmsg` or `gemmsg1x1` | kernel | float16 and bfloat16 convolutions where 16-bit products have no cooperative matrices: `gemmsg` keeps their columns, gradients and products in 16 bits on `gemmsg.slang`'s 16-bit instances wherever those run (the bits of the float32 route, rounded once), `gemmsg1x1` does so for 1 x 1 convolutions with one group only, and `widen` computes them in float32 on widened copies. By default as `gemmsg` on AMD GPUs and as `gemmsg1x1` on Intel GPUs, widened elsewhere. For comparisons (docs/log/M190, M192, M239). |
| `TORCH_VK_CONVCMW=noat`, `at` or `glast` | kernel | The weight gradient of float16 and bfloat16 convolutions on cooperative matrices (`convcmw.slang`), where it reads the output gradient channels last, 8 channels at a position in one load (AT): by default where a group's output channels are a multiple of 8 and there are fewer than 64 output positions, not a multiple of 8. `noat` never reads it so, `at` wherever a group's channels allow, and `glast` also reads an output gradient that is channels last already in place (not yet measured on any GPU). For comparisons (docs/log/M113). |
| `TORCH_VK_CONV_FEW=n` | kernel | Output channels per group up to which a convolution is summed directly by `dwconv.slang` (each output from its group's input channels and taps in order) instead of by im2col columns and a product; `0` never. By default 16 on NVIDIA and AMD GPUs, 4 elsewhere (docs/log/M75). |
| `TORCH_VK_GRP_INPUT_GRAD=n` | kernel | The input gradient of grouped convolutions with up to `n` input channels a group by `dwconv.slang`'s MODE 4 (blocks), where `TORCH_VK_DW_INPUT_GRAD` is `block`, instead of the transposed convolution by phases; `0` never. By default 16 on AMD GPUs, 4 on Intel GPUs and 0 elsewhere (docs/log/M191). |
| `TORCH_VK_NORM_LANES=n` | kernel | Batch norm's (and group norm's) statistics, forward and backward: `n` threads per channel (16, 32, 64, 128 or 256; a workgroup of 256 takes 256 / `n` channels). The default is 256, except on Intel GPUs (about one thread per 128 values of a channel, from 16) and AMD GPUs (64 for up to 512 values a channel), where fewer were measured faster for short channels (docs/log/M230). |
| `TORCH_VK_NORM_ONEPASS=0` or `1` | kernel | Batch norm's and group norm's forward statistics in one pass over the input (Welford's update, then Chan et al.'s combination) or two (the mean, then the squared deviations). One pass is the default on AMD and Intel GPUs, where it was measured faster, two elsewhere (docs/log/M230). |
| `TORCH_VK_NORM_PER=n` | tuning | Batch norm's output and input gradient, and group norm's input gradient (the element-wise launches of `normgrad.slang`): about `n` elements a thread (1–64; groups of four values where `TORCH_VK_VEC16` or `TORCH_VK_VEC32` applies). The default is 8 on Intel GPUs, where it was measured faster, and 1 elsewhere. The results are the same whatever `n` (docs/log/M231). |
| `TORCH_VK_NORM_ROWS=0` or `1` | tuning | Layer norm and RMS norm keep each thread's values of a row in registers, read once, for rows of up to 4096 values forward and 2048 backward, instead of reading them again on every pass, and for rows of up to 2048 values forward and backward, the weight and bias once for all of a workgroup's rows: on by default on Intel, where measured faster, `1` turns it on and `0` off on every GPU. The results are the same bits (docs/log/M275, M277). |
| `TORCH_VK_NORM_SG=0` or `1` | tuning | Layer norm and RMS norm take their row sums' last steps, those below the subgroup size, by subgroup shuffles instead of in shared memory with a barrier after each step, for rows of up to 3072 values (where the device runs the kernels with a fixed subgroup size): on by default on Intel, where measured faster, `1` turns it on and `0` off on every GPU. The results are the same bits (docs/log/M276). |
| `TORCH_VK_DWCONV=0` | kernel | Depthwise convolutions (one input channel per group) without the depthwise kernel (`dwconv.slang`): as grouped products of im2col columns. |
| `TORCH_VK_DW2D=0` or `1` | kernel | 2-D depthwise convolutions with a square 3 × 3, 5 × 5 or 7 × 7 kernel, stride 1 or 2 and dilation 1 (float32, float16 and bfloat16), and the input's gradient of those at stride 1, in strips of outputs (`dw2d.slang`), at stride 2 in blocks (`dw2dx.slang`, where `TORCH_VK_DW_INPUT_GRAD` is `block`, its default on AMD and Intel), and their weight gradients in one pass (`dw2dw.slang`): `0` never, `1` on every GPU. By default on Intel and AMD. The outputs' and input gradients' bits are the same either way; the weight gradients are summed in another order. For comparisons (docs/log/M235, M236, M237, M262). |
| `TORCH_VK_FUSION=1` or `0` | kernel | `torch.compile(backend="vk")`: `1` fuses on every device, `0` on none (the graph's ops run as with `backend="eager"`). By default it fuses on every device (until M250 not on Intel GPUs, where the interpreted fused kernels were slower than the ops they replace: docs/log/M198). |
| `TORCH_VK_FUSED_SPEC=2`, `1` or `0` | kernel | `torch.compile(backend="vk")`'s fused kernels: `2` runs each program with a pipeline vkcore specialises to it before the driver sees it (32 op slots pruned to the program's: docs/log/M250); `1` with one the driver specialises (docs/log/M208: as fast on AMD, but 2.7 to 3.7 s to build a pipeline rather than 0.1 to 0.8 s, and Intel's driver leaves its op loop rolled); `0` interprets it. By default `2` on AMD and Intel GPUs, where it was measured (an AMD iGPU; Intel's HD 530 only: GPT-2's GELU forward and backward 3.4 times faster than eager there), `0` elsewhere (NVIDIA, Mali and lavapipe have not been timed). Each new program takes a pipeline of its own, compiled at its first launch. |
| `TORCH_VK_FUSED_ROW=1` or `0` | kernel | `torch.compile(backend="vk")`: `1` runs a run of element-wise ops ending in a row reduction, the ops on the reduced value and the element-wise ops that read it as one kernel launch, a workgroup a row (a normalisation's or softmax's three kernels as one); `0` as separate kernels. The same bits either way (docs/log/M251). By default `1` on Intel and AMD GPUs, where it was timed (the HD 530: RMSNorm 1.7 to 2.0 times faster forward, softmax 1.2, layer norm 1.04 to 1.07, no slower anywhere measured; an AMD iGPU: RMSNorm 1.05 to 1.6, softmax 1.14 to 1.24, layer norm 1.2 to 1.3, and forward and backward no slower but one case by 1%), `0` elsewhere (NVIDIA, Mali and lavapipe have not been timed). |
| `TORCH_VK_FUSED_PRUNE=0` | kernel | With `TORCH_VK_FUSED_SPEC=2`: hands the driver the fused kernel's 32 slots unpruned, to compare (slow to build: about 0.7 s a slot on AMD; docs/log/M250). |
| `TORCH_VK_SDPA=math` or `flash` | kernel | `scaled_dot_product_attention`: `math` prefers the math path (the full attention matrix, as before 0.3), `flash` the fused kernel (`attention.slang`) wherever it applies, when `torch.nn.attention.sdpa_kernel` leaves both enabled. By default the fused kernel wherever it applies: float32, float16 and bfloat16, head dims up to 256, no mask gradient (see [kernel-routes.md](kernel-routes.md#attention)). `sdpa_kernel([SDPBackend.MATH])` or `([SDPBackend.OVERRIDEABLE])` chooses per call. |
| `TORCH_VK_GEMV=vector` or `scalar` | kernel | Matrix products with one to eight vectors (decoding steps: `x @ W.t()` for a few rows of `x`, `W @ v`, `addmv`, `_weight_int8pack_mm` with up to 8 rows): `vector` reads the weights in 16-byte loads and keeps float32 sums (`gemv4.slang`), `scalar` uses `gemv.slang` and the GEMM kernels for float weights and `qmm8.slang` for int8 ones. By default `vector`, except for float32 weights on NVIDIA and AMD GPUs. `_weight_int4pack_mm` always reads its 4-bit weights in 16-byte loads. |
| `TORCH_VK_EIG_COLUMNS=0` or `1` | kernel | `eig`, `eigvals`: `0` takes the Hessenberg reduction in one kernel a matrix (`eig.slang`'s HESSENBERG) for every size, `1` the reduction by columns over workgroups (as LAPACK's `gehd2`) for every size; with `TORCH_VK_EIG_SPREAD=0` both give the same bits. By default by columns from 256 rows (docs/log/M222). |
| `TORCH_VK_EIG_PACKED=0` | kernel | `eig`, `eigvals` of 2 to 64 rows, batches of at least four: the Hessenberg reduction and the single-shift QR on one workgroup a matrix (`eig.slang`'s HESSENBERG and QR) instead of four matrices a workgroup, 64 lanes each (HESS_PACKED and QR_PACKED; the same results either way; docs/log/M229). |
| `TORCH_VK_EIG_SPREAD=0` or `1` | kernel | `eig`, `eigvals`: the reduction by columns (`TORCH_VK_EIG_COLUMNS`) with each column step's sums a thread a column and a row (`0`, M222's) or spread over the lanes of many workgroups (`1`, the default; docs/log/M226). |
| `TORCH_VK_EIG_MULTISHIFT=0` or `1` | kernel | `eig`, `eigvals`: `0` takes the single-shift QR iteration on one workgroup a matrix (`eig.slang`'s QR) for every size, `1` the multishift QR (chains of shifts in windows, CHASE and APPLY, one matrix at a time) for every size, with aggressive early deflation (docs/log/M225). By default the multishift QR from 512 rows (docs/log/M224). |
| `TORCH_VK_EIG_SHIFTS=<m>` | kernel | `eig`, `eigvals`: the most shifts a chain of the multishift QR takes (2 to 32; default 32; fewer for small blocks). |
| `TORCH_VK_EIGH_QL=1` | kernel | `eigh`: tridiagonal QL instead of divide and conquer for every size from 4 (Jacobi below). |
| `TORCH_VK_EIGH_REDUCE_SMALL=0` | kernel | `eigh`: the tridiagonal reduction of matrices of up to 64 rows a dispatch a step over many workgroups, with the trailing update by a product, instead of every step in one dispatch, 64 lanes a matrix and four matrices a workgroup (`latrd.slang`'s SMALL; docs/log/M227). |
| `TORCH_VK_EIGH_QL_PACKED=0` (`=1`) | kernel | `eigh`: implicit QL (below 64 rows, and divide and conquer's leaves) a workgroup a matrix, iterated by its thread 0, instead of a lane a matrix, up to 256 matrices a workgroup (`tridiag.slang`'s PACKED; the same results either way; docs/log/M227). `=1` takes the lanes on AMD GPUs too, where they are off by default (a device loss there under investigation, M227). |
| `TORCH_VK_EIGH_SMALL=0` | kernel | `eigh`: Jacobi for 3 x 3 matrices, and as the fallback should QL not converge, with a dispatch per half round and a check by the host after every sweep, instead of the sweeps in one kernel (`factor.slang`'s EIG_SMALL). |
| `TORCH_VK_SVD_JACOBI=1` | kernel | `svd`: one-sided Jacobi instead of bidiagonalisation for every size. |
| `TORCH_VK_SVD_SMALL=0` | kernel | `svd`: one-sided Jacobi with a dispatch per round of rotations and a check by the host after every sweep, and bidiagonalisation from 32 columns, instead of the sweeps in one kernel (`factor.slang`'s SVD_SMALL) for matrices of 3 to 64 columns and at most 2^15 entries. |
| `TORCH_VK_LU_PANEL_ROWS=n` | kernel | LU panels of at most `n` rows (up to 256; default 128, 256 with 4 or more matrices) run on one workgroup per matrix (`getrf.slang`'s PANEL), taller ones with a dispatch per column (`0`: always the latter). |
| `TORCH_VK_LU_GROUPS=n` | kernel | LU panels' column-per-dispatch STEPs on at most `n` workgroups per matrix, each taking as many 32-row chunks as that needs (default: the GPU's compute units, at least 16, for fewer than 4 matrices and no limit for more; 8 shared by the batch where the count is unknown). |
| `TORCH_VK_LU_WORK=n` | kernel | The LU family's launches of at most `n` units of work (a matrix: m min(n, 64) min(m, n, 64), twice for float64 and complex64 and four times for complex128; solves n min(n, 64) (min(n, 64) + min(k, 64))), at least 8 matrices (default 2^28, about 0.3 s on the HD 530, times the GPU's float32 lanes over 96 where that is more: 8 on a 12-CU AMD iGPU; at most 64 times, and 8 for float64 and complex128; `0`: one launch's matrices, M201, M206). A value set here applies as it is on every GPU. The QR family's take the same bound as LU's, `eigh`'s n^2 min(n, 64) a matrix, `svd`'s max(m, n) k min(k, 64) (k = min(m, n)) and `ldl_factor`'s n^3 / 3 (M206). |
| `TORCH_VK_DENSE_ELEMENTS=n` | kernel | Dense linear algebra's launches of at most `n` elements (default and most 2^30): the matrices of a launch, and the right-hand sides of a solve, beyond which they run in pieces (M200, M202, M206). For tests of the pieces at small sizes. |
| `TORCH_VK_LU_SMALL=0` | kernel | LU factorisations of matrices of at most 16 rows and columns, and of at most 64 when there are fewer than 4 or on AMD GPUs, take the panels (`getrf.slang`'s PANEL or STEP) instead of one dispatch with several matrices to a workgroup (`getrf.slang`'s SMALL). |
| `TORCH_VK_LU_SMALL_SG=0` / `=1` / `=tree` | kernel | LU factorisations of 4 or more matrices of 17 to 32 rows and at most as many columns on Intel GPUs, and of matrices of more than 32 rows or columns (at most 64) on AMD GPUs, run SMALL with each step's pivot found by subgroup reductions (`getrf_small.slang`, the same results): `0` takes the route without it (`getrf.slang`'s PANEL, or SMALL on AMD), `1` takes it on any GPU that can run it for matrices of at most 64 rows and columns, `tree` as `1` with each pivot from SMALL's tree in shared memory. |
| `TORCH_VK_LU_TALL=0` / `=1` | kernel | LU panels taller than PANEL's, of at most 1024 rows, run on one workgroup per matrix a strip of columns at a time (`getrf_tall.slang`; default on AMD GPUs with subgroup size control): `0` takes `getrf.slang`'s START and a STEP per column instead, `1` the former on any GPU that can run it. |
| `TORCH_VK_QR_GROUPS=n` | kernel | QR panels on at most `n` workgroups per matrix, each taking as many 256-row chunks as that needs (default: as `TORCH_VK_LU_GROUPS`). |
| `TORCH_VK_QR_SMALL=0` | kernel | QR (`geqrf`, and so `qr`, `lstsq`, ...) of matrices of up to 64 rows and 64 columns by the panels over many workgroups, with the trailing update by products, instead of the whole factorisation in one dispatch, 64 lanes a matrix and four matrices a workgroup (`geqrf.slang`'s SMALL; docs/log/M228). `=1`: SMALL also on AMD GPUs for batches of matrices of 48 columns or more, which take the panels there by default (docs/log/M290). |
| `TORCH_VK_QR_STEP=0` | kernel | QR panels with two dispatches per column (`geqrf.slang`'s DOT and UPD) instead of one (START, then a STEP per column). |
| `TORCH_VK_SPMM=0` | kernel | Sparse @ dense products in float32 and float64 by gathered rows and sums, as other dtypes, instead of `spmm.slang`'s thread per output element. |
| `TORCH_VK_LU_SOLVE_SMALL=0` | kernel | `lu_solve` (and `solve`, `inv`, ...) of matrices of at most 64 rows with few right-hand sides (two workgroups' worth: 8 for 64 rows) by the interchanges, then each triangle's block inverse and product, instead of in one dispatch (`factor.slang`'s LU_SOLVE). |
| `TORCH_VK_LU_SOLVE_ADJOINT=0` | kernel | `lu_solve(adjoint=True)` (and solve's backward, `solve(left=False)`) of matrices of at most 64 rows by each triangle's block inverse and product, then the interchanges, instead of in one dispatch (`factor.slang`'s LU_SOLVE, adjoint mode; M231). |
| `TORCH_VK_LDL_BLOCKED=0` or `1` | kernel | `ldl_factor` and `ldl_solve`: `0` takes one kernel each for every size (`factor.slang`'s LDL, a workgroup per matrix, as `sytf2`; LDL_SOLVE, a thread per right-hand-side column), `1` the blocked routes for every size: the factorisation by panels of 32 columns and the trailing matrix's update by matrix products (LAPACK's `sytrf`), the solve as `sytrs2` (L made unit triangular, the interchanges on the right-hand sides, two blocked triangular solves and D's blocks). By default both are blocked from 256 rows (docs/log/M220, M221). |
| `TORCH_VK_TRSV_COLS=n` | kernel | Triangular solves of matrices larger than 64 x 64 with at most `n` right-hand sides use one dispatch per diagonal block (`trsv.slang`), others block inverses and products (default 128 on AMD, 64 elsewhere; `0`: always the latter). |
| `TORCH_VK_TRSM_FUSED=0` | kernel | Triangular solves by block inverses and products form each block's inverse in its own launch and copy each block's solution back, as before M188 (by default every inverse is formed in one launch and the solutions are copied once; the results are the same). |
| `TORCH_VK_TRI_INV_SHARED=0` | kernel | Inverses of single triangular blocks (in triangular solves of one block, `inv`, blocked LU and Cholesky) by `factor.slang`'s TRI_INV, through global memory, instead of `trinv.slang` with the columns in shared memory (the same results, bit for bit). |
| `TORCH_VK_SELECT_MIN=n` | kernel | `topk` (of at most a quarter of the row), `kthvalue`, `median` and `nanmedian` along rows at least `n` long (and 2^14 entries in all) by radix select (`select.slang`), shorter rows by sorting them (default 4096; `1`: every length). |
| `TORCH_VK_RADIX_MIN=n` | kernel | Sorts of rows at least `n` long use the radix sort, shorter ones the bitonic sort (default 65536). |
| `TORCH_VK_RADIX_TILE=2048` or `4096` | kernel | The radix sort's tile (default 4096 on AMD GPUs, 2048 elsewhere; 4096 needs 32 KiB of shared memory). |
| `TORCH_VK_REDUCE_COLS=n` | kernel | Reductions over strided dims with at least `n` adjacent outputs (column sums, a channels-last tensor's per-channel sums) of more than 4096 elements each take a thread per output and chunk (of at least 64 elements) instead of a workgroup per output (default 2 on Intel GPUs, 6 on AMD GPUs, 256 elsewhere). |
| `TORCH_VK_CUMBEST=0` | kernel | `cummax` and `cummin` take one thread per row (`rowscan.slang`) instead of a segmented scan over tiles (`cumbest.slang`). |
| `TORCH_VK_SUBGROUP=8`, `16` or `32` | tuning | Subgroup size for the `subgroup` kernels (default 16 for float32, 8 for float64), within the device's range. It applies to the cooperative-matrix kernel too, which needs 32: any other size the device runs turns cooperative matrices off. |
| `TORCH_VK_COMPUTE_UNITS=n` | tuning | The GPU's SM or compute-unit count, which matrix products choose their tile shape and k split by (default: the driver's count where it reports one, or a table's for Intel's discrete GPUs; `0`, unknown, elsewhere: then `gemmsg.slang`'s products size their k split for 3, M242). |
| `TORCH_VK_SPLIT_K=n` | tuning | Split the k of every matrix product on the `subgroup` or cooperative-matrix kernels into `n` pieces where it can (`1`: never), instead of choosing by the GPU's size; the other kernels never split. The pieces' sums are added in a fixed order, so results are the same from run to run either way. |
| `TORCH_VK_GEMM_TILE=l`, `m` or `s` | tuning | The cooperative-matrix kernel's tile (128 x 256, 128 x 128 or 64 x 128) for every product it runs (float16, bfloat16, and float32 in bfloat16 parts), instead of choosing by the GPU's size. `l` needs 38 KiB of shared memory: on GPUs with less (AMD's RDNA2 integrated GPUs) `m` stands in for it. |
| `TORCH_VK_GEMMSG_VEC=0` | tuning | The `subgroup` kernel reads B's blocks one value per load instead of four (float32, float16 and bfloat16 products whose B is 4-value aligned along its contiguous dimension). The results are the same bits; for testing (M240). |
| `TORCH_VK_VEC16=0` or `1` | tuning | 16-bit unary and binary ops on contiguous, 8-byte aligned operands of a multiple of 4 values read and write four values per access, contiguous copies of 1-, 2- and 4-byte elements move up to 16 bytes per access, and 16-bit batch norm's and group norm's outputs, input gradients and statistics take four values per access where each channel's run of values is a multiple of 4: on by default on Intel, `1` turns them on and `0` off on every GPU. The results are the same bits, except that batch and group norm's statistics then add in another order (M261), and on AMD a float16 NaN from them may take the other sign (M243, M260). |
| `TORCH_VK_VEC16W=0` or `1` | tuning | Where `TORCH_VK_VEC16` applies, 16-bit unary and binary ops on 16-byte aligned operands of a multiple of 8 values read and write eight values per access (M264), and so do 16-bit `lerp`, `addcmul`, `addcdiv` and `clamp` with tensor operands, and casts between float16 or bfloat16 and float32, on contiguous, 16-byte aligned operands of a multiple of 8 values (M274): on by default on Intel, `1` turns them on and `0` off on every GPU. The results are the same bits. |
| `TORCH_VK_VEC32=0` or `1` | tuning | float32 unary and binary ops on contiguous, 16-byte aligned operands of a multiple of 4 values read and write four values per access, and float32 batch norm's and group norm's outputs, input gradients and statistics take four values per access where each channel's run of values is a multiple of 4: on by default on Intel, `1` turns them on and `0` off on every GPU. The results are the same bits, except that batch and group norm's training statistics then add in another order (M264). |
| `TORCH_VK_GEMMSG_PREFETCH=0` or `1` | tuning | Whether the `subgroup` kernel loads B's next block while it multiplies the current one: by default on every GPU but Intel's, where the registers it holds made products slower. The results are the same bits; for testing (M240). |
| `TORCH_VK_GEMMSG_TILE=0`, `1` or `2` | tuning | The `subgroup` kernel's tile with 16 lanes (float32, float16 and bfloat16): `0` 32 x 64, `1` 64 x 32, `2` 128 x 16. By default each product takes the one whose padded size is least, if under 0.8 of 32 x 64's (products with few columns, such as 1 x 1 convolutions' weight gradients; docs/log/M249). For testing: the results are the same bits, except where the split of k changes with the tile. |
| `TORCH_VK_UNMAPPED=1` | testing | Put every tensor in device memory the host does not map, as tensors past the mapped memory's limit are (see [Device memory](#device-memory)): for testing the host's copies to and from it on any GPU. `TORCH_VK_BARRIERS=check` does not check kernels' writes to unmapped memory. |
| `TORCH_VK_GEMM_GROUP=g` | tuning | Launch the cooperative-matrix kernel's tiles in bands of `g` tile rows (`0`: row by row). |
| `TORCH_VK_GEMM_PIECE=n` | testing | Run matrix products with more than `n` rows, columns or matrices (a multiple of 256, at least 512) in pieces of at most `n`, one dispatch each, as those too large for one dispatch always run (more than 524,032 rows or columns, or 65,535 matrices: docs/log/M52). For testing that path on small products. |
| `TORCH_VK_WIDE_ADDRESSES=1` | testing | Run every kernel with 64-bit address arithmetic, as kernels run where a dispatch can reach more than 4 GiB past a tensor's address (docs/log/M56). For testing those kernels on small tensors; slower. |
| `TORCH_VK_MAX_QUEUED_MS=ms` | tuning | The most estimated GPU time the host lets queue up before it waits (see [Queued work](#queued-work)); `0`: no bound. Default 500. |
| `TORCH_VK_MAX_BATCH_MS=ms` | tuning | Submit a batch of queued kernels once its estimated GPU time reaches `ms` (or a quarter of `TORCH_VK_MAX_QUEUED_MS`, if less), whether or not the queue is bounded: GPU watchdogs reset a device whose submission runs too long (Windows after 2 s on every vendor; see docs/log/M59). `0`: no time limit. Default 200. With both this and `TORCH_VK_MAX_QUEUED_MS` at 0, no kernels are timed. |
| `TORCH_VK_ISOLATE_UNTIMED=0` or `1` | tuning | Put a kernel whose GPU time has not been measured yet in a submission of its own (the batch before it is submitted first), so that work of unknown cost never shares a submission until it has been timed. On by default; needs timestamp queries. |
| `TORCH_VK_MAX_IN_FLIGHT=n` | tuning | Let at most `n` submitted batches be queued or running on the GPU at once (`0`: no limit); before submitting another, wait for the oldest. Default 2 on Intel GPUs under Linux, where with batches of at most 8192 workgroups it keeps the work queued well under i915's 20 s limit, which counts queue time too, and 16 elsewhere. |
| `TORCH_VK_MEASURE_FIRST=0` or `1` | tuning | Submit a kernel whose GPU time has not been measured yet at the end of its batch, and only once earlier such batches have finished, so that kernels of unknown cost never queue up behind each other. On by default on Intel GPUs under Linux (i915's 20 s limit), off elsewhere. Needs timestamp queries. |
| `TORCH_VK_INT_POINTERS=1` or `0` | testing | `1`: make every kernel's pointers to 8- and 16-bit data from 64-bit integers (`OpConvertUToPtr`), as kernels run on AMD GPUs, whose Windows driver misreads those pointers otherwise (docs/log/M58); `0`: never, on AMD too (wrong results there). For testing those kernels on other GPUs. Needs `shaderInt64`: without it, kernels run as compiled. |
| `TORCH_VK_MAX_BATCH_GROUPS=n` | tuning | Submit a batch of queued kernels once it holds `n` workgroups (`0`: no limit). The default, 8192 on Intel GPUs and on GPUs without timestamp queries (where the time limit cannot act) and no limit elsewhere, keeps each submission short there: under Linux, i915 cancels GPU work still unfinished 20 s after it was submitted, and Mesa's driver does not report it. |
| `TORCH_VK_API=1.1` | small GPUs | Use the Vulkan 1.1 code path on a newer driver. |
| `TORCH_VK_BARRIERS=full`, `every` or `check` | debugging | Where the stream puts barriers. By default only where a command touches memory that one since the last barrier wrote, or writes memory one since then read, so kernels that touch disjoint memory run concurrently (docs/log/M37). `every`: a barrier before every command, matched to the two commands' kinds (compute to compute between kernels), as torch-vulkan 0.2 did; `full`: a full compute and transfer barrier before every command. Both rule out a missed dependency when a race is suspected. `check`: run each kernel alone and fail with an error if it changed device memory outside what it was declared to write; very slow, as it reads all live device memory twice per kernel. |
| `TORCH_VK_TRACE=1` | debugging | Print every kernel launch and wait for it to finish (slow; finds which kernel fails). |
| `TORCH_VK_READ_LOG=dir` | debugging | Log a hash of everything the host reads back from the device (`.cpu()`, `.item()`) to `dir/reads-<pid>.txt`, so that two runs can be compared bit for bit (`tools/dev/barrier_ab.py`). |
| `TORCH_VK_FALLBACK_DETAIL=1` | debugging | Count fallbacks per argument signature, e.g. `"aten::eq.Tensor_out [UInt16 1d, UInt16 1d, Bool 1d]"`. |
| `TORCH_VK_FALLBACK_TRACE=1` | debugging | Print each fallback's arguments (sizes, strides, small values) and where it came from, to stderr. |

### Benchmark and test scripts

Read by `benchmarks/*.py` and `tests/python`, not by the library.

| Variable | Effect |
|---|---|
| `TORCH_VK_BENCH_SMALL=1` | Small sizes only: a quick check that the benchmark scripts run (`benchmarks/integrated.py --small` sets it). |
| `TORCH_VK_BENCH_COMMIT=sha` | The commit `benchmarks/integrated.py` names on its results page, where the tree is not a git checkout. |
| `TORCH_VK_LONG_TESTS=1` | Also run `tests/python/test_long_submissions.py`'s tests, each more than 20 s of GPU work. |
| `TORCH_VK_STRESS_SEEDS=n`, `TORCH_VK_STRESS_STEPS=n` | The seeds (default 6) and steps per seed (default 250) of `tests/python/test_barriers.py`'s random sequences of ops. |
| `TORCH_VK_EXHAUSTIVE=1` | `tests/python/test_float16_narrowing.py` checks float32 to float16 narrowing over all 2^32 float32 bit patterns instead of a sample. |

## `torch.compile`

The default Inductor backend has no code generator for `"vk"`;
`torch.compile(model, backend="eager")` and `backend="aot_eager"` work, without
fusion. `backend="vk_graphs"` captures each graph Dynamo produces into a
[graph](#graphs) and replays it, as `mode="reduce-overhead"` does on CUDA:
no fusion either, but no host cost per kernel, which is most of the time of
small models and per-token decoding steps. It replays inference only
(`torch.no_grad()` or `torch.inference_mode()`, or inputs that need no
gradient); graphs that need gradients, draw random numbers or read values
back to the host run eagerly. Parameters are used in place; other inputs are
copied in, and copied back where the graph changes them.

`backend="vk"` fuses element-wise ops: in the forward and backward graphs
AOTAutograd traces, each run of element-wise ops over one shape and float
dtype (float32, float16, bfloat16) becomes one kernel that reads its inputs
once and writes its outputs once, such as GPT-2's tanh GELU written as seven
ops, or a bias, activation and residual add. Tensors of the run's shape,
scalars, and tensors broadcast along the other dimensions (a bias, a
per-channel scale, a per-row value, and expands of them, as in `mean`'s backward) can be its inputs. The kernel runs a small program (interpreted, or on AMD
and Intel GPUs in a pipeline specialised to it: below), so a long chain
can cost more than its memory traffic alone, but far less than the ops'
separate kernels: GPT-2's GELU forward and backward run about three times as
fast as eagerly. Each op computes its own kernel's formula, in float32
between the ops of a run (16-bit values are rounded once at the end, as with
Inductor's fusion on CUDA). Other ops run as they would eagerly; it does not
replay graphs as `vk_graphs` does. A reduction over the innermost dims of a
value of the run (RMSNorm's mean of squares, the row sums of a backward)
runs in the same kernel. Design and limitations: docs/log/M151 and M152.
On AMD and Intel GPUs each program runs in a pipeline specialised to it
(docs/log/M250); elsewhere one kernel interprets it. `TORCH_VK_FUSION=0`
runs the graph's ops as `backend="eager"` does.
