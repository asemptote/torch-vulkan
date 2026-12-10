# Several devices: vk:0, vk:1, ... (M150)

Issue #70, second step after M89. Until now a process had one device:
`TORCH_VK_DEVICE` chose which, and `vk:1` was an error. Now
`TORCH_VK_DEVICE` takes a comma-separated list, and each entry is a device,
`vk:0`, `vk:1`, ... in that order:

    TORCH_VK_DEVICE=0,1 python train.py          # indices into physical_devices()
    TORCH_VK_DEVICE=nvidia,llvmpipe python ...   # or parts of names

Unset, there is one device, chosen as before, so nothing changes for a
process that doesn't ask for more. This is `CUDA_VISIBLE_DEVICES`'s role
for CUDA, with names allowed.

## A runtime per device, a current device per thread

The Rust side held one `Runtime` (Vulkan device, memory pool, kernel cache,
stream). It now holds one per device, created on first use, and a current
device per thread. Every call from the C++ ops (allocate, launch,
synchronize, read, write) goes to the current device's runtime, so the ops'
code is unchanged: what changes is which device is current while an op
runs.

PyTorch's CUDA kernels get this from generated wrappers that put a device
guard around each kernel. torch-vulkan registers its kernels through
`vk::DeviceLibrary` (csrc/device.h) instead of `torch::Library` directly:
its `impl` wraps each kernel in a lambda of the same signature that makes
the device of the op's first vk tensor current (or of its `device`
argument, for factory functions), and checks that the op's other vk tensors
are on that device. Tensors on two devices are the error CUDA gives
("Expected all tensors to be on the same device, but found at least two
devices, vk:0 and vk:1!"), except in the ops that copy (`_copy_from`,
`copy_`, `_to_copy`, `set_`). The TORCH_LIBRARY_IMPL blocks changed in one
line each (`vk::DeviceLibrary m(lib);`); the 680 registrations did not.
Kernels written in Python (`_layout.with_layout`) and the CPU fallback do
the same. With one device the wrapper returns at once.

Behind the wrapper, `gpu_address` checks that the memory it addresses
belongs to the current device: a kernel on one device given another's
address would read whatever that address means there (or fault), so
anything that slipped past the wrapper is an error rather than a wrong
answer or a lost device.

## What else is per device

- **Allocations** record their device: the allocator allocates on the
  current device, frees go to the allocation's own pool whatever is
  current, and host reads and writes switch to the memory's device.
- **Copies between devices** go through the host: read on one, write on
  the other (`.to("vk:1")`, `copy_`). Vulkan has no copies between devices
  without external-memory extensions, and a host copy is what CUDA does
  without peer access.
- **Cached device properties.** Ops cached the device's capabilities,
  vendor, compute units and subgroup sizes in function-local statics, so a
  second, different device would have used the first's (a cooperative-
  matrix kernel on a device without them). Those are now
  `VK_PER_DEVICE(...)`: computed once per device.
- **Tables on the device**: the FFT's twiddles and Bluestein chirps, float8
  conversion tables and the error word that indexing kernels set are kept
  per device.
- **Graphs** belong to the device that captured them and replay there.
- `synchronize()` and `empty_cache()` without a device cover every device
  that has started; `memory_stats(device)` and `synchronize(device)` one.

The random generator stays shared: `torch.manual_seed` seeds every device's
draws, and they come from one Philox stream.

## Listing one GPU twice

`TORCH_VK_DEVICE=0,0` is allowed: two Vulkan devices on one GPU, each with
its own memory, queue and caches. It is what the tests use
(tests/python/test_devices.py), so CI's lavapipe and machines with one GPU
check the bookkeeping: ops on each device, copies both ways, mixed devices
as errors, the current device per thread, training a small network on
vk:1 against the CPU, a graph on vk:1, and each device's own memory
statistics.

## What is left for #70

- `DataParallel` and `DistributedDataParallel`: they need a collective
  backend (all-reduce between devices) and run one device per thread.
- Copies between devices go through the host. Where two GPUs could share
  memory (`VK_KHR_external_memory` on one driver), a device-to-device copy
  would skip the host.
- Events and streams across devices: each device has one in-order queue, and
  `record`/`block` are no-ops; a cross-device copy synchronises its source.
