# Choosing the Vulkan device (M89)

Issue #70, first step. torch-vulkan runs on one Vulkan device per process.
It took the first discrete GPU the loader listed, else the first integrated
one, else the first device, and nothing could change that. On a machine
with two GPUs, or a GPU and Mesa's llvmpipe (Linux distributions install
llvmpipe's driver beside the GPU's), the other device was out of reach
without `VK_DRIVER_FILES` and the JSON file of each driver.

## Change

`TORCH_VK_DEVICE` chooses the device: an index into the loader's list, or a
part of a device's name with case ignored (`nvidia`, `llvmpipe`, `UHD`),
which takes the first device that has it. A value that matches no device is
an error at the first use of "vk", and the error lists the devices:

    TORCH_VK_DEVICE=7 matches none of the Vulkan devices: 0: Tesla M4 (discrete), 1: llvmpipe (LLVM 21.1.8, 256 bits) (cpu)

Unset or empty, the choice is the one before. `torch_vulkan.physical_devices()`
lists the devices as `(name, kind)` pairs, in the order the indices count in.
It makes a Vulkan instance of its own for this, so it does not start
torch-vulkan's device: a script can look at the list and then set
`TORCH_VK_DEVICE` before its first tensor on "vk".

The choice is a pure function, `vkcore::choose_device`, over the devices'
names and kinds, so its unit tests need no GPU.

`vk:1` and up are now errors. Before, `torch.empty(3, device="vk:1")` and
`.to("vk:1")` quietly gave a tensor on `vk:0`: the empty kernels ignored the
device index, and the device guard's `exchangeDevice` did not check it as
`setDevice` did. Both check it now, with a message that points to
`TORCH_VK_DEVICE`.

## Why an index into the loader's order

The loader's order is the one `vulkaninfo --summary` prints, and it does not
depend on which devices torch-vulkan could run. Indices into a filtered or
sorted list would shift when a driver is installed or updated. Names work
for scripts that should run on any machine with that kind of GPU. A device
the loader lists but torch-vulkan cannot run (no buffer device addresses,
for example) can still be chosen, and then fails with the error that names
the missing feature, as it does today when it is the only device.

## What #70 still needs

`vk:1` and up: a context per device (queue, stream, memory pool, pipeline
cache), a device guard, copies between devices, and errors for ops that mix
them. `device_count()` stays 1, the device chosen here; `TORCH_VK_DEVICE`
then becomes the order and selection of the visible devices, as
`CUDA_VISIBLE_DEVICES` is for CUDA.

## Tests

`choose_device`'s unit tests (cargo test): the default order, indices, names
and the error's listing. `tests/python/test_device_select.py` checks that
`physical_devices()` lists the current device, that `vk:1` is an error, and
runs subprocesses that choose the device by index, by its name in capitals
and by part of its name, and two that choose no device. They choose only the device the tests already run
on, since other devices the loader lists may not run torch-vulkan.

On a cluster machine with a Tesla M4 and llvmpipe, each device was chosen by
index and by name and ran a small sum, and the Python tests passed with
either device as the default.
