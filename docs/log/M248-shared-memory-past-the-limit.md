# M248: kernels past the device's shared memory

A pipeline whose workgroup variables need more shared memory than the
device's `maxComputeSharedMemorySize` is invalid, and running one is
undefined behaviour. Some of the kernels are like that on some devices:
the cooperative-matrix products' large tiles need 35-38 KiB (M207), and the
Radeon 680M and lavapipe allow 32 KiB. csrc selects them only with
`kFeatureShared38K`; a trace of float16 MobileNetV2 and ResNet-18 training
steps on the 680M ran only their medium and small tiles.

`every_kernel_builds` still built every kernel, so with
`TORCH_VK_VALIDATE=1` on the 680M it reported six errors, all these tiles
(`gemmcm`, `convcm` at 38912 bytes, `convcmw` at 35328, float16 and
bfloat16), and validation runs on such GPUs were never clean.

## The change

- `vkcore::kernels::workgroup_bytes(spirv)` sums a module's `Workgroup`
  variables: scalars, vectors, matrices, arrays (constant or default
  spec-constant lengths) and structs, without their padding, so at most
  what the driver counts. On the large tiles it gives the validation
  layer's figures (a test checks three of them).
- `every_kernel_builds` skips kernels past the limit before building them
  and lists them, as it counts kernels that need features the device
  lacks.
- `KernelCache::get` prints, once per kernel,
  `torch_vulkan: <name> uses <N> bytes of shared memory, over this
  device's limit of <M>` when it builds one anyway. It doesn't refuse: a
  driver may accept such a kernel, and nothing that runs today should
  stop. The warning shows a route that selects a tile the device can't
  hold, as the long-dispatch warning shows a dispatch that risks the
  watchdog (M59).

## Checked

On the 680M with `TORCH_VK_VALIDATE=1`: `every_kernel_builds` passes with
no validation errors and lists the six tiles as too large (112 other
kernels need features it lacks); `workgroup_bytes_of_large_tiles` passes;
the warning wasn't printed, so the skip comes before the build. Before the
change the same test failed there with those six errors and no others.
