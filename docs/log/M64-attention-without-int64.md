# Fused attention without shaderInt64 (M64)

Issue #164. Every fused attention kernel (`attention.slang`) declared the
`Int64` capability, so on a GPU without `shaderInt64` (Arm's Mali-G31 in the
Fire TV, found by hw-check's `tv` kind, #163) none of them loaded, and
`scaled_dot_product_attention` raised instead of running: 71 of
`test_attention.py`'s 73 tests failed there.

## Cause

Two push-constant slots hold a dropout key in the forward kernel and output
pointers (grad_q, grad_k, grad_v) in the backward ones, so they are declared
`uint2` and turned into pointers with `as_ptr`. That cast was
`(T*)(uint64_t(w.x) | (uint64_t(w.y) << 32))`: 64-bit integers. Slang
compiles `bit_cast<T*>(w)` the same way (through a `uint64_t`).

## Fix

`as_ptr` now emits the cast itself, with `spirv_asm`: an `OpBitcast` from
the `uint2` to the pointer, which SPIR-V allows for physical storage buffer
pointers without 64-bit integers. The kernels then declare no `Int64`
(`spirv-val --target-env vulkan1.1` accepts them), and the TV's GPU runs the
fused kernels rather than the math path, which needs the whole score matrix.

AMD's Windows driver computes a wrong address from exactly this cast when
the pointer is to 8- or 16-bit data (M58), and the old 64-bit form was the
one it reads correctly. So `push_pointers.rs`, which already rewrites such
pointers on AMD, now also rewrites an `OpBitcast` from two 32-bit words to a
pointer to 8- or 16-bit data as `OpBitcast` to a `uint64` and
`OpConvertUToPtr`: on AMD the 16-bit attention kernels get the form they had
before. Its every-kernel test checks that the bfloat16 and float16 attention
kernels have those casts.

Considered instead: sending devices without `shaderInt64` to the math path
(`why_not()` in attention.cpp, as the issue suggested). That works, but costs
those devices, the small GPUs with the least memory, the fused kernels'
memory savings, for a cast that needs no 64-bit integers.

## Tests

`test_attention.py::test_fused_without_int64` runs the fused kernels forward
and backward in every dtype with `TORCH_VK_DISABLE=int64` (as a GPU without
`shaderInt64`), in a subprocess, against the math path on vk. It skips on
AMD, which needs `shaderInt64` for every kernel on 8- or 16-bit data (M58).
