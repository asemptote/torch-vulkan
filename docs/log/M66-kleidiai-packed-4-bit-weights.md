# KleidiAI-packed 4-bit weights (M66)

Issue #104. On Arm CPUs with dot products, where PyTorch is built with
KleidiAI (64-bit Termux's is), the CPU's `_dyn_quant_pack_4bit_weight`
packs 4-bit weights in KleidiAI's layout. vk's `_dyn_quant_matmul_4bit`
read only the reference layout and raised ("Expected bias length to match
output dimension") on weights packed on the CPU and moved to "vk". The
aarch64 Termux CI deselected its test (M40).

## The two layouts

PyTorch's `dyn_quant_pack_4bit_weight_kernel` (`int4mm_kernel.cpp`) uses
KleidiAI where `can_use_kleidiai` holds: channelwise weights with float32
scales, or groupwise weights (blocks of a multiple of 32) with bfloat16
scales. It tells the two apart by dtype:

- **Reference:** float32, the weights' bytes, then the scales, then the
  bias if any.
- **KleidiAI:** uint8, from `kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0`
  (channelwise) or `kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0` (groupwise), with
  the ukernels' nr = 8, kr = 16, sr = 2 (KleidiAI f68e4fe, the commit
  PyTorch 2.15 pins). Each block of 8 output rows holds the rows' 4-bit
  values interleaved (as signed values: the unsigned ones xor 8), then
  per-row sums, the scales (channelwise: float32 scale / 16; groupwise:
  bfloat16, after each block's values) and the bias (zeros without one).

The CPU's matmul uses KleidiAI's kernels when the packed tensor has
KleidiAI's size, so either layout works there.

## Fix

`dyn_quant_matmul_4bit` takes uint8 packed weights as KleidiAI's layout
and checks their size. `kleidi_to_reference` then rearranges them into the
reference layout on the GPU, with index arithmetic and a gather. Each
4-bit value's byte and nibble in KleidiAI's layout is a function of its
(row, k): the inverse of the packing routines' loops.

The bytes are read as int32 words, so no 8-bit storage is needed. The
bias is always applied, since KleidiAI stores zeros where there was none;
that changes nothing except turning -0.0 into 0.0. Then the existing
kernel (`qmm4.slang`) runs, so the results are the reference kernels',
bit for bit, whichever layout the weights came in.

The alternative, packing on the device, already exists
(`_dyn_quant_pack_4bit_weight` on "vk" makes the reference layout). It
doesn't help a user whose weights were packed on the CPU.

## Tests

- `test_quant.py::test_dyn_quant_matmul_4bit_kleidi_layout` packs with a
  Python port of KleidiAI's two packing loops, so it runs on any CPU. vk's
  results with those weights equal the CPU reference kernels' results
  exactly. A truncated tensor raises.
- `test_dyn_quant_matmul_4bit_exact`, where the CPU packed in KleidiAI's
  layout (on aarch64 Termux), now checks that vk's results with the CPU's
  packing equal its results with its own. Against KleidiAI's results it
  allows a relative 1e-5, plus bfloat16 rounding for bfloat16 inputs:
  KleidiAI's kernels round differently. The aarch64 Termux CI no longer
  deselects it. That job runs in the release workflow, so the first
  release run after this change is its first check on a KleidiAI CPU.
