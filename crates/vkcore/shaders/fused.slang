// axis T: f32=float f16=float bf16=float
// axis PROG: interp=0 spec=1 slots=2
//
// Element-wise ops fused into one launch (torch.compile's backend "vk":
// python/torch_vulkan/_fusion.py; docs/log/M151). A chain such as GPT-2's
// tanh GELU, x * sigmoid(x) or a bias, activation and residual add is a
// small program (_fused.slang) run for each element: the inputs are read
// once, the outputs written once, and nothing in between goes through
// memory.

#include "_fused.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID)
{
    float r[REGS];
    fused_setup(lid.x, r);
    for (uint i = id.x; i < p.n; i += p.stride)
        fused_element(i, r);
}
