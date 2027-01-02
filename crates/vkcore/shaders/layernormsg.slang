// axis T: f32=float f64=double f16=float bf16=float f16w=float bf16w=float
//
// layernorm.slang with the row sums' steps below the subgroup size by
// shuffles (_layernorm.slang's SUBGROUP_TAIL, M276): the same bits, fewer
// barriers. vkcore creates it with a fixed subgroup size, every subgroup
// full (kernels.rs's SUBGROUP_KERNELS); the host uses it where that runs.

#define SUBGROUP_TAIL 1
#include "_layernorm.slang"
