// axis T: f32=float f64=double f16=float bf16=float f16w=float bf16w=float
//
// Layer norm and RMS norm, one workgroup per row: _layernorm.slang. Its
// version with the row sums' last steps by subgroup shuffles is
// layernormsg.slang (M276).

#include "_layernorm.slang"
