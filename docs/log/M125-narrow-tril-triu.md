# tril and triu on 1- and 2-byte dtypes in one launch (M125)

Issue #75. `triangle.slang` had instances for float32, float64, int32, int64,
bool and the complex dtypes. For float16 and bfloat16, `tril` and `triu`
fell to `half_via_float`: a widening copy, the float32 kernel and a
narrowing copy back, 4 launches in all. A causal attention mask built from a
16-bit tensor took 4.4 times as long as from a float32 one. int8, uint8,
int16 and the float8 dtypes took the same detour through a wider dtype.

## Change

`tril` and `triu` only keep or zero values, and zero is all zero bits in
every one of these dtypes (`+0.0` for the floating ones). So the kernel
needs only their width. `triangle.slang` gains a `b2` (`uint16_t`)
instance, and `triangle_out` uses `b8` (already there for bool) for any
1-byte dtype and `b2` for any 2-byte one, where the device has 8- or 16-bit
integers in shaders. Kept values are copied bit for bit, NaN payloads and
signed zeros included.

## Tests

`test_tril_triu_narrow_dtypes_one_launch` covers float16, bfloat16, int16,
int8, uint8 and float8_e4m3fn. It takes random bit patterns, NaNs among
them, and checks `tril`, `triu` and `triu` of a transposed view at three
diagonals, plus the in-place `tril_`. Each must be one launch and give the
CPU's bits. The CPU has no float8 `tril`, so the reference is the CPU's
`tril` of the same bits as integers, which is the same thing.

## Measured

AMD integrated GPU (Radeon, Windows), 4096 x 4096, ms per call, median of
five batches of 10:

| dtype | `tril` before | `tril` after | `triu(1)` after |
|---|--:|--:|--:|
| float32 | 1.67 | 1.65 | 1.62 |
| float16 | 7.41 | 1.08 | 1.09 |
| bfloat16 | 7.35 | 1.10 | 1.13 |
| int8 | | 1.13 | 1.12 |

16-bit `tril` now takes two-thirds of float32's time, from 4.4 times.
