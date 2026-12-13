# M132: bincount and histc counted in shared memory

#53. `bincount` and `histc` added ones into their bins with the
accumulation kernel (`segreduce`), which sorts the bin numbers first so
that equal ones are summed together: a sort of every value, then segments,
however few the bins. With few bins the segments are long, and on the
HD 530 one `segreduce` dispatch for 2^20 values took 750 ms, close to what
some watchdogs allow for a single dispatch (M59).

## The kernel

`shaders/bincount.slang`, for at most 4096 bins (16 KiB of shared memory):

1. each workgroup (one per 16384 values, at most 256) counts its values,
   a grid stride, into a histogram in shared memory with integer atomic
   adds, and writes it to `partial[group][bin]`;
2. one thread per bin sums the workgroups' counts.

Integer adds give the same counts in any order, so the result does not
depend on scheduling. Values outside [0, bins) are not counted, which is
how `histc` drops the values outside its range.

- **bincount** without weights takes it whenever the bins (max + 1, or
  `minlength`) are at most 4096; weighted counts still accumulate.
- **histc** takes it where its counts are exact in its dtype, as the
  CPU's, which adds ones in the output dtype: up to 2^24 values for
  float32, 2^53 for float64. More bins, more values or 16-bit floats
  accumulate as before.

## histc's bins, as the CPU's

`histc` found each value's bin by `searchsorted` on `linspace` edges. The
CPU's histc kernel interpolates instead: bin `trunc((x - lo) * bins / (hi -
lo))` in the input's dtype, in that order, and `hi` in the last bin. The
two disagree for values within a rounding of an edge: 6 of 51 cases of a
comparison (float32, 10^5 and 2^20 values, a tenth of them on quarter
steps) were off by one or two counts. vk now computes the CPU's
expression with its own elementwise ops. Subtraction and multiplication
round correctly in Vulkan, and vk's division is the correctly rounded one
of `_fmath.slang` (#54), so the bins are the CPU's: 0 of the 51 differ.
On the same data the counting kernel and the accumulation give the same
counts (51 of 51, with the old bins).

## Measurements

Intel HD 530, ms, main against this change (`bincount` includes its
`min`/`max` read back to size the output, about 3 ms at 2^20):

| | bins | main | counting |
|---|--:|--:|--:|
| `bincount`, 2^16 values | 10 | 8.68 | 0.627 |
| `bincount`, 2^20 values | 10 | 110 | 3.56 |
| | 1000 | 32.8 | 3.15 |
| `bincount`, 2^22 values | 10 | 435 | 4.86 |
| | 4096 | 127 | 5.11 |
| `histc`, 2^20 values | 10 | 220 | 7.48 |
| | 4096 | 43.8 | 7.37 |
| `histc`, 2^22 values | 10 | 881 | 25.9 |
| | 4096 | 173 | 26.2 |

## Left

- Weighted `bincount` and `histc` past 4096 bins still sort: a counting
  kernel with float atomics, or bins in chunks, would cover them.
- `bincount` reads `min` and `max` back to the host to size its output,
  as PyTorch's CUDA kernel does.
