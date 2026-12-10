# M130: A radix sort for long rows

#53, item 1. Every sort on "vk" (`sort`, `argsort`, `topk`, `kthvalue`,
`median`, `unique`, accumulation into repeated indices, `randperm`, ...)
goes through `sort_rows`, which was a bitonic network (M10): a dispatch per
step above 1024 entries, about 66 dispatches and n log² n work for 2^22
keys. Long rows now take an LSD radix sort, `shaders/radix.slang`.

## The kernel

One 8-bit digit of `sort_keys`'s keys per pass (keys already map PyTorch's
order, NaN and -0 included, to unsigned integers). A pass is four
dispatches over tiles of 2048 or 4096 entries:

1. **count**: each tile's histogram of the digit, in shared memory
   (`counts[digit][tile]`);
2. **scan**: per digit, the exclusive prefix over tiles, and the digit's
   total;
3. **prefix**: the totals' exclusive prefix (one workgroup);
4. **scatter**: each tile ranks its entries stably by digit in shared memory
   (two 4-bit counting passes: per-thread counters, two bins to a word,
   and one scan over them) and writes each entry to
   `totals[d] + offsets[d][tile] + (its slot − the slot where the tile's
   run of d starts)`.

No subgroup operations and no global atomics, so it runs on every GPU
(the count pass adds into shared memory only: the same sums in any order).
Being stable, the result equals PyTorch's stable sort, as the bitonic
network's (which breaks ties by index) does.

- **Rows** sort as one sequence with the row number as the most significant
  digits (after the key's), read from the carried index.
- **Digits that cannot change the order** are not sorted: bfloat16 keys'
  low 16 bits and float16's low 8 are zero; int8 and int16 keys' middle
  bytes are sign copies, fixed by the top byte, which is sorted.
- **Passes whose digit every entry shares** are skipped on the GPU: the
  prefix dispatch sees a digit total equal to n and records, in a word the
  next pass reads, that the input buffer stays the same; the scatter then
  writes nothing. The host reads nothing. int64 keys of a small range (the
  common case: indices, labels) need 2 or 3 of their 8 passes.
- **Values.** `sort` gathered the values by the sorted indices, a random
  read of the whole input. For int32, int64, float32 and float64 the last
  pass also writes the sorted keys, and `sort_keys` decodes them (keys of
  floats lose the sign of a zero and a NaN's payload; those values alone are
  read from the input by their index). `unique` uses the same values.

Tiles of 4096 entries take 24 KiB of shared memory (16 KiB for 2048).

## Measurements

ms, one build, `TORCH_VK_RADIX_MIN` large (bitonic) against the default,
min of several runs.

L40S (tiles of 2048), float32 `sort`:

| n | bitonic | radix |
|--:|--:|--:|
| 2^15 | 0.097 | 0.110 |
| 2^18 | 0.210 | 0.128 |
| 2^20 | 0.536 | 0.246 |
| 2^22 | 2.00 | 0.745 |
| 8 rows × 2^17 | 0.379 | 0.280 |
| int64, 2^22, keys spread over 2^41 | 2.63 | 1.61 |

On the L40S tiles of 4096 were slower at every size (2^22: 0.764; 2^15:
0.141), as on the HD 530 (2^20: 29.4 against 26.2 ms). On the AMD
integrated GPU they were faster (2^22: 21.2 against 23.0 ms, with other
work on the GPU): 4096 there, 2048 elsewhere.

Intel HD 530 (tiles of 2048):

| | bitonic | radix |
|---|--:|--:|
| float32, 2^16 | 3.5 | 4.0 |
| float32, 2^18 | 15.0 | 6.5 |
| float32, 2^20 | 73.3 | 24.0 |
| float32, 2^22 | 389 | 96.6 |
| 8 rows × 2^17 | 53.3 | 29.0 |
| int64, 2^22, spread over 2^41 | 490 | 192 |
| int64, 2^22, values 0..999 | 489 | 79.3 |
| `unique` of those | 506 | 95.9 |

AMD integrated GPU (Radeon Graphics, tiles of 4096; the better of two
alternating runs, ms):

| | bitonic | radix |
|---|--:|--:|
| float32, 2^16 | 0.63 | 0.42 |
| float32, 2^18 | 3.00 | 1.02 |
| float32, 2^20 | 16.6 | 3.48 |
| float32, 2^22 | 86.7 | 14.0 |
| 8 rows × 2^17 | 9.59 | 3.96 |
| int64, 2^22, spread over 2^41 | 128 | 32.4 |
| int64, 2^22, values 0..999 | 128 | 16.3 |
| `unique` of those | 130 | 19.9 |

The bitonic network stays below 65536 entries per row
(`radix_min_length`, `TORCH_VK_RADIX_MIN`): the radix sort's 4 passes of 4
dispatches cost about 0.1 ms on the L40S whatever the size, and short rows,
many of them, sort in a single bitonic dispatch. The L40S crosses over
between 2^15 and 2^18, the HD 530 near 2^16.

## Where the time goes

Timed by leaving kernels out (2^20 to 2^22 float32): on the AMD GPU most of
a pass is the scatter's writes, 256 runs per tile of about 16 entries each
(sequential writes instead, wrong but in bounds: 21 → 12 ms at 2^22); the
ranking costs little. On the HD 530 the ranking is about 40 % of the
scatter. Larger tiles (8192 entries, 40 KiB) were slower on the AMD GPU
(31 against 21 ms).

## Left

- Radix select for `topk`, `kthvalue` and `median`, which still sort the
  whole row.
- Fewer bytes per pass (keys and indices interleaved, or 16-bit indices
  within a tile) might help the scatter's writes on integrated GPUs.
- `TORCH_VK_RADIX_TILE=2048` or `4096` and `TORCH_VK_RADIX_MIN=n` force the
  routes; `test_sorting.py::test_sort_routes` runs the sorting tests through
  each.
