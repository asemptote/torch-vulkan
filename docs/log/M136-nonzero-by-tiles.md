# M136: nonzero by tiles

#53, item 3, for its first user. `nonzero` (and through it `masked_select`,
`argwhere` and boolean indexing) took an int64 `cumsum` of the mask (a scan
in three phases plus a recursive one of the chunk totals, five dispatches,
writing 8 bytes per element twice), read its last element for the count,
then wrote each set element's coordinates at its running count. On an
integrated AMD Radeon, 2^22 elements took 5.2 ms, five times a copy of an
int64 tensor that size.

## The kernel

`shaders/compact.slang` works in tiles of 4096 elements, each thread 16
consecutive ones, and keeps 32-bit counts (fewer than 2^31 elements):

1. each tile counts its set elements;
2. one workgroup turns the counts into their exclusive prefix, with the
   total after them (the host reads it to size the output, as before);
3. each tile ranks its set elements with a workgroup scan of its threads'
   counts and writes their coordinates in order.

The mask is read twice, one byte per element, and nothing per element is
written but the coordinates. No global atomics and no waiting on other
workgroups (#53 proposed a single pass with decoupled look-back, which
needs either forward progress between workgroups or a fallback; with the
running count gone, two reads of a byte mask cost little). The result is
the same: coordinates in element order.

## Measurements

`torch.nonzero` of a random bool vector (half set), AMD integrated GPU, ms:

| n | before | tiles |
|--:|--:|--:|
| 2^16 | 0.216 | 0.122 |
| 2^20 | 1.44 | 0.263 |
| 2^22 | 5.21 | 0.576 |
| 2^24 | 20.8 | 1.68 |

On the HD 530 only the new route was timed: 0.702, 1.20, 3.76 and 13.0 ms
for the same sizes, where the old route's first step alone, an int64
`cumsum` of an int32 vector that size, takes 0.597, 2.54, 10.3 and 40.5 ms.

The other int64 scans (`cumsum` of masks for `unique`'s inverse and
`_coalesce`'s groups, and `cumsum` itself) still take the three phases.
