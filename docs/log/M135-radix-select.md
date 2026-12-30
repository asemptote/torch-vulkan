# M135: Radix select for topk, kthvalue and median

#53, item 1's second half. `topk`, `kthvalue`, `median` and `nanmedian`
sorted every row whole (M10, M130) and took k entries or one. A row of 2^22
float32 values took 13 ms on an integrated AMD Radeon and 92 ms on the
HD 530 for `topk(x, 1)`.

## Select

The result is defined by the stable sort, as before: `topk` returns the
first k entries of the stable sort (descending for the largest), ties in
index order; `kthvalue` and the medians the entry at a position of the
ascending one. An entry is (key, i), with `sort_keys`'s key and i its index
in the row, and the stable sort orders entries by key then by i. So the
first k are the entries at most the k-th entry T, compared as (key, i)
pairs, and there are exactly k of them: ties need no separate rule.

`shaders/select.slang` finds T an 8-bit digit at a time, most significant
first: the key's digits (only those `radix_key_digits` sorts by), then the
index's. Per digit, a histogram over the entries that match T's digits so
far (per tile of 4096, in shared memory; no global atomics, as M130), then
one workgroup per row picks the digit where the counts reach the rank still
sought. 32-bit keys of rows under 2^16 take six digits, twelve dispatches.
When the picked digit's count is exactly the rank sought, every entry with
that prefix is among the first k: the row is done, T's lower digits become
all ones, and its later passes return at once.

For `topk`, three more dispatches write the indices of the entries at most
T in index order (per-tile counts, their prefix, and a workgroup scan per
256 entries), and the k entries are then sorted (`sort_rows`, stable, so
ties stay in index order). `kthvalue` and the medians need T itself, so
their rows never stop early, and T's index is the answer; the median's
position per row counts the row's NaNs, which needs no sort. Each row may
seek a different rank, so `nanmedian`'s rows with different NaN counts take
one call.

## When

Selecting costs a fixed dozen dispatches, and `topk` sorts its k entries
afterwards. Sorting wins for single rows under 2^14 entries (on the HD 530,
a row of 4096: 0.8 ms sorted, 1.1 ms selected) and for `topk` of more than
about a quarter of the row (2^20 entries, k = n/2 on the AMD GPU: 3.4 ms
sorted, 4.3 ms selected). So select takes rows of at least 4096 with 2^14
entries in all (at most 65535 rows), `topk` only for k at most n/4;
`TORCH_VK_SELECT_MIN=n` changes the length (1: always).

## Measurements

`topk(x, k, dim=1)`, float32 `randn`, ms, sorted (`TORCH_VK_SELECT_MIN` past
the rows) against selected:

| rows x n | k | AMD, sorted | AMD, selected | HD 530, sorted | HD 530, selected |
|---|--:|--:|--:|--:|--:|
| 1 x 2^16 | 10 | 0.430 | 0.235 | 2.38 | 2.15 |
| 1 x 2^20 | 10 | 3.19 | 0.883 | 22.8 | 5.30 |
| 1 x 2^22 | 1 | 13.3 | 3.02 | 92.3 | 18.9 |
| 1 x 2^22 | 1000 | 13.0 | 3.38 | 92.3 | 20.4 |
| 1 x 2^22 | 2^20 | 15.4 | 11.9 | 93.5 | 54.9 |
| 8 x 2^18 | 10 | 6.84 | 1.36 | 55.6 | 9.54 |
| 64 x 2^14 | 100 | 5.20 | 0.945 | 36.2 | 5.47 |
| 1000 x 2^12 | 10 | 12.1 | 2.72 | 109 | 22.1 |
| 100 x 2^14 | 1024 | 8.00 | 1.55 | 58.7 | 10.8 |

`median(x, dim=1)` and `kthvalue(x, n // 10, dim=1)`, the same:

| rows x n | AMD median, sorted | AMD median, selected | AMD kthvalue, sorted | AMD kthvalue, selected | HD 530 median, sorted | HD 530 median, selected | HD 530 kthvalue, sorted | HD 530 kthvalue, selected |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 x 2^14 | 0.627 | 0.404 | 0.296 | 0.236 | 2.15 | 1.49 | 1.61 | 1.11 |
| 1 x 2^16 | 0.848 | 0.408 | 0.543 | 0.236 | 3.57 | 2.11 | 2.30 | 1.53 |
| 1 x 2^20 | 5.87 | 1.83 | 4.93 | 1.31 | 26.2 | 4.18 | 25.3 | 3.32 |
| 1 x 2^22 | 22.7 | 5.74 | 24.9 | 4.92 | 109 | 16.0 | 106 | 13.2 |
| 8 x 2^18 | 9.98 | 2.15 | 8.35 | 1.68 | 60.3 | 7.30 | 58.6 | 5.72 |
| 100 x 2^14 | 8.55 | 1.64 | 8.16 | 1.24 | 59.9 | 5.29 | 58.5 | 4.11 |
| 1000 x 2^12 | 13.6 | 3.74 | 12.5 | 2.88 | 112 | 13.9 | 109 | 11.1 |

The AMD GPU was shared with other work during some runs; the tables give
the better of two runs of each.

## Left

Rows longer than 2^31 entries in all, and more than 65535 rows, still sort.
`topk` of most of a row sorts it; selecting and then sorting k entries
could use the radix sort's decoded values instead of a gather when k is
large. `mode` still sorts (it needs runs of equal values).
