# M134: Sparse @ dense by rows

#53, item 2. `addmm` and `mm` of a sparse [n, m] matrix and a dense [m, k]
one (M18) gathered each entry's row of the dense matrix, scaled it, sorted
the entries by output row and summed the rows of each run (`segreduce`), in
chunks of 2^22 gathered elements. So every product wrote and read an
nnz x k intermediate, and sorted rows that a coalesced matrix already has
in order: on the HD 530, 10^6 entries times 128 columns took 950 ms in 31
chunks.

## The kernel

`shaders/spmm.slang` takes the entries grouped by row, with row pointers
from a `searchsorted` of the row indices, and gives each output element
(i, c) a thread that folds `vals[e] * dense[col[e], c]` over row i's entries
from zero. A workgroup of 256 threads takes CW consecutive columns of
256 / CW rows, CW the next power of two of k up to 64, so a matrix-vector
product has a thread per row and wide products read the dense rows along
their columns.

A coalesced matrix's entries are already sorted by row. Others (and the
transposed matrices of dense @ sparse) are sorted stably by row first, and
the kernel reads entries through that permutation, so each row's entries
are summed in entry order. Each product is rounded before it is added
(the kernels are compiled without fused multiply-adds), and the sum starts
from zero, so the results equal the gathered-rows route's (and an
`index_add` of the scaled rows) bit for bit, as long as that route fitted
one chunk; the new test checks this.

It runs for float32 and float64 (with the device's float64). Complex and
16-bit products keep the gathered rows: the kernel would need a complex
multiply and a wider accumulator to match them. `TORCH_VK_SPMM=0` turns the
kernel off.

## Not merge path

#53 proposed merge-path SpMV (CUB's DeviceSpmv): equal shares of rows plus
entries per thread, with a fix-up pass for rows split between threads. A
thread per row is simpler, and its imbalance only matters for rows much
longer than the average; it also keeps the CPU's summation order, which
merge path's split rows would not. If power-law matrices turn out slow, a
row-length cutoff with a workgroup per long row is the next step.

## Measurements

`torch.mm`, float32, random entries (so rows of about nnz / n entries), ms,
`TORCH_VK_SPMM=0` against the default:

Intel HD 530:

| n = m | nnz | k | coalesced, before | coalesced, by rows | uncoalesced, before | uncoalesced, by rows | CSR, before | CSR, by rows |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 10^4 | 10^5 | 1 | 3.81 | 0.669 | 3.70 | 3.39 | 4.30 | 0.809 |
| 10^4 | 10^5 | 16 | 8.66 | 0.980 | 8.71 | 4.03 | 9.24 | 1.45 |
| 10^4 | 10^5 | 128 | 53.9 | 5.12 | 54.7 | 9.36 | 54.6 | 5.67 |
| 10^5 | 10^6 | 1 | 28.2 | 2.53 | 30.7 | 29.7 | 34.5 | 8.88 |
| 10^5 | 10^6 | 16 | 84.0 | 7.25 | 88.8 | 33.7 | 90.3 | 13.5 |
| 10^5 | 10^6 | 128 | 952 | 50.1 | 980 | 95.1 | 958 | 56.4 |

An integrated AMD Radeon (Windows), the better of two runs of each:

| n = m | nnz | k | coalesced, before | coalesced, by rows | uncoalesced, before | uncoalesced, by rows | CSR, before | CSR, by rows |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 10^4 | 10^5 | 1 | 0.830 | 0.138 | 0.843 | 1.09 | 1.06 | 0.381 |
| 10^4 | 10^5 | 16 | 2.17 | 0.221 | 2.18 | 0.922 | 2.31 | 0.395 |
| 10^4 | 10^5 | 128 | 10.3 | 1.18 | 10.7 | 2.53 | 10.6 | 1.65 |
| 10^5 | 10^6 | 1 | 5.01 | 1.73 | 8.67 | 8.58 | 6.36 | 3.28 |
| 10^5 | 10^6 | 16 | 18.8 | 2.40 | 20.4 | 9.62 | 20.3 | 4.07 |
| 10^5 | 10^6 | 128 | 197 | 12.6 | 207 | 20.7 | 190 | 14.3 |

Uncoalesced matrices now spend most of their time in the sort (whose
sorted rows the kernel's row pointers reuse); for k = 1 that was already
so, and on the AMD GPU 10^5 uncoalesced entries times one column are
0.25 ms slower, the row pointers' `searchsorted` and the entries read
through the sort's permutation. The CSR columns above went
through COO (`repeat_interleave` of the row pointers, then a `searchsorted`
back); CSR @ dense now gives the kernel its row pointers as they are. CSR, ms,
`TORCH_VK_SPMM=0` against the default with the row pointers (the AMD GPU
busier than for the tables above: the better of two runs of each):

| n = m | nnz | k | HD 530, before | HD 530, by rows | AMD, before | AMD, by rows |
|--:|--:|--:|--:|--:|--:|--:|
| 10^4 | 10^5 | 1 | 4.28 | 0.200 | 1.35 | 0.088 |
| 10^4 | 10^5 | 16 | 9.22 | 0.668 | 3.04 | 0.129 |
| 10^4 | 10^5 | 128 | 54.6 | 3.94 | 11.5 | 0.999 |
| 10^5 | 10^6 | 1 | 34.6 | 1.79 | 7.20 | 1.82 |
| 10^5 | 10^6 | 16 | 90.3 | 5.25 | 23.3 | 2.24 |
| 10^5 | 10^6 | 128 | 958 | 40.3 | 206 | 10.8 |
