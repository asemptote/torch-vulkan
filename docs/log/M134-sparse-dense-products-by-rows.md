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
| 10^4 | 10^5 | 1 | 3.65 | 0.660 | 3.76 | 3.44 | 4.29 | 0.851 |
| 10^4 | 10^5 | 16 | 8.62 | 0.939 | 8.61 | 4.13 | 9.24 | 1.45 |
| 10^4 | 10^5 | 128 | 54.0 | 5.10 | 54.7 | 9.57 | 54.6 | 5.68 |
| 10^5 | 10^6 | 1 | 28.3 | 2.54 | 30.7 | 32.2 | 34.6 | 8.84 |
| 10^5 | 10^6 | 16 | 84.0 | 7.27 | 88.7 | 36.3 | 90.2 | 13.5 |
| 10^5 | 10^6 | 128 | 952 | 50.1 | 979 | 97.6 | 958 | 56.4 |

AMD_TABLE

Uncoalesced matrices now spend most of their time in the sort; for k = 1
that was already so. CSR matrices pay for their conversion to COO
(`repeat_interleave` of the row pointers), which the kernel could skip by
taking the CSR row pointers directly.
