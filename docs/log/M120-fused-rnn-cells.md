# Fused LSTM and GRU cells (M120)

Issue #75, item 3. On every device but the CPU, PyTorch's recurrent layers
(nn.LSTM, nn.GRU, nn.LSTMCell, nn.GRUCell) call
`aten::_thnn_fused_lstm_cell` and `_thnn_fused_gru_cell` once per time step,
with the step's two products done beforehand. Backward calls
`_thnn_fused_lstm_cell_backward_impl` and `_thnn_fused_gru_cell_backward`.
Until now, "vk" ran these cells as Python compositions of element-wise ops.
That took 16 launches per LSTM step forward and 35 backward (M50), plus
Python's dispatch overhead on each op. For an LSTM with a small batch, the
cells, not the products, set the time per step.

## Change

`shaders/rnn.slang` runs each of the four cells in one launch. Each thread
handles one (row, hidden unit) of the [B, H] state and reads the gates of
that unit (columns q H + j). The bias gradients are sums over the rows,
which the host does as one reduction each. `csrc/rnn.cpp` registers the
four aten ops. The Python compositions are gone. Cases the kernel doesn't
take run composed from at:: ops in C++, with the same formulas: other
dtypes, mixed dtypes, shapes other than [B, k H] and [B, H], and tensors
of 2^31 elements or more.

The formulas and their order of operations are the composition's, which
were CUDA's kernels' (aten/src/ATen/native/cuda/RNN.cu). The shaders are
compiled with `-fp-mode precise`, so no multiply-adds are fused. As a
result, float32 and float64 give the composition's bits, and the tests
check that. float16 and bfloat16 read and write 16 bits and compute in
float32, rounding each output once. That matches CUDA's kernels
(accscalar_t), where the composition rounded after every op. Their
results are within an ulp or two of the float32 cell's.

Launches per call are now 1 forward, and 1 backward plus a sum per bias.
An LSTM layer's time step takes at most 4 launches in all: the two
products, the cell, and the copy of the step's output.

## Measurements

Bidirectional layers in float32, batch_first, best of 4, in ms. "Train" is
forward plus backward of the output's sum.

An AMD integrated GPU (Radeon, Windows):

| layer | before | after |
|---|--:|--:|
| LSTM 512 → 256, T 242, B 1, forward | 117.9 | 39.8 |
| LSTM 128 → 128, T 200, B 8, forward | 93.4 | 45.5 |
| GRU 256 → 256, T 200, B 4, forward | 135.4 | 123.9 |
| the same, train | 341 / 307 / 457 | 225 / 239 / 423 |

The GRU barely improved. Its per-step products ([4, 256] × [256, 768])
take about 130 µs each on this GPU in gemmsg's tiles, which leaves the cell
a small share of the step (#51; the fix is in #214).

L40S. "Before" is an older build that still had the Python cells:

| layer | float32 before | after | bfloat16 before | after |
|---|--:|--:|--:|--:|
| LSTM 512 → 256, T 242, B 1, forward | 44.9 | 10.0 | 45.7 | 10.6 |
| LSTM 128 → 128, T 200, B 8, forward | 38.6 | 14.1 | 38.1 | 8.4 |
| GRU 256 → 256, T 200, B 4, forward | 41.1 | 25.2 | 40.5 | 9.7 |
| LSTM 512 → 256, train | 151.4 | 40.8 | 461.3 | 73.2 |
| LSTM 128 → 128, train | 128.5 | 56.6 | 356.3 | 35.9 |
| GRU 256 → 256, train | 137.2 | 86.0 | 327.1 | 44.5 |

The bfloat16 training steps gain the most, 4–10×. Their composed backward
widened every 16-bit op to float32 and back.

## Credit

Fork J wrote the same cells independently, as draft #213 (`rnncell.slang`).
Its tests are folded into `tests/python/test_rnn.py`:
- bit-equality with the composition in float32 and float64;
- 16-bit cells against the float32 cell;
- whole layers in float64 (two layers, batch_first, bidirectional without
  bias, projections);
- launches per LSTM time step.
