# A speed-regression check (M70)

Issue #46: nothing failed when a kernel got slower. The benchmark scripts
record timings but compare them with nothing.

## The check

`benchmarks/regression.py` times fifteen fixed cases on device "vk":
matrix products (float32 at 1024 and 4096, float16 at 4096), `eigh` and
`svd` (256 and 1024), `solve` (512 and 2048), a batched 1-D FFT and a 2-D
FFT, a ResNet-sized 3×3 convolution, attention, `softmax` and `sort`. Each is
the median of synchronised calls over about half a second; the whole set runs
twice and keeps each case's faster median, so a clock still ramping up or a
moment of contention does not fail it.

`--save` stores the results as the GPU's baseline,
`benchmarks/results/regression/<gpu>.json` (the device name in lower case
with dashes), with the torch version and commit. `--compare` exits 1 if any
case takes more than `--limit` (1.5) times its baseline; where the GPU has no
baseline it says so and passes.

## Where it runs

Not in CI: lavapipe's timings measure the runner's CPU and its other jobs.
The hardware check runs it (`tools/cluster/hw-check.sh`, a new "speed"
column) on its Intel and NVIDIA GPUs, which are dedicated to the run. Its
AMD machine is a shared desktop, and its Mali is too slow and too
memory-poor for these sizes. RELEASING.md now stores the released build's
baselines on those two GPUs after tagging, so each release is compared with
the previous one; a slowdown that is expected is explained in the release
notes and the baseline refreshed with it.

## Stability

On the L40S, run twice in one job (the second against the first's
baseline), every case was within ×1.09 of the first: the limit has room for
noise and still catches the regressions that matter, a kernel falling back
to a slow path (×3 and more). A desktop's integrated GPU shared with other
work did not hold: 6 of 15 cases exceeded ×1.5 in a run made while other
jobs used the GPU, which is why the check is only run on dedicated GPUs.

The first baseline, `nvidia-l40s.json`, is from main at `e3f6959`, built
with M69's shader changes, which none of the cases use. The Intel HD 530's
is to be stored at the next hardware check (`--save`).
