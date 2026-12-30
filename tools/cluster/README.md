# Running PyTorch's test suites on "vk" on a cluster

> Maintainer tooling for one PBS cluster setup (and the workstations beside
> it). Site details (hosts, queues, paths) live in the untracked
> `cluster.env`; see `cluster.env.example`. Apart from the release's
> hardware check (`hw-check.sh`, RELEASING.md), nothing else in the
> repository depends on these scripts.

`tools/pytorch_tests.py` runs PyTorch's own device-generic tests (`test_ops.py`,
`test_torch.py`, ...) on device `"vk"`. A full `test_ops.py` is ~33,000 tests
(~1 s each, mostly harness overhead), so it is split into shards and run in
parallel. These scripts do that on Linux machines that share a home directory
(here: workstations reached through a gateway and a PBS cluster).

## One-time setup (on any of the machines)

```sh
# the main copy of the repo at $CLUSTER_TREES/torch-vulkan (default
# ~/torch-vulkan; git clone, or a copy of a working tree: sync.sh)
bash $CLUSTER_TREES/torch-vulkan/tools/cluster/setup.sh
```

`setup.sh` installs Rust and the Vulkan SDK (for `slangc`) in the home
directory, checks out PyTorch's `test/` directory at the installed torch's
commit into `pytorch-src/` in the repo (git-ignored; an existing
`~/pytorch-src` from an earlier setup is moved there), creates the copy's
`.venv` with torch, and builds (Cargo's files on local `/tmp`; network file
systems are slow for them). Each copy with its venv is a few GB, so
`CLUSTER_TREES` (`cluster.env`) can put the copies on a big scratch volume
rather than in a home directory under quota; large, rarely read things (the
SDK, the Rust toolchain) can live there too, behind symlinks. So can uv's
package cache (`UV_CACHE_DIR`, by default `~/.cache/uv`), which every venv's
torch install adds to: a CUDA torch alone is a few GB.

The scripts that reach the machines from the local repo (`queue-run.sh`,
`dev.sh`, `sync.sh`) read the site's details (ssh options,
user name, host names, PBS queues, the shared run directory) from the
environment or from `tools/cluster/cluster.env`, git-ignored: copy
`cluster.env.example` there and fill it in. `sync.sh` and `dev.sh` copy it
to the cluster along with the tree.

After changing the code locally, `tools/cluster/sync.sh HOST --build -J
GATEWAY` copies the working tree (uncommitted changes included) to
`~/torch-vulkan` there (or `TORCH_VULKAN_DIR`: a name under `~`, or an
absolute path such as `$CLUSTER_TREES/NAME` for a second copy) and rebuilds
it with `build.sh` (log in the copy's `build.log`, ending with
`build exit N`). The copy then matches the working tree: files an earlier
sync copied that this one does not (deleted, or another branch's) are
removed, while the venv, build outputs, logs, results and other files the
sync never copied are kept (the list is in the copy's `.sync-files`).
`build.sh` removes the old extension before building, and `sync.sh --build`
exits with the build's status, so a failed build leaves nothing stale for
tests to import.

## Running shards

- `run-shard.sh SHARD SHARD_COUNT DRIVER OUT_DIR TEST_FILE...`: one shard, at
  low priority; `DRIVER` is `lavapipe` (Mesa's CPU Vulkan driver: any
  machine, no GPU) or `nvidia`.
- `pbs-lavapipe.sh`: a PBS job array, one single-core lavapipe shard per job.
- `pbs-gpu.sh`: one GPU job running several shards side by side on its GPU.
- `pbs-vs-cuda.sh`: `benchmarks/vs_cuda.py` on a GPU node, vk against the
  same PyTorch release built for CUDA (`CUDA_PYTHON`), for the README's
  benchmark tables.
- `pbs-models.sh`: `benchmarks/models/sweep.py` (PyTorch's TorchBench, TIMM
  and HuggingFace suites in eager mode, vk against CUDA on one GPU; docs/log/M51),
  its CPU reference phase as a CPU job and its GPU phase on a GPU node.

A full run (every file in `test_files.txt`) goes through the queues below
(`queue-run.sh`); these scripts run a fixed set of shards by hand, such as a
rerun of one run's failures on one GPU.

Each script's header has a `qsub` example. Pass several test files in
`TEST_FILES` to run each one's slice in the same shard. To re-run only the
tests that failed, give the runner `--ids FAILURES.txt --name NAME` in
`TEST_FILES` instead of file names.

Outputs (per shard, in `OUT_DIR`): `<run>.jsonl` (each test's outcome, written
as it finishes, so crashes and hangs lose one test, not the shard),
`<run>.log`, and after the CPU re-check `<run>.cpu-too.txt` (failures that
also fail on the CPU).

### Bounds-checked runs

With `TORCH_VK_VALIDATE=gpu` (and `VK_LAYER_PATH` pointing at the SDK's
`share/vulkan/explicit_layer.d`), the Khronos validation layer checks every
memory access the kernels make through buffer device addresses against the
live allocations. The runner then records any test during which the layer
reported something with the outcome `validation` and the layer's message.
This catches out-of-bounds and null accesses that real GPUs often survive
silently. The SDK's layer needs a newer `libstdc++` than some
distributions have; put one on `LD_LIBRARY_PATH`. Pass all three to
`qsub -v`.

## Merging

```sh
python tools/pytorch_tests.py --merge --out OUT_DIR
```

prints outcome totals and the most common vk-only failure messages over all
shards in `OUT_DIR`, and writes `<run>.failures.txt` (vk-only failures) and
`<run>.expected.txt` (failures matching the runner's `EXPECTED` list, with
the reason), and `cpu_ops.txt`: every aten op that ran on the CPU instead
of the GPU, with the number of tests and calls and an example test id (each
test's fallbacks are recorded in its results). Concatenating the
`failures.txt` files gives the input for an
`--ids` re-run.

## Queued runs: the cluster plus workstation backfill

`queue-run.sh start NAME` (from the local repo root) spreads a full run over
every machine that can take part. Each driver family gets a queue of small
shards on the shared file system: `$RUNS/NAME` for lavapipe and
`$RUNS/NAME-nvidia`.

- Cluster workers take shards from the start of each queue: the PBS lavapipe
  array, plus one job per GPU queue (`GPU_QUEUES`).
- Workstation workers (`pool.sh`) take shards from the end, one per core on
  each of `BACKFILL_HOSTS` (lavapipe). Each is ranked: worker k runs only while
  the cores other processes use (a per-machine `top` monitor) plus k fit in
  the machine (resuming a paused shard needs one core more). As other users' load rises, the highest ranks pause
  their shards and come back in order as it falls; a shard paused for 20
  minutes goes back to the queue, so backfill workers stay (idle) until no
  shard is queued or claimed. (A shard left in `claimed/` by a worker that
  died keeps them waiting: move it back to `queue/`.) A workstation's own
  GPU (`GPU_HOST`) can join the NVIDIA run (`BACKFILL_GPU_WORKERS`), but a
  small one (4 GB) runs out of memory in some tests, so by default it is
  left for quick checks (`dev.sh` with `DRIVER=nvidia-host`).

The two sides meet in the middle, so whatever starts soonest does the most,
and a busy cluster queue no longer holds the run up. Every worker claims a
shard by renaming its file into `claimed/` (`worker.sh`).

With `--from PREV`, the test files' tests are collected first
(`pytorch_tests.py --collect`) and `plan_shards.py` plans each queue from
them and an earlier run:
the times its tests took (the runner records each test's wall
time), packed longest first into one-file shards of about 5 minutes, and
numbered from the longest. The cluster then starts the slowest tests first
instead of finishing on them, and each shard needs one pytest start-up.
`queue-run.sh status NAME` shows the progress per machine. Results merge as
for fixed shards.

## The dev copy

`dev.sh` keeps a second checkout (`DEV_DIR`, with its own venv and Cargo
target directory) for experiments, so it can be rebuilt while a full run
uses the main copy (`$CLUSTER_TREES/torch-vulkan`). From the local repo root: `dev.sh init` once, then
`dev.sh build` (sync and rebuild), `dev.sh run ID...`, `dev.sh pt FILE -k
EXPR`, `dev.sh rss ID...` (peak memory and time per test) and `dev.sh py
SCRIPT`; the script's header lists the settings.

## The release's hardware check

`hw-check.sh` (RELEASING.md, before tagging) runs what CI's lavapipe cannot:
from the local repo root of the release candidate,

```sh
tools/cluster/hw-check.sh            # intel and nvidia (mali if HW_MALI_HOST is set, tv if HW_TV_SERIAL is)
tools/cluster/hw-check.sh nvidia     # one machine
```

copies the working tree to `~/$HW_DIR` (default `torch-vulkan-hwcheck`) on
an Intel GPU under Linux (`HW_INTEL_HOST`, plain ssh) and on the cluster
(built on `DEV_HOST`; the first time with `setup.sh`), builds both, and runs
on the Intel GPU and, as a PBS job on `HW_NVIDIA_QUEUE`, on an NVIDIA GPU
with cooperative matrices (an L40S):

- **fast paths**: the kernels that GPU must take do run (Intel: 16-lane
  gemm4s and conv4s, float16 arithmetic; NVIDIA: float16 and bfloat16
  gemmcm, so bf16parts and split k), since their tests skip where a feature
  is missing and would pass unnoticed if a driver stopped exposing it;
- **tests/python**, with the validation layer (from the SDK in `~/opt`;
  `HW_VALIDATE=0` without);
- on Intel, the **long submissions** past i915's 20 s request watchdog
  (`TORCH_VK_LONG_TESTS=1`, test_long_submissions.py);
- the **release smoke** test with the CPU fallback off.

It prints one Markdown table, a row per machine and a pass/fail cell per
check, and exits non-zero unless every cell passed; the logs (also each
machine's `.hw-check/*.log`) are in a temporary directory it names. With
`HW_MALI_HOST` (a phone in Termux), `mali` adds a row for the tree built
there by `tools/build-termux.sh`, from the Intel build's SPIR-V. With
`HW_TV_SERIAL` (the adb serial of an Android device too small to build on,
such as a Fire TV, in Termux's debuggable build), `tv` adds a row for the
tree cross-built on the local machine by `tools/build-android-cross.sh` and
copied there over adb. `HW_TV_VULKAN` names a directory on the device
holding a `libvulkan.so` to preload, for a system that has no Vulkan driver.
With 1.5 GB of RAM, `tests/python` runs there one file per process, without
the few tests sized for a desktop (their CPU references or second Python
process ran a Fire TV out of memory, and it rebooted); about 30 minutes.

## Things learned the hard way

- A kernel that never finishes hangs the GPU (Linux compute drivers have no
  watchdog), and pytest's default timeout cannot interrupt a process waiting
  on the GPU: shards use `--timeout-method thread`, and the runner records the
  test as crashed and continues.
- PBS queues limit CPUs (and on GPU queues, jobs) per user per queue, not
  jobs; node memory, not CPUs, is often what limits how many shards run.
- Rebuilding the extension while shards are running can crash them (the
  shared library is replaced under them): wait for runs to finish first.
- `cc` compiles csrc/ with its `parallel` feature: one file's change rebuilds
  all fourteen, about 4 minutes one after another and 45 s in parallel.
