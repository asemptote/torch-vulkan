# Releasing torch-vulkan

The steps for a release, in order. Each step's result is checked before the
next one starts.

## 1. The code is ready

- CI on `main` is green for the commit to be released, and the release's
  milestone issues are closed. A push's run can be superseded by the next
  push while it waits; the nightly run (of main's latest commit) and a run
  started by hand (`gh workflow run ci.yml --ref main`) never are.
- PyTorch's test files have been run with fallback recording
  (`tools/pytorch_tests.py`, sharded with `tools/cluster/`): no test computes
  or raises on the CPU, apart from failures that are listed with a reason in
  the script's `EXPECTED` table. A targeted rerun of the tests that fell back
  in the last full run is enough when that run's other results stand.
- The strict OpInfo sweep (`python tools/opinfo_coverage.py --strict`) passes.
- If `tools/torch-version` changed since the last release, every step of
  CONTRIBUTING.md's "Upgrading PyTorch" was done.

## 2. Devices

CI's lavapipe cannot run the cooperative-matrix kernels (gemmcm: float16 and
bfloat16 products, float32 matmul precision by bfloat16 parts) or i915's
request watchdog, so the release candidate goes through the **hardware
check**, required before tagging: from the candidate's checkout,

```sh
tools/cluster/hw-check.sh
```

(site settings in the untracked `tools/cluster/cluster.env`; see
`tools/cluster/README.md`). It builds the tree on an Intel GPU under Linux
(16-lane kernels, the watchdog's long submissions) and on an NVIDIA GPU with
cooperative matrices (an L40S), checks that the kernels each must run do
run there, and runs `tests/python` with the validation layer and the strict
smoke test, and on the Intel and NVIDIA GPUs the speed check
(`benchmarks/regression.py --compare`: no case more than 1.5 times slower
than that GPU's stored baseline), ending with one table of pass/fail per
machine. Every cell must pass; keep the table for the release notes' tested
hardware. A speed failure that is expected (a case traded for another) is
explained in the release notes, and the baseline refreshed with it. With a Mali
phone in `HW_MALI_HOST`, `tools/cluster/hw-check.sh intel nvidia mali` adds
a row for the tree built from source there (the wheel check below stays).
With an Android device's adb serial in `HW_TV_SERIAL`, `tv` adds a row for
a Mali GPU too small to build on (a Fire TV), cross-built locally.

Besides that, run `tests/python` (with `TORCH_VK_VALIDATE=1` where the
validation layer is installed) on each other kind of device the README lists
as tested:

- lavapipe: CI;
- Intel under Windows;
- an Arm Mali phone under Termux, with the release candidate's Termux wheel
  for its userspace (the `wheel-termux-arm` or `wheel-termux-aarch64`
  artifact of a release-workflow run by hand, `gh workflow run release.yml`)
  installed with pip as a Termux user would, and the smoke test
  (`python tools/release_smoke.py`, with the CPU fallback off) on the GPU. The
  workflow tests the aarch64 wheel only on lavapipe, and the arm wheel only
  for importing (lavapipe's 32-bit ARM shaders fault), so this is their GPU
  check.

Record anything new in the README's hardware table or limitations.

## 3. Documentation

- README: the PyTorch version, what runs on the GPU, the hardware table,
  benchmark figures (re-measured, with the machine named), limitations, and
  the installation commands' version numbers.
- A release notes draft: what's new since the previous release, taken from
  the `docs/log/` files added since then.

## 4. Version and tag

1. Set `version` in `pyproject.toml`, and `version` and `date-released` in
   `CITATION.cff`, and merge that to `main`.
2. Tag the merge: `git tag -a vX.Y.Z -m "torch-vulkan X.Y.Z"` and push the
   tag. The release workflow builds the Windows and Linux wheels, the Termux
   wheels (aarch64 and arm, in Termux's Docker image on arm64 runners,
   against Termux's `python-torch`, which must be `tools/torch-version`'s
   release) and the SPIR-V bundle for Termux builds from source, tests the
   Linux and aarch64 Termux wheels on lavapipe outside the source tree, and
   creates a **draft** release. It fails if the tag doesn't match
   `pyproject.toml`'s version.
3. Check the draft: five assets (the Windows, Linux, Termux aarch64 and
   Termux arm wheels, `torch-vulkan-spirv-vX.Y.Z.tar.gz`), and install a
   wheel on a real GPU. The release notes name the `python-torch` version the
   Termux wheels need.

## 5. Publish

1. Paste the release notes into the draft and publish it.
2. Announce where appropriate.
3. Store the released build's speed baselines, the next release's reference:
   `python benchmarks/regression.py --save` on the hardware check's Intel and
   NVIDIA GPUs (and any other GPU kept as a reference), from the tag's
   checkout, then commit `benchmarks/results/regression/` to `main`.

A tag that was never published can be deleted and redone; a published release
is not changed afterwards (fixes go in the next patch release).
