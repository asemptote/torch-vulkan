"""Speed-regression check (#46): a fixed set of cases on device "vk", each
timed, against stored results for the same GPU.

    python benchmarks/regression.py                     # time the cases
    python benchmarks/regression.py --save              # store them as this GPU's baseline
    python benchmarks/regression.py --compare           # exit 1 where a case is more than
                                                        # --limit (1.5) times its baseline

Baselines: benchmarks/results/regression/<gpu>.json (the GPU's name, in
lower case with dashes), stored from a release's build and refreshed at each
release (RELEASING.md). --compare passes, saying so, where this GPU has no
baseline. The hardware check (tools/cluster/hw-check.sh) runs --compare on
its GPUs. Not in CI: lavapipe's timings depend on the runner's CPU and load.

Each case is timed as the median of its calls (each synchronised) over about
half a second, after a warm-up call, and the whole set twice, keeping the
faster of the two medians, so that one slow moment (a clock ramping up,
another process) does not fail the check.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

import torch

import torch_vulkan as tv

LIMIT = 1.5
BASELINES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "regression")


def cases():
    """name -> (function of the inputs, inputs on the CPU)."""
    g = torch.Generator().manual_seed(0)

    def randn(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=g, dtype=dtype)

    def spd(n):
        a = randn(n, n)
        return a @ a.T / n + torch.eye(n)

    out = {}
    for n in (1024, 4096):
        out[f"matmul f32 {n}"] = (torch.matmul, (randn(n, n), randn(n, n)))
    out["matmul f16 4096"] = (torch.matmul, (randn(4096, 4096).half(), randn(4096, 4096).half()))
    for n in (256, 1024):
        out[f"eigh f32 {n}"] = (torch.linalg.eigh, (spd(n),))
        out[f"svd f32 {n}"] = (lambda a: torch.linalg.svd(a, full_matrices=False), (randn(n, n),))
    for n in (512, 2048):
        out[f"solve f32 {n}"] = (torch.linalg.solve, (spd(n), randn(n, 16)))
    out["fft c64 2^16 x64"] = (torch.fft.fft, (torch.complex(randn(64, 1 << 16), randn(64, 1 << 16)),))
    out["fft2 c64 2048^2"] = (torch.fft.fft2, (torch.complex(randn(2048, 2048), randn(2048, 2048)),))
    out["conv2d f32 resnet 3x3"] = (lambda x, w: torch.nn.functional.conv2d(x, w, padding=1),
                                    (randn(32, 128, 56, 56), randn(128, 128, 3, 3)))
    out["sdpa f32 b8 h8 1024x64"] = (torch.nn.functional.scaled_dot_product_attention,
                                     (randn(8, 8, 1024, 64), randn(8, 8, 1024, 64), randn(8, 8, 1024, 64)))
    out["softmax f32 4096^2"] = (lambda x: torch.softmax(x, -1), (randn(4096, 4096),))
    out["sort f32 2^24"] = (lambda x: torch.sort(x).values, (randn(1 << 24),))
    return out


def time_case(fn, args, seconds=0.5):
    vargs = [a.to("vk") for a in args]
    fn(*vargs)
    tv.synchronize()
    times = []
    start = time.perf_counter()
    while len(times) < 3 or (time.perf_counter() - start < seconds and len(times) < 50):
        t = time.perf_counter()
        fn(*vargs)
        tv.synchronize()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        return ""


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--save", nargs="?", const="", help="store the results as the baseline (or in this file)")
    p.add_argument("--compare", nargs="?", const="", help="compare with the baseline (or with this file)")
    p.add_argument("--limit", type=float, default=LIMIT, help="slowest allowed time / baseline time")
    p.add_argument("--only", help="comma-separated substrings of the case names to run")
    args = p.parse_args()

    gpu = tv.device_name()
    default = os.path.join(BASELINES, slug(gpu) + ".json")
    baseline = None
    if args.compare is not None:
        path = args.compare or default
        if not os.path.exists(path):
            print(f"no baseline for {gpu} ({path}): nothing to compare, passed")
            return 0
        with open(path) as f:
            baseline = json.load(f)

    print(f"{gpu}, torch {torch.__version__}, torch-vulkan {commit() or '?'}")
    todo = cases()
    if args.only:
        keys = args.only.split(",")
        todo = {k: v for k, v in todo.items() if any(s in k for s in keys)}
    results = {}
    with torch.no_grad():
        for _ in range(2):
            for name, (fn, inputs) in todo.items():
                ms = time_case(fn, inputs)
                results[name] = min(ms, results.get(name, float("inf")))
            tv.empty_cache()

    failed = []
    for name, ms in results.items():
        line = f"{name:28s} {ms:10.3f} ms"
        if baseline is not None:
            base = baseline["cases"].get(name)
            if base is None:
                line += "   (no baseline)"
            else:
                ratio = ms / base
                line += f"   baseline {base:10.3f} ms   x{ratio:.2f}"
                if ratio > args.limit:
                    line += f"   SLOWER than x{args.limit}"
                    failed.append(name)
        print(line, flush=True)

    if args.save is not None:
        path = args.save or default
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"gpu": gpu, "torch": torch.__version__, "commit": commit(),
                       "cases": {k: round(v, 4) for k, v in results.items()}}, f, indent=1)
            f.write("\n")
        print(f"saved {path}")
    if baseline is not None:
        if failed:
            print(f"speed regression: {len(failed)} of {len(results)} cases more than x{args.limit} slower "
                  f"than {baseline.get('commit') or 'the baseline'}: {', '.join(failed)}")
            return 1
        print(f"speed check passed: {len(results)} cases within x{args.limit} of {baseline.get('commit') or 'the baseline'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
