"""Checks that CI's parallel test jobs together ran the whole test suite, and
merges their times for tools/ci/durations.json.

    python3 tools/ci/check_shards.py REPORT_DIR [--durations OUT]

REPORT_DIR holds the reports of tools/ci/shard.py (--shard-report), any
number of configurations. For each configuration, every part 1..N must have
reported, all of them must have collected the same tests, and the tests they
ran must be those exactly once each. OUT gets the measured times, by
configuration, in durations.json's form (the tests of a second or more, and
"*", the mean of the others): copy it over tools/ci/durations.json when the
parts' times have drifted apart. New tests need no update: they count as "*".
"""

import argparse
import collections
import hashlib
import json
import pathlib
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", type=pathlib.Path)
    ap.add_argument("--durations", type=pathlib.Path)
    args = ap.parse_args()

    by_config = collections.defaultdict(list)
    for f in sorted(args.reports.rglob("*.json")):
        r = json.loads(f.read_text())
        by_config[r["config"]].append(r)
    if not by_config:
        sys.exit(f"no reports in {args.reports}")

    errors, durations = [], {}
    for config, reports in sorted(by_config.items()):
        n = {r["shards"] for r in reports}
        parts = sorted(r["shard"] for r in reports)
        if len(n) != 1 or parts != list(range(1, n.pop() + 1)):
            errors.append(f"{config}: parts {parts} reported, of {sorted({r['shards'] for r in reports})}")
            continue
        collected = {(r["collected"], r["collected_sha256"]) for r in reports}
        if len(collected) != 1:
            errors.append(f"{config}: the parts collected different tests: {sorted(collected)}")
            continue
        count, digest = collected.pop()
        ran = collections.Counter(t for r in reports for t in r["times"])
        twice = sorted(t for t, c in ran.items() if c > 1)
        if twice:
            errors.append(f"{config}: {len(twice)} tests ran in more than one part, e.g. {twice[:5]}")
        ids = sorted(ran)
        if len(ids) != count or hashlib.sha256("\n".join(ids).encode()).hexdigest() != digest:
            errors.append(f"{config}: the parts ran {len(ids)} distinct tests of the {count} collected")
        times = [sum(r["times"].values()) for r in sorted(reports, key=lambda r: r["shard"])]
        print(f"{config}: {count} tests in {len(reports)} parts, each ran exactly once; "
              f"seconds per part: {', '.join(f'{t:.0f}' for t in times)}")
        times = {t: s for r in reports for t, s in r["times"].items()}
        quick = [s for s in times.values() if s < 1]
        durations[config] = {t: round(s, 1) for t, s in times.items() if s >= 1}
        durations[config]["*"] = round(sum(quick) / max(len(quick), 1), 3)

    if args.durations:
        args.durations.write_text(json.dumps(durations, indent=1, sort_keys=True) + "\n")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
