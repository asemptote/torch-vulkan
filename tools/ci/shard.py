"""One part of the test suite, for CI's parallel test jobs (.github/workflows/ci.yml):

    python -m pytest -p tools.ci.shard --shard 2/6 --shard-config lanes8 --shard-report part.json

The parts are contiguous runs of the collected tests in the order of their
ids, so one file's tests stay together and every job draws the same
boundaries whatever order pytest collected in; their lengths are about equal
in the times of tools/ci/durations.json (under the key --shard-config: the
tests of a second or more, and "*", the mean time of the others, which is
also what a new test counts as). No part is empty: a test longer than a fair
share gets a part of its own, and the rest share the others. A part keeps
pytest's order for its own tests.

The report records a hash of every test id collected and the tests this part
ran, with their times: tools/ci/check_shards.py checks from the reports of
all parts that together they ran each collected test exactly once, and
merges the times into a new durations.json.
"""

import hashlib
import json
import pathlib
import statistics

import pytest

DURATIONS = pathlib.Path(__file__).with_name("durations.json")


def pytest_addoption(parser):
    group = parser.getgroup("shard", "CI's parts of the test suite (tools/ci/shard.py)")
    group.addoption("--shard", metavar="K/N", help="run the K-th of N parts of the collected tests (K from 1)")
    group.addoption("--shard-config", default="", help="the configuration's key in tools/ci/durations.json")
    group.addoption("--shard-report", metavar="PATH", help="write the part's tests and their times here (JSON)")


def pytest_configure(config):
    spec = config.getoption("shard")
    if spec:
        k, n = (int(s) for s in spec.split("/"))
        if not 1 <= k <= n:
            raise pytest.UsageError(f"--shard {spec}: want K/N with 1 <= K <= N")
        config.pluginmanager.register(Shard(config, k, n), "ci-shard")


def parts(ids, durations, n):
    """Each id's part (0 to n-1): the ids, in order, in n runs of about equal
    time. A part ends before the test that would take it past an equal share
    of the time left by more than half that test, or when only as many tests
    are left as parts after it."""
    known = [t for i, t in durations.items() if i != "*"]
    default = durations.get("*", statistics.median(known) if known else 1.0)
    times = [durations.get(i, default) for i in ids]
    out, k, acc, left = {}, 0, 0.0, sum(times)
    share = left / n
    for j, (i, t) in enumerate(zip(ids, times)):
        if k < n - 1 and acc > 0 and (acc + t / 2 > share or len(ids) - j == n - 1 - k):
            k, acc, share = k + 1, 0.0, left / (n - 1 - k)
        out[i] = k
        acc += t
        left -= t
    return out


class Shard:
    def __init__(self, config, k, n):
        self.config, self.k, self.n = config, k, n
        key = config.getoption("shard_config")
        self.durations = json.loads(DURATIONS.read_text()).get(key, {}) if DURATIONS.is_file() else {}
        self.collected = []
        self.times = {}

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        self.collected = sorted({item.nodeid for item in items})
        part = parts(self.collected, self.durations, self.n)
        keep = [item for item in items if part[item.nodeid] == self.k - 1]
        drop = [item for item in items if part[item.nodeid] != self.k - 1]
        if drop:
            config.hook.pytest_deselected(items=drop)
        items[:] = keep

    def pytest_runtest_logreport(self, report):
        self.times[report.nodeid] = self.times.get(report.nodeid, 0.0) + report.duration

    def pytest_sessionfinish(self, session):
        path = self.config.getoption("shard_report")
        if not path:
            return
        report = {
            "config": self.config.getoption("shard_config"),
            "shard": self.k,
            "shards": self.n,
            "collected": len(self.collected),
            "collected_sha256": hashlib.sha256("\n".join(self.collected).encode()).hexdigest(),
            "times": self.times,
        }
        pathlib.Path(path).write_text(json.dumps(report, indent=0, sort_keys=True))
