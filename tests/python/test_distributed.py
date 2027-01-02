"""The "vk" torch.distributed backend (docs/log/M254, M255): two or three processes
on one device, each collective against values computed in rank order on one device,
compared bit for bit; then DistributedDataParallel against one process
averaging the same gradients."""

import datetime
import os
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not built")

WORLD = 2


def _data(rank, n, dtype, seed=0):
    """Rank ``rank``'s input: the same on every process that asks."""
    g = torch.Generator().manual_seed(1000 * seed + rank)
    if dtype == torch.bool:
        return torch.rand(n, generator=g) > 0.5
    if dtype.is_complex:
        return torch.randn(n, generator=g, dtype=dtype)
    if dtype.is_floating_point:
        return torch.randn(n, generator=g).to(dtype)
    return torch.randint(-50 if dtype.is_signed else 0, 50, (n,), generator=g).to(dtype)


def _ref(parts, op):
    """The left-to-right reduction of ``parts`` (vk tensors), written out
    independently of the backend: 16-bit floats in float32, rounded once.
    Complex tensors reach backends as their real views (torch.distributed),
    so their average divides each component."""
    if parts[0].is_complex():
        return torch.view_as_complex(_ref([torch.view_as_real(p) for p in parts], op))
    dtype = parts[0].dtype
    wide = dtype in (torch.float16, torch.bfloat16)
    acc = parts[0].float() if wide else parts[0]
    for p in parts[1:]:
        q = p.float() if wide else p
        if op == "sum" or op == "avg":
            acc = torch.logical_or(acc, q) if dtype == torch.bool else acc + q
        elif op == "product":
            acc = torch.logical_and(acc, q) if dtype == torch.bool else acc * q
        elif op == "min":
            acc = torch.logical_and(acc, q) if dtype == torch.bool else torch.minimum(acc, q)
        elif op == "max":
            acc = torch.logical_or(acc, q) if dtype == torch.bool else torch.maximum(acc, q)
        elif op == "band":
            acc = acc & q
        elif op == "bor":
            acc = acc | q
        elif op == "bxor":
            acc = acc ^ q
    if op == "avg":
        acc = acc / len(parts)
    return acc.to(dtype) if wide else acc


_OPS = {
    "sum": dist.ReduceOp.SUM, "avg": dist.ReduceOp.AVG, "product": dist.ReduceOp.PRODUCT,
    "min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX,
    "band": dist.ReduceOp.BAND, "bor": dist.ReduceOp.BOR, "bxor": dist.ReduceOp.BXOR,
}


def _same(a, b):
    a, b = a.cpu(), b.cpu()
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.view(torch.uint8) if a.dtype == torch.bool else a,
        b.view(torch.uint8) if b.dtype == torch.bool else b)


def _dtypes():
    import torch_vulkan._kernels as k

    out = [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64,
           torch.uint8, torch.bool, torch.complex64]
    if k._native_has_float64():
        out.append(torch.float64)
    return out


def _check_allreduce(rank, fail):
    for dtype in _dtypes():
        ops = ["sum", "product", "min", "max"]
        if dtype.is_floating_point or dtype.is_complex:
            ops.append("avg")
        if not (dtype.is_floating_point or dtype.is_complex):
            ops += ["band", "bor", "bxor"]
        if dtype.is_complex:
            ops = ["sum", "avg"]  # (torch itself refuses the others)
        for op in ops:
            for n in (1, 1025):
                parts = [_data(r, n, dtype).to("vk") for r in range(WORLD)]
                if op == "product" and dtype.is_floating_point:
                    parts = [(p.float() * 0.5 + 1).to(dtype) for p in parts]
                t = parts[rank].clone()
                dist.all_reduce(t, op=_OPS[op])
                if not _same(t, _ref(parts, op)):
                    fail.append(f"all_reduce {op} {dtype} n={n}")
    # a non-contiguous tensor and a zero-dimensional one
    parts = [_data(r, 35, torch.float32).reshape(5, 7).to("vk") for r in range(WORLD)]
    t = parts[rank].clone().t()
    dist.all_reduce(t)
    if not _same(t, _ref([p.t() for p in parts], "sum")):
        fail.append("all_reduce non-contiguous")
    s = torch.tensor(float(rank + 1), device="vk")
    dist.all_reduce(s)
    if s.item() != sum(range(1, WORLD + 1)):
        fail.append("all_reduce 0-dim")
    e = torch.empty(0, device="vk")
    dist.all_reduce(e)
    # several tensors in one call
    ts = [_data(rank, 9, torch.float32, seed=s).to("vk") for s in (1, 2)]
    dist.all_reduce_coalesced(ts)
    for s, t in zip((1, 2), ts):
        if not _same(t, _ref([_data(r, 9, torch.float32, seed=s).to("vk")
                              for r in range(WORLD)], "sum")):
            fail.append("all_reduce_coalesced")


def _check_moves(rank, fail):
    for dtype in (torch.float32, torch.bfloat16, torch.int64, torch.bool):
        parts = [_data(r, 257, dtype).to("vk") for r in range(WORLD)]
        # broadcast from the last rank
        t = parts[rank].clone()
        dist.broadcast(t, src=WORLD - 1)
        if not _same(t, parts[-1]):
            fail.append(f"broadcast {dtype}")
        # all_gather, list and tensor forms
        outs = [torch.empty_like(parts[0]) for _ in range(WORLD)]
        dist.all_gather(outs, parts[rank])
        if not all(_same(o, p) for o, p in zip(outs, parts)):
            fail.append(f"all_gather {dtype}")
        flat = torch.empty(WORLD * 257, dtype=dtype, device="vk")
        dist.all_gather_into_tensor(flat, parts[rank])
        if not _same(flat, torch.cat(parts)):
            fail.append(f"all_gather_into_tensor {dtype}")
        # gather and scatter through rank 0
        outs = [torch.empty_like(parts[0]) for _ in range(WORLD)] if rank == 0 else None
        dist.gather(parts[rank], outs, dst=0)
        if rank == 0 and not all(_same(o, p) for o, p in zip(outs, parts)):
            fail.append(f"gather {dtype}")
        got = torch.empty_like(parts[0])
        dist.scatter(got, list(parts) if rank == 0 else None, src=0)
        if not _same(got, parts[rank]):
            fail.append(f"scatter {dtype}")
    # reduce to rank 1
    parts = [_data(r, 100, torch.float16).to("vk") for r in range(WORLD)]
    t = parts[rank].clone()
    dist.reduce(t, dst=1)
    if rank == 1 and not _same(t, _ref(parts, "sum")):
        fail.append("reduce")
    # reduce-scatter: rank r gets chunk r of the rank-ordered sum
    for dtype in (torch.float32, torch.bfloat16):
        full = [_data(r, WORLD * 33, dtype, seed=3).to("vk") for r in range(WORLD)]
        want = _ref([f.chunk(WORLD)[rank] for f in full], "sum")
        out = torch.empty(33, dtype=dtype, device="vk")
        dist.reduce_scatter_tensor(out, full[rank])
        if not _same(out, want):
            fail.append(f"reduce_scatter_tensor {dtype}")
        out = torch.empty(33, dtype=dtype, device="vk")
        dist.reduce_scatter(out, list(full[rank].chunk(WORLD)))
        if not _same(out, want):
            fail.append(f"reduce_scatter {dtype}")
    dist.barrier()
    # CPU tensors go to Gloo
    c = torch.ones(3) * (rank + 1)
    dist.all_reduce(c)
    if c.tolist() != [float(sum(range(1, WORLD + 1)))] * 3:
        fail.append("cpu all_reduce")
    objs = [None] * WORLD
    dist.all_gather_object(objs, {"rank": rank})
    if objs != [{"rank": r} for r in range(WORLD)]:
        fail.append("all_gather_object")


def _model(bn=False):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(6, 24)]
    if bn:
        layers.append(torch.nn.BatchNorm1d(24))
    layers += [torch.nn.Tanh(), torch.nn.Linear(24, 3)]
    return torch.nn.Sequential(*layers).to("vk")


def _batch(rank, step):
    g = torch.Generator().manual_seed(7919 * step + rank)
    return torch.randn(5, 6, generator=g).to("vk")


def _check_ddp(rank, fail):
    from torch.nn.parallel import DistributedDataParallel as DDP

    steps = 3
    # DDP: each rank's gradients divided by the world size, then summed in
    # rank order, then the same SGD step on every rank.
    model = _model()
    ddp = DDP(model, bucket_cap_mb=0.0005)  # several buckets
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
    for step in range(steps):
        opt.zero_grad()
        ddp(_batch(rank, step)).square().mean().backward()
        opt.step()
    # one process: the same, with the ranks' gradients combined in that order
    ref = _model()
    ropt = torch.optim.SGD(ref.parameters(), lr=0.05)
    for step in range(steps):
        grads = []
        for r in range(WORLD):
            ref.zero_grad()
            ref(_batch(r, step)).square().mean().backward()
            grads.append([p.grad.clone() for p in ref.parameters()])
        for i, p in enumerate(ref.parameters()):
            g = grads[0][i] / WORLD
            for r in range(1, WORLD):
                g = g + grads[r][i] / WORLD
            p.grad = g
        ropt.step()
    if not all(_same(a, b) for a, b in zip(model.parameters(), ref.parameters())):
        fail.append("ddp parameters differ from one process's")

    # batch norm with broadcast buffers, and uneven inputs under join()
    model = _model(bn=True)
    ddp = DDP(model)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.05)
    with ddp.join():
        for step in range(steps + rank):
            opt.zero_grad()
            ddp(_batch(rank, step)).square().mean().backward()
            opt.step()
    # (the ranks' running statistics differ after join: rank 1's last
    # forward ran alone; the parameters must not)
    params = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    pouts = [torch.empty_like(params) for _ in range(WORLD)]
    dist.all_gather(pouts, params)
    if not all(_same(pouts[0], o) for o in pouts):
        fail.append("ddp with batch norm and join: parameters differ between ranks")


def _check_async_ops(rank, fail):
    """Collectives issued with async_op=True while this thread goes on
    queueing work on the device; results checked after every wait."""
    x = _data(rank, 64 * 64, torch.float32, seed=9).reshape(64, 64).to("vk")
    parts = [[_data(r, 3000, torch.float32, seed=s).to("vk") for r in range(WORLD)]
             for s in range(4)]
    ts = [p[rank].clone() for p in parts]
    works = []
    y = x
    for t in ts:
        works.append(dist.all_reduce(t, async_op=True))
        for _ in range(3):
            y = torch.tanh(y @ x) * 0.5
    for w in works:
        w.wait()
    for t, p in zip(ts, parts):
        if not _same(t, _ref(p, "sum")):
            fail.append("async all_reduce")
    z = x
    for _ in range(3 * len(ts)):
        z = torch.tanh(z @ x) * 0.5
    if not _same(y, z):
        fail.append("device work queued during async collectives")
    # the same tensor, then a view of it, all-reduced again before any
    # wait: each call reads the sums of the one before (docs/log/M258)
    c = parts[2][rank].clone()
    ws = [dist.all_reduce(c, async_op=True), dist.all_reduce(c, async_op=True),
          dist.all_reduce(c[100:2000], async_op=True)]
    for w in ws:
        w.wait()
    r = _ref([_ref(parts[2], "sum")] * WORLD, "sum")
    r[100:2000] = _ref([r[100:2000]] * WORLD, "sum")
    if not _same(c, r):
        fail.append("async all_reduce of a tensor being all-reduced")
    # an error on the communication thread reaches the caller's wait()
    # (both ranks raise: after the exchange, as AVG of integers is refused)
    i = torch.ones(8, dtype=torch.int32, device="vk")
    try:
        dist.all_reduce(i, op=dist.ReduceOp.AVG)
        fail.append("all_reduce AVG of int32 did not raise")
    except (ValueError, RuntimeError):
        pass
    # a broadcast and an all-gather in flight at once, waited in reverse
    b = parts[0][rank].clone()
    outs = [torch.empty_like(b) for _ in range(WORLD)]
    w1 = dist.broadcast(b, src=0, async_op=True)
    w2 = dist.all_gather(outs, parts[1][rank], async_op=True)
    w2.wait()
    w1.wait()
    if not _same(b, parts[0][0]) or not all(_same(o, p) for o, p in zip(outs, parts[1])):
        fail.append("async broadcast and all_gather")


def _worker(rank, world, store_uri, transport, result_dir, asynchronous=True):
    global WORLD
    WORLD = world  # (read by the checks)
    os.environ["TORCH_VK_DIST_TRANSPORT"] = transport
    os.environ["TORCH_VK_DIST_ASYNC"] = "1" if asynchronous else "0"
    fail = []
    try:
        import torch_vulkan  # noqa: F401

        dist.init_process_group("vk", init_method=store_uri,
                                rank=rank, world_size=world)
        pg = dist.distributed_c10d._get_default_group()
        if pg.transport != transport or pg.asynchronous != asynchronous:
            fail.append(f"{pg}: wanted {transport}, asynchronous={asynchronous}")
        for check in (_check_allreduce, _check_moves, _check_async_ops, _check_ddp):
            check(rank, fail)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        fail.append(traceback.format_exc())
    with open(os.path.join(result_dir, f"rank{rank}.txt"), "w") as f:
        f.write("\n".join(fail))


@pytest.mark.parametrize("transport,world,asynchronous", [
    ("shm", 2, True), ("gloo", 2, True), ("shm", 3, True), ("shm", 2, False)])
def test_processes(transport, world, asynchronous, tmp_path):
    if transport == "gloo" and not dist.is_gloo_available():
        pytest.skip("PyTorch built without Gloo")
    store = tmp_path / "store"
    mp.spawn(_worker, args=(world, store.as_uri(), transport, str(tmp_path), asynchronous),
             nprocs=world)
    fails = [(tmp_path / f"rank{r}.txt").read_text() for r in range(world)]
    assert fails == [""] * world, "\n".join(f"rank {r}: {f}" for r, f in enumerate(fails) if f)


def _bits(a):
    """``a``'s bytes, for comparing results bit for bit (-0.0 against 0.0
    included, which ``torch.equal`` calls equal)."""
    return a.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _rank_order_worker(rank, world, store_uri, result_dir, asynchronous):
    """Every rank's all-reduce must give the bits of the rank-order
    reduction, ranks 2 and 3 included (which sum in place through rank 0's
    received values, docs/log/M259), with the communication thread and
    without it."""
    os.environ["TORCH_VK_DIST_TRANSPORT"] = "shm"
    os.environ["TORCH_VK_DIST_ASYNC"] = "1" if asynchronous else "0"
    fail = []
    try:
        import torch_vulkan  # noqa: F401

        dist.init_process_group("vk", init_method=store_uri, rank=rank, world_size=world)
        cases = [(torch.float32, op) for op in ("sum", "avg", "product")]
        cases += [(torch.int32, op) for op in ("sum", "product", "bxor")]
        cases += [(torch.complex64, "sum")]
        if _native_float64():
            cases += [(torch.float64, "sum")]
        for dtype, op in cases:
            for n in (1, 4099, 1 << 18):
                parts = [_data(r, n, dtype, seed=7).to("vk") for r in range(world)]
                if op == "product" and dtype.is_floating_point:
                    parts = [p * 0.25 + 1 for p in parts]
                t = parts[rank].clone()
                dist.all_reduce(t, op=_OPS[op])
                if not torch.equal(_bits(t), _bits(_ref(parts, op))):
                    fail.append(f"rank {rank}: all_reduce {op} {dtype} n={n}")
        # two buckets in flight, then the same tensor again
        a = _data(rank, 5000, torch.float32, seed=8).to("vk")
        b = a.clone()
        ws = [dist.all_reduce(a, async_op=True), dist.all_reduce(b, async_op=True)]
        for w in ws:
            w.wait()
        dist.all_reduce(a)
        ref = _ref([_data(r, 5000, torch.float32, seed=8).to("vk") for r in range(world)], "sum")
        if not torch.equal(_bits(b), _bits(ref)) or not torch.equal(
                _bits(a), _bits(_ref([ref] * world, "sum"))):
            fail.append(f"rank {rank}: all_reduce in flight")
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        fail.append(traceback.format_exc())
    with open(os.path.join(result_dir, f"rank{rank}.txt"), "w") as f:
        f.write("\n".join(fail))


def _native_float64():
    import torch_vulkan._kernels as k

    return k._native_has_float64()


@pytest.mark.parametrize("world,asynchronous", [(3, True), (3, False), (4, True), (4, False)])
def test_rank_order_on_every_rank(world, asynchronous, tmp_path):
    store = tmp_path / "store"
    mp.spawn(_rank_order_worker, args=(world, store.as_uri(), str(tmp_path), asynchronous),
             nprocs=world)
    fails = [(tmp_path / f"rank{r}.txt").read_text() for r in range(world)]
    assert fails == [""] * world, "\n".join(f for f in fails if f)


def _lost_peer_worker(rank, world, store_uri, result_dir, case, flags):
    """Rank 1 is late to an all-reduce ("late"), exits before making it
    ("lost"), or exits after DDP's set-up, so that rank 0's backward
    all-reduces its gradients alone ("ddp"). Rank 0 must be waited for,
    or fail with an error within the timeout, never hang or go on with
    unreduced values (the communication thread's error reaching wait():
    #366 lost it). ``flags``: the shared-memory control words (docs/log/M259)
    or the store's messages."""
    import time

    os.environ["TORCH_VK_DIST_TRANSPORT"] = "shm"
    os.environ["TORCH_VK_DIST_ASYNC"] = "1"
    os.environ["TORCH_VK_DIST_SHM_FLAGS"] = flags
    out = ""
    try:
        import torch_vulkan  # noqa: F401

        dist.init_process_group("vk", init_method=store_uri, rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=6))
        start = time.monotonic()
        try:
            if case == "ddp":
                torch.manual_seed(0)
                m = torch.nn.Linear(16, 4).to("vk")
                ddp = torch.nn.parallel.DistributedDataParallel(m)
                if rank == 1:
                    os._exit(0)
                start = time.monotonic()
                ddp(torch.ones(2, 16, device="vk")).sum().backward()
                out = "ok (backward returned)"
            else:
                x = torch.full((1000,), float(rank + 1), device="vk")
                if rank == 1:
                    if case == "lost":
                        os._exit(0)
                    time.sleep(2.0)
                start = time.monotonic()
                dist.all_reduce(x)
                out = f"ok {x[0].item()}"
        except Exception as e:  # noqa: BLE001
            out = f"raised after {time.monotonic() - start:.1f} s: {e}"
        if case == "late":
            dist.destroy_process_group()
    except Exception:
        out = traceback.format_exc()
    with open(os.path.join(result_dir, f"rank{rank}.txt"), "w") as f:
        f.write(out)
    if case != "late":
        os._exit(0)  # (skip the group's teardown, which would wait for the lost rank)


@pytest.mark.parametrize("flags", ["1", "0"])
@pytest.mark.parametrize("case", ["late", "lost", "ddp"])
def test_lost_or_late_peer(case, flags, tmp_path):
    """A late peer is waited for; a peer that exits makes the other rank's
    all-reduce, or DDP's backward, raise within the timeout."""
    store = tmp_path / "store"
    mp.spawn(_lost_peer_worker, args=(2, store.as_uri(), str(tmp_path), case, flags), nprocs=2)
    r0 = (tmp_path / "rank0.txt").read_text()
    if case == "late":
        assert r0 == "ok 3.0", r0
        assert (tmp_path / "rank1.txt").read_text() == "ok 3.0"
    else:
        assert r0.startswith("raised after"), r0
        assert float(r0.split()[2]) < 30, r0


def _failed_bucket_worker(rank, store_path, result_dir):
    """DDP on CPU tensors over a process group whose all-reduce Work is
    the vk group's ``_FutureWork`` with a failed future: backward must raise
    the collective's error. (Handing DDP the failed future itself crashed
    its reducer in ``parseCppCommHookResult``: ``Future.set_exception``
    leaves the C++ future completed with the exception as its value.)"""
    from torch.nn.parallel import DistributedDataParallel as DDP

    from torch_vulkan.distributed import _done, _FutureWork

    class _Failing(dist.ProcessGroup):
        def __init__(self):
            super().__init__(0, 1)

        def getBackendName(self):
            return "failing"

        def broadcast(self, tensors, opts):
            return _done(tensors)

        def allgather(self, outputs, inputs, opts=None):
            for out, inp in zip(outputs, inputs):
                for o in out:
                    o.copy_(inp[0])
            return _done(outputs)

        def allreduce(self, tensors, opts=None):
            fut = torch.futures.Future()
            fut.set_exception(RuntimeError("peer 1 lost"))
            return _FutureWork(fut)

    dist.init_process_group("gloo", store=dist.FileStore(store_path, 1), rank=0, world_size=1)
    ddp = DDP(torch.nn.Linear(8, 4), process_group=_Failing())
    try:
        ddp(torch.randn(2, 8)).sum().backward()
        out = "backward returned"
    except RuntimeError as e:
        out = f"raised: {e}"
    with open(os.path.join(result_dir, "out.txt"), "w") as f:
        f.write(out)
    os._exit(0)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs PyTorch built with Gloo")
def test_ddp_sees_a_failed_bucket(tmp_path):
    mp.spawn(_failed_bucket_worker, args=(str(tmp_path / "store"), str(tmp_path)), nprocs=1)
    out = (tmp_path / "out.txt").read_text()
    assert out.startswith("raised:") and "peer 1 lost" in out, out


def test_backend_registered():
    import torch_vulkan  # noqa: F401

    assert "vk" in dist.Backend.backend_list


def test_two_threads_queue_work():
    """The communication thread queues device work (copies, sums) while
    the training thread queues its own: both must come out right."""
    import threading

    import torch_vulkan  # noqa: F401

    g = torch.Generator().manual_seed(5)
    a = torch.randn(96, 96, generator=g)
    vs = [torch.randn(20000, generator=g) for _ in range(8)]
    want_a = a.to("vk")
    for _ in range(40):
        want_a = torch.tanh(want_a @ a.to("vk")) * 0.5
    want_a = want_a.cpu()
    want_v = [(v.to("vk") * 3 + 1).cpu() for v in vs]

    got_v = [None] * len(vs)

    def other():
        for i, v in enumerate(vs):
            got_v[i] = (v.to("vk") * 3 + 1).cpu()

    for _ in range(3):
        th = threading.Thread(target=other)
        th.start()
        x, av = a.to("vk"), a.to("vk")
        for _ in range(40):
            x = torch.tanh(x @ av) * 0.5
        th.join()
        assert torch.equal(x.cpu(), want_a)
        assert all(torch.equal(g_, w) for g_, w in zip(got_v, want_v))
