"""A ``torch.distributed`` backend for vk tensors (#252, docs/log/M253 to M255).

``import torch_vulkan`` registers it as ``"vk"``::

    dist.init_process_group("vk", ...)        # one process per vk device
    model = DistributedDataParallel(model.to("vk"))

Host memory is transport only. Every sum, product, minimum, maximum or
average of vk tensors is computed on the device by this project's kernels,
adding the ranks' values in rank order 0, 1, ..., W - 1 on every rank, so
every rank gets the same bits, and the same bits as one device adding the
same tensors in that order. 16-bit floats accumulate in float32 and round
once.

Bytes travel between processes through shared memory when every rank is
on one machine, and through Gloo's byte-moving collectives on ``uint8``
tensors otherwise (``TORCH_VK_DIST_TRANSPORT=shm`` or ``gloo`` chooses).
CPU tensors go to an ordinary Gloo group, so CPU collectives keep working.

Collectives on vk tensors run on a communication thread (M255): each
returns a Work at once, and DDP's backward goes on while bytes travel.
All-reduce is an all-gather followed by the sum (stage 1 of M253).
"""

import contextlib
import datetime
import os
import secrets
import socket
import sys
import weakref

import torch
import torch.distributed as dist

from . import _native
from torch._C._distributed_c10d import (
    AllgatherOptions,
    AllreduceCoalescedOptions,
    AllreduceOptions,
    BarrierOptions,
    BroadcastOptions,
    GatherOptions,
    ReduceOp,
    ReduceOptions,
    ReduceScatterOptions,
    ScatterOptions,
    _create_work_from_future,
)

__all__ = ["VkProcessGroup"]

_TIMEOUT = datetime.timedelta(minutes=30)


def _done(result):
    fut = torch.futures.Future()
    fut.set_result(result)
    return _create_work_from_future(fut)


def _passthrough(fut):
    return fut.wait()


class _FutureWork(dist.Work):
    """The ``Work`` of a collective running on the communication thread:
    ``wait()`` raises the collective's error. (The ``Work`` that
    ``_create_work_from_future`` makes returns True from ``wait()`` even
    when its future failed, which would leave the tensors quietly
    unreduced.)

    ``get_future()`` hands out a ``then()`` of the future rather than the
    future itself. ``Future.set_exception`` keeps the error on the Python
    side only: to C++ the future has completed with the exception object as
    its value, and DDP's reducer, reading that value as the bucket's
    tensors, crashed. A ``then()`` callback that raises fails its future in
    C++, so the reducer's ``value()`` raises the collective's error instead,
    as gloo's futures do (docs/log/M254)."""

    def __init__(self, fut):
        super().__init__()
        self._fut = fut
        self._cfut = None

    def wait(self, timeout=None):
        self._fut.wait()  # (raises the future's error)
        return True

    def synchronize(self):
        self._fut.wait()

    def is_completed(self):
        return self._fut.done()

    def is_success(self):
        if not self._fut.done():
            raise RuntimeError("vk process group: is_success() of a collective still running")
        return self.exception() is None

    def exception(self):
        if not self._fut.done():
            return None
        try:
            self._fut.value()
        except Exception as e:  # noqa: BLE001
            return e
        return None

    def result(self):
        return self._fut.wait()

    def get_future(self):
        if self._cfut is None:
            self._cfut = self._fut.then(_passthrough)
        return self._cfut


def _red_op(op):
    """A ReduceOp (or its RedOpType) as a RedOpType."""
    return getattr(op, "op", op)


def _to_bytes(t):
    """The tensor's elements, contiguous, as a CPU uint8 tensor (a copy)."""
    t = t.detach()
    if t.device.type != "cpu":
        t = t.contiguous().cpu()
    else:
        t = t.contiguous().clone()
    return t.reshape(-1).view(torch.uint8)


def _from_bytes(buf, like):
    """Bytes (a CPU uint8 tensor) read as a CPU tensor shaped like ``like``."""
    if like.numel() == 0:
        return torch.empty(like.shape, dtype=like.dtype)
    return buf.view(like.dtype).reshape(like.shape)


_FLOAT16 = (torch.float16, torch.bfloat16)


def _reduce(parts, op, world):
    """Reduce ``parts`` (one device tensor per rank, in rank order) on the
    device, left to right. Returns a new tensor in the parts' dtype."""
    op = _red_op(op)
    dtype = parts[0].dtype
    if op == ReduceOp.RedOpType.PREMUL_SUM:
        raise NotImplementedError("vk process group: PREMUL_SUM is not supported yet")
    if dtype == torch.bool:
        # As Gloo and NCCL: SUM and MAX are "any", PRODUCT and MIN "all".
        if op in (ReduceOp.RedOpType.SUM, ReduceOp.RedOpType.MAX, ReduceOp.RedOpType.BOR):
            fn = torch.logical_or
        elif op in (ReduceOp.RedOpType.PRODUCT, ReduceOp.RedOpType.MIN,
                    ReduceOp.RedOpType.BAND):
            fn = torch.logical_and
        elif op == ReduceOp.RedOpType.BXOR:
            fn = torch.logical_xor
        else:
            raise ValueError(f"vk process group: {op} is not defined for bool tensors")
        acc = parts[0]
        for p in parts[1:]:
            acc = fn(acc, p)
        return acc
    if op in (ReduceOp.RedOpType.SUM, ReduceOp.RedOpType.AVG, ReduceOp.RedOpType.PRODUCT):
        if op == ReduceOp.RedOpType.AVG and not (dtype.is_floating_point or dtype.is_complex):
            raise ValueError(f"vk process group: AVG needs a floating-point tensor, not {dtype}")
        wide = dtype in _FLOAT16
        acc = parts[0].float() if wide else parts[0]
        for p in parts[1:]:
            q = p.float() if wide else p
            acc = acc * q if op == ReduceOp.RedOpType.PRODUCT else acc + q
        if op == ReduceOp.RedOpType.AVG:
            acc = acc / world
        return acc.to(dtype) if wide else acc
    if dtype.is_complex and op in (ReduceOp.RedOpType.MIN, ReduceOp.RedOpType.MAX):
        raise ValueError(f"vk process group: {op} is not defined for complex tensors")
    fn = {
        ReduceOp.RedOpType.MIN: torch.minimum,
        ReduceOp.RedOpType.MAX: torch.maximum,
        ReduceOp.RedOpType.BAND: torch.bitwise_and,
        ReduceOp.RedOpType.BOR: torch.bitwise_or,
        ReduceOp.RedOpType.BXOR: torch.bitwise_xor,
    }.get(op)
    if fn is None:
        raise NotImplementedError(f"vk process group: {op} is not supported")
    acc = parts[0]
    for p in parts[1:]:
        acc = fn(acc, p)
    return acc


_IN_PLACE = {
    ReduceOp.RedOpType.SUM: "add_",
    ReduceOp.RedOpType.AVG: "add_",
    ReduceOp.RedOpType.PRODUCT: "mul_",
    ReduceOp.RedOpType.BAND: "bitwise_and_",
    ReduceOp.RedOpType.BOR: "bitwise_or_",
    ReduceOp.RedOpType.BXOR: "bitwise_xor_",
}


def _reduce_in_place(t, part, op, rank, world):
    """The reduction of ``_reduce`` written straight into ``t`` (rank
    ``rank``'s own values), without a new tensor or a copy back: ((p0 +
    p1) + p2) + ... in rank order, each operation commutative (IEEE
    addition and multiplication, and the bitwise operations, give the same
    bits either way round). Rank 0 or 1 does t op= the other of p0 and p1,
    then t op= p2, p3, ... Rank r >= 2 first reduces p0 .. p(r-1) into
    rank 0's received values (which the call owns), then t op= that
    (the same bits as that op= t), then t op= p(r+1), ... Returns False
    where this does not apply: 16-bit floats (which accumulate in
    float32), bool, and MIN and MAX (whose choice between -0 and +0 may
    depend on the order of the arguments). ``part(q)`` is rank q's values
    on the device, a tensor the caller may overwrite (docs/log/M259)."""
    op = _red_op(op)
    name = _IN_PLACE.get(op)
    if name is None or t.dtype in _FLOAT16 or t.dtype == torch.bool:
        return False
    if op == ReduceOp.RedOpType.AVG and not (t.dtype.is_floating_point or t.dtype.is_complex):
        raise ValueError(f"vk process group: AVG needs a floating-point tensor, not {t.dtype}")
    if op == ReduceOp.RedOpType.PREMUL_SUM:
        return False
    if rank <= 1:
        fn = getattr(t, name)
        for q in [1 - rank] + list(range(2, world)):
            fn(part(q))
    else:
        acc = part(0)
        for q in range(1, rank):
            getattr(acc, name)(part(q))
        fn = getattr(t, name)
        fn(acc)
        for q in range(rank + 1, world):
            fn(part(q))
    if op == ReduceOp.RedOpType.AVG:
        t.div_(world)
    return True


# ---------------------------------------------------------------- host copies
#
# An all-reduce's tensor goes to the host and the peers' values come back
# to the device (docs/log/M258). A plain ``.cpu()`` or ``.to("vk")``
# waits for all the work queued on the device, the rest of the backward
# included. Instead, the caller records a timeline value when it issues the
# all-reduce (everything that wrote the tensor was queued before it), and
# the communication thread copies the tensor out of the device's mapping
# once that batch has finished; the peers' values go into receive buffers
# kept from one call to the next, each written once the sums that last
# read it have finished. Unmapped memory is copied as before, after all the
# queued work.

# Receive buffers kept per device, size and peer: a new one is used while
# the sums reading the last one may still be queued.
_RECV_RING = 2


def _flush(t):
    """Submits the work queued on ``t``'s device; the timeline value that
    signals its end."""
    return _native.flush_for(t.data_ptr())


def _fast_copies(t):
    return t.is_contiguous() and t.numel() > 0 and not t.is_conj() and not t.is_neg()


class _HostCopies:
    """A group's buffers for its all-reduces' host copies, and what its own
    device work has written: per device, (lo, hi, value) for each range of
    device memory written by work that the batch ``value`` ends."""

    def __init__(self):
        self._recv, self._written = {}, {}

    def fill(self, t, after):
        """A function that writes ``t``'s bytes into a CPU uint8 tensor
        (the transport's buffer, shared memory say) once the batch
        ``after`` has finished, and the group's own earlier work writing
        those bytes (an all-reduce of the same tensor, say)."""
        n = t.numel() * t.element_size()
        lo, hi = t.data_ptr(), t.data_ptr() + n
        written = self._written.setdefault(t.device, [])
        wait = max([after] + [v for (l, h, v) in written if l < hi and lo < h])
        # (later calls were issued after this one, so the batch they wait
        # for ends everything up to this one's: an entry for work submitted
        # by then is no longer needed)
        written[:] = [w for w in written if w[2] > after]

        def fill(buf):
            _native.read_after(t.data_ptr(), buf.data_ptr(), n, wait)
        return fill

    def recv(self, t, slot, data, used):
        """The bytes ``data`` (a CPU uint8 tensor) in a receive buffer for
        ``t``'s device, size and ``slot``, read as a tensor like ``t``; the
        buffer is appended to ``used`` (for ``finished``). ``data`` may be
        the transport's own memory: it is copied before this returns."""
        n = t.numel() * t.element_size()
        ring = self._recv.setdefault((t.device, n, slot), [])
        if len(ring) < _RECV_RING:
            # (a new buffer's memory may still be in use by queued work, as
            # the pool reuses memory in stream order: wait for all of it)
            buf = torch.empty(n, dtype=torch.uint8, device=t.device)
            entry = [buf, _flush(buf)]
        else:
            entry = ring.pop(0)
        ring.append(entry)
        buf, last = entry
        data = data.contiguous()
        _native.write_after(buf.data_ptr(), data.data_ptr(), n, last)
        used.append(entry)
        return buf.view(t.dtype).view(t.shape)

    def finished(self, t, used):
        """Submits the reduction just queued into ``t`` from the buffers
        ``used``, and records what it writes and reads."""
        value = _flush(t)
        n = t.numel() * t.element_size()
        self._written.setdefault(t.device, []).append((t.data_ptr(), t.data_ptr() + n, value))
        for entry in used:
            entry[1] = value


# ---------------------------------------------------------------- transports
#
# A transport moves bytes (CPU uint8 tensors) and nothing else. Every rank
# calls each of its methods in the same order, as with any collective.


class _GlooTransport:
    """Bytes through a Gloo group's all-gather and broadcast of uint8
    tensors: across machines, or anywhere by choice."""

    name = "gloo"

    def __init__(self, gloo, rank, world):
        self.gloo, self.rank, self.world = gloo, rank, world

    def allgather(self, data):
        """Every rank's ``data`` (the same number of bytes on every rank)."""
        out = [torch.empty_like(data) for _ in range(self.world)]
        self.gloo.allgather([out], [data]).wait()
        return out

    def allgather_with(self, nbytes, fill, use):
        """``allgather`` of the ``nbytes`` bytes ``fill(buf)`` writes into
        a CPU uint8 tensor; calls ``use(q, bytes)`` for each other rank q."""
        data = torch.empty(nbytes, dtype=torch.uint8)
        if nbytes:
            fill(data)
        for q, b in enumerate(self.allgather(data)):
            if q != self.rank:
                use(q, b)

    def broadcast(self, data, root, nbytes):
        buf = data if self.rank == root else torch.empty(nbytes, dtype=torch.uint8)
        opts = BroadcastOptions()
        opts.rootRank = root
        self.gloo.broadcast([buf], opts).wait()
        return buf

    def scatter(self, pieces, root, nbytes):
        """Rank r gets ``pieces[r]`` from the root (nbytes each)."""
        out = torch.empty(nbytes, dtype=torch.uint8)
        opts = ScatterOptions()
        opts.rootRank = root
        self.gloo.scatter([out], [pieces] if self.rank == root else [], opts).wait()
        return out

    def gather(self, data, root):
        out = [torch.empty_like(data) for _ in range(self.world)] if self.rank == root else []
        opts = GatherOptions()
        opts.rootRank = root
        self.gloo.gather([out] if self.rank == root else [], [data], opts).wait()
        return out

    def barrier(self):
        self.gloo.barrier().wait()

    def close(self):
        pass


@contextlib.contextmanager
def _untracked():
    """Keep multiprocessing's resource tracker out of our segments. Before
    Python 3.13 it registers every segment a process opens and unlinks it
    when that process exits, under the owner still using it; and processes
    started by one parent share one tracker, so one rank's bookkeeping
    undoes another's. Each owner unlinks its own segment instead (close())."""
    if sys.version_info >= (3, 13) or os.name != "posix":
        yield
        return
    from multiprocessing import resource_tracker

    reg, unreg = resource_tracker.register, resource_tracker.unregister
    resource_tracker.register = resource_tracker.unregister = lambda *a, **k: None
    try:
        yield
    finally:
        resource_tracker.register, resource_tracker.unregister = reg, unreg


def _open_shm(name, create=False, size=0):
    from multiprocessing import shared_memory

    kw = {"track": False} if sys.version_info >= (3, 13) else {}
    with _untracked():
        return shared_memory.SharedMemory(name=name, create=create, size=size, **kw)


def _unlink_shm(shm):
    with _untracked():
        shm.unlink()


class _ShmTransport:
    """Bytes through shared memory, for ranks on one machine.

    Each rank owns one segment and writes its message there; the store
    says which segment and how many bytes, and the readers say when they
    have copied it out, before the owner writes its next message. Every
    call is a rendezvous of all the ranks.
    """

    name = "shm"

    def __init__(self, store, rank, world, timeout):
        self.store, self.rank, self.world, self.timeout = store, rank, world, timeout
        if rank == 0:
            store.set("tag", secrets.token_hex(4))
        self.tag = store.get("tag").decode()
        self.seq = 0
        self.mine = None  # (SharedMemory, generation)
        self.gen = 0
        self.peers = {}  # rank -> SharedMemory, the segment it last named
        self.last = None  # the sequence number of my last message
        self._timeout_s = (timeout.total_seconds() if isinstance(timeout, datetime.timedelta)
                           else float(timeout))
        # Each rank's control words, in a small segment of its own (words:
        # 0 the sequence number + 1 of its last message, 1 its size, 2 its
        # segment's generation, 3 + p rank p's acknowledgement of it),
        # written with release and read with acquire ordering; or None to
        # signal through the store (TORCH_VK_DIST_SHM_FLAGS=0). Rank 0
        # decides, so that all agree.
        self.ctrl = self.ctrl_peers = None
        if rank == 0:
            store.set("flags", "0" if os.environ.get("TORCH_VK_DIST_SHM_FLAGS", "").strip() == "0" else "1")
        if store.get("flags").decode() == "1":
            self.ctrl = self._control(rank, create=True)
            store.set(f"ctrl/{rank}", "")
            self._wait([f"ctrl/{p}" for p in range(world)])
            self.ctrl_peers = {q: self._control(q) for q in range(world) if q != rank}

    def _control(self, rank, create=False):
        """Rank ``rank``'s control segment and an int64 view of its words."""
        shm = _open_shm(f"tvk{self.tag}_{rank}_c", create=create, size=8 * (3 + self.world))
        words = torch.frombuffer(shm.buf, dtype=torch.int64, count=3 + self.world)
        if create:
            words.zero_()
        return shm, words

    def _await(self, ptr, value, what):
        if not _native.shm_wait_acquire(ptr, value, self._timeout_s):
            raise RuntimeError(f"vk process group: {what} within {self._timeout_s:g} s "
                               "(did a rank exit or stop?)")

    def _wait(self, keys):
        self.store.wait(keys, self.timeout)

    def _segment(self, nbytes):
        shm = self.mine
        if shm is not None and shm.size >= nbytes:
            return shm
        if shm is not None:
            shm.close()
            _unlink_shm(shm)
        self.gen += 1
        size = max(nbytes, 2 * (shm.size if shm is not None else 0), 1 << 20)
        self.mine = _open_shm(self._name(self.rank, self.gen), create=True, size=size)
        return self.mine

    def _name(self, rank, gen):
        """The name of rank ``rank``'s segment of generation ``gen``."""
        return f"tvk{self.tag}_{rank}_{gen}"

    def _retire(self):
        """Wait until every peer has read my previous message."""
        n = self.last
        if n is None:
            return
        if self.ctrl is not None:
            w = self.ctrl[1]
            for p in range(self.world):
                if p != self.rank:
                    self._await(w.data_ptr() + 8 * (3 + p), n + 1, f"rank {p} did not read message {n}")
            self.last = None
            return
        keys = [f"{n}/ack/{self.rank}/{p}" for p in range(self.world) if p != self.rank]
        self._wait(keys)
        for k in keys + [f"{n}/msg/{self.rank}"]:
            try:
                self.store.delete_key(k)
            except Exception:
                pass
        self.last = None

    def _exchange(self, data, read, fill=None, use=None):
        """Post ``data`` (a list of CPU uint8 tensors, concatenated; or None),
        and read ``read(q)`` = None or (offset, nbytes) bytes of rank q's
        message. Returns {q: bytes}. With ``fill = (nbytes, f)``, the
        message is what ``f(buf)`` writes into this rank's segment; with
        ``use``, ``use(q, bytes)`` is given a view of rank q's segment
        (valid only during the call) in place of a copy in the result."""
        n = self.seq
        self.seq += 1
        self._retire()
        total = self._post(data, fill)
        posted = data is not None or fill is not None
        if self.ctrl is not None:
            w = self.ctrl[1]
            w[1], w[2] = total, self.gen if posted else 0
            _native.shm_store_release(w.data_ptr(), n + 1)
        else:
            self.store.set(f"{n}/msg/{self.rank}", f"{self.mine.name if posted else '-'} {total}")
        self.last = n
        got = {}
        for q in range(self.world):
            if q == self.rank:
                continue
            if self.ctrl is not None:
                w = self.ctrl_peers[q][1]
                self._await(w.data_ptr(), n + 1, f"rank {q} did not post message {n}")
                total, gen = int(w[1]), int(w[2])
                name = self._name(q, gen) if gen else "-"
            else:
                key = f"{n}/msg/{q}"
                self._wait([key])
                name, total = self.store.get(key).decode().split()
                total = int(total)
            want = read(q)
            if want is not None and name != "-":
                self._read(q, name, total, want, use, got)
            if self.ctrl is not None:
                _native.shm_store_release(w.data_ptr() + 8 * (3 + self.rank), n + 1)
            else:
                self.store.set(f"{n}/ack/{q}/{self.rank}", "")
        return got

    def _post(self, data, fill):
        """Writes this rank's message into its segment; returns its size."""
        if fill is not None:
            total, f = fill
            shm = self._segment(total)
            if total:
                f(torch.frombuffer(shm.buf, dtype=torch.uint8, count=total))
            return total
        if data is None:
            return 0
        total = sum(d.numel() for d in data)
        shm = self._segment(total)
        off = 0
        for d in data:
            if d.numel():
                torch.frombuffer(shm.buf, dtype=torch.uint8, count=d.numel(), offset=off).copy_(d)
            off += d.numel()
        return total

    def _read(self, q, name, total, want, use, got):
        off, nbytes = want
        if off + nbytes > total:
            raise RuntimeError("vk process group: ranks disagree on a message's size")
        seg = self.peers.get(q)
        if seg is None or seg.name.lstrip("/") != name.lstrip("/"):
            if seg is not None:
                seg.close()
            seg = self.peers[q] = _open_shm(name)
        if use is not None:
            use(q, torch.frombuffer(seg.buf, dtype=torch.uint8, count=nbytes, offset=off)
                if nbytes else torch.empty(0, dtype=torch.uint8))
        else:
            out = torch.empty(nbytes, dtype=torch.uint8)
            if nbytes:
                out.copy_(torch.frombuffer(seg.buf, dtype=torch.uint8, count=nbytes, offset=off))
            got[q] = out

    def allgather(self, data):
        nbytes = data.numel()
        got = self._exchange([data], lambda q: (0, nbytes))
        return [data if r == self.rank else got[r] for r in range(self.world)]

    def allgather_with(self, nbytes, fill, use):
        """``allgather`` without staging copies: ``fill(buf)`` writes this
        rank's ``nbytes`` bytes straight into its segment, and ``use(q,
        bytes)`` reads rank q's straight from q's segment."""
        self._exchange(None, lambda q: (0, nbytes), fill=(nbytes, fill), use=use)

    def broadcast(self, data, root, nbytes):
        if self.rank == root:
            self._exchange([data], lambda q: None)
            return data
        return self._exchange(None, lambda q: (0, nbytes) if q == root else None)[root]

    def scatter(self, pieces, root, nbytes):
        if self.rank == root:
            self._exchange(list(pieces), lambda q: None)
            return pieces[root]
        return self._exchange(
            None, lambda q: (self.rank * nbytes, nbytes) if q == root else None)[root]

    def gather(self, data, root):
        nbytes = data.numel()
        if self.rank == root:
            got = self._exchange(None, lambda q: (0, nbytes))
            return [data if r == root else got[r] for r in range(self.world)]
        self._exchange([data], lambda q: None)
        return []

    def barrier(self):
        self._exchange(None, lambda q: None)

    def close(self):
        try:
            self._retire()
        except Exception:
            pass
        for seg in self.peers.values():
            try:
                seg.close()
            except Exception:
                pass
        self.peers = {}
        controls = list((self.ctrl_peers or {}).values()) + ([self.ctrl] if self.ctrl else [])
        mine = self.ctrl[0] if self.ctrl else None
        shms = [shm for shm, _ in controls]
        # (the int64 views pin the mappings: drop them before closing)
        self.ctrl = self.ctrl_peers = controls = None
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass
        if mine is not None:
            try:
                _unlink_shm(mine)
            except Exception:
                pass
        if self.mine is not None:
            try:
                self.mine.close()
                _unlink_shm(self.mine)
            except Exception:
                pass
            self.mine = None


def _choose_transport(store, rank, world, timeout):
    kind = os.environ.get("TORCH_VK_DIST_TRANSPORT", "").strip().lower()
    if kind not in ("", "shm", "gloo"):
        raise ValueError(f"TORCH_VK_DIST_TRANSPORT={kind!r}: expected shm or gloo")
    if not kind:
        # shm when every rank is on this machine (the usual torchrun case)
        store.set(f"host/{rank}", socket.gethostname())
        keys = [f"host/{r}" for r in range(world)]
        store.wait(keys, timeout)
        hosts = {store.get(k) for k in keys}
        kind = "shm" if len(hosts) == 1 else "gloo"
    if kind == "gloo":
        if not dist.is_gloo_available():
            raise RuntimeError("vk process group: the gloo transport needs PyTorch built with Gloo")
        # (a Gloo group of its own: the group's CPU collectives may run on
        # another thread at the same time, and each Gloo group's operations
        # must come in the same order on every rank)
        gloo = dist.ProcessGroupGloo(dist.PrefixStore("gloo", store), rank, world, timeout)
        return _GlooTransport(gloo, rank, world)
    return _ShmTransport(dist.PrefixStore("shm", store), rank, world, timeout)


# ------------------------------------------------------------- process group


def _vk(tensors):
    devs = {t.device.type for t in tensors if t is not None}
    if devs == {"vk"}:
        return True
    if "vk" in devs:
        raise ValueError("vk process group: a collective mixes vk and other tensors")
    return False


def _flat(lists):
    return [t for ts in lists for t in ts]


def _async_default():
    v = os.environ.get("TORCH_VK_DIST_ASYNC", "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"TORCH_VK_DIST_ASYNC={v!r}: expected 0 or 1")
    return v == "1"


class _CommThread:
    """Runs a group's collectives one at a time, in the order they were
    issued (the same order on every rank), on a thread of their own, so
    the caller (DDP's reducer, in the backward) goes on queueing work on
    the device while bytes travel (docs/log/M255)."""

    def __init__(self, name):
        import queue
        import threading

        self._jobs = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fn, fut = job
            try:
                result = fn()
            except BaseException as e:  # noqa: BLE001 (handed to the waiter)
                fut.set_exception(e)
            else:
                fut.set_result(result)

    def submit(self, fn):
        fut = torch.futures.Future()
        self._jobs.put((fn, fut))
        return fut

    def stop(self):
        self._jobs.put(None)
        self._thread.join(timeout=60)


class VkProcessGroup(dist.ProcessGroup):
    """A process group whose collectives on vk tensors compute on the
    device and move only bytes between processes. CPU tensors go to Gloo.

    Collectives on vk tensors run on a communication thread: each returns a
    ``Work`` at once, completed when the result has been queued on the
    device (the device's one in-order queue runs anything queued after
    ``wait()`` after it). ``TORCH_VK_DIST_ASYNC=0`` runs them on the
    calling thread instead, each finished before it returns."""

    def __init__(self, store, rank, world, timeout=_TIMEOUT):
        super().__init__(rank, world)
        self._rank, self._world = rank, world
        self._gloo = None
        if dist.is_gloo_available():
            self._gloo = dist.ProcessGroupGloo(dist.PrefixStore("gloo", store), rank, world, timeout)
        self._transport = _choose_transport(dist.PrefixStore("vk", store), rank, world, timeout)
        self._copies = _HostCopies()
        self._comm = _CommThread(f"vk-pg-{rank}") if _async_default() else None
        weakref.finalize(self, VkProcessGroup._close, self._comm, self._transport)

    @staticmethod
    def _close(comm, transport):
        if comm is not None:
            comm.stop()
        transport.close()

    def getBackendName(self):
        return "vk"

    @property
    def transport(self):
        """``"shm"`` or ``"gloo"``: how this group moves bytes."""
        return self._transport.name

    @property
    def asynchronous(self):
        """Whether collectives on vk tensors run on the communication thread."""
        return self._comm is not None

    def _cpu(self):
        if self._gloo is None:
            raise RuntimeError("vk process group: CPU tensors need PyTorch built with Gloo")
        return self._gloo

    def _run(self, fn):
        """A Work for ``fn()`` (which returns the output tensors): on the
        communication thread, or now."""
        if self._comm is None:
            return _done(fn())
        return _FutureWork(self._comm.submit(fn))

    # -- the collectives themselves, on the thread that runs them

    def _parts(self, t, got):
        return [t if r == self._rank else _from_bytes(b, t).to(t.device)
                for r, b in enumerate(got)]

    def _allreduce_now(self, tensors, op, after=None):
        """All-reduce ``tensors``; ``after`` (from ``_issue``) is the
        timeline value by which everything that wrote them was submitted,
        or None to copy them as a plain ``.cpu()`` does."""
        for t in tensors:
            if after is None or t.device != tensors[0].device or not _fast_copies(t):
                got = self._transport.allgather(_to_bytes(t))
                part = lambda q: _from_bytes(got[q], t).to(t.device)  # noqa: E731,B023
                if not _reduce_in_place(t, part, op, self._rank, self._world):
                    t.copy_(_reduce(self._parts(t, got), op, self._world))
                continue
            used, got = [], {}
            nbytes = t.numel() * t.element_size()
            self._transport.allgather_with(
                nbytes, self._copies.fill(t, after),
                lambda q, view: got.__setitem__(q, self._copies.recv(t, q, view, used)))  # noqa: B023
            part = got.__getitem__
            if not _reduce_in_place(t, part, op, self._rank, self._world):
                parts = [t if r == self._rank else part(r) for r in range(self._world)]
                t.copy_(_reduce(parts, op, self._world))
            self._copies.finished(t, used)
        return tensors

    @staticmethod
    def _issue(tensors):
        """The timeline value by which the work queued so far on the
        tensors' device (everything that wrote them) is submitted."""
        return _flush(tensors[0]) if tensors and tensors[0].numel() > 0 else None

    def _allgather_now(self, outs, t):
        got = self._transport.allgather(_to_bytes(t))
        for r, (o, b) in enumerate(zip(outs, got, strict=True)):
            o.copy_(t if r == self._rank else _from_bytes(b, t))

    def _reduce_scatter_now(self, out, ins, op):
        if len(ins) != self._world:
            raise ValueError("vk process group: reduce_scatter needs one input per rank")
        mine = ins[self._rank]
        for i in ins:
            if i.shape != mine.shape or i.dtype != mine.dtype:
                raise ValueError("vk process group: reduce_scatter's inputs differ in shape")
        # Stage 1: every rank's inputs travel to every rank; rank r reads
        # only its chunk r (shm) and sums it in rank order.
        nbytes = mine.numel() * mine.element_size()
        got = self._transport.allgather(torch.cat([_to_bytes(i) for i in ins]))
        lo = self._rank * nbytes
        parts = [mine if r == self._rank
                 else _from_bytes(b[lo:lo + nbytes], mine).to(mine.device)
                 for r, b in enumerate(got)]
        out.copy_(_reduce(parts, op, self._world))

    def _gather_now(self, outs, t, root):
        got = self._transport.gather(_to_bytes(t), root)
        if self._rank == root:
            for r, (o, b) in enumerate(zip(outs, got, strict=True)):
                o.copy_(t if r == self._rank else _from_bytes(b, t))

    # -- all-reduce

    def allreduce(self, tensors, opts=AllreduceOptions()):
        if not _vk(tensors):
            return self._cpu().allreduce(tensors, opts)
        op = opts.reduceOp
        after = self._issue(tensors)
        return self._run(lambda: self._allreduce_now(tensors, op, after))

    def allreduce_coalesced(self, tensors, opts=AllreduceCoalescedOptions()):
        if not _vk(tensors):
            return self._cpu().allreduce_coalesced(tensors, opts)
        op = opts.reduceOp
        after = self._issue(tensors)
        return self._run(lambda: self._allreduce_now(tensors, op, after))

    def reduce(self, tensors, opts=ReduceOptions()):
        if not _vk(tensors):
            return self._cpu().reduce(tensors, opts)
        t, root, op = tensors[opts.rootTensor], opts.rootRank, opts.reduceOp

        def run():
            got = self._transport.gather(_to_bytes(t), root)
            if self._rank == root:
                t.copy_(_reduce(self._parts(t, got), op, self._world))
            return tensors
        return self._run(run)

    # -- moving data

    def broadcast(self, tensors, opts=BroadcastOptions()):
        if not _vk(tensors):
            return self._cpu().broadcast(tensors, opts)
        t, root = tensors[opts.rootTensor], opts.rootRank

        def run():
            nbytes = t.numel() * t.element_size()
            data = _to_bytes(t) if self._rank == root else None
            got = self._transport.broadcast(data, root, nbytes)
            if self._rank != root:
                t.copy_(_from_bytes(got, t))
            return tensors
        return self._run(run)

    def allgather(self, output_tensors, input_tensors, opts=AllgatherOptions()):
        if not _vk(input_tensors + _flat(output_tensors)):
            return self._cpu().allgather(output_tensors, input_tensors, opts)

        def run():
            for outs, t in zip(output_tensors, input_tensors, strict=True):
                self._allgather_now(outs, t)
            return output_tensors
        return self._run(run)

    def _allgather_base(self, output, input, opts=AllgatherOptions()):
        if not _vk([output, input]):
            return self._cpu()._allgather_base(output, input, opts)

        def run():
            self._allgather_now(list(output.chunk(self._world)), input)
            return [output]
        return self._run(run)

    all_gather_single = _allgather_base

    def allgather_into_tensor_coalesced(self, outputs, inputs, opts=AllgatherOptions()):
        if not _vk(outputs + inputs):
            return self._cpu().allgather_into_tensor_coalesced(outputs, inputs, opts)

        def run():
            for o, i in zip(outputs, inputs, strict=True):
                self._allgather_now(list(o.chunk(self._world)), i)
            return outputs
        return self._run(run)

    all_gather_single_coalesced = allgather_into_tensor_coalesced

    def allgather_coalesced(self, output_lists, input_list, opts=AllgatherOptions()):
        if not _vk(input_list + _flat(output_lists)):
            return self._cpu().allgather_coalesced(output_lists, input_list, opts)

        def run():
            for outs, t in zip(output_lists, input_list, strict=True):
                self._allgather_now(outs, t)
            return output_lists
        return self._run(run)

    def gather(self, output_tensors, input_tensors, opts=GatherOptions()):
        if not _vk(input_tensors + _flat(output_tensors)):
            return self._cpu().gather(output_tensors, input_tensors, opts)
        root = opts.rootRank

        def run():
            self._gather_now(output_tensors[0] if self._rank == root else [],
                             input_tensors[0], root)
            return output_tensors
        return self._run(run)

    def gather_single(self, output, input, opts=GatherOptions()):
        if not _vk([output, input]):
            return self._cpu().gather_single(output, input, opts)
        root = opts.rootRank

        def run():
            outs = list(output.chunk(self._world)) if self._rank == root else []
            self._gather_now(outs, input, root)
            return [output] if self._rank == root else []
        return self._run(run)

    def scatter(self, output_tensors, input_tensors, opts=ScatterOptions()):
        if not _vk(output_tensors + _flat(input_tensors)):
            return self._cpu().scatter(output_tensors, input_tensors, opts)
        root = opts.rootRank

        def run():
            out = output_tensors[0]
            nbytes = out.numel() * out.element_size()
            pieces = [_to_bytes(i) for i in input_tensors[0]] if self._rank == root else None
            out.copy_(_from_bytes(self._transport.scatter(pieces, root, nbytes), out))
            return output_tensors
        return self._run(run)

    # -- reduce-scatter

    def reduce_scatter(self, output_tensors, input_tensors, opts=ReduceScatterOptions()):
        if not _vk(output_tensors + _flat(input_tensors)):
            return self._cpu().reduce_scatter(output_tensors, input_tensors, opts)
        op = opts.reduceOp

        def run():
            for out, ins in zip(output_tensors, input_tensors, strict=True):
                self._reduce_scatter_now(out, ins, op)
            return output_tensors
        return self._run(run)

    def _reduce_scatter_base(self, output, input, opts=ReduceScatterOptions()):
        if not _vk([output, input]):
            return self._cpu()._reduce_scatter_base(output, input, opts)
        op = opts.reduceOp

        def run():
            self._reduce_scatter_now(output, list(input.chunk(self._world)), op)
            return [output]
        return self._run(run)

    reduce_scatter_single = _reduce_scatter_base

    def reduce_scatter_tensor_coalesced(self, outputs, inputs, opts=ReduceScatterOptions()):
        if not _vk(outputs + inputs):
            return self._cpu().reduce_scatter_tensor_coalesced(outputs, inputs, opts)
        op = opts.reduceOp

        def run():
            for o, i in zip(outputs, inputs, strict=True):
                self._reduce_scatter_now(o, list(i.chunk(self._world)), op)
            return outputs
        return self._run(run)

    reduce_scatter_single_coalesced = reduce_scatter_tensor_coalesced

    # -- synchronisation

    def barrier(self, opts=BarrierOptions()):
        # (after the collectives issued before it, as on the other backends)
        def run():
            self._transport.barrier()
            return []
        return self._run(run)

    def __repr__(self):
        mode = "async" if self.asynchronous else "sync"
        return (f"VkProcessGroup(rank={self._rank}, world={self._world}, "
                f"transport={self.transport}, {mode})")


def _create(store, rank, world, timeout):
    return VkProcessGroup(store, rank, world, timeout)


if "vk" not in dist.Backend.backend_list:
    dist.Backend.register_backend("vk", _create, devices=["cpu", "vk"])
