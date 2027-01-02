# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Executors run a list of shard tasks and stream results back.

Every executor implements:

    run(fn, tasks, on_result, progress, stage)

where tasks is a list of (task_id, rows, args). Results are handed to
`on_result(task_id, result)` as they arrive, so the coordinator reduces them
incrementally and never holds all partials at once.

SerialExecutor   in-process; laptops and tests.
DaskExecutor     any dask.distributed Client, including an adaptive
                 dask-jobqueue cluster where workers join as the scheduler
                 starts them (see dfeols.cluster).

Crossing fixed effects later only need more rounds through the same run()
interface (map over shards, reduce on the coordinator, broadcast back).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

log = logging.getLogger("dfeols")


@contextlib.contextmanager
def keep_pool(executor, open_ended: bool = True):
    """Keep `executor`'s workers while the block runs, though they idle between passes or
    fits (cluster.PoolHold); released as usual after the block. A no-op for executors without
    an adaptive pool (SerialExecutor, a plain Client, a held session pool).

    `open_ended` (the default for a caller's own block): more fits follow than any one fit's
    progress report knows of, so workers about to retire are replaced ahead. Holds nest."""
    hold = getattr(getattr(executor, "cluster", None), "dfeols_pool_hold", None)
    if hold is None:
        yield
        return
    hold.enter(open_ended)
    try:
        yield
    finally:
        hold.exit()


def holds_pool(open_ended: bool):
    """Decorator for a multi-pass driver taking `executor=`: its pool is kept while it runs
    (keep_pool)."""

    def deco(f):
        @functools.wraps(f)
        def g(*args, **kw):
            with keep_pool(kw.get("executor"), open_ended=open_ended):
                return f(*args, **kw)

        g.dfeols_holds_pool = open_ended  # tests check each driver still holds it
        return g

    return deco


@dataclass
class Reduce:
    """A part of each task's result summed in a tree instead of handed to on_result: `get`
    takes the part from a result, `strip` the rest (what on_result sees), `combine` sums
    parts (fan_in at a time), and `done` receives the sum (None with no tasks). On Dask the
    parts and sums stay on the workers; the coordinator fetches only the final sum.

    With `trees` > 1 each result's part is taken in that many slices, `get(result, j)`, each
    summed in its own tree (a combine then holds 1/trees of the sum: D11 H L3's top combines,
    ~38 GB in one tree), and `done` receives the list of the trees' sums."""

    get: Callable
    strip: Callable
    combine: Callable
    done: Callable
    fan_in: int = 4
    # memory a combine asks of its worker (GB; DaskExecutor's MEMORY resource), None: a whole
    # worker. A combine is the top task in its worker's queue, so while it waits for its
    # memory the worker starts nothing else: with whole-worker combines D6 r4's CG passes ran
    # one task per worker (36011018: ~970 combines a pass, 4-thread workers)
    combine_gb: float | None = None
    trees: int = 1
    # Durable sums (docs/idea_execution_layer.md, on DaskExecutor): with `store` (a directory
    # every worker and the coordinator see), each worker adds its tasks' parts into one running
    # sum per tree in its own memory, `fold(acc, part, j)` (None: combine(acc, part)), and
    # writes it to the store, `seal(acc)` (None: as it is), at least every `flush_s` seconds
    # (0: only at the end of the pass) and at the end of the pass. The coordinator sums the
    # files. A lost worker then costs only the shards it ran since its last write, which run
    # again; nothing waits in a worker's memory for the coordinator.
    store: str | None = None
    fold: Callable | None = None
    seal: Callable | None = None
    flush_s: float = 0.0

    def part(self, res, j: int = 0):
        return _take_part(self.get, self.trees, res, j)


def _take_part(get: Callable, trees: int, res, j: int):
    """A result's part (slice j with several trees). Dask tasks submit this with `get`, never
    the bound `Reduce.part`: that pickles the whole Reduce, `done` and what it holds, into every
    task (b0df5d7, H L2 36318522: round 1's done held its 22.5M-level sums, a 1.2 GiB graph,
    and the coordinator ran out of memory)."""
    return get(res) if trees == 1 else get(res, j)


class _Tree:
    """Balanced combine tree: fan_in items at one level make one at the next."""

    def __init__(self, reduce: Reduce, submit: Callable):
        self.r, self.submit, self.levels, self.combines = reduce, submit, [[]], 0

    def add(self, item, level: int = 0) -> None:
        if level == len(self.levels):
            self.levels.append([])
        self.levels[level].append(item)
        if len(self.levels[level]) == self.r.fan_in:
            items, self.levels[level] = self.levels[level], []
            self.combines += 1
            self.add(self.submit(self.r.combine, *items), level + 1)

    def finish(self):
        carry = None
        for items in self.levels:
            items = items + ([carry] if carry is not None else [])
            if len(items) > 1:
                self.combines += 1
                carry = self.submit(self.r.combine, *items)
            elif items:
                carry = items[0]
        self.levels = [[]]
        return carry


class _Pool:
    """Combine in completion order (DaskExecutor): parts and sums wait in `ready` once their
    futures finish; fan_in of them make a combine as soon as they exist, and once every part
    is in, any two ready ones are combined at once. The chain left after the last shard is
    then the combines already running plus one or two more, not the tree's depth (DB1B,
    342 shards, fan_in 4: five combines of A-sized sums one after another, 57 s). The order
    of the sums follows the workers, so A can differ between runs in the last bits."""

    def __init__(self, reduce: Reduce, submit: Callable):
        self.r, self.submit = reduce, submit
        self.ready: list = []
        self.running: set = set()  # part and combine futures not finished yet
        self.parts_left = 0
        self.combines = 0
        self._counted = True  # add() counts the parts, unless expect() gave the total

    def expect(self, n: int) -> None:
        """All n parts counted before they are submitted: with tasks submitted as workers
        free up (_Feeder), the parts so far could all arrive mid-run and look like the last."""
        self.parts_left, self._counted = n, False

    def add(self, part) -> None:
        self.running.add(part)
        self.parts_left += self._counted

    def arrived(self, f, is_part: bool) -> None:
        self.running.discard(f)
        self.ready.append(f)
        self.parts_left -= is_part
        k = self.r.fan_in
        while len(self.ready) >= k or (self.parts_left == 0 and len(self.ready) >= 2):
            items, self.ready = self.ready[:k], self.ready[k:]
            self.combines += 1
            self.running.add(self.submit(self.r.combine, *items))

    def finished(self) -> bool:
        return not self.running and self.parts_left == 0 and len(self.ready) <= 1

    def root(self):
        return self.ready[0] if self.ready else None


class _Pools:
    """One _Pool per tree (Reduce.trees), routing each part and sum to its own tree. They share
    one `running` set, which DaskExecutor.run consults for every future it is given."""

    def __init__(self, reduce: Reduce, submit_for: Callable):
        self.running: set = set()
        self.tree_of: dict = {}
        self.pools = []
        for j in range(reduce.trees):
            def sub(fn, *items, j=j):
                f = submit_for(fn, *items)
                self.tree_of[f] = j
                return f

            p = _Pool(reduce, sub)
            p.running = self.running
            self.pools.append(p)

    @property
    def combines(self) -> int:
        return sum(p.combines for p in self.pools)

    def expect(self, n: int) -> None:
        for p in self.pools:
            p.expect(n)

    def add(self, part, j: int = 0) -> None:
        self.tree_of[part] = j
        self.pools[j].add(part)

    def arrived(self, f, is_part: bool) -> None:
        self.pools[self.tree_of.pop(f)].arrived(f, is_part)

    def discard(self, f) -> None:
        self.running.discard(f)
        self.tree_of.pop(f, None)

    def finished(self) -> bool:
        return all(p.finished() for p in self.pools)

    def roots(self) -> list:
        return [p.root() for p in self.pools]


def _nbytes(a) -> int:
    """Bytes of an array, or of the arrays in a dict (nested dicts and lists included)."""
    import numpy as np

    if isinstance(a, np.ndarray):
        return a.nbytes
    if isinstance(a, dict):
        return sum(_nbytes(v) for v in a.values())
    if isinstance(a, (list, tuple)):
        return sum(_nbytes(v) for v in a)
    return 0


# scheduler states of a key computed again after its worker was lost (DaskExecutor._fetch)
_RECOMPUTING = ("released", "waiting", "queued", "processing", "no-worker")


async def _remove_workers(addrs, reason, dask_scheduler=None):
    """On the scheduler: remove these workers (closing them), so what they held is computed
    again elsewhere (DaskExecutor._evict_holders)."""
    out = []
    for a in addrs:
        if a in dask_scheduler.workers:
            sid = f"dfeols-{reason}-{time.time()}"
            out.append(await dask_scheduler.remove_worker(a, stimulus_id=sid, close=True))
    return out


def _stall_states(keys, dask_scheduler=None):
    """On the scheduler: the states of these keys ({state: count}) and its workers' load:
    how many run nothing, their status ({status: count}) and the most tasks one holds
    processing (DaskExecutor's stall note)."""
    states: dict = {}
    for k in keys:
        ts = dask_scheduler.tasks.get(k)
        st = ts.state if ts is not None else "forgotten"
        states[st] = states.get(st, 0) + 1
    status: dict = {}
    idle = most = 0
    for ws in dask_scheduler.workers.values():
        n = len(ws.processing)
        idle += n == 0
        most = max(most, n)
        status[str(ws.status.name)] = status.get(str(ws.status.name), 0) + 1
    return {"states": states, "idle": idle, "workers": len(dask_scheduler.workers), "status": status,
            "most": most}


_NOT_THERE = object()  # _fetch_alone: no worker holds the key, or none gave it


async def _fetch_alone(client, key):
    """A finished key's value, read from a worker that holds it in a gather of its own.
    Future.result() joins Dask's one shared gather of every key asked for at once, so a key on
    a stuck worker holds up the rest, and when its wait times out the shared gather is
    cancelled for all of them: each other fetch then ends in sync() as UnboundLocalError
    (Kilts 37304954: three in one second, then round 1 failed). Cancelling this one cancels
    only itself."""
    from distributed.utils_comm import gather_from_workers

    who = await client.scheduler.who_has(keys=[key])
    addrs = who.get(key) or ()
    if not addrs:
        return _NOT_THERE
    data, _missing, _failed, _gone = await gather_from_workers({key: list(addrs)}, rpc=client.rpc)
    return data.get(key, _NOT_THERE)


def _sync_cancelled(e: BaseException) -> bool:
    """True for the UnboundLocalError that distributed.utils.sync raises (`return result`
    with no result) when the coroutine it waits on was cancelled rather than finished."""
    tb = e.__traceback__
    last = None
    while tb is not None:
        last = tb
        tb = tb.tb_next
    if last is None:
        return False
    code = last.tb_frame.f_code
    return code.co_name == "sync" and code.co_filename.replace("\\", "/").endswith("distributed/utils.py")


PINNED_PREFIX = "dfeols-"  # the executor's task keys; a parked pass pins them (_release_stranded)


def _task_state(key, dask_scheduler=None):
    """On the scheduler: the state of a key, None if it is unknown (DaskExecutor._key_state)."""
    ts = dask_scheduler.tasks.get(key)
    return None if ts is None else ts.state


def _release_stranded(dask_scheduler=None) -> list:
    """On the scheduler: send to a worker the no-worker tasks that may run anywhere
    (allow_other_workers) but whose named workers are all gone. Dask leaves them in no-worker
    for good: a joining worker takes only the no-worker tasks it is valid for, and
    valid_workers() ignores loose restrictions (distributed 2026.8.0,
    bulk_schedule_unrunnable_after_adding_worker). It bites when every worker has left: the
    tasks recomputed then all go to no-worker, pinned to workers that never return (fpp cbin
    2026-12-03, 09:06 'Lost all workers': round 1's lost sums waited on shards pinned by
    affinity, and the pass sat at 36/36 for 90 min). Recommending processing lets Dask's
    decide_worker, which does honour loose restrictions, pick a worker. Returns the keys."""
    s = dask_scheduler
    if not s.running:
        return []
    keys = []
    for ts in list(s.unrunnable):
        if not ts.worker_restrictions or any(a in s.workers for a in ts.worker_restrictions):
            continue
        if not ts.loose_restrictions and str(ts.key).startswith(PINNED_PREFIX):
            # a parked pass pins its tasks to their worker (DaskExecutor parking); that worker
            # left: the task may run anywhere now
            ts.loose_restrictions = True
        if ts.loose_restrictions:
            keys.append(ts.key)
    if keys:
        s.transitions({k: "processing" for k in keys}, stimulus_id=f"dfeols-release-stranded-{time.time()}")
    return [str(k) for k in keys]


def _unbox(box):
    """A shared argument's task: returns the one object it was submitted with (see
    DaskExecutor._scatter_shared)."""
    return box[0]


class _RunLineFilter(logging.Filter):
    """Drops Dask's "Run out-of-band function ..." INFO line, which the worker logs for each
    client.run: dfeols asks every worker for its lifetime before each pass, which made 1,690
    of these lines in the workers' .err of one fit (BYZ 37164698)."""

    def filter(self, record):
        return not (record.levelno <= logging.INFO and record.getMessage().startswith("Run out-of-band function"))


def _hush_run_lines() -> None:
    """Install _RunLineFilter on this worker's distributed.worker logger, once: the first
    call's own line is logged before the function runs, so each worker keeps one."""
    lg = logging.getLogger("distributed.worker")
    if not any(isinstance(f, _RunLineFilter) for f in lg.filters):
        lg.addFilter(_RunLineFilter())


def _life_left(dask_worker=None):
    """(seconds until Dask's lifetime closes this worker, the lifetime), or None without one.
    Counted from the worker process's start: Dask starts the timer in Worker.__init__, a little
    later, so the time left is at most a few seconds short."""
    _hush_run_lines()
    life = getattr(dask_worker, "lifetime", None)
    if not life:
        return None
    import psutil

    return float(life) - (time.time() - psutil.Process().create_time()), float(life)


def due_to_retire(lives: dict, expect: float | None, margin: float = 120.0,
                  max_fraction: float = 0.25) -> list:
    """Workers to retire before a pass starts: those whose lifetime would end during it.

    lives: {worker: (seconds left, lifetime)}; expect: the pass's expected length (the last
    pass of its type), None if none ran yet. A worker is due when its lifetime ends within the
    margin, or within 1.25 x expect + margin, unless it has more than max_fraction of its
    lifetime left (retiring it would throw away much of a worker: it retires during the pass,
    as without this). The limit is on the time left, which is what retiring throws away, not
    on the pass's length: a fit's first pass is cold and can be several times its later ones,
    and BACI PPML P2 (OSCER 36606965) took its 37-min first IRLS pass as the next one's
    length, more than a quarter of a 3-h life, so a worker 19 min from its end was kept and
    lost a 16-min task mid-pass. If every worker is due, the one with the most time left
    stays, so the pass can start."""
    due = []
    for w, (left, life) in lives.items():
        if left <= margin:
            due.append(w)
        elif expect is not None and left <= max_fraction * life and left <= 1.25 * expect + margin:
            due.append(w)
    if due and len(due) == len(lives):
        due.remove(max(due, key=lambda w: lives[w][0]))
    return sorted(due)


def over_limit(lives: dict, limit: int | None, leaving=()) -> list:
    """Workers to retire before a pass so that at most `limit` stay: the ones with the least
    lifetime left, apart from those already `leaving`.

    lives: {worker: (seconds left, lifetime) or None (no lifetime: counted last)}. Replace-ahead
    asks for a replacement while the old worker still runs, and the old one leaves only at its
    lifetime, so the pool runs over max_workers (and over the IO ceiling, which cancels
    nothing) until it does: H L3 37006892 (max 12, ceiling 12) ran CG at 15-18 workers for
    hours, ~25% of its worker-hours for no rows/s. The workers nearest their end are the ones
    replacements were asked for."""
    if limit is None:
        return []
    stay = [w for w in lives if w not in set(leaving)]
    n = len(stay) - max(int(limit), 1)
    if n <= 0:
        return []
    stay.sort(key=lambda w: (lives[w] is None, lives[w][0] if lives[w] is not None else 0.0, str(w)))
    return sorted(stay[:n])


def _same(x):
    """A copy of a shared argument on one worker (DaskExecutor._spread): the object itself,
    which the worker fetched from the copy above it in the tree."""
    return x


# Durable sums (Reduce.store), on each worker: (store dir, tree) -> [running sum, task ids in
# it], the store dir's last write, the file this worker's sums go to in the current pass (one
# a pass: each write replaces it) and a sequence number so a worker's files never collide
_ACC: dict = {}
_ACC_T: dict = {}
_ACC_FILE: dict = {}
_ACC_SEQ = [0]
_ACC_LOCK = threading.Lock()


def _fold_combine(combine, acc, part, j):
    """Reduce.fold's default: the running sum by the Reduce's own combine."""
    return part if acc is None else combine(acc, part)


def _acc_write(store: str, seal, trees: int, end: bool = True) -> str | None:
    """Write this worker's running sums for `store` (all trees) to its one file for the pass
    (under _ACC_LOCK). The sums keep growing through the pass and each write replaces the file
    (written to a temporary name, then renamed over it, so a worker killed while writing leaves
    its last whole file), so the coordinator reads one file a worker, not one per flush (H L3
    36853632: 100-137 files of up to 2.7 GB a step, summed in up to 15 min). `end`: the end of
    the pass, after which the sums start again in a new file (a new round's tasks must not
    replace the file that covers the last round's). The file holds the task ids first, then
    the sums, so the coordinator can choose files by their ids before loading any sums."""
    import pickle
    from pathlib import Path

    slots = [_ACC.get((store, j)) for j in range(trees)]
    tids = slots[0][1] if slots[0] else []
    name = _ACC_FILE.pop(store, None) if end else _ACC_FILE.get(store)
    if not tids:
        return None
    if name is None:
        try:
            from distributed import get_worker

            tag = get_worker().name
        except Exception:  # noqa: BLE001
            tag = "local"
        _ACC_SEQ[0] += 1
        name = f"{str(tag).replace('/', '_')}-{os.getpid()}-{_ACC_SEQ[0]:06d}.pkl"
        if not end:
            _ACC_FILE[store] = name
    d = Path(store)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (name + ".tmp")  # not *.pkl: the coordinator never reads a part-written file
    with open(tmp, "wb") as fh:
        pickle.dump(sorted(tids), fh, protocol=pickle.HIGHEST_PROTOCOL)
        pickle.dump([s[0] if seal is None else seal(s[0]) for s in slots], fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, d / name)
    if end:
        for j in range(trees):
            _ACC.pop((store, j), None)
    _ACC_T[store] = time.monotonic()
    return str(d / name)


def _run_fold(fn, get, strip, trees, fold, seal, store, flush_s, tid, *args):
    """On a worker: run a task, add its part(s) to this worker's running sums for `store`, and
    return the rest (Reduce.strip). The sums are written when the last write is flush_s old."""
    res = fn(*args)
    with _ACC_LOCK:
        _ACC_T.setdefault(store, time.monotonic())
        for j in range(trees):
            slot = _ACC.setdefault((store, j), [None, []])
            slot[0] = fold(slot[0], _take_part(get, trees, res, j), j)
            if j == 0:
                slot[1].append(tid)
        if flush_s and time.monotonic() - _ACC_T[store] >= flush_s:
            _acc_write(store, seal, trees, end=False)
    return strip(res)


def _acc_flush(store: str, seal, trees: int):
    """On every worker at the end of a pass: write what is left of the running sums."""
    with _ACC_LOCK:
        out = _acc_write(store, seal, trees)
        _ACC_T.pop(store, None)
    return out


def _acc_drop(store: str, trees: int):
    """On every worker: forget a store's running sums (a pass that failed)."""
    with _ACC_LOCK:
        for j in range(trees):
            _ACC.pop((store, j), None)
        _ACC_T.pop(store, None)
        _ACC_FILE.pop(store, None)


def select_sum_files(headers: list) -> tuple[list, set]:
    """Files whose task ids don't overlap, in their given order, and the ids they cover.
    headers: [(file, ids)]. A task's part counted in two files (Dask ran it again after its
    worker had already written it, or a copy) is summed from one of them only: the files are
    taken largest first (each is a worker's whole pass, so dropping the smaller one runs the
    fewest tasks again), and a file overlapping one already taken is left out, its other
    tasks run again, so every part is summed exactly once."""
    order = sorted(range(len(headers)), key=lambda i: (-len(headers[i][1]), i))
    take, covered = set(), set()
    for i in order:
        s = set(headers[i][1])
        if s & covered:
            continue
        take.add(i)
        covered |= s
    return [f for i, (f, _ids) in enumerate(headers) if i in take], covered


def _on_worker(fn, *args):
    """Run fn and note the worker that ran it (DaskExecutor.run with affinity)."""
    res = fn(*args)
    if isinstance(res, dict):
        try:
            from distributed import get_worker

            res["_worker"] = get_worker().address
        except Exception:  # not on a worker (local_help runs fn itself)
            pass
    return res


def _order(tasks):
    """Largest-first (LPT) for load balance, but one small task first so the
    ETA calibrates quickly."""
    if len(tasks) < 3:
        return list(tasks)
    s = sorted(tasks, key=lambda t: -t[1])
    small = s.pop(-1)
    return [small] + s


# _Feeder: a task whose shard is not cached where it goes reads it again (D6 r4: 4-5 s
# against ~0.7 s from the cache), so it counts this many times its rows
MISS_COST = 4.0


class _Feeder:
    """Hands out a run's tasks (with affinity) to workers as they free up, instead of placing
    them all at the start. Dask keeps a loose restriction (workers=[w],
    allow_other_workers=True) on w while w exists, however busy, and work stealing will not
    move a task whose input is that worker's copy of the CG block, so a placement made up
    front stays: with any fixed one, D11 L3 (job 36113341, cg836) had six workers with 18-29
    tasks queued at 100 s of a ~190 s step while the other 17 ran nothing.

    Each worker has its own queue (the tasks whose shard it holds, `where`, in run order) and
    holds at most `depth` x its threads tasks submitted. A worker with room takes from its
    own queue, else from the shared one (no live owner), else the last task of the worker
    whose queue would take longest, when that worker would finish it later than this one,
    reading the shard again (MISS_COST), would. Work is counted in rows, a hit 1 and a miss
    MISS_COST a row, per thread, at each worker's own pace (`rates`: work a second a thread,
    learnt from the tasks' times, observe(); kept by the executor across runs, since a slow
    node stays slow: the tail of cg836 was on five hosts). tasks: (tid, rows, args) in run
    order."""

    def __init__(self, tasks, where: dict, threads: dict, depth: float = 2.0, rates: dict | None = None):
        self.rows = {tid: max(int(r or 0), 1) for tid, r, _a in tasks}
        self.pos = {tid: i for i, (tid, _r, _a) in enumerate(tasks)}
        self.where = where
        self.depth = depth
        self.threads: dict = {}
        self.inflight: dict = {}
        self.work: dict = {}  # worker -> work in flight (rows x hit or miss cost)
        self.cost: dict = {}  # task in flight -> its work there
        self.ran: dict = {}  # task finished, its time not seen yet -> (worker, work)
        self.rates = {} if rates is None else rates
        self.own: dict = {}
        self.qrows: dict = {}
        self.rest: deque = deque()
        for tid, _r, _a in tasks:
            self.rest.append(tid)
        self.workers(threads)

    def __len__(self):
        return len(self.rest) + sum(len(q) for q in self.own.values())

    def workers(self, threads: dict) -> None:
        """Follow the connected workers: a new one starts empty; a gone one's queue goes
        back to the shared queue (in run order), and its tasks in flight are Dask's."""
        back, changed = [], False
        for w in [w for w in self.own if w not in threads]:
            back += self.own.pop(w)
            del self.qrows[w], self.threads[w], self.inflight[w], self.work[w]
            changed = True
        for w, t in threads.items():
            if w not in self.own:
                self.own[w], self.qrows[w], self.inflight[w], self.work[w] = deque(), 0, 0, 0.0
                changed = True
            self.threads[w] = max(int(t or 1), 1)
        if changed:
            keep = []
            for t in list(self.rest) + back:
                w = self.where.get(t)
                if w in self.own:
                    self.own[w].append(t)
                    self.qrows[w] += self.rows[t]
                else:
                    keep.append(t)
            self.rest = deque(sorted(keep, key=self.pos.__getitem__))
            for w, q in self.own.items():
                self.own[w] = deque(sorted(q, key=self.pos.__getitem__))

    def _take(self, w):
        if self.own[w]:
            t = self.own[w].popleft()
            self.qrows[w] -= self.rows[t]
            return t
        if self.rest:
            return self.rest.popleft()
        busy = [v for v in self.own if v != w and self.own[v]]
        if not busy:
            return None
        def left(v):  # seconds until v is through its work, queue and in flight
            return (self.work[v] + self.qrows[v]) / self.threads[v] / self.rate(v)

        v = max(busy, key=left)
        t = self.own[v][-1]
        if left(v) <= (self.work[w] / self.threads[w] + MISS_COST * self.rows[t]) / self.rate(w):
            return None  # its owner finishes it sooner than w would, reading the shard
        self.own[v].pop()
        self.qrows[v] -= self.rows[t]
        return t

    def fill(self) -> list:
        """[(tid, worker)] to submit now: every worker topped up to depth x threads, a task
        at a time in turn, so no worker takes the whole shared queue."""
        out = []
        room = {w: int(self.depth * self.threads[w]) - self.inflight[w] for w in self.own}
        while True:
            moved = False
            for w in sorted(room, key=lambda w: -room[w]):
                if room[w] <= 0:
                    continue
                t = self._take(w)
                if t is None:
                    room[w] = 0
                    continue
                out.append((t, w))
                room[w] -= 1
                self.inflight[w] += 1
                self.cost[t] = self.rows[t] * (1.0 if self.where.get(t) == w else MISS_COST)
                self.work[w] += self.cost[t]
                moved = True
            if not moved:
                return out

    def rate(self, w) -> float:
        """w's work a second a thread; a worker not timed yet counts as the median one."""
        if w in self.rates:
            return self.rates[w]
        known = sorted(self.rates.values())
        return known[len(known) // 2] if known else 1.0

    def done(self, w, tid) -> None:
        c = self.cost.pop(tid, 0.0)
        self.ran[tid] = (w, c)
        if w in self.inflight:
            self.inflight[w] -= 1
            self.work[w] = max(self.work[w] - c, 0.0)

    def observe(self, tid, seconds) -> None:
        """A finished task's own time (its result's timing): w's pace, a moving average."""
        w, c = self.ran.pop(tid, (None, 0.0))
        if w is None or not c or not seconds or seconds <= 0:
            return
        r = c / seconds
        self.rates[w] = r if w not in self.rates else 0.7 * self.rates[w] + 0.3 * r

    def stragglers(self, out: dict, per_row: float, busy: dict, min_s: float, factor: float) -> list:
        """[(tid, worker)]: tasks to copy to another worker, once nothing is left to hand out.
        out: {tid: (its worker, seconds since it was handed out)} of the tasks not finished
        and not copied yet; per_row: seconds a row of this run's finished tasks; busy:
        {worker: copies running there}. A task is late past max(min_s, factor x its expected
        time); the latest go first, each to the fastest other worker with a thread free.
        Tasks already running are Dask's, and the feeder's stealing moves only queued ones:
        in D11 L3 (36130493) 65 of 310 CG steps each waited on one task of 60-430 s
        (median 3-4 s) on a node shared with other jobs, 3.2 of 8.1 h."""
        free = {w: self.threads[w] - self.inflight[w] - busy.get(w, 0) for w in self.own}
        late = []
        for t, (w, age) in out.items():
            due = max(min_s, factor * self.rows.get(t, 1) * per_row)
            if age > due:
                late.append((age - due, t, w))
        res = []
        for _over, t, w in sorted(late, key=lambda x: -x[0]):
            cands = [v for v in free if v != w and free[v] > 0]
            if not cands:
                break
            v = max(cands, key=self.rate)
            free[v] -= 1
            res.append((t, v))
        return res


class SerialExecutor:
    """Run every shard task in this process, one after another.

    The default executor for `fit` and `prep`: no cluster needed, so it suits small data,
    tests and checking a specification before a full run.
    """

    def slots(self):
        return 1, 1

    def run(
        self,
        fn: Callable,
        tasks,
        on_result,
        progress,
        stage: str,
        local_help: bool = False,
        reduce: Reduce | None = None,
        affinity: str | None = None,  # one process: every task's state is here
    ):
        progress.set_slots(1, 1)
        trees = [_Tree(reduce, lambda f, *a: f(*a)) for _ in range(reduce.trees)] if reduce else []
        for tid, _rows, args in _order(tasks):
            progress.running[stage].add(tid)
            t = time.perf_counter()
            res = fn(*args)
            secs = time.perf_counter() - t
            if trees:
                for j, tree in enumerate(trees):
                    tree.add(reduce.part(res, j))
                res = reduce.strip(res)
            on_result(tid, res)
            progress.task_done(stage, tid, res.get("timing", {}).get("total", secs), res.get("timing"))
        if trees:
            roots = [t.finish() for t in trees]
            reduce.done(roots[0] if reduce.trees == 1 else roots)


class DaskExecutor:
    """Run shard tasks on a `dask.distributed` Client.

    Usually made by `dfeols.executor(profile)`, which starts the workers through the
    cluster's scheduler. Build one directly to use a Client you already have.

    With `worker_memory` (dfeols.cluster's workers declare it as the Dask resource MEMORY,
    with a thread per core), each task asks for its estimated memory, so a worker runs as
    many shards at once as fit: the tasks are mostly single-threaded numpy and scipy (DB1B
    2005Q2-Q3: 4 threads made a task 0-15% faster). Without it, or with a plain Client, one
    task runs per worker, which keeps memory predictable.

    Parameters
    ----------
    client : distributed.Client
        A connected Dask client.
    max_workers : int, optional
        Most workers the fit expects, shown in progress reports ("12 of 40 workers").
    tick : float, default 5.0
        Seconds between scheduler queries while tasks run.
    retries : int, default 3
        Times Dask reruns a task that fails, for example because its worker died.
    worker_memory : int, optional
        Bytes of memory each worker declares as the Dask resource MEMORY.
    retire_at_pass : bool, default False
        Before each pass (a `run`), retire the workers whose Dask lifetime would end during
        it (`due_to_retire`), so workers leave between passes, when they hold almost nothing,
        rather than in the middle of one. A worker that retires mid-pass hands its results to
        the others, and those transfers stalled the receivers until the scheduler dropped
        them with their results (2026-11-27: of 30 OSCER runs, every lost result followed a
        dropped worker, most within 30 min of a lifetime retirement). Also retires the
        workers over max_workers, nearest their end first (`over_limit`: replacements asked
        for ahead that arrived early). Workers over the IO ceiling are parked instead
        (`_parking`). `dfeols.executor`
        turns it on for batch-system workers (the profile's `retire_at_pass`).
    """

    MARGIN = 1.25  # on the worker-memory estimate
    # seconds to fetch one finished result before giving up: a worker that cannot read a
    # result it spilled (job 35937527: ENOSPC on 3 workers' local disk) leaves Dask's gather
    # retrying forever ("Couldn't gather keys"), and the coordinator sat 53 min until cancelled
    GATHER_TIMEOUT_S = float(os.environ.get("DFEOLS_GATHER_TIMEOUT_S", "900"))
    EMPTY_READS = 1  # readings of no workers in a row the feeder disbelieves after one with some
    FETCH_CANCEL_RETRIES = 3  # a finished result whose fetch Dask cancelled is asked for again this often
    # a result in memory on a worker that does not hand it over in GATHER_TIMEOUT_S: its holders
    # are removed and it is computed again, at most this often for one fetch (_evict_holders)
    FETCH_EVICTIONS = 2
    STALL_NOTE_S = float(os.environ.get("DFEOLS_STALL_NOTE_S", "600"))  # no shard back this long: say why
    SUMS_NOTE_S = 600.0  # a pass still summing its parts this long after its last task says so
    STRANDED_S = 30.0  # how often a pass looks for tasks stranded in no-worker (_release_stranded)

    def __init__(
        self,
        client,
        max_workers: int | None = None,
        tick: float = 5.0,
        retries: int = 3,
        worker_memory: int | None = None,
        retire_at_pass: bool = False,
    ):
        self.client = client
        from .memlog import register

        register(client)  # workers say their memory in their own logs (DFEOLS_MEMORY_LOG_S)
        self.max_workers = max_workers
        self.worker_memory = worker_memory
        self.retire_at_pass = retire_at_pass
        self._pass_s: dict = {}  # pass type (progress.stage_kind) -> seconds its last run took
        # a worker retires before a pass only if the pass takes at most this share of its life
        self.retire_max_fraction = float(os.environ.get("DFEOLS_RETIRE_MAX_FRACTION", "0.25"))
        self.tick_s = tick
        self.retries = retries
        self.scatter_min_bytes = 1 << 20  # arrays this large shared by every task are scattered
        self.spread_min_bytes = 32 << 20  # ... and this large copied to every worker in a tree
        self.spread_fan_out = 4
        self._affinity: dict[str, dict] = {}  # affinity key -> {task id: worker address}
        self._rates: dict = {}  # worker address -> its pace (_Feeder), across runs
        # finished results fetched at once, each its own round trip to the worker that holds
        # it: one at a time, a fetch from a busy worker held up the rest (D6 r4 job 36097628,
        # cg5: one fetch blocked 148 s while 1,078 results waited; fetching was 300-700 s
        # of each 500-900 s pass)
        self.fetch_threads = int(os.environ.get("DFEOLS_FETCH_THREADS", "16"))
        # tasks with affinity held submitted per worker thread (_Feeder): enough that a worker
        # never waits on the coordinator for its next task, few enough that the rest stay
        # free to go to whichever worker frees up first
        self.queue_depth = float(os.environ.get("DFEOLS_QUEUE_DEPTH", "2"))
        # a task handed out (_Feeder) and not back after this many seconds, and factor x its
        # expected time, gets a copy on an idle worker once no task is left to hand out; the
        # first of the two to finish counts (_Feeder.stragglers). 0 turns copies off
        self.copy_after_s = float(os.environ.get("DFEOLS_COPY_AFTER_S", "30"))
        self.copy_factor = float(os.environ.get("DFEOLS_COPY_FACTOR", "4"))
        self._life: dict = {}  # worker address -> seconds of lifetime left, at the last pass start
        self._park_set: list = []  # the workers a parked pass type runs on, kept pass to pass
        self._park_said: tuple | None = None

    def keep_pool(self, open_ended: bool = True):
        """Context manager: keep this executor's workers while the block runs, between its
        fits too (executors.keep_pool). fit, fit_glm, lpm_dthazard and prep hold the pool
        themselves; use this around several calls in a row."""
        return keep_pool(self, open_ended)

    def slots(self):
        try:
            info = self.client.scheduler_info(n_workers=-1)
        except TypeError:
            info = self.client.scheduler_info()
        workers = info.get("workers", {})
        return len(workers), self.max_workers  # workers (jobs), as max_workers counts them

    def _running_keys(self):
        try:
            proc = self.client.processing()
            return {k for ks in proc.values() for k in ks}
        except Exception:
            return set()

    def _key_state(self, key) -> str | None:
        """The scheduler's state of a key ("memory", "waiting", "processing", ...), None if
        it cannot be asked."""
        try:
            return self.client.run_on_scheduler(_task_state, key)
        except Exception:
            return None

    def _fetch(self, f, what: str):
        """f's result, read from its worker alone (_fetch_alone), else f.result(); or a clear
        error when the result cannot be fetched in GATHER_TIMEOUT_S.
        The limit is for a result that sits finished on a worker and never arrives; one lost
        with its worker and being computed again (state waiting, queued, processing or
        no-worker) is waited for as long as that takes: H L3 36407900 stopped in cg13 when a
        node's 2 workers went and one rest, behind 2,276 lost shards run again, took over 900 s."""
        cancelled = evicted = 0
        if getattr(f, "status", None) == "finished" and hasattr(self.client, "rpc"):
            try:
                got = self.client.sync(_fetch_alone, self.client, f.key,
                                       callback_timeout=self.GATHER_TIMEOUT_S)
            except TimeoutError:
                if self._key_state(f.key) not in _RECOMPUTING:
                    if not (evicted < self.FETCH_EVICTIONS and self._evict_holders(f, what)):
                        self._unfetched(f, what)
                    evicted += 1
                got = _NOT_THERE
            except Exception as e:  # noqa: BLE001 (a worker gone mid-read: Dask's own fetch below)
                log.debug("%s: reading its result from its worker failed (%r); asking Dask", what, e)
                got = _NOT_THERE
            if got is not _NOT_THERE:
                return got
        while True:
            try:
                return f.result(timeout=self.GATHER_TIMEOUT_S)
            except TimeoutError:
                state = self._key_state(f.key)
                if state in _RECOMPUTING:
                    log.info("%s: its result was lost with its worker; still waiting while it is "
                             "computed again (%s)", what, state)
                    continue
                if state == "memory" and evicted < self.FETCH_EVICTIONS and self._evict_holders(f, what):
                    evicted += 1
                    continue
            except UnboundLocalError as e:
                # Dask's sync() returns this when the wait it runs on the event loop is cancelled
                # (asyncio.CancelledError) instead of ending in a result, an error or a timeout:
                # another fetch's timeout cancels the gather every fetch at that time shares
                # (_fetch_alone, which fetches first, does not share it; Kilts 37299226 and
                # 37304954). It is a fetch that did not arrive: wait for a lost result, ask again
                if not _sync_cancelled(e):
                    raise
                state = self._key_state(f.key)
                cancelled += 1
                if state in _RECOMPUTING or (state == "memory" and cancelled <= self.FETCH_CANCEL_RETRIES):
                    log.warning("%s: fetching its result was cancelled inside Dask (%s); asking again",
                                what, state)
                    continue
            self._unfetched(f, what)

    def _evict_holders(self, f, what: str) -> bool:
        """f's result sits in memory on workers that do not hand it over (Kilts 37306740: one
        crash-looping, and the fetch's timeout failed round 1 after 6 h): remove them, so Dask
        computes it again from its task. What else they held is computed again too, as for a
        lost worker; a part already summed is not, since nothing asks for it. False if there
        is no holder to remove."""
        try:
            where = sorted(self.client.who_has([f]).get(f.key, ()))
        except Exception:  # noqa: BLE001 (then the fetch gives up as before)
            where = []
        if not where:
            return False
        log.warning("%s: its result did not arrive from %s in %.0f s; removing that worker so "
                    "the result is computed again", what, ", ".join(where), self.GATHER_TIMEOUT_S)
        try:
            self.client.run_on_scheduler(_remove_workers, where, "unfetched")
        except Exception as e:  # noqa: BLE001
            log.warning("%s: removing %s failed (%r)", what, ", ".join(where), e)
            return False
        return True

    def _unfetched(self, f, what: str):
        """Raise the error for a finished result that could not be fetched (_fetch)."""
        try:
            where = sorted(self.client.who_has([f]).get(f.key, ()))
        except Exception:
            where = []
        raise RuntimeError(
            f"{what}: finished, but its result could not be fetched from "
            f"{', '.join(where) or 'its worker'} in {self.GATHER_TIMEOUT_S:.0f} s (the "
            "worker may have run out of local disk for spilled data, or died; see its log "
            "and the scheduler log); DFEOLS_GATHER_TIMEOUT_S sets the limit"
        ) from None

    def _note_sums(self, stage: str, pool, waited: float) -> None:
        """Say what a pass whose shards are all in still waits for (fpp cbin 2026-12-03: demean
        + X'X sat at 36/36 for 90 min with nothing in the log): its parts not arrived, and the
        scheduler state of each part or combine still running."""
        states: dict = {}
        for f in list(pool.running):
            st = self._key_state(f.key) or "unknown"
            states[st] = states.get(st, 0) + 1
        log.info(
            "%s: every shard is done, but its sums are still waited for after %.0f min: %d part(s) "
            "not arrived, %d sum(s) ready to combine, %d part(s) or combine(s) running (%s)",
            stage, waited / 60, sum(p.parts_left for p in pool.pools), sum(len(p.ready) for p in pool.pools),
            len(pool.running), ", ".join(f"{n} {k}" for k, n in sorted(states.items())) or "none",
        )

    def _unstrand(self, stage: str) -> None:
        """Release tasks stranded in no-worker after every worker left (_release_stranded)."""
        try:
            keys = self.client.run_on_scheduler(_release_stranded)
        except Exception as e:  # noqa: BLE001 (housekeeping: the next look tries again)
            log.debug("%s: looking for stranded tasks failed: %r", stage, e)
            return
        if keys:
            log.info(
                "%s: %d task(s) waited for workers that are gone (every worker had left; Dask "
                "keeps such tasks waiting): sent to the workers there are now, e.g. %s",
                stage, len(keys), ", ".join(sorted(keys)[:3]),
            )

    def _retire_due(self, stage: str) -> list[str]:
        """Retire, before a pass of `stage` starts, the workers whose lifetime would end during
        it (retire_at_pass; due_to_retire), and those over the pool's limit (`_pool_limit`:
        replacements asked for ahead that arrived before the workers they replace left;
        over_limit). Returns their addresses."""
        if not self.retire_at_pass:
            return []
        from .progress import stage_kind

        expect = self._pass_s.get(stage_kind(stage))
        try:
            every = self.client.run(_life_left)
        except Exception as e:  # noqa: BLE001 (housekeeping: the pass runs regardless)
            log.debug("%s: cannot ask the workers for their lifetimes: %r", stage, e)
            return []
        lives = {w: v for w, v in every.items() if v is not None}
        self._life = {w: v[0] for w, v in lives.items()}
        self._share_ends(lives)
        due = due_to_retire(lives, expect, max_fraction=self.retire_max_fraction)
        if due:
            log.debug(  # routine: before most passes of a long fit (36606965)
                "%s: retiring %d of %d workers before the pass, not during it (their lifetime ends "
                "within %.0f min%s)",
                stage, len(due), len(lives), max(max(lives[w][0] for w in due), 0) / 60,
                f"; the last such pass took {expect / 60:.0f} min" if expect else "",
            )
        limit, why = self._pool_limit()
        extra = over_limit(every, limit, leaving=due)
        if extra:
            log.info(
                "%s: %d workers connected, over the %s of %d: retiring the %d nearest their "
                "lifetime before the pass (their replacements have arrived)",
                stage, len(every) - len(due), why, limit, len(extra),
            )
            due = sorted(set(due) | set(extra))
        if not due:
            return []
        try:
            self.client.retire_workers(workers=due, close_workers=True)
        except Exception as e:  # noqa: BLE001 (they then retire at their lifetime, as before)
            log.warning("%s: retiring workers before the pass failed: %r", stage, e)
            return []
        return due

    def _share_ends(self, lives: dict) -> None:
        """Tell replace-ahead when each worker's own lifetime ends (cluster.dfeols_worker_ends,
        {worker name: epoch s}), so it asks for a replacement a lead before that rather than
        before the earliest its retirement window allows (cluster.retiring)."""
        cl = getattr(self, "cluster", None)
        if cl is None or not lives:
            return
        try:
            try:
                info = self.client.scheduler_info(n_workers=-1)
            except TypeError:  # older distributed
                info = self.client.scheduler_info()
            names = {a: d.get("name") for a, d in info.get("workers", {}).items()}
        except Exception as e:  # noqa: BLE001 (housekeeping: replace-ahead uses the window)
            log.debug("cannot name the workers for replace-ahead: %r", e)
            return
        now = time.time()
        ends = dict(getattr(cl, "dfeols_worker_ends", None) or {})
        for a, (left, _life) in lives.items():
            if names.get(a) is not None:
                ends[names[a]] = now + left
        keep = set(names.values())  # forget workers that have left
        cl.dfeols_worker_ends = {n: t for n, t in ends.items() if n in keep}

    def _pool_limit(self) -> tuple[int | None, str]:
        """(most workers a pass should start with, what sets it): max_workers; None without it.
        Workers over the IO ceiling are not retired but parked (`_parking`): passes of the type it
        was measured on run on ceiling-many, and the others, which may gain from more workers,
        on all (Ted 2027-01-02: park, don't cancel)."""
        return self.max_workers, "max_workers"

    def _parking(self, stage: str) -> int | None:
        """Workers a pass of `stage` runs on while an IO ceiling holds for its pass type
        (cluster.PoolCeiling.parks), else None (every worker)."""
        from .progress import stage_kind

        ceil = getattr(getattr(self, "cluster", None), "dfeols_pool_ceiling", None)
        try:
            return ceil.parks(stage_kind(stage)) if ceil is not None else None
        except Exception:  # noqa: BLE001 (parking is an economy; the pass runs on all)
            return None

    def _active(self, threads: dict, k: int | None) -> dict:
        """The workers a parked pass hands tasks to: k of the connected ones, the same as the
        last parked pass where they are still connected (their CG caches and shard copies),
        topped up by those with the most lifetime left (the ones nearest their end wait, and
        retire from the idle side). All of them with k None or k >= connected."""
        if k is None or len(threads) <= k:
            return threads
        keep = [w for w in self._park_set if w in threads][:k]
        rest = sorted((w for w in threads if w not in keep), key=lambda w: (-self._life.get(w, 0.0), w))
        self._park_set = keep + rest[: k - len(keep)]
        return {w: threads[w] for w in self._park_set}

    def _say_parked(self, stage: str, active: int, connected: int) -> None:
        if (active, connected) == self._park_said:
            return
        self._park_said = (active, connected)
        from .progress import stage_kind

        log.info("%s: IO ceiling: %s passes run on %d of %d workers; %d wait for the other stages",
                 stage, stage_kind(stage), active, connected, connected - active)

    def _pass_done(self, stage: str, seconds: float) -> None:
        """Remember how long a pass of this type took, for the next one's retirements and for
        replace-ahead (cluster.dfeols_pass_seconds: retirements come up to one pass early)."""
        from .progress import stage_kind

        self._pass_s[stage_kind(stage)] = seconds
        cl = getattr(self, "cluster", None)
        if cl is not None and self.retire_at_pass:
            cl.dfeols_pass_seconds = seconds

    def _workers(self) -> list[str]:
        return sorted(self._threads())

    def _threads(self) -> dict:
        """{worker address: threads} of the connected workers."""
        try:
            info = self.client.scheduler_info(n_workers=-1)
        except TypeError:
            info = self.client.scheduler_info()
        return {a: int(w.get("nthreads") or 1) for a, w in info.get("workers", {}).items()}

    def _spread(self, root, key: str, priority: int, workers: list | None = None) -> dict:
        """Copies of a shared argument (the future `root`) on every worker, in a tree: each
        copy is fetched from the one above it, fan_out at a time, so no worker sends more than
        fan_out copies. Tasks whose worker is known (affinity) take that worker's copy. D6 r4
        (36011018, 12.1M levels x 7: 0.68 GB) waited ~2.5 min at each CG step while 36 workers
        fetched the block from the one that held it. {worker address: future}."""
        workers = self._workers() if workers is None else list(workers)
        if len(workers) < 2:
            return {}
        k = self.spread_fan_out
        out: dict = {}
        for i, w in enumerate(workers):
            parent = root if i < k else out[workers[i // k - 1]]
            out[w] = self.client.submit(
                _same,
                parent,
                key=f"{key}-on-{i}",
                workers=[w],
                allow_other_workers=True,
                pure=False,
                retries=self.retries,
                priority=priority,
            )
        return out

    def _shared_ids(self, tasks) -> set:
        """ids of the arguments every task passes, of scatter_min_bytes or more."""
        ids = None
        for _tid, _rows, args in tasks:
            mine = {id(a) for a in args if _nbytes(a) >= self.scatter_min_bytes}
            ids = mine if ids is None else ids & mine
        return ids or set()

    def _scatter_shared(
        self, tasks, run_id: str = "", spread: bool = False, workers: list | None = None
    ) -> dict:
        """Large arguments passed to every task go to the workers once, not once per task:
        arrays (plan C's CG block) and dicts of them (round 2's linear maps, with plan C's FE
        solution: D6, 758k levels, a 46 MiB graph).

        Each is a task returning it (_unbox), not client.scatter: scatter(broadcast=True)
        calls Scheduler.replicate, which loops until every worker holds a copy while the
        Active Memory Manager (on by default) drops the extra copies, so it can spin for
        hours (D5 pairyear 35923333 at its first CG step, D6 35924356 at singletons2:
        2 h each, until the workers reached their walltime). And scattered data has no
        recipe: when its last holder left, Dask logged that it "can't be recovered" and the
        tasks waiting on it never started. A task's argument stays in the scheduler's graph,
        so Dask recomputes it on a lost worker, and workers fetch it from each other as they
        need it.

        With `spread` (the tasks' workers are known), an argument of spread_min_bytes or more
        is also copied to every worker (_spread). {id(argument): (future, {worker: copy})}."""
        ids = self._shared_ids(tasks)
        if not ids:
            return {}
        shared = {id(a): a for a in tasks[0][2] if id(a) in ids}
        import warnings

        out = {}
        with warnings.catch_warnings():  # "Sending large graph": by design, once per run
            warnings.filterwarnings("ignore", message=".*[Ll]arge graph.*")
            for j, (i, a) in enumerate(shared.items()):
                # in a list, so Dask passes a dict as one object rather than walking its keys
                key = f"dfeols-shared-{run_id or uuid.uuid4().hex[:8]}-{j}"
                root = self.client.submit(_unbox, [a], key=key, pure=False, retries=self.retries)
                big = spread and _nbytes(a) >= self.spread_min_bytes
                out[i] = (root, self._spread(root, key, len(tasks) + 3, workers) if big else {})
        return out

    def run(
        self,
        fn: Callable,
        tasks,
        on_result,
        progress,
        stage: str,
        local_help: bool = False,
        reduce: Reduce | None = None,
        affinity: str | None = None,
        affinity_prune: Callable | None = None,
    ):
        """local_help: while no workers are connected, the coordinator runs
        queued tasks itself (lowest priority first). Only for tasks without
        side effects, since a task a worker had just picked up may then run
        twice (its worker result is discarded). reduce: see Reduce; a lost part
        is recomputed by Dask from its task. affinity: a name for state the
        tasks leave in their worker's memory (plan C's shard cache): each task
        goes to the worker that last ran the same task id under that name, if it
        is still there (else anywhere), so CG steps find their shard in the
        cache (D6 r4 job 36011018: tasks went to any worker, 2.5% hits, and
        reading the shard again was 4-5 s of each ~5 s task). A result's "cached" (False: the
        worker did not keep the state, its cache was full) keeps the map from following a
        task to a worker without it. affinity_prune(affinity, {task id: worker}) runs on
        every worker after a run in which a task moved to another worker (_Feeder, or Dask
        stealing), so the old worker drops its stale copy (worker.iter_cache_keep). With
        connected workers and affinity, or a shared argument (_scatter_shared) and no
        local_help, tasks are submitted as workers free up (_Feeder), at most queue_depth x a
        worker's threads at a time, each with its worker's copy of the shared arguments."""
        import queue
        from concurrent.futures import ThreadPoolExecutor

        if reduce and local_help:
            raise ValueError("reduce and local_help together are not supported")
        if reduce is not None and reduce.store:  # its passes come back through here
            return self._run_durable(fn, tasks, on_result, progress, stage, reduce, affinity, affinity_prune)
        self._retire_due(stage)
        t_pass = time.monotonic()
        ordered = _order(tasks)
        futs, fargs = {}, {}
        n = len(ordered)
        run_id = uuid.uuid4().hex[:8]  # task keys must never repeat across runs (e.g. two preps)
        where = self._affinity.setdefault(affinity, {}) if affinity else {}
        # every task given to a worker by the coordinator (and its worker's copy of the shared
        # block): a task left to Dask took the single root copy, so each miss fetched the
        # block from one worker again (36097628: ~2.5 min at the start of each pass)
        # a pass without affinity whose tasks share a large argument goes through the feeder
        # too: Dask sends a task whose one dependency is on one worker to that worker
        # (decide_worker: the holders are the only candidates), and tasks with resources
        # (MEMORY) are never root-ish, so all of them went to the worker holding the shared
        # task. D5 duration (36499181): plan C's round 2 (lin2, the crossing FEs' solution) ran
        # its 4,427 tasks on one of 32 workers, 4 at a time (4,178 s against 207 s on 0.8.0).
        # Placements and paces are this run's own, and no late copies (these tasks write files)
        fed = bool(affinity) or (not local_help and bool(self._shared_ids(ordered)))
        threads = self._threads() if fed else {}
        # parked: a pass of the type the IO ceiling saturated runs on ceiling-many workers; the
        # others stay idle for the stages that gain from them. Its tasks are pinned to their
        # worker (no work stealing onto the idle ones; _release_stranded frees them if it leaves)
        k_park = self._parking(stage) if fed and not local_help else None
        ceil = getattr(getattr(self, "cluster", None), "dfeols_pool_ceiling", None)
        parked = 0  # connected workers this pass leaves idle, for the progress rows
        if k_park is not None:
            n_conn = len(threads)
            threads = self._active(threads, k_park)
            parked = n_conn - len(threads)
            if parked:
                self._say_parked(stage, len(threads), n_conn)
        if ceil is not None:  # the ceiling's samples count the workers this pass runs on
            ceil.active = k_park
        rates = self._rates if affinity else {}
        # fed with no worker connected yet: the feeder starts empty and hands tasks out as
        # workers join (the tick's feeder.workers), rather than submitting every task, part and
        # rest at once: OSCER 37287568 and 37297838 (27,139 shards, about 81k submits with
        # 0 workers) lost the client's scheduler stream 7-13 s into round 1 each time, every
        # future cancelled (scheduler-connection-lost); with workers connected the feeder paced
        # the same pass (37276062). local_help keeps its own way of using an empty pool.
        feeder = (_Feeder(ordered, where, threads, self.queue_depth, rates)
                  if threads or (fed and not local_help) else None)
        shared = self._scatter_shared(ordered, run_id, spread=feeder is not None, workers=sorted(threads))
        # finished futures arrive here from their done callbacks (run off the event loop), once
        # each: distributed.wait(FIRST_COMPLETED) over every pending future, called again after
        # each completion, leaves a waiter task per future on the loop it shares with the
        # scheduler, so the loop's work grows as calls x pending (the stalls of 36011018 and
        # 36016180, 5 s a median mid-step, measured by the D11 chat)
        doneq: queue.Queue = queue.Queue()
        pool = self._pool(reduce, stage, run_id, n + 2, doneq.put) if reduce else None
        if pool is not None:
            pool.expect(n)
        part_futs: set = set()
        kw = {}
        gb_of = getattr(progress, "task_gb_of", None) if self.worker_memory else None
        if self.worker_memory:
            gb = getattr(progress, "task_gb", None)
            need = self.worker_memory if gb is None else min(gb * 1e9 * self.MARGIN, self.worker_memory)
            kw["resources"] = {"MEMORY": int(need)}
        trows = {tid: r for tid, r, _a in ordered}

        def task_kw(tid):  # a task's own memory, when the estimate depends on its rows
            if gb_of is None:
                return kw
            gb = gb_of(max(int(trows[tid] or 0), 1))
            return {**kw, "resources": {"MEMORY": int(min(gb * 1e9 * self.MARGIN, self.worker_memory))}}
        run_fn = (lambda *a: (_on_worker, fn, *a)) if affinity else (lambda *a: (fn, *a))

        def arg(a, w):
            if id(a) not in shared:
                return a
            root, copies = shared[id(a)]
            return copies.get(w, root)

        targs = {tid: args for tid, _rows, args in ordered}
        pos = {tid: i for i, (tid, _r, _a) in enumerate(ordered)}
        fworker: dict = {}  # future -> the worker the feeder gave it to
        # finished, its result not yet fetched -> its worker. Its slot frees only once the
        # coordinator has the result: freed at finish, the worker ran its next task beside
        # results still waiting for a fetch (Kilts 37319504: round-1 results of GBs piled up
        # while the coordinator took ~1 shard/s, 32 GB workers held ~14 GB of them, paused,
        # then passed 95% and lost them; 818 restarts in 7.5 h)
        unfetched: dict = {}
        key_to_tid: dict = {}
        pending: set = set()
        # copies of late tasks (_Feeder.stragglers): each attempt is (task, part) by its result
        # future; the first attempt of a task to bring back its part or result wins, and the
        # other is cancelled and forgotten, so every part is summed once
        attempt: dict = {}  # result future -> (task future, part future or None)
        part_of: dict = {}  # part future -> its attempt's result future
        first: dict = {}  # tid -> its first attempt's result future
        copied: dict = {}  # tid -> its copy's result future
        copy_w: dict = {}  # a copy's result future -> its worker
        busy: dict = {}  # worker -> copies running there
        handed: dict = {}  # tid -> when it was handed out
        won: set = set()
        per_row: list = []  # seconds a row of the finished tasks
        n_won = 0

        def submit(tid, w=None, copy=False):
            args = targs[tid]
            key = f"dfeols-{stage}-{progress.label}-{run_id}-{tid}" + ("-copy" if copy else "")
            place = {"workers": [w], "allow_other_workers": k_park is None} if w else {}
            sargs = [arg(a, w) for a in args]
            m = f = self.client.submit(
                *run_fn(*sargs), key=key, priority=n - pos[tid], retries=self.retries, pure=False,
                **task_kw(tid), **place,
            )
            parts = []
            if reduce:  # on_result sees the result without its part; the part goes in the tree
                hi = {"priority": n + 1, "pure": False}  # ahead of the shards still queued
                for j in range(reduce.trees):  # one slice a tree (Reduce.trees)
                    pk = f"{key}-part" + (f"{j}" if reduce.trees > 1 else "")
                    part = self.client.submit(_take_part, reduce.get, reduce.trees, m, j, key=pk, **hi)
                    pool.add(part, j)
                    part_futs.add(part)
                    part.add_done_callback(doneq.put)
                    parts.append(part)
                f = self.client.submit(reduce.strip, m, key=f"{key}-rest", **hi)
                for part in parts:
                    part_of[part] = f
                # the coordinator needs only the part(s) and the rest: held, every shard's whole
                # result stayed on its worker beside its part for the rest of the pass (H L3
                # 36407900, cg13: 1,117 results and 1,079 parts on one worker, all moved at each
                # retirement). Dask keeps its recipe while the part and rest depend on it.
                # A part is held here only until it arrives (release_part); then the pool, and
                # once summed nothing, so Dask frees it after its combine. Held for the whole
                # pass, the parts of A piled up uncounted beside the shard cache and the
                # combines: ZTF base6 S3 (OSCER 36494466) lost workers holding 54-154 parts each
                # to the nanny's 95% limit, 21 in a row on one combine. A sum lost with its
                # worker is computed again from its shards (Dask's lineage) instead
                m.release()
                m = None
            f.add_done_callback(doneq.put)
            attempt[f] = (m, parts)
            futs[f] = tid
            fargs[f] = args
            key_to_tid[f.key] = tid
            pending.add(f)
            if copy:
                copied[tid], copy_w[f] = f, w
                busy[w] = busy.get(w, 0) + 1
            else:
                first[tid] = f
                handed[tid] = time.monotonic()
                if w:
                    fworker[f] = w

        def drop(f):  # an attempt that lost, or a copy that failed: cancelled and forgotten
            tid = futs[f]
            m, parts = attempt[f]  # m: None with reduce (released at submit; Dask drops it with
            # its part and rest, and cancelling a key no client holds asserts in the scheduler)
            pending.discard(f)
            for part in parts:
                pool.discard(part)
                part_futs.discard(part)
            if f in fworker:  # its worker's slot is free; its pace: as slow as it was
                feeder.done(fworker.pop(f), tid)
                feeder.observe(tid, time.monotonic() - handed[tid])
            if f in unfetched:
                feeder.done(unfetched.pop(f), tid)
            if f in copy_w:
                busy[copy_w.pop(f)] -= 1
            for x in (f, *parts, m):
                if x is not None:
                    x.cancel()

        def release_part(own, part):  # the coordinator's own references to a part that arrived
            part_of.pop(part, None)
            if own in attempt:
                m, ps = attempt[own]
                attempt[own] = (m, [p for p in ps if p is not part])

        def settle(f):  # f's attempt brought back something first: the other one goes
            nonlocal n_won
            tid = futs[f]
            if tid in won:
                return
            # won even with no copy yet: a task whose part is in the tree but whose result is
            # late must not be copied, since dropping it would cancel into the combines (H L2
            # 36337907: the scheduler's cancel asserted and dropped the client)
            won.add(tid)
            if tid not in copied:
                return
            n_won += f in copy_w
            for g in (first[tid], copied[tid]):
                if g is not f and g in pending:
                    drop(g)

        if feeder is None:
            for tid, _rows, _args in ordered:
                submit(tid)
        else:
            for tid, w in feeder.fill():
                submit(tid, w)
        order = list(futs)  # submission order = priority order (local_help: no feeder)
        from .diag import RunLog

        diag = RunLog(self.client, progress, stage, n)

        def backlog():  # results finished on the workers that the coordinator has not taken
            return sum(1 for f in list(pending) if f.status == "finished")

        fetcher = ThreadPoolExecutor(max(1, self.fetch_threads), thread_name_prefix="dfeols-fetch")

        beat = {"loop": time.monotonic(), "done": time.monotonic(), "fetching": 0, "n_done": 0}
        beat_lock = threading.Lock()

        def fetch_one(f, tid):  # in a fetch thread; the result comes back through doneq
            t = time.perf_counter()
            with beat_lock:
                beat["fetching"] += 1
            try:
                doneq.put((f, tid, self._fetch(f, f"shard {tid} in {stage}"), time.perf_counter() - t, None))
            except BaseException as e:  # raised on the coordinator's thread
                doneq.put((f, tid, None, 0.0, e))
            finally:
                with beat_lock:
                    beat["fetching"] -= 1

        stop_watch = threading.Event()

        def watch():  # a thread of its own: says what a pass with no shard back waits on, even
            # when the coordinator's own loop is what is stuck (Kilts 37306740: 50 min, no shard
            # back, the workers idle and silent, nothing in the log to say why)
            next_s = self.STALL_NOTE_S
            while not stop_watch.wait(min(60.0, self.STALL_NOTE_S)):
                quiet = time.monotonic() - beat["done"]
                if quiet < next_s:
                    if quiet < self.STALL_NOTE_S:
                        next_s = self.STALL_NOTE_S
                    continue
                next_s += self.STALL_NOTE_S
                try:  # pending changes under it on the coordinator's thread: a copy, or none
                    keys = [f.key for f in tuple(pending)]
                except RuntimeError:
                    keys = []
                try:
                    sch = self.client.run_on_scheduler(_stall_states, keys)
                except Exception as e:  # noqa: BLE001
                    sch = {"error": repr(e)}
                fed = (f", {len(feeder)} to hand out, {len(fworker)} handed to workers"
                       if feeder is not None else "")
                if "error" in sch:
                    s_txt = f"the scheduler could not be asked ({sch['error']})"
                else:
                    s_txt = (
                        "its tasks " + ", ".join(f"{n} {k}" for k, n in sorted(sch["states"].items()))
                        + f"; {sch['idle']} of {sch['workers']} workers running nothing, at most "
                        f"{sch['most']} on one ("
                        + ", ".join(f"{n} {k}" for k, n in sorted(sch["status"].items())) + ")"
                    )
                log.warning(
                    "%s: no shard back for %.0f min (%d of %d in, %d submitted and not back%s, %d "
                    "fetch(es) running; the coordinator's loop last ran %.0f s ago): %s",
                    stage, quiet / 60, beat["n_done"], n, len(pending), fed, beat["fetching"],
                    time.monotonic() - beat["loop"], s_txt,
                )

        watcher = threading.Thread(target=watch, name="dfeols-stall-watch", daemon=True)
        watcher.start()

        last_live, empty_reads = dict(threads), 0  # the feeder's last believed workers (EMPTY_READS)
        moved = False  # a task's state now on another worker than before: prune after
        last_task = None
        sums_note = self.SUMS_NOTE_S  # the pass's sums still not in this long after its last task
        t_status = float("-inf")
        t_strand = time.monotonic()
        try:
            while pending or (feeder is not None and len(feeder)) or (pool and not pool.finished()):
                beat["loop"] = time.monotonic()
                if local_help and feeder is None and self.slots()[0] == 0:
                    running = self._running_keys()
                    cand = [
                        f
                        for f in reversed(order)
                        if f in pending and f.key not in running and f.status == "pending"
                    ]
                    if cand:
                        f = cand[0]
                        f.cancel()
                        pending.discard(f)
                        tid = futs[f]
                        progress.running[stage].add(tid)
                        res = fn(*fargs[f])
                        on_result(tid, res)
                        timing = res.get("timing", {})
                        progress.task_done(stage, tid, timing.get("total", 0.0), res.get("timing"))
                        progress.tick()
                        beat["done"] = time.monotonic()
                        beat["n_done"] += 1
                        continue
                got = []
                try:
                    got.append(doneq.get(timeout=self.tick_s))
                    while True:
                        got.append(doneq.get_nowait())
                except queue.Empty:
                    pass
                fetched = [g for g in got if isinstance(g, tuple)]
                # a future cancelled by local_help, or already handled, is not waited on any more
                done = [
                    f
                    for f in got
                    if not isinstance(f, tuple) and (f in pending or (pool is not None and f in pool.running))
                ]
                for f in done:
                    if not (f in pending or (pool is not None and f in pool.running)):
                        continue  # its attempt lost to a copy earlier in this batch
                    if f not in futs:  # a part or a combine: into the pool
                        own = part_of.get(f)
                        if f.status == "error":
                            if own in copy_w and futs[own] not in won:  # a failed copy
                                drop(own)
                                continue
                            exc = f.exception()
                            raise RuntimeError(f"combining the parts failed in {stage}: {exc!r}") from exc
                        if own is not None:
                            settle(own)
                        pool.arrived(f, f in part_futs)
                        part_futs.discard(f)
                        if own is not None:  # its attempt won: the pool (or a combine) holds it now
                            release_part(own, f)
                        continue
                    tid = futs[f]
                    if f.status == "error":
                        if f in copy_w and tid not in won:  # the first attempt may still finish
                            log.debug("%s: copy of shard %s failed: %r", stage, tid, f.exception())
                            drop(f)
                            continue
                        exc = f.exception()
                        raise RuntimeError(f"shard {tid} failed in {stage}: {exc!r}") from exc
                    settle(f)
                    if f in fworker:  # its worker has room again once its result is fetched
                        unfetched[f] = fworker.pop(f)
                    if f in copy_w:
                        busy[copy_w.pop(f)] -= 1
                    fetcher.submit(fetch_one, f, tid)
                if feeder is not None and done:
                    for tid, w in feeder.fill():
                        submit(tid, w)
                freed = False
                for f, tid, res, fetch_s, err in fetched:
                    if err is not None:
                        raise err
                    if f in unfetched:  # the result is here: its worker's slot is free
                        feeder.done(unfetched.pop(f), tid)
                        freed = True
                    if f not in pending:
                        continue
                    if affinity and isinstance(res, dict) and "_worker" in res:
                        res = dict(res)
                        w = res.pop("_worker")
                        if res.pop("cached", True):
                            moved = moved or where.get(tid) not in (None, w)
                            where[tid] = w
                        elif where.get(tid) == w:  # its worker no longer has it
                            where.pop(tid, None)
                    if feeder is not None:
                        secs = (res.get("timing") or {}).get("total")
                        feeder.observe(tid, secs)
                        if secs:
                            per_row.append(secs / feeder.rows.get(tid, 1))
                    t_on = time.perf_counter()
                    on_result(tid, res)
                    t_end = time.perf_counter()
                    timing = res.get("timing", {})
                    progress.task_done(stage, tid, timing.get("total", 0.0), res.get("timing"))
                    diag.task(tid, res.get("timing"), fetch_s, t_end - t_on)
                    pending.discard(f)
                    f.release()
                    beat["done"] = time.monotonic()
                    beat["n_done"] += 1
                    if not pending:
                        last_task = time.perf_counter()
                if freed and feeder is not None:
                    for tid, w in feeder.fill():
                        submit(tid, w)
                if time.monotonic() - t_status >= self.tick_s:  # scheduler queries: once a tick
                    t_status = time.monotonic()
                    if feeder is not None:  # workers that joined or left
                        live = self._threads()
                        # one reading of no workers while the last had some is not taken at its
                        # word: Kilts 37299226 read 0 at 01:40:48 while the scheduler removed
                        # none (3 went a minute later), and the feeder dropped every worker's
                        # queue. A second such reading, a tick later, is believed
                        if live or not last_live or empty_reads >= self.EMPTY_READS:
                            empty_reads = 0
                            last_live = live
                        else:
                            empty_reads += 1
                            log.debug("%s: the scheduler listed no workers (%d of %d readings in a "
                                      "row); keeping the last %d", stage, empty_reads,
                                      self.EMPTY_READS + 1, len(last_live))
                            live = last_live
                        if k_park is not None:  # a worker that left: a parked one takes its place
                            n_conn = len(live)
                            live = self._active(live, k_park)
                            parked = n_conn - len(live)
                            if parked:
                                self._say_parked(stage, len(live), n_conn)
                        feeder.workers(live)
                        for tid, w in feeder.fill():
                            submit(tid, w)
                        if affinity and self.copy_after_s > 0 and not len(feeder) and len(per_row) >= 3:
                            now = time.monotonic()
                            out = {
                                futs[f]: (w, now - handed[futs[f]])
                                for f, w in fworker.items()
                                if futs[f] not in copied and futs[f] not in won
                            }
                            rate = sorted(per_row)[len(per_row) // 2]
                            late = feeder.stragglers(out, rate, busy, self.copy_after_s, self.copy_factor)
                            for tid, w in late:
                                submit(tid, w, copy=True)
                        s, mx = len(live), self.max_workers
                    else:
                        s, mx = self.slots()
                    progress.set_slots(s, mx, parked)
                    progress.running[stage] = {key_to_tid[k] for k in self._running_keys() if k in key_to_tid}
                if time.monotonic() - t_strand >= self.STRANDED_S:
                    t_strand = time.monotonic()
                    self._unstrand(stage)
                if pool and not pending and last_task is not None:
                    waited = time.perf_counter() - last_task
                    if waited >= sums_note:
                        sums_note += self.SUMS_NOTE_S
                        self._note_sums(stage, pool, waited)
                progress.tick()
                diag.tick(backlog)
        finally:
            stop_watch.set()
            fetcher.shutdown(wait=False, cancel_futures=True)
        if affinity_prune is not None and moved:
            try:
                self.client.run(affinity_prune, affinity, dict(where))
            except Exception as e:  # the cache's housekeeping only
                log.debug("%s: affinity prune failed: %r", stage, e)
        summ = diag.close()
        log.debug("%s %s: %s", stage, progress.label, summ)
        if copied:  # summed over the fit for its last line (Progress.late_copies)
            log.debug(
                "%s %s: %d late tasks copied to another worker; the copy finished first for %d",
                stage, progress.label, len(copied), n_won,
            )
            lc = getattr(progress, "late_copies", None)
            if lc is not None:
                lc[0] += len(copied)
                lc[1] += n_won
        if pool:
            sums = [
                self._fetch(r, f"the sum of {stage}'s parts") if r is not None else None for r in pool.roots()
            ]
            reduce.done(sums[0] if reduce.trees == 1 else sums)
            log.debug(
                "%s %s: parts summed on the workers in %d combines (%.0f s after the last task)",
                stage,
                progress.label,
                pool.combines,
                time.perf_counter() - (last_task or time.perf_counter()),
            )
        self._pass_done(stage, time.monotonic() - t_pass)
        if ceil is not None:
            ceil.active = None

    MAX_DURABLE_ROUNDS = 4  # a pass plus reruns of shards whose sums were lost

    def _run_durable(self, fn, tasks, on_result, progress, stage, reduce: Reduce, affinity, affinity_prune):
        """A pass with durable sums (Reduce.store): each worker folds its tasks' parts into its
        own running sums and writes them to the store (_run_fold, _acc_flush); the coordinator
        then sums the files that cover every task once (select_sum_files) and runs again the
        tasks no file covers (their worker was lost before writing them). Copies of late tasks
        are off: a copy's part would be counted twice and cost a whole file."""
        import functools
        import pickle
        import shutil
        from pathlib import Path

        run_dir = str(Path(reduce.store) / f"{stage}-{uuid.uuid4().hex[:8]}")
        fold = reduce.fold or functools.partial(_fold_combine, reduce.combine)
        wrapped = functools.partial(_run_fold, fn, reduce.get, reduce.strip, reduce.trees, fold, reduce.seal,
                                    run_dir, float(reduce.flush_s))
        all_tasks = [(tid, rows, (tid, *args)) for tid, rows, args in tasks]
        want = {tid for tid, _r, _a in tasks}
        todo, cb, copy_s = all_tasks, on_result, self.copy_after_s
        keep: list = []
        self.copy_after_s = 0.0
        try:
            for rnd in range(self.MAX_DURABLE_ROUNDS):
                self.run(wrapped, todo, cb, progress, stage, affinity=affinity, affinity_prune=affinity_prune)
                try:
                    self.client.run(_acc_flush, run_dir, reduce.seal, reduce.trees)
                except Exception as e:  # noqa: BLE001 (a worker leaving now: its tasks run again)
                    log.warning("%s: writing the workers' sums: %r", stage, e)
                headers = []
                for f in sorted(Path(run_dir).glob("*.pkl")) if Path(run_dir).exists() else []:
                    with open(f, "rb") as fh:
                        headers.append((f, pickle.load(fh)))
                keep, covered = select_sum_files(headers)
                missing = want - covered
                if not missing:
                    break
                log.warning("%s: the sums of %d shard(s) were lost with their worker before it wrote "
                            "them; running them again (round %d)", stage, len(missing), rnd + 2)
                todo = [t for t in all_tasks if t[0] in missing]
                cb = lambda tid, res: None  # noqa: E731 (their rest was seen already)
                for f, _ids in headers:  # files left out (overlaps) would be chosen again: drop them
                    if f not in keep:
                        f.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"{stage}: sums still missing for {len(missing)} shard(s) after "
                                   f"{self.MAX_DURABLE_ROUNDS} rounds")
            t0 = time.perf_counter()
            sums = [None] * reduce.trees
            for f in keep:
                with open(f, "rb") as fh:
                    pickle.load(fh)
                    parts = pickle.load(fh)
                for j, p in enumerate(parts):
                    sums[j] = p if sums[j] is None else reduce.combine(sums[j], p)
            reduce.done(sums[0] if reduce.trees == 1 else sums)
            # routine, once a CG step (37006892: 31 lines between its progress rows): debug
            log.debug("%s %s: sums of %d shards from %d files written by the workers, summed in %.0f s",
                     stage, progress.label, len(want), len(keep), time.perf_counter() - t0)
        except BaseException:
            try:
                self.client.run(_acc_drop, run_dir, reduce.trees)
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            self.copy_after_s = copy_s
            shutil.rmtree(run_dir, ignore_errors=True)

    def _pool(self, reduce: Reduce, stage: str, run_id: str, priority: int, on_done=None) -> _Pools:
        """Combine tasks, each summing fan_in parts as soon as they exist, ahead of the shards
        still queued (parts do not pile up on the workers). A combine holds fan_in parts at
        once: it asks for reduce.combine_gb, else a whole worker."""
        kw = {}
        if self.worker_memory:
            gb = reduce.combine_gb
            need = self.worker_memory if gb is None else min(gb * 1e9, self.worker_memory)
            kw["resources"] = {"MEMORY": int(need)}
        seq = iter(range(1 << 30))

        def submit(fn, *items):
            key = f"dfeols-{stage}-combine-{run_id}-{next(seq)}"
            f = self.client.submit(fn, *items, key=key, pure=False, retries=self.retries, priority=priority, **kw)
            if on_done is not None:
                f.add_done_callback(on_done)
            return f

        return _Pools(reduce, submit)
