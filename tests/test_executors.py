"""Executors: the combine tree (Reduce) on Dask and in-process."""

import threading
from types import SimpleNamespace

import pytest

from dfeols.executors import MISS_COST, DaskExecutor, Reduce, SerialExecutor, _Feeder
from dfeols.progress import Progress


def _task(i):
    return {"part": [i], "x": i, "timing": {"total": 0.0}}


def _combine(*parts):
    return sorted(sum(parts, []))


@pytest.mark.parametrize("n", [1, 4, 5, 17])
@pytest.mark.parametrize("dask", [False, True])
def test_reduce_sums_every_part_once(n, dask):
    got, seen = {}, []
    red = Reduce(
        get=lambda r: r["part"],
        strip=lambda r: {k: v for k, v in r.items() if k != "part"},
        combine=_combine,
        done=lambda p: got.setdefault("sum", p),
    )
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    tasks = [(i, 1, (i,)) for i in range(n)]
    if dask:
        distributed = pytest.importorskip("distributed")
        with (
            distributed.LocalCluster(n_workers=2, threads_per_worker=2, dashboard_address=None) as lc,
            distributed.Client(lc) as c,
        ):
            DaskExecutor(c, max_workers=2, tick=0.1).run(
                _task, tasks, lambda t, r: seen.append(r), prog, "s", reduce=red
            )
    else:
        SerialExecutor().run(_task, tasks, lambda t, r: seen.append(r), prog, "s", reduce=red)
    assert sorted(got["sum"]) == list(range(n))  # every part exactly once
    assert len(seen) == n and all("part" not in r for r in seen)


@pytest.mark.parametrize("seed", range(20))
def test_pool_combines_in_completion_order(seed):
    """_Pool with parts and combines finishing in random order: every part summed once. When
    combines finish before the next part does, one combine is left after the last part."""
    import random

    from dfeols.executors import _Pool

    rng = random.Random(seed)
    n = rng.randint(1, 60)
    fan_in = rng.choice([2, 3, 4])
    for instant in (False, True):
        vals, submitted = {}, []

        def submit(fn, *items, vals=vals, submitted=submitted):
            fut = object()
            vals[fut] = fn(*(vals[i] for i in items))
            submitted.append(fut)
            return fut

        pool = _Pool(Reduce(get=None, strip=None, combine=_combine, done=None, fan_in=fan_in), submit)
        parts = []
        for i in range(n):
            p = object()
            vals[p] = [i]
            pool.add(p)
            parts.append(p)
        rng.shuffle(parts)
        after_last = None
        while not pool.finished():
            combines = [f for f in pool.running if f not in parts]
            if parts and not (instant and combines):
                pool.arrived(parts.pop(), True)
                if not parts:
                    after_last = len(submitted)
            else:
                f = combines[0] if instant else rng.choice(sorted(pool.running, key=id))
                if f in parts:
                    parts.remove(f)
                pool.arrived(f, f not in submitted)
        assert vals[pool.root()] == list(range(n))
        if instant and n > 1:
            assert len(submitted) - after_last <= 1


class _NoReduce:
    """An executor whose run() has no reduce: each shard's part goes to the coordinator."""

    def __init__(self):
        self.e = SerialExecutor()

    def slots(self):
        return self.e.slots()

    def run(self, fn, tasks, on_result, progress, stage, local_help=False):
        return self.e.run(fn, tasks, on_result, progress, stage)


@pytest.mark.parametrize("level_space_gb", [None, 2e-4])  # 2e-4: A over budget, blocks only
def test_parts_summed_on_workers_equal_per_shard(tmp_path, level_space_gb):
    import sys
    from pathlib import Path

    import numpy as np
    import polars as pl

    import dfeols

    sys.path.insert(0, str(Path(__file__).parent))
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw", "week"], target_rows=3000
    )
    f = "eng ~ feat + posts | spell + cw + week"
    kw = dict(crossing_fe="iterate", log_every=1e9, level_space_gb=level_space_gb)
    a = dfeols.fit(ds, f, executor=_NoReduce(), workdir=str(tmp_path / "a"), **kw)
    distributed = pytest.importorskip("distributed")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        b = dfeols.fit(
            ds, f, executor=DaskExecutor(c, max_workers=2, tick=0.1), workdir=str(tmp_path / "b"), **kw
        )
    ca, cb = a.options["crossing_cg"], b.options["crossing_cg"]
    assert len(ds.shards) > 4 and ca["mode"] == cb["mode"] == ("level" if level_space_gb is None else "pass")
    assert (
        ca["A_nnz"] == cb["A_nnz"]
        and ca["block_nnz"] == cb["block_nnz"]
        and ca["parts_nnz"] == cb["parts_nnz"]
    )
    assert ca["shipped_nnz"] == ca["parts_nnz"] and cb["shipped_nnz"] <= ca["shipped_nnz"]
    if level_space_gb is None:
        assert cb["shipped_nnz"] == cb["A_nnz"] < ca["shipped_nnz"]  # the coordinator got A once
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)


def _sum_shared(i, big):
    return {"x": float(big.sum()) + i, "timing": {"total": 0.0}}


def test_shared_argument_survives_losing_its_worker():
    """A shared argument (DaskExecutor._scatter_shared) is a task: when the worker holding it
    dies before the tasks run, Dask recomputes it rather than logging "can't be recovered" and
    leaving them waiting (D5 35923333, D6 35924356). No broadcast either: no Scheduler.replicate."""
    import numpy as np

    distributed = pytest.importorskip("distributed")
    big = np.ones(300_000)  # over scatter_min_bytes
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=2, tick=0.1)
        tasks = [(i, 1, (i, big)) for i in range(4)]
        shared = ex._scatter_shared(tasks, "t")
        ((fut, copies),) = shared.values()
        assert copies == {}  # the tasks' workers are not known: no copies on every worker
        distributed.wait(fut)
        holder = next(iter(c.who_has(fut)[fut.key]))
        import os

        try:  # the worker dies mid-call (its nanny starts a fresh one, without the data)
            c.run(os._exit, 1, workers=[holder])
        except Exception:
            pass
        assert holder not in c.who_has(fut).get(fut.key, ())
        got = {}
        prog = Progress(None, label="t", every=1e9)
        prog.add_stage("s", {i: 1 for i in range(4)})
        prog.start("s")
        ex.run(_sum_shared, tasks, lambda t, r: got.setdefault(t, r["x"]), prog, "s")
    assert got == {i: 300_000.0 + i for i in range(4)}


def test_diagnostics_written(tmp_path, monkeypatch):
    """A Dask fit writes tasks.jsonl (a line per task, a summary per stage) and cluster.jsonl
    (scheduler snapshots) in its workdir; the scheduler log goes next to the worker logs.
    CG stages after the second are summarised only. DFEOLS_DIAG=0 writes neither."""
    import json
    import logging

    import polars as pl

    import dfeols
    from dfeols import diag
    from simdata import sim_panel

    distributed = pytest.importorskip("distributed")
    monkeypatch.setenv("DFEOLS_DIAG_SECONDS", "0")
    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw"], target_rows=3000
    )
    f = "eng ~ feat + posts | spell + cw"
    kw = dict(crossing_fe="iterate", log_every=1e9, level_space_gb=0, iter_tol=1e-12)
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=2, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        sched = diag.attach_scheduler_log(tmp_path / "logs")
        res = dfeols.fit(
            ds, f, executor=DaskExecutor(c, max_workers=2, tick=0.1), workdir=str(tmp_path / "b"), **kw
        )
        monkeypatch.setenv("DFEOLS_DIAG", "0")
        dfeols.fit(
            ds, f, executor=DaskExecutor(c, max_workers=2, tick=0.1), workdir=str(tmp_path / "c"), **kw
        )
    for name in ("distributed", "dask_jobqueue"):  # leave other tests' logging alone
        lg = logging.getLogger(name)
        for h in [h for h in lg.handlers if getattr(h, "baseFilename", "") == str(sched.resolve())]:
            lg.removeHandler(h)
            h.close()
    assert sched.exists()
    lines = [json.loads(x) for x in (tmp_path / "b" / "tasks.jsonl").read_text().splitlines()]
    summ = {r["stage"]: r["summary"] for r in lines if "summary" in r}
    tasks = [r for r in lines if "summary" not in r]
    steps = res.options["crossing_cg"]["steps"]
    assert steps > diag.DETAIL_CG_STEPS
    assert {"round1", "round2", "cg1", f"cg{steps}"} <= set(summ)
    assert summ["round1"]["tasks"] == len(ds.shards) == sum(r["stage"] == "round1" for r in tasks)
    assert not any(r["stage"] == f"cg{diag.DETAIL_CG_STEPS + 1}" for r in tasks)
    assert all(r["fetch_s"] >= 0 and r["on_result_s"] >= 0 and "total" in r for r in tasks)
    assert summ["round1"]["mean_running"] > 0
    snaps = [json.loads(x) for x in (tmp_path / "b" / "cluster.jsonl").read_text().splitlines()]
    assert snaps and all("states" in s and len(s["workers"]) == 2 for s in snaps)
    assert {w["threads"] for s in snaps for w in s["workers"]} == {2}
    assert not (tmp_path / "c" / "tasks.jsonl").exists() and not (tmp_path / "c" / "cluster.jsonl").exists()


def _where(i, big=None):
    from distributed import get_worker

    return {"w": get_worker().address, "s": None if big is None else float(big.sum()), "timing": {"total": 0.0}}


def test_affinity_sends_tasks_back_to_their_worker():
    """Tasks run under an affinity name go to the worker that last ran the same task id (plan C:
    round 1 leaves each shard's state there, and the CG steps find it; job 36011018 hit the
    cache on 2.5% of tasks). A large shared argument then reaches every worker as a copy in a
    tree (_spread) and the tasks take their worker's copy."""
    import numpy as np

    distributed = pytest.importorskip("distributed")
    n = 24
    big = np.ones(5_000_000)  # 40 MB: over spread_min_bytes
    with (
        distributed.LocalCluster(n_workers=4, threads_per_worker=2, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=4, tick=0.05)
        runs = []
        for k in range(3):
            got = {}
            prog = Progress(None, label="t", every=1e9)
            prog.add_stage(f"s{k}", {i: 1 for i in range(n)})
            prog.start(f"s{k}")
            args = (lambda i: (i,)) if k == 0 else (lambda i: (i, big))
            ex.run(_where, [(i, 1, args(i)) for i in range(n)], lambda t, r, g=got: g.setdefault(t, r),
                   prog, f"s{k}", affinity="fit1")
            runs.append(got)
        assert all("_worker" not in r for r in runs[1].values())  # the note is the executor's
        # each task goes back to its worker unless another would finish it sooner (_Feeder):
        # with equal workers, nearly all
        for prev, cur in ((runs[0], runs[1]), (runs[1], runs[2])):
            back = sum(cur[t]["w"] == prev[t]["w"] for t in cur)
            assert back >= 0.75 * n, (back, n)
        assert all(r["s"] == 5_000_000.0 for r in runs[2].values())
        assert ex._affinity["fit1"] == {t: r["w"] for t, r in runs[2].items()}
        root = c.submit(lambda: big, pure=False)
        copies = ex._spread(root, "k", 10)
        assert sorted(copies) == sorted(c.scheduler_info()["workers"])
        assert all(f.result().sum() == 5_000_000.0 for f in copies.values())


def _simulate(feeder, speed=None, hit=1.0, miss=MISS_COST, joins=None):
    """Run a _Feeder against simulated workers: each thread runs a task in rows x (hit if it
    ran on the task's owner, else miss) / speed seconds. {tid: worker}, makespan."""
    import heapq

    speed = speed or {}
    joins = dict(joins or {})  # time -> {worker: threads}
    free = {w: t for w, t in feeder.threads.items()}
    queued = {w: [] for w in feeder.threads}
    events, ran, now, seq = [], {}, 0.0, 0

    def start(w):
        nonlocal seq
        while free[w] and queued[w]:
            t = queued[w].pop(0)
            cost = feeder.rows[t] * (hit if feeder.where.get(t) == w else miss) / speed.get(w, 1.0)
            free[w] -= 1
            seq += 1
            heapq.heappush(events, (now + cost, seq, t, w))

    def submit():
        for t, w in feeder.fill():
            assert t not in ran
            ran[t] = w
            queued[w].append(t)
        for w in queued:
            start(w)

    submit()
    while events or len(feeder):
        if joins and (not events or min(joins) <= events[0][0]):
            now = min(joins)
            new = joins.pop(now)
            feeder.workers({**feeder.threads, **new})
            for w, k in new.items():
                free[w], queued[w] = k, []
            submit()
            continue
        now, _s, t, w = heapq.heappop(events)
        free[w] += 1
        feeder.done(w, t)
        feeder.observe(t, feeder.rows[t] * (hit if feeder.where.get(t) == w else miss) / speed.get(w, 1.0))
        submit()
    return ran, now


def test_feeder_keeps_owners_until_another_worker_would_be_sooner():
    """_Feeder: a task runs on its owner unless that owner's queue is longer than reading the
    shard again elsewhere (MISS_COST); unowned tasks go to whoever is free. D11 L3 job
    36113341 (cg836): with a fixed placement six workers held 18-29 tasks at 100 s while 17
    ran nothing."""
    threads = {"a": 4, "b": 4, "c": 4, "d": 4}
    tasks = [(i, 10, ()) for i in range(40)]  # a hit 10 s, a miss 40 s
    even = {i: "abcd"[i % 4] for i in range(40)}
    ran, span = _simulate(_Feeder(tasks, even, threads))
    assert ran == even and span == 30.0  # balanced already: nothing moves
    # everything cached on a: a keeps 28 (70 s), the others take one 40 s miss a thread
    ran, span = _simulate(_Feeder(tasks, {i: "a" for i in range(40)}, threads))
    assert sorted(ran) == list(range(40)) and sum(w == "a" for w in ran.values()) == 28
    assert span == 70.0  # a alone: 100 s
    # no owner: spread over everyone, 10 misses each, 3 rounds
    ran, span = _simulate(_Feeder(tasks, {}, threads))
    assert span == 120.0
    # a slow owner sheds its tail once its pace is known; the pace carries to the next run
    tasks = [(i, 10, ()) for i in range(160)]
    even = {i: "abcd"[i % 4] for i in range(160)}
    rates: dict = {}
    ran, span = _simulate(_Feeder(tasks, even, threads, rates=rates), speed={"b": 0.25})
    assert span <= 200.0 and sum(w == "b" for w in ran.values()) < 25  # placed up front: 400 s
    assert rates["b"] == pytest.approx(0.25) and rates["a"] == pytest.approx(1.0)
    ran, span = _simulate(_Feeder(tasks, even, threads, rates=rates), speed={"b": 0.25})
    assert span <= 200.0


def test_feeder_follows_workers_that_leave_and_join():
    """A gone worker's queue goes back to the shared one, a new worker takes tasks at once."""
    tasks = [(i, 10, ()) for i in range(24)]
    f = _Feeder(tasks, {i: "abc"[i % 3] for i in range(24)}, {"a": 1, "b": 1, "c": 1}, depth=1)
    first = dict(f.fill())
    assert first == {0: "a", 1: "b", 2: "c"}
    f.workers({"a": 1, "b": 1})  # c left: its 7 queued tasks are anyone's
    assert len(f.rest) == 7 and "c" not in f.own
    f.workers({"a": 1, "b": 1, "z": 2})
    assert sorted(w for _t, w in f.fill()) == ["z", "z"]
    ran, _span = _simulate(_Feeder(tasks, {}, {"a": 1}), joins={25.0: {"b": 1}})
    assert sorted(ran) == list(range(24)) and 8 <= sum(w == "b" for w in ran.values()) <= 12


def _kept(i, keep):
    from distributed import get_worker

    return {"w": get_worker().address, "cached": keep(i), "timing": {"total": 0.0}}


def _keep_even(i):
    return i % 2 == 0


def test_affinity_follows_only_kept_state():
    """A task whose worker did not keep its state ("cached": False, the cache was full) is not
    pinned there: D6 r4 job 36097628's hits fell from 2241 of 2902 to 485 as the map followed
    tasks to workers without their shard."""
    distributed = pytest.importorskip("distributed")
    n = 12
    with (
        distributed.LocalCluster(n_workers=3, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=3, tick=0.05)
        prog = Progress(None, label="t", every=1e9)
        prog.add_stage("s", {i: 1 for i in range(n)})
        prog.start("s")
        got = {}
        ex.run(_kept, [(i, 1, (i, _keep_even)) for i in range(n)], lambda t, r: got.setdefault(t, r),
               prog, "s", affinity="fit")
        assert all("cached" not in r for r in got.values())
        assert ex._affinity["fit"] == {t: r["w"] for t, r in got.items() if t % 2 == 0}


def test_iter_cache_keep_drops_other_owners_shards():
    """worker.iter_cache_keep: on each worker, the fit's entries whose shard is owned by another
    worker go (a task that moved left its state behind); others' fits and unowned shards stay."""
    import dfeols.worker as wk

    distributed = pytest.importorskip("distributed")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=False,
                                 dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        a, b = sorted(c.scheduler_info()["workers"])
        with wk._ITER_LOCK:
            wk._ITER_CACHE.clear()
            for k in [("f", 0), ("f", 1), ("f", 2), ("g", 0)]:
                wk._ITER_CACHE[k] = (None, 1)
        c.run(wk.iter_cache_keep, "f", {0: a, 1: b}, workers=[a])
        assert sorted(wk._ITER_CACHE) == [("f", 0), ("f", 2), ("g", 0)]
        wk._ITER_CACHE.clear()


def _rows_task(i):
    return {"timing": {"total": 0.0}}


def test_task_memory_follows_each_tasks_rows():
    """progress.task_gb_of: each task asks the MEMORY its own rows need (plan C's CG steps:
    D6 r4 job 36113346 asked the largest shard's 14.7 GB of a 24 GB worker for every task,
    so workers ran one step task at a time)."""
    distributed = pytest.importorskip("distributed")
    mem = 10e9
    with (
        distributed.LocalCluster(n_workers=1, threads_per_worker=2, resources={"MEMORY": mem},
                                 dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=1, tick=0.05, worker_memory=mem)
        seen = {}

        def record(dask_scheduler=None):
            return {k: dict(ts.resource_restrictions or {}) for k, ts in dask_scheduler.tasks.items()}

        prog = Progress(None, label="t", every=1e9)
        prog.add_stage("s", {i: 1 for i in range(3)})
        prog.start("s")
        prog.task_gb, prog.task_gb_of = 8.0, lambda r: r / 1e6  # 1 GB a million rows

        def on(tid, res):
            seen.update(c.run_on_scheduler(record))

        ex.run(_rows_task, [(0, 1_000_000, (0,)), (1, 2_000_000, (1,)), (2, 4_000_000, (2,))], on, prog, "s")
        asked = {int(k.rsplit("-", 1)[1]): r["MEMORY"] for k, r in seen.items() if k.startswith("dfeols-s-")}
        assert asked == {0: 1.25e9, 1: 2.5e9, 2: 5e9}


def test_feeder_stragglers_go_to_the_fastest_free_worker():
    """_Feeder.stragglers: a task far past its expected time is copied to the fastest other
    worker with a thread free; the latest first, one copy a free thread."""
    f = _Feeder([(0, 10, ()), (1, 10, ()), (2, 1000, ())], {}, {"a": 1, "b": 1, "c": 2})
    f.rates.update({"a": 1.0, "b": 3.0, "c": 2.0})
    f.inflight.update({"a": 1, "b": 0, "c": 1})
    out = {0: ("a", 100.0), 1: ("a", 40.0), 2: ("c", 100.0)}
    # 2 is expected to take 4 x 1000 x 0.05 = 200 s: not late; 0 is later than 1
    assert f.stragglers(out, 0.05, {}, 30.0, 4.0) == [(0, "b"), (1, "c")]
    assert f.stragglers(out, 0.05, {"b": 1}, 30.0, 4.0) == [(0, "c")]  # b runs a copy already
    assert f.stragglers({0: ("a", 20.0)}, 0.05, {}, 30.0, 4.0) == []  # under min_s


def _slow_once(i, d):
    """Task 0's first attempt hangs (a slow node) until the test ends; any other runs at once."""
    import os
    import time

    if i == 0:
        try:
            os.close(os.open(os.path.join(d, "started"), os.O_CREAT | os.O_EXCL))
            while not os.path.exists(os.path.join(d, "stop")):
                time.sleep(0.05)
        except FileExistsError:
            pass
    time.sleep(0.05)
    return {"part": [i], "x": i, "timing": {"total": 0.05}}


def test_late_task_copied_and_counted_once(tmp_path, monkeypatch):
    """A task stuck on its worker gets a copy on an idle one (DFEOLS_COPY_AFTER_S) once nothing
    is left to hand out; the copy's part is summed, the stuck one is cancelled, and every part
    and result comes back once."""
    import time

    distributed = pytest.importorskip("distributed")
    n = 12
    got, seen = {}, []
    red = Reduce(
        get=lambda r: r["part"],
        strip=lambda r: {k: v for k, v in r.items() if k != "part"},
        combine=_combine,
        done=lambda p: got.setdefault("sum", p),
    )
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    try:
        with (
            distributed.LocalCluster(n_workers=3, threads_per_worker=1, dashboard_address=None) as lc,
            distributed.Client(lc) as c,
        ):
            ex = DaskExecutor(c, max_workers=3, tick=0.05)
            ex.copy_after_s = 0.5
            t = time.perf_counter()
            ex.run(_slow_once, [(i, 1, (i, str(tmp_path))) for i in range(n)],
                   lambda tid, r: seen.append(tid), prog, "s", reduce=red, affinity="fit")
            took = time.perf_counter() - t
    finally:
        (tmp_path / "stop").touch()
    assert (tmp_path / "started").exists()
    assert sorted(got["sum"]) == list(range(n))  # every part once
    assert sorted(seen) == list(range(n))
    assert took < 15, took


def _quick(i):
    import time

    time.sleep(0.05)
    return {"part": [i], "x": i, "timing": {"total": 0.05}}


def test_task_whose_part_is_in_is_not_copied(tmp_path):
    """A task whose part has come back but whose result is late (its strip waits for a thread)
    has won: it is not copied, and nothing of it is cancelled. H L2 36337907 copied such a task;
    the copy won and dropping the first attempt cancelled its part, already in the combine tree,
    and the scheduler's cancel asserted (`assert ts.who_wants`) and dropped the client at the
    end of CG step 1."""
    import os
    import threading
    import time

    distributed = pytest.importorskip("distributed")
    n, d = 12, str(tmp_path)
    got, seen = {}, []

    def strip(r):  # task 0's first strip is late (3 s); its part is not
        if r["x"] == 0:
            try:
                os.close(os.open(os.path.join(d, "late"), os.O_CREAT | os.O_EXCL))
                time.sleep(3)
            except FileExistsError:
                pass
        return {k: v for k, v in r.items() if k != "part"}

    red = Reduce(get=lambda r: r["part"], strip=strip, combine=_combine, done=lambda p: got.setdefault("sum", p))
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    err = []
    with (
        distributed.LocalCluster(n_workers=3, threads_per_worker=2, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=3, tick=0.05)
        ex.copy_after_s = 0.5

        def go():
            try:
                ex.run(_quick, [(i, 1, (i,)) for i in range(n)], lambda tid, r: seen.append(tid), prog, "s",
                       reduce=red, affinity="fit")
            except BaseException as e:
                err.append(e)

        t = threading.Thread(target=go, daemon=True)
        t.start()
        t.join(30)
        assert not t.is_alive(), "run hung"
    assert not err, err
    assert sorted(got["sum"]) == list(range(n))  # every part once
    assert sorted(seen) == list(range(n))


@pytest.mark.parametrize("n", [1, 5, 17])
@pytest.mark.parametrize("dask", [False, True])
def test_reduce_trees_sum_each_slice_once(n, dask):
    # Reduce.trees: each result's part taken in slices get(result, j), one tree a slice; done
    # gets the list of the trees' sums
    # done holds an unpicklable lock: the tasks must not carry the Reduce (b0df5d7 submitted the
    # bound Reduce.part, which put round 1's done and its sums in every task: H L2 36318522)
    got = {}
    k = 3
    lock = threading.Lock()

    def done(sums):
        with lock:
            got.setdefault("sums", sums)

    red = Reduce(
        get=lambda r, j: [x for x in r["part"] if x % k == j],
        strip=lambda r: {a: b for a, b in r.items() if a != "part"},
        combine=_combine,
        done=done,
        trees=k,
    )
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    tasks = [(i, 1, (i,)) for i in range(n)]
    if dask:
        distributed = pytest.importorskip("distributed")
        with (
            distributed.LocalCluster(n_workers=2, threads_per_worker=2, dashboard_address=None) as lc,
            distributed.Client(lc) as c,
        ):
            DaskExecutor(c, max_workers=2, tick=0.1).run(_task, tasks, lambda t, r: None, prog, "s", reduce=red)
    else:
        SerialExecutor().run(_task, tasks, lambda t, r: None, prog, "s", reduce=red)
    sums = got["sums"]
    assert len(sums) == k
    for j, s in enumerate(sums):
        assert sorted(s or []) == [i for i in range(n) if i % k == j]


def _slow_again(d):
    """0.0 s the first time, 2 s after (the marker file is there): a recompute that outlasts
    a short fetch limit."""
    import os
    import time

    p = os.path.join(d, "ran")
    if os.path.exists(p):
        time.sleep(2)
    else:
        open(p, "w").close()
    return 42


def test_fetch_waits_for_a_lost_result_computed_again(tmp_path):
    """A finished result whose worker dies is computed again by Dask; the fetch limit is for a
    result stuck on a live worker, so the fetch waits past it (H L3 36407900, cg13: a node's
    workers went and a rest's recompute took over 900 s, which stopped the fit)."""
    import os

    distributed = pytest.importorskip("distributed")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        w0 = sorted(c.scheduler_info()["workers"])[0]
        f = c.submit(_slow_again, str(tmp_path), key="lost-then-again", workers=[w0],
                     allow_other_workers=True, pure=False)
        distributed.wait(f)
        try:
            c.run(lambda: os._exit(1), workers=[w0])
        except Exception:
            pass
        ex = DaskExecutor(c, max_workers=2)
        ex.GATHER_TIMEOUT_S = 0.5
        assert ex._fetch(f, "shard 0 in s") == 42


def test_fetch_gives_up_on_a_result_stuck_in_memory():
    """A result the scheduler holds in memory that never arrives (a worker that cannot read
    what it spilled: 35937527) still stops the fetch after the limit."""

    class _F:
        key = "k"

        def result(self, timeout=None):
            raise TimeoutError

    class _C:
        def run_on_scheduler(self, fn, key):
            return "memory"

        def who_has(self, fs):
            return {"k": ("tcp://w:1",)}

    ex = DaskExecutor(_C(), max_workers=1)
    ex.GATHER_TIMEOUT_S = 0.01
    with pytest.raises(RuntimeError, match="could not be fetched from tcp://w:1"):
        ex._fetch(_F(), "shard 0 in s")


def _sync_cancelled_error():
    """The UnboundLocalError distributed.utils.sync raises when its coroutine is cancelled."""
    import asyncio

    from distributed.utils import LoopRunner, sync

    lr = LoopRunner(asynchronous=False)
    lr.start()

    async def cancelled():
        raise asyncio.CancelledError()

    try:
        sync(lr.loop, cancelled)
    except UnboundLocalError as e:
        return e
    finally:
        lr.stop()
    raise AssertionError("sync did not raise UnboundLocalError")


def test_fetch_asks_again_when_dask_cancels_the_wait(caplog):
    """Kilts 37299226: a fetch begun 9 s before its worker was killed for memory ended at its
    900 s limit in Dask's sync() as UnboundLocalError (its wait cancelled, no result) and failed
    round 1. It is a fetch that did not arrive: asked again, up to FETCH_CANCEL_RETRIES times for
    a result in memory; another UnboundLocalError is not swallowed."""
    pytest.importorskip("distributed")
    err = _sync_cancelled_error()

    class _F:
        key = "k"

        def __init__(self, fails, exc=err):
            self.fails, self.exc = fails, exc

        def result(self, timeout=None):
            if self.fails:
                self.fails -= 1
                raise self.exc
            return 42

    class _C:
        def run_on_scheduler(self, fn, key):
            return "memory"

        def who_has(self, fs):
            return {"k": ("tcp://w:1",)}

    ex = DaskExecutor(_C(), max_workers=1)
    with caplog.at_level("WARNING", logger="dfeols"):
        assert ex._fetch(_F(2), "shard 0 in s") == 42
    assert caplog.text.count("cancelled inside Dask") == 2
    with pytest.raises(RuntimeError, match="could not be fetched"):
        ex._fetch(_F(ex.FETCH_CANCEL_RETRIES + 1), "shard 0 in s")
    other = UnboundLocalError("a bug of the task's own")
    with pytest.raises(UnboundLocalError, match="own"):
        ex._fetch(_F(1, other), "shard 0 in s")


def test_a_stuck_fetch_does_not_cancel_the_others(monkeypatch):
    """Kilts 37304954: fetches made at once share one Dask gather, so a fetch whose worker was
    stuck timed out, cancelled the shared gather, and three others failed in the same second
    (UnboundLocalError in sync), then round 1. Each fetch now reads its own key: those on the
    stuck worker fail alone, after the limit, and the rest arrive."""
    import asyncio
    import time
    from concurrent.futures import ThreadPoolExecutor

    distributed = pytest.importorskip("distributed")
    import distributed.worker as dw

    n = 16
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        stuck, ok = sorted(c.scheduler_info()["workers"])
        fs = [c.submit(lambda i: i, i, workers=[stuck if i % 4 == 0 else ok], pure=False) for i in range(n)]
        distributed.wait(fs)
        real = dw.get_data_from_worker

        async def slow(rpc, keys, worker, *a, **k):
            await asyncio.sleep(60 if worker == stuck else 0.5)
            return await real(rpc, keys, worker, *a, **k)

        monkeypatch.setattr(dw, "get_data_from_worker", slow)
        ex = DaskExecutor(c, max_workers=2)
        ex.GATHER_TIMEOUT_S = 2.0
        ex.FETCH_CANCEL_RETRIES = 0
        ex.FETCH_EVICTIONS = 0  # the stuck worker stays (test_a_result_its_worker_will_not_hand_over...)

        def one(i):
            time.sleep(0.02 * i)
            try:
                return ex._fetch(fs[i], f"shard {i} in s")
            except RuntimeError as e:
                return str(e)

        with ThreadPoolExecutor(n) as pool:
            got = list(pool.map(one, range(n)))
    for i, g in enumerate(got):
        if i % 4 == 0:
            assert "could not be fetched" in g
        else:
            assert g == i, (i, g)


def test_reduce_keeps_no_whole_results_on_the_workers():
    """With a Reduce, only parts and rests stay wanted: each task's whole result is released
    once its part and rest are submitted, so a lost worker does not take finished shards that
    must run again for nothing (H L3 36407900: 1,117 of them on one worker)."""
    distributed = pytest.importorskip("distributed")
    n, got, held = 12, {}, []
    red = Reduce(
        get=lambda r: r["part"],
        strip=lambda r: {k: v for k, v in r.items() if k != "part"},
        combine=_combine,
        done=lambda p: got.setdefault("sum", p),
    )
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        seen = []

        def on_result(tid, r):  # at the last rest: whole results whose part is done
            seen.append(tid)
            if len(seen) == n:
                mem = {k for k, ws in c.who_has().items() if ws}
                held.extend(k for k in mem if f"{k}-part" in mem)  # every rest is done by now

        DaskExecutor(c, max_workers=2, tick=0.05).run(
            _task, [(i, 1, (i,)) for i in range(n)], on_result, prog, "s", reduce=red, affinity="fit"
        )
    assert sorted(got["sum"]) == list(range(n))
    assert held == []


def test_summed_parts_are_not_held_for_the_rest_of_the_pass():
    """A part is freed once its combine has summed it, not held until the pass ends: held, the
    parts of A piled up on the workers beside the shard cache and the combines (ZTF base6 S3,
    OSCER 36494466: workers lost to the nanny's memory limit held 54-154 parts each)."""
    distributed = pytest.importorskip("distributed")
    import time

    n, got, left = 13, {}, []
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        def done(p):  # the pass is over but run() has not returned: are its parts still held?
            got["sum"] = p
            for _ in range(100):
                parts = [k for k, ws in c.who_has().items() if ws and str(k).endswith("-part")]
                if not parts:
                    break
                time.sleep(0.02)
            left.extend(parts)

        red = Reduce(
            get=lambda r: r["part"],
            strip=lambda r: {k: v for k, v in r.items() if k != "part"},
            combine=_combine,
            done=done,
        )
        prog = Progress(None, label="t", every=1e9)
        prog.add_stage("s", {i: 1 for i in range(n)})
        prog.start("s")
        DaskExecutor(c, max_workers=2, tick=0.05).run(
            _task, [(i, 1, (i,)) for i in range(n)], lambda t, r: None, prog, "s", reduce=red
        )
    assert sorted(got["sum"]) == list(range(n))
    assert left == []


def test_due_to_retire_rules():
    """A worker retires before a pass its lifetime would end in, unless it has much of its
    lifetime left (retiring would waste it); never the whole pool at once."""
    from dfeols.executors import due_to_retire

    life = 12 * 3600.0
    lives = {"a": (30 * 60.0, life), "b": (5 * 3600.0, life), "c": (60.0, life)}
    # no pass of this type yet: only one about to go anyway
    assert due_to_retire(lives, None) == ["c"]
    # a 25-min pass: a (30 min left, under 1.25 x 25 + 2) and c; b has hours
    assert due_to_retire(lives, 25 * 60.0) == ["a", "c"]
    # a 20-min pass: 1.25 x 20 + 2 = 27 min, so a (30 min) lasts through it
    assert due_to_retire(lives, 20 * 60.0) == ["c"]
    # a 4-h pass: a (30 min left) would end during it and throws away little, so it goes; b
    # (5 h left, over a quarter of its 12-h life) would end during it too but stays
    assert due_to_retire(lives, 4 * 3600.0) == ["a", "c"]
    assert due_to_retire(lives, 6 * 3600.0) == ["a", "c"]
    # 36606965: a 37-min cold first pass taken as the next one's length, 3-h life, 19 min left
    assert due_to_retire({"w": (19 * 60.0, 3 * 3600.0), "x": (2 * 3600.0, 3 * 3600.0)}, 37 * 60.0) == ["w"]
    # all due: the one with the most time left stays, so the pass can start
    assert due_to_retire({"a": (100.0, life), "b": (50.0, life)}, None) == ["b"]
    assert due_to_retire({"a": (100.0, life)}, None) == []


def test_over_limit_retires_those_nearest_their_end():
    """Replacements asked for ahead that arrived early: the workers over the limit go, those
    nearest their lifetime first, apart from the ones already leaving."""
    from dfeols.executors import over_limit

    life = 12 * 3600.0
    lives = {"a": (30 * 60.0, life), "b": (5 * 3600.0, life), "c": (60.0, life), "d": (11 * 3600.0, life)}
    assert over_limit(lives, 4) == []
    assert over_limit(lives, None) == []
    assert over_limit(lives, 3) == ["c"]
    assert over_limit(lives, 2) == ["a", "c"]
    # c already leaves (due_to_retire): one more for a limit of 2
    assert over_limit(lives, 2, leaving=["c"]) == ["a"]
    assert over_limit(lives, 3, leaving=["c"]) == []
    # never below one worker; a worker without a lifetime goes last
    assert over_limit(lives, 0) == ["a", "b", "c"]
    assert over_limit({"x": None, "y": (100.0, life)}, 1) == ["y"]


def test_pool_limit_is_max_workers_an_io_ceiling_parks_instead():
    """Workers over the IO ceiling are parked, not retired (Ted 2027-01-02)."""
    from dfeols.cluster import PoolCeiling

    ex = DaskExecutor(None, max_workers=12)
    assert ex._pool_limit() == (12, "max_workers")
    ceil = PoolCeiling()
    ex.cluster = SimpleNamespace(dfeols_pool_ceiling=ceil)
    ceil.ceiling, ceil.saturated = 8, ("cg", 30e6)
    assert ex._pool_limit() == (12, "max_workers")
    assert ex._parking("cg3") == 8 and ex._parking("round1") is None and ex._parking("round2") is None
    ceil.min_workers = 10
    assert ex._parking("cg4") == 10
    ceil.ceiling, ceil.saturated = None, None
    assert ex._parking("cg5") is None
    assert DaskExecutor(None)._pool_limit() == (None, "max_workers")
    assert DaskExecutor(None)._parking("cg1") is None


def test_parked_workers_are_the_same_pass_to_pass_and_those_with_most_life():
    ex = DaskExecutor(None, max_workers=12)
    ex._life = {"a": 100.0, "b": 900.0, "c": 500.0, "d": 50.0}
    th = {w: 2 for w in "abcd"}
    assert sorted(ex._active(th, 2)) == ["b", "c"]
    ex._life["e"] = 1000.0  # a replacement joins with a full life: the active two stay
    assert sorted(ex._active({**th, "e": 2}, 2)) == ["b", "c"]
    # c leaves: the parked worker with the most life left takes its place
    assert sorted(ex._active({w: 2 for w in "abde"}, 2)) == ["b", "e"]
    assert ex._active(th, None) == th and ex._active(th, 4) == th and ex._active(th, 9) == th


def _run_with_workers(n_workers: int, max_workers: int, ceiling: int | None = None, retire: bool = True) -> int:
    """Run one CG step on a LocalCluster of n_workers with long lifetimes; workers left after."""
    from types import SimpleNamespace

    distributed = pytest.importorskip("distributed")
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("cg1", {i: 1 for i in range(4)})
    prog.start("cg1")
    seen = []
    with (
        distributed.LocalCluster(n_workers=n_workers, threads_per_worker=1, dashboard_address=None,
                                 lifetime="3600s", lifetime_stagger="0s") as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=max_workers, tick=0.05, retire_at_pass=retire)
        from dfeols.cluster import PoolCeiling

        ceil = PoolCeiling()
        ceil.ceiling, ceil.saturated = ceiling, (("cg", 1e6) if ceiling else None)
        ex.cluster = SimpleNamespace(dfeols_pool_ceiling=ceil)
        ex.run(_task, [(i, 1, (i,)) for i in range(4)], lambda t, r: seen.append(t), prog, "cg1")
        left = len(c.scheduler_info()["workers"])
    assert sorted(seen) == list(range(4))
    return left


def test_run_retires_workers_over_max_workers_before_the_pass():
    """37006892: max 12, 15-18 workers ran CG because replacements arrived before the workers
    they replace reached their lifetime. The surplus now retires before the next pass."""
    assert _run_with_workers(3, max_workers=2) == 2
    assert _run_with_workers(3, max_workers=2, ceiling=1) == 2  # over the ceiling: parked, not retired
    assert _run_with_workers(3, max_workers=3) == 3
    assert _run_with_workers(3, max_workers=2, retire=False) == 3


def _parked_run(stages, ceiling=1, n_workers=3, n=12, parked=None):
    """Run passes with affinity on a LocalCluster of n_workers under an IO ceiling measured on
    CG steps; {stage: set of workers its tasks ran on}, workers connected after, the log."""
    import logging

    distributed = pytest.importorskip("distributed")
    from dfeols.cluster import PoolCeiling

    used, caught = {}, []

    class H(logging.Handler):
        def emit(self, r):
            caught.append(r.getMessage())

    h = H()
    logging.getLogger("dfeols").addHandler(h)
    try:
        with (
            distributed.LocalCluster(n_workers=n_workers, threads_per_worker=1, dashboard_address=None) as lc,
            distributed.Client(lc) as c,
        ):
            ex = DaskExecutor(c, max_workers=n_workers, tick=0.05)
            ceil = PoolCeiling()
            ceil.ceiling, ceil.saturated = ceiling, ("cg", 1e6)
            ex.cluster = SimpleNamespace(dfeols_pool_ceiling=ceil)
            for st in stages:
                prog = Progress(None, label="t", every=1e9)
                prog.add_stage(st, {i: 1 for i in range(n)})
                prog.start(st)
                got = {}
                ex.run(_where_slow, [(i, 1, (i,)) for i in range(n)], lambda t, r, g=got: g.setdefault(t, r),
                       prog, st, affinity="fit")
                assert sorted(got) == list(range(n))
                used[st] = {r["w"] for r in got.values()}
                if parked is not None:
                    parked[st] = prog.parked  # as the pass's progress rows last showed it
                assert ceil.active is None  # reset after the pass
            left = len(c.scheduler_info()["workers"])
    finally:
        logging.getLogger("dfeols").removeHandler(h)
    return used, left, caught


def _where_slow(i):
    import time as _t

    from distributed import get_worker

    _t.sleep(0.05)
    return {"w": get_worker().address, "timing": {"total": 0.05}}


def test_a_saturated_pass_type_runs_on_the_ceiling_and_the_others_on_every_worker():
    """Parking (Ted 2027-01-02): CG steps, where the IO ceiling was measured, run on ceiling-many
    workers, the same ones step to step; round 1 and round 2 run on all; nobody is retired."""
    parked = {}
    used, left, caught = _parked_run(["round1", "cg1", "cg2", "round2"], ceiling=1, parked=parked)
    assert parked == {"round1": 0, "cg1": 2, "cg2": 2, "round2": 0}  # the progress rows' 'parked'
    assert len(used["cg1"]) == 1 and used["cg2"] == used["cg1"]
    assert len(used["round1"]) == 3 and len(used["round2"]) == 3
    assert left == 3
    assert any("IO ceiling: cg passes run on 1 of 3 workers; 2 wait for the other stages" in m for m in caught)


def test_release_stranded_frees_a_parked_pass_task_whose_worker_left():
    from types import SimpleNamespace as NS

    from dfeols.executors import _release_stranded

    t = NS(key="dfeols-cg3-t-ab12-7", loose_restrictions=False, worker_restrictions={"w-old"})
    other = NS(key="someone-else", loose_restrictions=False, worker_restrictions={"w-old"})
    sent = {}
    sched = NS(running={"w-new"}, workers={"w-new": object()}, unrunnable=[t, other],
               transitions=lambda recs, stimulus_id: sent.update(recs))
    assert _release_stranded(sched) == ["dfeols-cg3-t-ab12-7"]
    assert t.loose_restrictions and not other.loose_restrictions


def test_ceiling_samples_count_the_workers_a_parked_pass_runs_on():
    from dfeols.cluster import PoolCeiling

    ps = {"t": 0.0, "run": "r", "kinds": {"cg": (0, 0)}, "stage": "cg", "queued": 5}
    ceil = PoolCeiling(window_s=60.0, passes=lambda: ps)
    ceil.active = 12  # 15 connected, the parked pass runs on 12
    ceil.observe(0.0, 15)
    for k in range(1, 8):
        ps.update(t=10.0 * k, kinds={"cg": (10_000_000 * k, 10 * k)})
        ceil.observe(10.0 * k, 15)
    assert ceil.samples and ceil.samples[-1]["workers"] == 12
    assert ceil.parks("cg") is None  # no ceiling set yet
    ceil.ceiling, ceil.saturated = 12, ("cg", 1e6)
    assert ceil.parks("cg") == 12 and ceil.parks("round1") is None


def test_life_left_reads_the_workers_lifetime():
    distributed = pytest.importorskip("distributed")
    from dfeols.executors import _life_left

    with (
        distributed.LocalCluster(n_workers=1, threads_per_worker=1, dashboard_address=None,
                                 lifetime="600s", lifetime_stagger="0s") as lc,
        distributed.Client(lc) as c,
    ):
        (left, life), = c.run(_life_left).values()
    assert life == 600.0 and 500.0 < left <= 600.0
    assert _life_left(None) is None


def test_run_retires_due_workers_before_the_pass_not_during_it():
    """Two workers whose lifetime would end during a CG step: one retires before the step
    starts (the other stays so it can run), the step still completes on the one left, and
    the step's length is remembered for the next."""
    distributed = pytest.importorskip("distributed")
    n, seen = 6, []
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("cg3", {i: 1 for i in range(n)})
    prog.start("cg3")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None,
                                 lifetime="600s", lifetime_stagger="0s") as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=2, tick=0.05, retire_at_pass=True)
        ex.retire_max_fraction = 2.0  # a test-sized lifetime: let a long pass count
        ex._pass_s["cg"] = 500.0  # the last CG step took 500 s: both lifetimes end in the next
        ex.run(_task, [(i, 1, (i,)) for i in range(n)], lambda t, r: seen.append(t), prog, "cg3")
        left = len(c.scheduler_info()["workers"])
    assert sorted(seen) == list(range(n))
    assert left == 1
    assert ex._pass_s["cg"] < 500.0  # this step's own length


def test_run_retires_nothing_without_retire_at_pass():
    distributed = pytest.importorskip("distributed")
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("cg1", {0: 1})
    prog.start("cg1")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None,
                                 lifetime="600s", lifetime_stagger="0s") as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=2, tick=0.05)
        ex._pass_s["cg"] = 500.0
        ex.run(_task, [(0, 1, (0,))], lambda t, r: None, prog, "cg1")
        assert len(c.scheduler_info()["workers"]) == 2


def _where_shared(i, big):
    import time as _t

    from distributed import get_worker

    _t.sleep(0.05)
    return {"w": get_worker().address, "x": float(big[0]) + i, "timing": {"total": 0.05}}


def test_shared_argument_without_affinity_spreads_over_the_workers():
    """A pass without affinity whose tasks share an argument over scatter_min_bytes (plan C's
    round 2: lin2 with the crossing FEs' solution) goes through the feeder, each worker with
    its own copy. Left to Dask, a task whose one dependency sits on one worker goes to that
    worker (decide_worker: a single holder is the only candidate), and tasks with resources
    are never root-ish, so D5 duration (36499181) ran all 4,427 round-2 tasks on one of 32
    workers. Stealing off here, so the test does not depend on it to rebalance."""
    import dask
    import numpy as np

    distributed = pytest.importorskip("distributed")
    big = np.ones(300_000)  # over scatter_min_bytes
    n = 24
    with (
        dask.config.set({"distributed.scheduler.work-stealing": False}),
        distributed.LocalCluster(n_workers=3, threads_per_worker=2, processes=False,
                                 resources={"MEMORY": 8e9}, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        c.wait_for_workers(3)
        ex = DaskExecutor(c, max_workers=3, tick=0.05, worker_memory=8e9)  # MEMORY, as on OSCER
        got = {}
        prog = Progress(None, label="t", every=1e9)
        prog.add_stage("s", {i: 1 for i in range(n)})
        prog.start("s")
        prog.task_gb = 1.0
        ex.run(_where_shared, [(i, 1, (i, big)) for i in range(n)], lambda t, r: got.setdefault(t, r), prog, "s")
    assert {t: r["x"] for t, r in got.items()} == {i: 1.0 + i for i in range(n)}
    assert len({r["w"] for r in got.values()}) == 3
    assert ex._affinity == {}  # no placements recorded for a pass without affinity


_R2_SEEN: set = set()


def _round2_where(*args):
    from distributed import get_worker

    from dfeols import worker as _w

    _R2_SEEN.add(get_worker().address)
    return _w.shard_round2(*args)


def test_plan_c_round2_spreads_over_the_workers(tmp_path, monkeypatch):
    """Plan C's round 2 shares lin2 (the crossing FEs' solution) as one task, with no affinity:
    it goes through the feeder, so its tasks run on every worker, not only the one holding
    lin2 (D5 duration 36499181: 4,427 tasks on one of 32 workers). Stealing off, as nothing
    should depend on it to rebalance."""
    import dask
    import polars as pl

    import dfeols
    from dfeols import estimate
    from simdata import sim_panel

    distributed = pytest.importorskip("distributed")
    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw"], target_rows=1500
    )
    assert len(ds.shards) >= 8
    monkeypatch.setattr(estimate, "shard_round2", _round2_where)
    _R2_SEEN.clear()
    with (
        dask.config.set({"distributed.scheduler.work-stealing": False}),
        distributed.LocalCluster(
            n_workers=3, threads_per_worker=2, processes=False, resources={"MEMORY": 8e9},
            dashboard_address=None,
        ) as lc,
        distributed.Client(lc) as c,
    ):
        c.wait_for_workers(3)
        ex = DaskExecutor(c, max_workers=3, tick=0.05, worker_memory=8e9)  # tasks carry MEMORY, as on OSCER
        ex.scatter_min_bytes = 1  # lin2 (only) goes as a shared task, as at scale; 0 would share plan2 too
        res = dfeols.fit(ds, "eng ~ feat + posts | spell + cw", executor=ex, crossing_fe="iterate",
                         log_every=1e9, level_space_gb=0, iter_tol=1e-10)
    assert res.options["crossing_cg"]["steps"] > 0
    assert len(_R2_SEEN) >= 2


def test_a_pass_waiting_on_its_sums_says_what_for(caplog):
    """fpp cbin (2026-12-03): demean + X'X sat at 36/36 for 90 min with nothing in the log.
    The note names the parts not arrived and the state of each part or combine still running."""
    import logging
    from types import SimpleNamespace

    from dfeols.executors import DaskExecutor, Reduce, _Pools

    r = Reduce(get=lambda res: res, strip=lambda res: res, combine=lambda *a: sum(a), done=lambda s: None)
    class Fut:  # hashable, like a Dask future
        def __init__(self, key):
            self.key = key

    pools = _Pools(r, lambda fn, *items: Fut(f"c{len(items)}"))
    pools.expect(3)
    for k in ("p0", "p1"):
        pools.add(Fut(k))
    me = SimpleNamespace(_key_state=lambda key: {"p0": "no-worker"}.get(key))
    with caplog.at_level(logging.INFO, logger="dfeols"):
        DaskExecutor._note_sums(me, "demean + X'X", pools, 5400.0)
    msg = caplog.records[-1].getMessage()
    assert "after 90 min" in msg and "3 part(s) not arrived" in msg
    assert "2 part(s) or combine(s) running (1 no-worker, 1 unknown)" in msg


def _task_slow(i):
    import time

    time.sleep(0.1)
    return {"part": [i], "x": i, "timing": {"total": 0.1}}


def _combine_slow(*parts):
    import time

    time.sleep(1.0)
    return sorted(sum(parts, []))


def test_sums_lost_with_every_worker_are_computed_again():
    """Every worker leaves after the last shard while the sums are still in the tree, and new
    ones join: the shards Dask runs again to rebuild the lost parts are pinned (affinity) to
    workers that are gone, and Dask left them in no-worker for good, so the pass waited for
    ever (fpp cbin 2026-12-03, 09:06 'Lost all workers': 36/36 for 90 min). They are sent to
    the new workers (_release_stranded) and every part is summed once."""
    import os

    distributed = pytest.importorskip("distributed")
    n, got, seen, err = 16, {}, [], {}
    red = Reduce(
        get=lambda r: r["part"],
        strip=lambda r: {k: v for k, v in r.items() if k != "part"},
        combine=_combine_slow,
        done=lambda p: got.setdefault("sum", p),
    )
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=2, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=2, tick=0.1)
        ex.STRANDED_S = 0.5

        def lose_all():  # combines in flight: the nannies start new workers at new addresses
            import time

            time.sleep(0.3)
            try:
                c.run(lambda: os._exit(1))
            except Exception:
                pass

        def on_result(tid, r):
            seen.append(tid)
            if len(seen) == n:
                threading.Thread(target=lose_all, daemon=True).start()

        def go():
            try:
                ex.run(_task_slow, [(i, 1, (i,)) for i in range(n)], on_result, prog, "s",
                       reduce=red, affinity="fit")
            except BaseException as e:  # noqa: BLE001
                err["e"] = e

        t = threading.Thread(target=go, daemon=True)
        t.start()
        t.join(90)
        assert not t.is_alive(), "the pass still waits for sums lost with every worker"
    assert "e" not in err, err.get("e")
    assert sorted(got["sum"]) == list(range(n))


def test_release_stranded_leaves_other_no_worker_tasks():
    """Only tasks that may run anywhere and whose named workers are all gone are released."""
    from types import SimpleNamespace as NS

    from dfeols.executors import _release_stranded

    def ts(key, loose, restr):
        return NS(key=key, loose_restrictions=loose, worker_restrictions=set(restr))

    sent = {}
    sched = NS(
        running={"w-new"},
        workers={"w-new": object()},
        unrunnable=[ts("gone", True, ["w-old"]), ts("strict", False, ["w-old"]),
                    ts("alive", True, ["w-new"]), ts("free", True, [])],
        transitions=lambda recs, stimulus_id: sent.update(recs),
    )
    assert _release_stranded(sched) == ["gone"]
    assert sent == {"gone": "processing"}
    sched.running = set()
    assert _release_stranded(sched) == []


# ---- durable sums (Reduce.store, docs/idea_execution_layer.md)


def test_select_sum_files_counts_each_task_once():
    from dfeols.executors import select_sum_files

    keep, cov = select_sum_files([("a", [0, 1, 2]), ("b", [3]), ("c", [2, 4]), ("d", [5])])
    assert keep == ["a", "b", "d"] and cov == {0, 1, 2, 3, 5}  # c overlaps a: 4 runs again


def test_select_sum_files_drops_the_smaller_of_two_overlapping_files():
    """One file a worker a pass: an overlap leaves out the file with fewer tasks, so the
    fewest run again; the files kept stay in their given order."""
    from dfeols.executors import select_sum_files

    keep, cov = select_sum_files([("w1", [7]), ("w2", [0, 1, 2, 7]), ("w3", [3, 4])])
    assert keep == ["w2", "w3"] and cov == {0, 1, 2, 3, 4, 7}


def _fold_list(acc, part, j):
    return list(part) if acc is None else acc + list(part)


def _sum_files(store):
    import pickle

    out = {}
    for f in sorted(store.glob("*.pkl")):
        with open(f, "rb") as fh:
            out[f.name] = (pickle.load(fh), pickle.load(fh))
    return out


def test_durable_flushes_replace_one_file_a_worker_a_pass(tmp_path):
    """Each flush replaces the worker's one file for the pass with its sums so far; the end of
    the pass writes that file a last time, and the next pass (or round) starts a new one."""
    from dfeols import executors as E

    store = str(tmp_path / "sums")
    args = (lambda i: {"part": [i]}, lambda r: r["part"], _strip_part, 1, _fold_list, None, store, 1e-9)
    try:
        for i in range(5):
            assert E._run_fold(*args, i, i) == {}
            files = _sum_files(tmp_path / "sums")
            assert len(files) == 1 and list(files.values())[0] == (list(range(i + 1)), [list(range(i + 1))])
        first = list(files)[0]
        E._acc_flush(store, None, 1)
        assert list(_sum_files(tmp_path / "sums")) == [first]
        E._run_fold(*args, 5, 5)  # round 2: a new file; the first keeps tasks 0-4
        files = _sum_files(tmp_path / "sums")
        assert len(files) == 2 and files[first][0] == [0, 1, 2, 3, 4]
        assert [v[0] for k, v in files.items() if k != first] == [[5]]
    finally:
        E._acc_drop(store, 1)
    assert store not in E._ACC_FILE


def test_durable_write_killed_midway_leaves_the_last_whole_file(tmp_path, monkeypatch):
    """A worker that dies while replacing its file leaves the file it wrote before, whole; the
    part-written one is not a *.pkl the coordinator reads."""
    import pickle

    from dfeols import executors as E

    store = str(tmp_path / "sums")
    args = (lambda i: {"part": [i]}, lambda r: r["part"], _strip_part, 1, _fold_list, None, store, 1e-9)
    try:
        E._run_fold(*args, 0, 0)
        E._run_fold(*args, 1, 1)
        real, calls = pickle.dump, []

        def dies_on_the_sums(obj, fh, **kw):
            calls.append(1)
            if len(calls) == 2:
                raise SystemExit("killed")
            return real(obj, fh, **kw)

        monkeypatch.setattr(pickle, "dump", dies_on_the_sums)
        with pytest.raises(SystemExit):
            E._run_fold(*args, 2, 2)
        monkeypatch.setattr(pickle, "dump", real)
        assert list(_sum_files(tmp_path / "sums").values()) == [([0, 1], [[0, 1]])]
        assert len(list((tmp_path / "sums").glob("*.tmp"))) == 1
    finally:
        E._acc_drop(store, 1)


def _red(got, store=None, trees=1, flush_s=0.0):
    return Reduce(
        get=(lambda r: r["part"]) if trees == 1 else _get_slice,
        strip=_strip_part,
        combine=_combine,
        done=lambda p: got.setdefault("sum", p),
        trees=trees,
        store=store,
        flush_s=flush_s,
    )


def _get_slice(r, j):
    return [x for x in r["part"] if x % 2 == j]


def _strip_part(r):
    return {k: v for k, v in r.items() if k != "part"}


@pytest.mark.parametrize("trees", [1, 2])
@pytest.mark.parametrize("flush_s", [0.0, 1e-9])  # at the end only; after every task
def test_durable_sums_every_part_once(tmp_path, trees, flush_s):
    distributed = pytest.importorskip("distributed")
    n, got, seen = 13, {}, []
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("cg1", {i: 1 for i in range(n)})
    prog.start("cg1")
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=2, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        DaskExecutor(c, max_workers=2, tick=0.05).run(
            _task, [(i, 1, (i,)) for i in range(n)], lambda t, r: seen.append(r), prog, "cg1",
            reduce=_red(got, str(tmp_path / "sums"), trees, flush_s), affinity="fit",
        )
    total = got["sum"] if trees == 1 else sorted(sum(got["sum"], []))
    assert sorted(total) == list(range(n))
    assert len(seen) == n and all("part" not in r for r in seen)
    assert not any((tmp_path / "sums").iterdir())  # the pass's files are removed


def _task_kills_its_worker(i, marker, store):
    """_task, except that the first worker to hold two shards in its running sum (Reduce.store)
    dies at its next task, taking that sum with it."""
    import os
    import time
    from pathlib import Path

    from dfeols import executors as E

    time.sleep(0.05)
    held = sum(len(v[1]) for k, v in E._ACC.items() if str(k[0]).startswith(store) and k[1] == 0)
    if held >= 2 and not Path(marker).exists():
        Path(marker).touch()
        os._exit(1)
    return _task(i)


def test_durable_sums_survive_a_lost_worker(tmp_path, caplog):
    """A worker dies holding the running sum of the shards it ran: those shards run again on
    the others and the total counts each exactly once."""
    import functools
    import logging

    distributed = pytest.importorskip("distributed")
    n, got = 12, {}
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("cg1", {i: 1 for i in range(n)})
    prog.start("cg1")
    fn = functools.partial(_task_kills_its_worker, marker=str(tmp_path / "killed"),
                           store=str(tmp_path / "sums"))
    with (
        caplog.at_level(logging.WARNING, logger="dfeols"),
        distributed.LocalCluster(n_workers=3, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        DaskExecutor(c, max_workers=3, tick=0.05).run(
            fn, [(i, 1, (i,)) for i in range(n)], lambda t, r: None, prog, "cg1",
            reduce=_red(got, str(tmp_path / "sums")),
        )
    assert sorted(got["sum"]) == list(range(n))
    assert (tmp_path / "killed").exists()
    assert any("running them again" in r.getMessage() for r in caplog.records)


def test_step_fold_and_seal_equal_step_combine():
    import numpy as np

    from dfeols import crossing as cx

    rng = np.random.default_rng(0)
    P, c = 500, 3
    parts = []
    for _ in range(9):
        idx = np.sort(rng.choice(P, size=rng.integers(1, 80), replace=False))
        parts.append((idx, rng.normal(size=(len(idx), c))))
    want = cx.step_combine(*parts, P=P)
    for bounds in (None, cx.tree_bounds(P, 3)):
        trees = 1 if bounds is None else 3
        for j in range(trees):
            acc = None
            for p in parts:
                q = p if bounds is None else cx._slice_levels(p, int(bounds[j]), int(bounds[j + 1]))
                acc = cx.step_fold(acc, q, j, P=P, bounds=bounds)
            idx, S = cx.step_seal(acc)
            lo, hi = (0, P) if bounds is None else (int(bounds[j]), int(bounds[j + 1]))
            sel = (want[0] >= lo) & (want[0] < hi)
            np.testing.assert_array_equal(idx, want[0][sel])
            np.testing.assert_allclose(S, want[1][sel], rtol=1e-12, atol=1e-12)


def test_fit_with_durable_cg_sums_equals_in_process(tmp_path, monkeypatch, caplog):
    """Plan C with a pass per CG step (level_space_gb tiny) on Dask with DFEOLS_DURABLE_CG: the
    same coefficients as the in-process fit."""
    import sys
    from pathlib import Path

    import numpy as np
    import polars as pl

    import dfeols

    sys.path.insert(0, str(Path(__file__).parent))
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw", "week"], target_rows=3000
    )
    f = "eng ~ feat + posts | spell + cw + week"
    kw = dict(crossing_fe="iterate", log_every=1e9, level_space_gb=2e-4)
    a = dfeols.fit(ds, f, executor=_NoReduce(), workdir=str(tmp_path / "a"), **kw)
    monkeypatch.setenv("DFEOLS_DURABLE_CG", "1")
    monkeypatch.setenv("DFEOLS_DURABLE_FLUSH_S", "0")
    distributed = pytest.importorskip("distributed")
    import logging

    with (
        caplog.at_level(logging.DEBUG, logger="dfeols"),  # a debug line each CG step (log_output.md)
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        b = dfeols.fit(
            ds, f, executor=DaskExecutor(c, max_workers=2, tick=0.1), workdir=str(tmp_path / "b"), **kw
        )
    assert b.options["crossing_cg"]["mode"] == "pass"
    assert any("files written by the workers" in r.getMessage() for r in caplog.records)
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)


def test_durable_running_sums_count_against_step_task_memory(monkeypatch, caplog):
    """The running sums a worker holds through a CG step (step_fold) are left out of no task's
    MEMORY: CG step tasks share the rest, so their requests grow by 1 / (1 - held share)."""
    import logging
    from types import SimpleNamespace

    from dfeols import crossing as cx
    from dfeols.estimate import durable_held_fraction

    assert cx.step_fold_bytes(36_500_000, 4) == 36_500_000 * 73  # ~2.7 GB: block, seen, sealed copy
    plan = SimpleNamespace(cg_checkpoint="/x/cg.npz")
    ex = SimpleNamespace(worker_memory=60e9)
    monkeypatch.delenv("DFEOLS_DURABLE_CG", raising=False)
    assert durable_held_fraction(plan, 36_500_000, 4, ex) == 0.0  # off by default
    monkeypatch.setenv("DFEOLS_DURABLE_CG", "1")
    assert durable_held_fraction(SimpleNamespace(cg_checkpoint=None), 36_500_000, 4, ex) == 0.0
    assert durable_held_fraction(plan, 36_500_000, 4, ex) == pytest.approx(36_500_000 * 73 / 60e9)
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        assert durable_held_fraction(plan, 36_500_000, 4, SimpleNamespace(worker_memory=4e9)) == 0.5
    assert any("Use bigger workers" in r.getMessage() for r in caplog.records)


def _round1_parts(P1, P, n, seed):
    """Random round-1 parts as level_sums_of gives them: ((levels, sums), cross-tab)."""
    import numpy as np

    from dfeols.worker import shard_xtab

    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n):
        idx = np.sort(rng.choice(P, size=rng.integers(1, P // 2), replace=False))
        S = rng.normal(size=(len(idx), 4))
        rows = rng.integers(5, 60)
        g = np.vstack([rng.integers(0, P1, rows), rng.integers(P1, P, rows)])
        parts.append(((idx, S), shard_xtab(g, rng.random(rows), P1, P)))
    return parts


@pytest.mark.parametrize("trees", [1, 3])
def test_round1_fold_equals_level_sums_combine(trees, monkeypatch):
    """Durable round-1 sums (round1_fold, round1_seal) equal the combine trees' sum
    (level_sums_combine), per-level sums and cross-tab, with a seal in mid-pass (a flush)
    followed by more shards, and pending cross-tabs merged several times on the way."""
    import numpy as np

    from dfeols import crossing as cx

    monkeypatch.setattr(cx, "XTAB_FOLD_MIN", 8)
    P1, P = 23, 61
    parts = _round1_parts(P1, P, 40, seed=trees)
    (widx, wS), wxt = cx.level_sums_combine(*parts, P=P)
    bounds = None if trees == 1 else cx.tree_bounds(P, trees)
    xbounds = None if trees == 1 else cx.tree_bounds(P1, trees) * (P - P1)
    got = []
    for j in range(trees):
        acc = None
        for i, p in enumerate(parts):
            if bounds is not None:
                p = (cx._slice_levels(p[0], int(bounds[j]), int(bounds[j + 1])),
                     cx._slice_xtab(p[1], int(xbounds[j]), int(xbounds[j + 1])))
            acc = cx.round1_fold(acc, p, j, P=P, bounds=bounds)
            if i == 17:
                cx.round1_seal(acc)  # a flush: the sum goes on from here
        got.append(cx.round1_seal(acc))
    (idx, S), xt = cx.level_sums_combine(*got, P=P) if trees > 1 else got[0]
    if trees > 1:  # the trees' cross-tabs are disjoint key ranges: joined, as level_sums_done does
        xt = cx.join_xtabs([g[1] for g in got])
    np.testing.assert_array_equal(idx, widx)
    np.testing.assert_allclose(S, wS, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(xt[0], wxt[0])
    np.testing.assert_allclose(xt[1], wxt[1], rtol=1e-12)


def test_round1_fold_drops_the_cross_tab_past_its_share(monkeypatch):
    """A running cross-tab past XTAB_FOLD_SHARE of the worker is dropped (CG then uses Jacobi)
    and the shards still to run are told to skip theirs (over_flag "xtab"), as in
    level_sums_combine; a part that comes already dropped drops the sum. The per-level sums
    are kept either way."""
    from dfeols import crossing as cx

    monkeypatch.setattr(cx, "XTAB_FOLD_MIN", 1)
    monkeypatch.setattr(cx, "_OVER", set())
    P1, P = 23, 61
    parts = _round1_parts(P1, P, 6, seed=7)
    acc = None
    for p in parts:
        acc = cx.round1_fold(acc, p, 0, P=P, worker_bytes=1000, token="t-fold")
    lev, xt = cx.round1_seal(acc, worker_bytes=1000, token="t-fold")
    assert cx._xtab_dropped(xt) and "durable round-1 sums" in xt["reason"]
    assert cx.over_flag("t-fold", "xtab")
    assert len(lev[0]) > 0
    acc = cx.round1_fold(None, parts[0], 0, P=P)
    acc = cx.round1_fold(acc, (parts[1][0], cx.xtab_dropped("too big")), 0, P=P)
    acc = cx.round1_fold(acc, parts[2], 0, P=P)
    assert cx.round1_seal(acc)[1]["reason"] == "too big"


def test_durable_round1_sums_only_where_round_1_is_checkpointed(monkeypatch, tmp_path):
    """Durable round-1 sums go with DFEOLS_DURABLE_CG, a work directory and a checkpointed
    round 1; they write hourly by default (DFEOLS_DURABLE_ROUND1_FLUSH_S overrides), and their
    memory (round1_fold_bytes) counts the cross-tab up to its share of the worker."""
    from types import SimpleNamespace

    from dfeols import crossing as cx
    from dfeols import estimate as est

    plan = SimpleNamespace(crossing_iterate=True, level_nnz=0, glm=False, sidecar_dir=None, iter_token="t")
    monkeypatch.delenv("DFEOLS_DURABLE_CG", raising=False)
    monkeypatch.delenv("DFEOLS_DURABLE_ROUND1_FLUSH_S", raising=False)
    assert est._durable_round1_sums(plan, tmp_path, 100, 5, 1, 64e9) == {}
    monkeypatch.setenv("DFEOLS_DURABLE_CG", "1")
    assert est._durable_round1_sums(plan, None, 100, 5, 1, 64e9) == {}
    assert est._durable_round1_sums(SimpleNamespace(**{**vars(plan), "level_nnz": 10}), tmp_path, 100, 5, 1, 64e9) == {}
    d = est._durable_round1_sums(plan, tmp_path, 100, 5, 3, 64e9)
    assert d["store"] == str(tmp_path / "round1_sums") and d["flush_s"] == 3600.0
    monkeypatch.setenv("DFEOLS_DURABLE_ROUND1_FLUSH_S", "60")
    assert est._durable_round1_sums(plan, tmp_path, 100, 5, 1, 64e9)["flush_s"] == 60.0
    P = 36_500_000  # D11 H L3: ~3.2 GB of per-level sums, ~8.2 GB of cross-tab at 4 a level
    assert cx.round1_fold_bytes(P, 5, 64e9) == cx.step_fold_bytes(P, 5) + int(cx.xtab_gb(4 * P) * 1e9)
    assert cx.round1_fold_bytes(P, 5, 8e9) == cx.step_fold_bytes(P, 5) + int(0.25 * 8e9)


def test_fit_with_durable_round1_sums_equals_in_process(tmp_path, monkeypatch, caplog):
    """Plan C with level space off (as D11 H L3) on Dask with DFEOLS_DURABLE_CG: round 1's
    per-level sums and cross-tab come from the workers' files (round1_fold) and the fit equals
    the in-process one, cross-tab preconditioner and all. A rerun in the same work directory
    takes round 1 from its checkpoint."""
    import logging
    import sys
    from pathlib import Path

    import numpy as np
    import polars as pl

    import dfeols

    sys.path.insert(0, str(Path(__file__).parent))
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw", "week"], target_rows=3000
    )
    f = "eng ~ feat + posts | spell + cw + week"
    kw = dict(crossing_fe="iterate", log_every=1e9, level_space_gb=0)
    a = dfeols.fit(ds, f, executor=_NoReduce(), workdir=str(tmp_path / "a"), **kw)
    monkeypatch.setenv("DFEOLS_DURABLE_CG", "1")
    monkeypatch.setenv("DFEOLS_DURABLE_ROUND1_FLUSH_S", "0")
    monkeypatch.setenv("DFEOLS_DURABLE_FLUSH_S", "0")
    distributed = pytest.importorskip("distributed")
    with (
        caplog.at_level(logging.DEBUG, logger="dfeols"),  # its notes are debug (log_output.md)
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        b = dfeols.fit(
            ds, f, executor=DaskExecutor(c, max_workers=2, tick=0.1), workdir=str(tmp_path / "b"), **kw
        )
    msgs = [r.getMessage() for r in caplog.records]
    assert any("durable round 1 sums hold up to" in m for m in msgs)
    assert any(m.startswith("round1 ") and "files written by the workers" in m for m in msgs)
    assert not (tmp_path / "b" / "round1_sums").exists() or not any((tmp_path / "b" / "round1_sums").rglob("*.pkl"))
    ca, cb = a.options["crossing_cg"], b.options["crossing_cg"]
    assert cb["mode"] == "pass" and cb["xtab_dropped"] is None and cb["preconditioner"] == "xtab"
    assert cb["preconditioner"] == ca["preconditioner"] and cb["steps"] == ca["steps"]
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)
    np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-8)


def test_life_left_hushes_the_workers_run_lines(caplog):
    """Dask's "Run out-of-band function" INFO line for each client.run: once a worker, not
    once a pass (1,690 lines in BYZ 37164698's worker .err)."""
    import logging

    from dfeols.executors import _RunLineFilter, _life_left

    lg = logging.getLogger("distributed.worker")
    try:
        _life_left()
        _life_left()
        assert sum(isinstance(f, _RunLineFilter) for f in lg.filters) == 1
        with caplog.at_level(logging.INFO, logger="distributed.worker"):
            lg.info("Run out-of-band function %r", "_life_left")
            lg.info("Starting Worker plugin shuffle")
        assert "out-of-band" not in caplog.text and "Starting Worker plugin" in caplog.text
    finally:
        for f in [f for f in lg.filters if isinstance(f, _RunLineFilter)]:
            lg.removeFilter(f)


def _n_tasks(dask_scheduler):
    return len(dask_scheduler.tasks)


def test_fed_pass_started_with_no_workers_waits_for_them():
    """A fed pass (affinity) started while no worker is connected submits nothing until one
    joins, then feeds the tasks as workers free up: with the feeder off at 0 workers, OSCER
    jobs 37287568 and 37297838 submitted 27,139 tasks with their parts and rests at once and
    lost the client's scheduler stream within seconds, every future cancelled."""
    import threading

    distributed = pytest.importorskip("distributed")
    n = 30
    got, seen, before = {}, [], []
    red = Reduce(
        get=lambda r: r["part"],
        strip=lambda r: {k: v for k, v in r.items() if k != "part"},
        combine=_combine,
        done=lambda p: got.setdefault("sum", p),
    )
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    with (
        distributed.LocalCluster(n_workers=0, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        def join():
            before.append(c.run_on_scheduler(_n_tasks))
            lc.scale(2)

        threading.Timer(2.0, join).start()
        DaskExecutor(c, max_workers=2, tick=0.05).run(
            _task, [(i, 1, (i,)) for i in range(n)], lambda tid, r: seen.append(tid), prog, "s",
            reduce=red, affinity="fit",
        )
    assert before == [0]  # nothing on the scheduler while no worker was there
    assert sorted(got["sum"]) == list(range(n))  # every part once
    assert sorted(seen) == list(range(n))


def test_feeder_disbelieves_one_reading_of_no_workers(monkeypatch, caplog):
    """Kilts 37299226 read 0 workers at 01:40:48 while the scheduler removed none, and the
    feeder dropped every worker's queue. One such reading after one with workers is not taken;
    the next one is (EMPTY_READS)."""
    import logging

    from dfeols import executors as exm

    distributed = pytest.importorskip("distributed")
    sizes = []
    orig = exm._Feeder.workers

    def spy(self, threads):
        sizes.append(len(threads))
        return orig(self, threads)

    monkeypatch.setattr(exm._Feeder, "workers", spy)

    class _Blink(DaskExecutor):
        calls = 0

        def _threads(self):
            _Blink.calls += 1
            return {} if _Blink.calls == 3 else super()._threads()

    n = 20
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {i: 1 for i in range(n)})
    prog.start("s")
    seen = []
    with (
        caplog.at_level(logging.DEBUG, logger="dfeols"),
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        _Blink(c, max_workers=2, tick=0.05).run(
            _slow_task, [(i, 1, (i,)) for i in range(n)], lambda tid, r: seen.append(tid), prog, "s",
            affinity="fit",
        )
    assert sorted(seen) == list(range(n))
    assert _Blink.calls >= 3 and 0 not in sizes  # the blink never reached the feeder
    assert any("listed no workers" in r.getMessage() for r in caplog.records)


def _slow_task(i):
    import time

    time.sleep(0.05)
    return {"timing": {"total": 0.05}}


def test_a_result_its_worker_will_not_hand_over_is_computed_again(monkeypatch, caplog):
    """Kilts 37306740: a result in memory on a crash-looping worker did not arrive in the
    fetch limit, and the pass failed after 6 h. Its holder is removed and Dask computes it
    again; the fetch then gets it."""
    import asyncio

    distributed = pytest.importorskip("distributed")
    import distributed.worker as dw

    with (
        caplog.at_level("WARNING", logger="dfeols"),
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        stuck, _ok = sorted(c.scheduler_info()["workers"])
        f = c.submit(lambda: 42, workers=[stuck], allow_other_workers=True, pure=False)
        distributed.wait(f)
        real = dw.get_data_from_worker

        async def slow(rpc, keys, worker, *a, **k):
            if worker == stuck:
                await asyncio.sleep(60)
            return await real(rpc, keys, worker, *a, **k)

        monkeypatch.setattr(dw, "get_data_from_worker", slow)
        ex = DaskExecutor(c, max_workers=2)
        ex.GATHER_TIMEOUT_S = 2.0
        assert ex._fetch(f, "shard 0 in s") == 42
        assert stuck not in c.scheduler_info()["workers"]
    assert "removing that worker so the result is computed again" in caplog.text


def test_a_result_that_never_arrives_still_stops_after_the_evictions():
    """Removing its holders is tried FETCH_EVICTIONS times; then the fetch fails as before."""
    from dfeols import executors as exm

    class _F:
        key = "k"

        def result(self, timeout=None):
            raise TimeoutError

    class _C:
        removed = 0

        def run_on_scheduler(self, fn, *a):
            if fn is exm._remove_workers:
                _C.removed += 1
                return ["OK"]
            return "memory"

        def who_has(self, fs):
            return {"k": ("tcp://w:1",)}

    ex = DaskExecutor(_C(), max_workers=1)
    ex.GATHER_TIMEOUT_S = 0.01
    with pytest.raises(RuntimeError, match="could not be fetched from tcp://w:1"):
        ex._fetch(_F(), "shard 0 in s")
    assert _C.removed == ex.FETCH_EVICTIONS


def _sleepy_task(i):
    import time

    time.sleep(3.0 if i == 0 else 0.01)
    return {"timing": {"total": 0.01}}


def test_a_pass_with_no_shard_back_says_what_it_waits_on(caplog):
    """Kilts 37306740: 50 min with no shard back and the workers idle, and nothing in the log
    said why. A thread of its own says, after STALL_NOTE_S, the tasks' scheduler states, the
    workers running nothing, and when the coordinator's loop last ran."""
    import logging

    distributed = pytest.importorskip("distributed")
    prog = Progress(None, label="t", every=1e9)
    prog.add_stage("s", {0: 1})
    prog.start("s")
    with (
        caplog.at_level(logging.WARNING, logger="dfeols"),
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=2, tick=0.05)
        ex.STALL_NOTE_S = 1.0
        ex.run(_sleepy_task, [(0, 1, (0,))], lambda tid, r: None, prog, "s", affinity="fit")
    line = next(r.getMessage() for r in caplog.records if "no shard back for" in r.getMessage())
    assert "1 processing" in line and "1 of 2 workers running nothing" in line
    assert "the coordinator's loop last ran" in line
