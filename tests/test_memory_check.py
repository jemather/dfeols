"""fit() refuses a shard that cannot fit in the profile's worker memory."""

import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("dask")
from dfeols.estimate import _check_worker_memory


def _ex(mem):
    return SimpleNamespace(profile=SimpleNamespace(name="site", worker={"memory": mem}))


def test_refuses_far_over_worker_memory():
    with pytest.raises(MemoryError, match="993,842,500 rows"):
        _check_worker_memory(_ex("24GB"), "twfe", 993_842_500, 379.2)


def test_refuses_past_the_nanny_kill_point(monkeypatch):
    # D11 H 2026-11-18: 23.9 GB estimated, 22.35 GiB (24.0 GB) workers, killed after 2.5 h
    ex = SimpleNamespace(worker_memory=int(22.35 * 2**30), profile=None)
    with pytest.raises(MemoryError, match="Dask kills a worker past 95%"):
        _check_worker_memory(ex, "h_l1", 150_000_000, 23.9)
    with pytest.raises(MemoryError):
        _check_worker_memory(_ex("24GB"), "twfe", 50_000_000, 30.0)
    monkeypatch.setenv("DFEOLS_MEMORY_CHECK", "warn")
    _check_worker_memory(ex, "h_l1", 150_000_000, 23.9)  # an override for a run known to fit


def test_warns_past_the_pause_point(caplog):
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        _check_worker_memory(_ex("24GB"), "twfe", 50_000_000, 20.0)
    assert "may stall or run out of memory" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        _check_worker_memory(_ex("24GB"), "twfe", 50_000_000, 15.0)
    assert not caplog.text


def test_no_profile_no_check():
    _check_worker_memory(object(), "twfe", 10**9, 1e6)  # serial / plain Dask client: nothing known


def test_tasks_at_once():
    # Kilts 2026-12-26: 9.2 GB tasks on 4-core 48 GB workers run four at once (11.5 GB reserved
    # each); the worker's cores cap it, and a task past half the worker runs alone
    from dfeols.estimate import tasks_at_once
    from dfeols.executors import DaskExecutor

    prof = SimpleNamespace(name="site", worker={"memory": "48GB", "cores": 4})
    ex = SimpleNamespace(worker_memory=int(48e9), profile=prof, MARGIN=DaskExecutor.MARGIN)
    assert tasks_at_once(ex, 9.2) == (4, 48.0)
    assert tasks_at_once(ex, 2.0) == (4, 48.0)
    assert tasks_at_once(ex, 20.0) == (1, 48.0)
    assert tasks_at_once(ex, 12.0)[0] == 3
    assert tasks_at_once(object(), 9.2) is None  # serial, or a plain client: no placing by memory


def _stamp(i):
    import time

    t = time.time()
    time.sleep(0.4)
    return {"t": (t, time.time())}


@pytest.mark.parametrize("task_gb, together", [(1.0, True), (None, False)])
def test_tasks_share_a_worker_by_memory(task_gb, together):
    # a worker with 4 threads and 4 GB of MEMORY runs 1 GB tasks together (1.25 GB with the
    # margin: 3 at once), and tasks with no estimate one at a time (a whole worker each)
    distributed = pytest.importorskip("distributed")
    from dfeols.executors import DaskExecutor
    from dfeols.progress import Progress

    with (
        distributed.LocalCluster(
            n_workers=1, threads_per_worker=4, resources={"MEMORY": 4e9}, dashboard_address=None
        ) as lc,
        distributed.Client(lc) as c,
    ):
        ex = DaskExecutor(c, max_workers=1, tick=0.1, worker_memory=int(4e9))
        prog = Progress(None, label="t", every=1e9)
        prog.task_gb = task_gb
        prog.add_stage("s", {i: 1 for i in range(6)})
        prog.start("s")
        spans = []
        ex.run(_stamp, [(i, 1, (i,)) for i in range(6)], lambda tid, r: spans.append(r["t"]), prog, "s")
        assert ex.slots()[0] == 1  # workers, not threads
    at_once = max(sum(a <= s < b for a, b in spans) for s, _ in spans)  # running at each start
    assert at_once == (3 if together else 1)


def test_plan_c_task_slot_reserves_the_cache(monkeypatch):
    """Plan C tasks count their arrays over all crossing levels, and share a worker with the CG
    cache (job 35991256: 4 L2 tasks a worker beside a 6 GB cache, 14 workers lost at once)."""
    from types import SimpleNamespace

    from dfeols.estimate import iterate_level_gb, task_slot_gb

    monkeypatch.delenv("DFEOLS_ITER_CACHE_GB", raising=False)
    W = 24_000_000_000
    ex = SimpleNamespace(worker_memory=W)
    f = SimpleNamespace(depvars=["y"])
    plan = SimpleNamespace(
        crossing_iterate=True,
        iter_cache_bytes=W // 4,
        global_fes=[("gene^cell_type", "c", 6_240_000)],
        formula=f,
        endog_names=[],
        k_x=3,
    )
    small = SimpleNamespace(**{**vars(plan), "global_fes": [("gene", "g", 61_000)]})
    assert iterate_level_gb(plan, 5_000_000) > 0.6 > iterate_level_gb(small, 5_000_000)
    assert task_slot_gb(plan, 4.0, ex) == pytest.approx(4.0 * 4 / 3)  # a quarter of W is cache
    assert task_slot_gb(SimpleNamespace(**{**vars(plan), "crossing_iterate": False}), 4.0, ex) == 4.0
    monkeypatch.setenv("DFEOLS_ITER_CACHE_GB", "100")  # the cache never takes more than half
    assert task_slot_gb(plan, 4.0, ex) == pytest.approx(8.0)


def test_plan_c_cache_shrinks_to_fit_a_task_beside_it(monkeypatch, caplog):
    """Kilts 37292279: 48 GB workers, the default 19.2 GB CG cache and ~30 GB round-1 tasks; three
    workers killed 3 times each. The default cache shrinks so a task fits beside it under Dask's
    pause point; DFEOLS_ITER_CACHE_GB set by hand is kept, and the check counts it."""
    from types import SimpleNamespace

    from dfeols.estimate import WORKER_PAUSE_SHARE, _fit_iter_cache

    monkeypatch.delenv("DFEOLS_ITER_CACHE_GB", raising=False)
    W = 48_000_000_000
    ex = SimpleNamespace(worker_memory=W)
    plan = SimpleNamespace(iter_cache_bytes=int(0.4 * W))
    with caplog.at_level("INFO", logger="dfeols"):
        got = _fit_iter_cache(plan, ex, "kilts", 24.8)
    assert got == pytest.approx(WORKER_PAUSE_SHARE * 48 - 24.8)
    assert plan.iter_cache_bytes == int(got * 1e9) and "CG cache" in caplog.text
    plan = SimpleNamespace(iter_cache_bytes=int(0.4 * W))
    assert _fit_iter_cache(plan, ex, "small", 5.0) == pytest.approx(19.2)  # fits: the default
    assert plan.iter_cache_bytes == int(0.4 * W)
    monkeypatch.setenv("DFEOLS_ITER_CACHE_GB", "19.2")
    plan = SimpleNamespace(iter_cache_bytes=int(0.4 * W))
    assert _fit_iter_cache(plan, ex, "kilts", 24.8) == pytest.approx(19.2)  # by hand: kept
    with pytest.raises(MemoryError, match="beside the 19.2 GB CG cache"):
        _check_worker_memory(_ex("48GB"), "kilts", 2_313_602, 30.0, cache_gb=19.2)
    _check_worker_memory(_ex("48GB"), "kilts", 2_313_602, 30.0)  # alone it fits
