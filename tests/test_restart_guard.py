"""A worker job whose Dask process keeps getting killed is cancelled, and its node avoided
(OSCER H L3 36464754, 2026-11-27: node c880's workers were SIGKILLed 316 times; OSCER doesn't
enforce memory requests, so another job overrunning its request ran the node out of memory)."""

import asyncio
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import dfeols
from dfeols import cluster as cmod
from dfeols.cluster import _restart_guard, exclude_directives, exclude_nodes, make_cluster, restarts_due


def test_exclude_directives_widen_or_add():
    assert exclude_directives(["--exclusive"], ["c880"]) == ["--exclusive", "--exclude=c880"]
    assert exclude_directives(["--exclude=c922", "--qos=x"], ["c880"]) == ["--qos=x", "--exclude=c922,c880"]
    assert exclude_directives(["-x c922"], ["c922", "c880"]) == ["--exclude=c922,c880"]
    assert exclude_directives(["--exclude c1,c2"], []) == ["--exclude=c1,c2"]
    assert exclude_directives([], []) == []


def test_restarts_due_counts_restarts_in_the_window():
    # the first registration is the job's start, not a restart
    assert not restarts_due([0], 0, 1, 60)
    assert restarts_due([0, 10], 10, 1, 60)
    assert not restarts_due([0, 10, 20], 20, 3, 60)
    assert restarts_due([0, 10, 20, 30], 30, 3, 60)
    assert not restarts_due([0, 10, 20, 100], 100, 3, 60)  # two of them too long ago
    assert not restarts_due([0, 1, 2, 3, 4], 4, 0, 60)  # 0: off


def test_exclusion_reaches_the_next_job_script(monkeypatch, tmp_path):
    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    p = replace(dfeols.profile("local", scratch=str(tmp_path)), scheduler="slurm", interface=None,
                extra_directives=["--exclude=c922"])
    cl = make_cluster(p)
    try:
        assert "#SBATCH --exclude=c922\n" in cl.job_script()
        exclude_nodes(cl, ["c880"])
        assert "#SBATCH --exclude=c922,c880\n" in cl.job_script()
        assert cl.job_script().count("--exclude") == 1
    finally:
        cl.close()


class FakeJob:
    def __init__(self, job_id):
        self.job_id = job_id
        self.closed = False

    async def close(self):
        self.closed = True


class FakeCluster:
    def __init__(self, names):
        self.options = {"job_extra_directives": ["--exclude=c922"]}
        self.new_spec = {"cls": object, "options": self.options}
        self.worker_spec = {n: self.new_spec for n in names}
        self.workers = {n: FakeJob(str(100 + i)) for i, n in enumerate(names)}
        self.plugins = []
        self.scheduler = SimpleNamespace(add_plugin=self.plugins.append)
        self.corrected = 0

    async def _correct_state(self):
        self.corrected += 1
        for n in self.worker_spec:  # what SpecCluster does: a job for each spec without one
            self.workers.setdefault(n, FakeJob(f"new-{n}"))


def _register(plugin, name, addr):
    sched = SimpleNamespace(workers={addr: SimpleNamespace(name=name)})
    plugin.add_worker(scheduler=sched, worker=addr)


def test_a_crash_looping_job_is_cancelled_and_its_node_excluded():
    cl = FakeCluster(["w0", "w1"])
    nodes = {"100": "c880", "101": "c900"}
    clock = [0.0]

    async def go():
        _restart_guard(cl, limit=3, window=1800, node_of=nodes.get, clock=lambda: clock[0], settle=0)
        g = cl.plugins[0]
        old = cl.workers["w0"]
        _register(g, "w1", "tcp://b:1")  # a healthy worker: one start
        for i in range(3):  # start + 2 restarts: not yet
            clock[0] += 30
            _register(g, "w0", f"tcp://a:{i}")
        await asyncio.sleep(0.05)
        assert not old.closed and cl.dfeols_restart_guard["cancelled"] == 0
        clock[0] += 30
        _register(g, "w0", "tcp://a:9")  # third restart
        for _ in range(100):
            await asyncio.sleep(0.01)
            if cl.dfeols_restart_guard["cancelled"]:
                break
        assert old.closed and cl.corrected == 1
        assert cl.workers["w0"].job_id == "new-w0" and not cl.workers["w1"].closed
        assert cl.options["job_extra_directives"] == ["--exclude=c922,c880"]
        assert cl.dfeols_restart_guard["excluded"] == ["c880"]
        # the replacement job starts afresh: its own first registration isn't a restart
        _register(g, "w0", "tcp://c:1")
        await asyncio.sleep(0.05)
        assert cl.dfeols_restart_guard["cancelled"] == 1

    asyncio.run(go())


def test_exclusions_are_capped_and_restarts_spread_out_are_left_alone():
    cl = FakeCluster(["w0", "w1", "w2"])
    nodes = {"100": "n0", "101": "n1", "102": "n2"}
    clock = [0.0]

    async def go():
        _restart_guard(cl, limit=2, window=600, node_of=nodes.get, max_excluded=2, clock=lambda: clock[0], settle=0)
        g = cl.plugins[0]
        # w2 restarts every 20 min: never 2 within 10 min
        for i in range(5):
            clock[0] += 1200
            _register(g, "w2", f"tcp://s:{i}")
        for n in ("w0", "w1"):
            for i in range(3):
                clock[0] += 10
                _register(g, n, f"tcp://{n}:{i}")
        clock[0] += 10
        for i in range(3):  # w2 now loops fast too, but two nodes are already excluded
            clock[0] += 10
            _register(g, "w2", f"tcp://f:{i}")
        for _ in range(100):
            await asyncio.sleep(0.01)
            if cl.dfeols_restart_guard["cancelled"] == 3:
                break
        st = cl.dfeols_restart_guard
        assert st["cancelled"] == 3
        # w0's and w1's cancellations run concurrently, so either node can be excluded first;
        # Slurm doesn't care about the order (failed 2 of 3 full-suite runs, 2026-12-22)
        assert sorted(st["excluded"]) == ["n0", "n1"]
        (d,) = cl.options["job_extra_directives"]
        assert d.startswith("--exclude=c922,") and sorted(d.split("=", 1)[1].split(",")) == ["c922", "n0", "n1"]

    asyncio.run(go())


async def _die():
    os._exit(1)


def test_local_nanny_restarts_get_the_worker_replaced():
    from distributed import Client, LocalCluster

    with LocalCluster(n_workers=0, threads_per_worker=1, processes=True, dashboard_address=None) as cl, \
            Client(cl) as c:
        _restart_guard(cl, limit=2, window=600, node_of=None)  # installed before workers start, as in executor()
        cl.scale(1)
        c.wait_for_workers(1)
        t0 = time.time()
        while not cl.workers and time.time() - t0 < 30:
            time.sleep(0.05)
        old = next(iter(cl.workers.values()))
        for _ in range(2):
            addr = next(iter(cl.scheduler.workers))
            c.run(_die, workers=[addr], wait=False)
            t0 = time.time()
            while time.time() - t0 < 30:  # the nanny brings it back under a new address
                ws = dict(cl.scheduler.workers)
                if ws and addr not in ws:
                    break
                time.sleep(0.1)
        t0 = time.time()
        while time.time() - t0 < 30 and not cl.dfeols_restart_guard["cancelled"]:
            time.sleep(0.1)
        assert cl.dfeols_restart_guard["cancelled"] == 1
        c.wait_for_workers(1, timeout=30)
        t0 = time.time()
        while time.time() - t0 < 30 and not [w for w in cl.workers.values() if w is not old]:
            time.sleep(0.05)
        assert old not in cl.workers.values() and len(cl.workers) == 1


def test_nanny_memory_kills_read_from_the_worker_log(tmp_path):
    from dfeols.cluster import nanny_memory_kills

    line = ("2026-11-28 18:44:46,235 - distributed.nanny.memory - WARNING - Worker tcp://10.251.85.0:45697 "
            "(pid=2859902) exceeded 95% memory budget. Restarting...\n")
    (tmp_path / "dfeols-worker-36496443.err").write_text("start\n" + line + "other\n" + line)
    (tmp_path / "dfeols-worker-36496444.err").write_text("start\nKilled\n")
    assert nanny_memory_kills(str(tmp_path), "36496443") == 2
    assert nanny_memory_kills(str(tmp_path), "36496444") == 0
    assert nanny_memory_kills(str(tmp_path), "999") == 0
    assert nanny_memory_kills(None, "36496443") == 0
    assert nanny_memory_kills(str(tmp_path), "36496443", tail=len(line) + 8) == 1  # only the tail


def test_a_job_its_own_nanny_restarts_for_memory_is_left_alone():
    """ZTF base6 S3 (OSCER 36494466): every restart was the nanny's memory limit, and the guard
    excluded 6 healthy nodes as if other jobs had run them out of memory."""
    cl = FakeCluster(["w0", "w1"])
    nodes = {"100": "c880", "101": "c900"}
    clock = [0.0]
    asked = []

    def kills(log_dir, jid):
        asked.append(jid)
        return 3 if jid == "100" else 0

    async def go():
        _restart_guard(cl, limit=3, window=1800, node_of=nodes.get, clock=lambda: clock[0],
                       memory_kills=kills)
        g = cl.plugins[0]
        old = cl.workers["w0"]
        for i in range(4):  # start + 3 restarts
            clock[0] += 30
            _register(g, "w0", f"tcp://a:{i}")
        for _ in range(100):
            await asyncio.sleep(0.01)
            if cl.dfeols_restart_guard["memory"]:
                break
        st = cl.dfeols_restart_guard
        assert st["memory"] == 1 and st["cancelled"] == 0 and st["excluded"] == []
        assert not old.closed and cl.options["job_extra_directives"] == ["--exclude=c922"]
        # read at each restart (said at the first, Kilts 37299226) and once more at the limit
        assert asked == ["100"] * 3

    asyncio.run(go())


class _QueuedNanny:
    """A worker 'job' like dask-jobqueue's: start() returns at once (submitted), and the worker
    connects only `delay` s later (the queue wait). close() cancels it."""

    def __new__(cls, *a, **kw):
        from distributed.deploy.spec import ProcessInterface

        class Q(ProcessInterface):
            def __init__(self, scheduler, name=None, delay=4.0, **kw):
                super().__init__()
                self.scheduler, self.name, self.delay, self.kw = scheduler, name, delay, kw
                self.nanny, self.cancelled = None, False

            async def start(self):
                from distributed import Nanny

                async def later():
                    await asyncio.sleep(self.delay)
                    if not self.cancelled:
                        self.nanny = await Nanny(self.scheduler, name=self.name, **self.kw)

                self._t = asyncio.ensure_future(later())
                await super().start()

            async def close(self):
                self.cancelled = True
                self._t.cancel()
                if self.nanny is not None:
                    await self.nanny.close()
                await super().close()

        return Q(*a, **kw)


def test_a_queued_replacement_survives_dasks_lost_worker_cleanup():
    """OSCER probe 36586407: SpecCluster closes the job under a lost worker's name
    lost-worker-timeout after the scheduler drops it, unless a worker of that name has connected:
    the replacement, still queued, was cancelled 15 s after the guard submitted it."""
    import dask
    from distributed import Client, LocalCluster

    with dask.config.set({"distributed.deploy.lost-worker-timeout": "1s"}), \
            LocalCluster(n_workers=0, threads_per_worker=1, processes=True, dashboard_address=None) as cl, \
            Client(cl) as c:
        _restart_guard(cl, limit=2, window=600, node_of=None)  # settle: 1 s + 2
        cl.scale(1)
        c.wait_for_workers(1)
        t0 = time.time()
        while not cl.workers and time.time() - t0 < 30:
            time.sleep(0.05)
        name, old = next(iter(cl.workers.items()))
        # the replacement waits 4 s "in the queue", longer than the 1 s clean-up
        cl.worker_spec[name] = {"cls": _QueuedNanny, "options": {"delay": 4.0, "nthreads": 1}}
        for _ in range(2):
            addr = next(iter(cl.scheduler.workers))
            c.run(_die, workers=[addr], wait=False)
            t0 = time.time()
            while time.time() - t0 < 30:
                ws = dict(cl.scheduler.workers)
                if ws and addr not in ws:
                    break
                time.sleep(0.1)
        t0 = time.time()
        while time.time() - t0 < 60 and not cl.dfeols_restart_guard.get("replaced"):
            time.sleep(0.2)
        new = cl.workers.get(name)
        assert cl.dfeols_restart_guard["cancelled"] == 1
        assert new is not None and new is not old and not new.cancelled
        c.wait_for_workers(1, timeout=30)
        assert [w.name for w in cl.scheduler.workers.values()] == [name]


def test_a_first_memory_restart_is_said_at_once(caplog):
    """Kilts 37299226: four 32 GB workers were each killed once at 95% in round 1 (the guard acts
    only at `limit`), and the coordinator's log never said why the pass slowed."""
    import logging

    cl = FakeCluster(["w0", "w1"])
    kills = {"100": 1}

    async def go():
        _restart_guard(cl, limit=3, window=1800, node_of=None, settle=0,
                       memory_kills=lambda logs, jid: kills.get(jid, 0))
        g = cl.plugins[0]
        _register(g, "w0", "tcp://a:1")  # its start: nothing to say
        _register(g, "w1", "tcp://b:1")
        await asyncio.sleep(0.05)
        assert "memory limit" not in caplog.text
        _register(g, "w0", "tcp://a:2")  # restarted once, by its nanny for memory
        _register(g, "w1", "tcp://b:2")  # restarted once, killed from outside: not this message
        await asyncio.sleep(0.05)
        assert caplog.text.count("restarted by its own nanny past the worker's memory limit") == 1
        assert "job 100" in caplog.text and "job 101" not in caplog.text
        _register(g, "w0", "tcp://a:3")  # same count in its log: said once
        await asyncio.sleep(0.05)
        assert caplog.text.count("restarted by its own nanny past the worker's memory limit") == 1
        assert cl.dfeols_restart_guard["cancelled"] == 0 and not cl.workers["w0"].closed

    with caplog.at_level(logging.WARNING, logger="dfeols"):
        asyncio.run(go())
