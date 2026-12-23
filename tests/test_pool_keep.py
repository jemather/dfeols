"""Idle workers are kept about as long as a replacement would wait in the queue (1.25 x the
measured wait, idle_minutes to keep_cap_minutes), and while a fit holds the pool a worker job
still waiting in the queue is never withdrawn (OSCER 2026-12-07: ~480 queued workers withdrawn
mid-fit after 15-145 min in the queue and asked for again; Ted 2026-12-08)."""

import asyncio
from types import SimpleNamespace

from distributed.deploy.adaptive_core import AdaptiveCore

from dfeols import cluster as cmod
from dfeols.executors import keep_pool

MIN = 60.0


class QueueAdaptive(AdaptiveCore):
    """Dask's own scale-down rule over a fake pool with queued jobs: `jobs` are planned and
    requested, `arrived` have connected, `busy` run tasks. Dask withdraws queued jobs first."""

    def __init__(self, arrived, queued=(), wait_count=3):
        super().__init__(minimum=0, maximum=100, wait_count=wait_count)
        self.arrived = set(arrived)
        self.jobs = set(arrived) | set(queued)
        self.busy: set = set()
        self.want = len(self.jobs)
        self.withdrawn: set = set()

    @property
    def plan(self):
        return set(self.jobs)

    @property
    def requested(self):
        return set(self.jobs)

    @property
    def observed(self):
        return set(self.arrived)

    async def target(self):
        return self.want

    async def workers_to_close(self, target):
        idle = sorted(self.arrived - self.busy)
        return idle[: max(len(self.arrived) - target, 0)]

    async def scale_down(self, workers):
        for w in workers:
            if w not in self.arrived:
                self.withdrawn.add(w)
            self.jobs.discard(w)
            self.arrived.discard(w)

    async def scale_up(self, n):
        pass


def _cluster(ad, waits=None, planned=None, now=0.0):
    cl = SimpleNamespace(_adaptive=ad)
    cmod._pool_hold(cl)
    if waits is not None:
        cl.dfeols_replace_ahead = {"waits": list(waits), "planned": dict(planned or {}), "seen": {}}
    clock = [now]
    cmod._pool_keep(cl, interval=10.0, floor=15 * MIN, cap=60 * MIN, prior_wait=30 * MIN,
                    clock=lambda: clock[0])
    return cl, clock


def _tick(ad, want, busy=()):
    ad.want, ad.busy = want, set(busy)
    asyncio.run(ad.adapt())


def test_keep_seconds_follows_the_queue_wait_within_floor_and_cap():
    ks = cmod.keep_seconds
    assert ks([], 30 * MIN, 0, 15 * MIN, 60 * MIN) == 37.5 * MIN  # the prior wait until one is seen
    assert ks([4 * MIN], 30 * MIN, 0, 15 * MIN, 60 * MIN) == 15 * MIN  # quick queue: idle_minutes
    assert ks([40 * MIN], 30 * MIN, 0, 15 * MIN, 60 * MIN) == 50 * MIN
    assert ks([2 * 3600.0], 30 * MIN, 0, 15 * MIN, 60 * MIN) == 60 * MIN  # capped
    assert ks([4 * MIN], 30 * MIN, 44 * MIN, 15 * MIN, 60 * MIN) == 55 * MIN  # a wait in progress counts


def test_dask_alone_withdraws_queued_jobs_when_the_target_falls():
    """What the wrapper prevents: Dask withdraws the queued jobs first, after wait_count ticks."""
    ad = QueueAdaptive(["w0", "w1"], ["q0", "q1"], wait_count=3)
    for _ in range(3):
        _tick(ad, 2, ["w0", "w1"])
    assert ad.withdrawn == {"q0", "q1"}


def test_a_fit_never_withdraws_a_queued_job():
    ad = QueueAdaptive(["w0", "w1"], ["q0", "q1"])
    cl, _ = _cluster(ad, waits=[40 * MIN])
    # the target is below the plan while a fit runs: replace-ahead's spares (q0, q1) no longer
    # wanted, as when the worker they were for has left or the brake came on
    with keep_pool(SimpleNamespace(cluster=cl), open_ended=False):
        for _ in range(1000):  # far past any keep time
            _tick(ad, 2, ["w0", "w1"])
    assert ad.withdrawn == set() and ad.jobs == {"w0", "w1", "q0", "q1"}
    ad.arrived |= {"q0"}  # a queued spare arrives: it is a worker like any other
    assert "q0" in ad.observed


def test_in_a_fit_idle_connected_workers_go_after_the_keep_time():
    """More connected workers than the target in a fit: an idle one is released, after 1.25 x
    the queue wait (40 min seen -> 50 min = 300 ticks of 10 s), not idle_minutes; queued kept."""
    ad = QueueAdaptive(["w0", "w1", "w2"], ["q0"])
    cl, _ = _cluster(ad, waits=[40 * MIN])
    hold = cl.dfeols_pool_hold
    hold.enter()
    for t in range(299):
        _tick(ad, 2, ["w0", "w1"])
        assert "w2" in ad.arrived, t
    assert ad.wait_count == 300 and cl.dfeols_pool_keep["keep"] == 50 * MIN
    _tick(ad, 2, ["w0", "w1"])
    assert ad.arrived == {"w0", "w1"} and ad.jobs == {"w0", "w1", "q0"} and not ad.withdrawn
    hold.exit()


def test_in_a_fit_queued_jobs_never_push_out_connected_workers():
    """BYZ jackknife 37164698: target 40, 20 connected and 41 queued in a slow queue. The plan
    (61) over the target closed idle connected workers one by one to make room for queued
    jobs, down to 0 at 07:41:50, and the fit sat 4.7 h with none. Connected workers at or under
    the target stay, however many are queued."""
    ad = QueueAdaptive([f"w{i}" for i in range(20)], [f"q{i}" for i in range(41)])
    cl, _ = _cluster(ad, waits=[2 * MIN])
    with keep_pool(SimpleNamespace(cluster=cl), open_ended=True):
        for _ in range(2000):  # far past any keep time; all idle between IRLS passes
            _tick(ad, 40)
    assert len(ad.arrived) == 20 and len(ad.jobs) == 61 and not ad.withdrawn


def test_between_fits_queued_jobs_go_after_the_keep_time():
    """No fit holding the pool: Dask's own rule, with the keep time (15 min floor = 90 ticks)."""
    ad = QueueAdaptive(["w0"], ["q0"])
    cl, _ = _cluster(ad, waits=[2 * MIN])
    for _ in range(89):
        _tick(ad, 1, ["w0"])
    assert not ad.withdrawn and ad.wait_count == 90
    _tick(ad, 1, ["w0"])
    assert ad.withdrawn == {"q0"}


def test_a_wait_in_progress_lengthens_the_keep_time_up_to_the_cap():
    ad = QueueAdaptive(["w0"], ["q0"])
    cl, clock = _cluster(ad, waits=[5 * MIN], planned={"q0": 0.0})
    _tick(ad, 2, ["w0"])
    assert cl.dfeols_pool_keep["keep"] == 15 * MIN
    clock[0] = 44 * MIN  # q0 has waited 44 min
    _tick(ad, 2, ["w0"])
    assert cl.dfeols_pool_keep["keep"] == 55 * MIN
    clock[0] = 5 * 3600.0
    _tick(ad, 2, ["w0"])
    assert cl.dfeols_pool_keep["keep"] == 60 * MIN and ad.wait_count == 360


def test_without_replace_ahead_the_floor_is_used():
    ad = QueueAdaptive(["w0"], [])
    cl, _ = _cluster(ad)
    _tick(ad, 1, ["w0"])
    assert cl.dfeols_pool_keep["keep"] == 15 * MIN and ad.wait_count == 90


def test_the_executor_installs_it_on_a_real_adaptive_cluster(monkeypatch, tmp_path):
    from dataclasses import replace

    import dfeols

    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    p = replace(dfeols.profile("local", scratch=str(tmp_path)), scheduler="slurm", interface=None)
    cl = cmod.make_cluster(p)
    try:
        cl.adapt(minimum_jobs=0, maximum_jobs=1)
        cmod._pool_hold(cl)
        cmod._replace_ahead(cl, 1, 1800)
        st = cmod._pool_keep(cl, 10.0, floor=15 * MIN, cap=60 * MIN, prior_wait=30 * MIN)
        assert st is cl.dfeols_pool_keep and st["keep"] == 15 * MIN
        # the instance's own recommendations is the wrapper (a plain function, not the bound method)
        assert "recommendations" in vars(cl._adaptive)
    finally:
        cl.close()


def test_profile_defaults():
    from dfeols import site

    w = site.DEFAULTS["worker"]
    assert w["keep_with_queue"] is True and w["keep_cap_minutes"] == 60
