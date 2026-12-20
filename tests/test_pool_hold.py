"""A multi-pass driver keeps its workers through one pass's long tail and the gaps between passes
(OSCER 36487273, 2026-11-28: fit_glm on BACI, IRLS iteration 1's last shards ran 15+ min, adaptive
scaling released the idle workers after idle_minutes, and the next iteration waited ~30 min in the
queue for them); they are released as before once the driver returns."""

import asyncio
from types import SimpleNamespace

from distributed.deploy.adaptive_core import AdaptiveCore

from dfeols import cluster as cmod
from dfeols import progress
from dfeols.executors import holds_pool, keep_pool

LIFE, STAG = 3 * 3600.0, 300.0


class FakeAdaptive(AdaptiveCore):
    """Dask's own scale-down rule (a worker goes after wait_count ticks recommended for closing,
    idle ones only, as Scheduler.workers_to_close picks), over a fake pool. `want` stands in for
    the scheduler's adaptive_target, `busy` for the workers running tasks."""

    def __init__(self, n, wait_count=3):
        super().__init__(minimum=0, maximum=n, wait_count=wait_count)
        self.workers = {f"w{i}" for i in range(n)}
        self.busy: set = set()
        self.want = n
        self.next = n

    @property
    def plan(self):
        return set(self.workers)

    @property
    def requested(self):
        return set(self.workers)

    @property
    def observed(self):
        return set(self.workers)

    async def target(self):
        return self.want

    async def workers_to_close(self, target):
        idle = sorted(self.workers - self.busy)
        return idle[: max(len(self.workers) - target, 0)]

    async def scale_down(self, workers):
        self.workers -= set(workers)

    async def scale_up(self, n):
        while len(self.workers) < n:
            self.workers.add(f"w{self.next}")
            self.next += 1


def _cluster(n=4, wait_count=3):
    ad = FakeAdaptive(n, wait_count)
    cl = SimpleNamespace(_adaptive=ad, dfeols_lifetime=(LIFE, STAG))
    cmod._pool_hold(cl)
    return cl, ad


def _tick(ad, want, busy=()):
    ad.want, ad.busy = want, set(busy)
    asyncio.run(ad.adapt())
    return len(ad.workers)


def _two_passes(ad, sizes):
    """Pass 1 busy, then a tail of one busy worker for 6 ticks (twice wait_count: longer than
    idle_minutes), a 2-tick gap while the coordinator solves, pass 2 busy again."""
    w = sorted(ad.workers)
    sizes.append(_tick(ad, 4, w))
    for _ in range(6):
        sizes.append(_tick(ad, 1, w[:1]))
    for _ in range(2):
        sizes.append(_tick(ad, 0))
    sizes.append(_tick(ad, 4, sorted(ad.workers)))


def test_without_a_hold_the_tail_releases_workers():
    cl, ad = _cluster()
    sizes = []
    _two_passes(ad, sizes)
    assert min(sizes) == 1  # the idle three went in the tail; pass 2 asked for them again
    assert ad.next > 4


def test_a_driver_keeps_its_pool_through_a_long_tail_then_releases_it():
    cl, ad = _cluster()
    ex = SimpleNamespace(cluster=cl)
    sizes = []

    @holds_pool(open_ended=True)
    def driver(*, executor):
        _two_passes(ad, sizes)
        _two_passes(ad, sizes)
        return cl.dfeols_pool_hold.active

    assert driver(executor=ex) is True
    assert sizes == [4] * len(sizes)
    assert ad.workers == {"w0", "w1", "w2", "w3"}  # the same workers: none released and re-asked
    hold = cl.dfeols_pool_hold
    assert not hold.active and hold.peak == 0
    # after the driver: idle workers go after wait_count ticks, as before
    assert [_tick(ad, 0) for _ in range(3)] == [4, 4, 0]


def test_holds_nest_and_a_worker_leaving_at_its_lifetime_is_replaced():
    cl, ad = _cluster()
    ex = SimpleNamespace(cluster=cl)
    hold = cl.dfeols_pool_hold
    with keep_pool(ex):
        _tick(ad, 4, ad.workers)
        with keep_pool(ex, open_ended=False):  # fit inside fit_glm
            assert hold.holds == [True, False] and hold.open_ended
            ad.workers.discard("w2")  # retires at its lifetime in the tail
            assert _tick(ad, 1, ["w0"]) == 4  # replaced: the next pass wants it
        assert hold.active and hold.peak == 4
        for _ in range(4):
            assert _tick(ad, 0) == 4  # between fits
    assert not hold.active
    assert [_tick(ad, 0) for _ in range(3)] == [4, 4, 0]


def test_the_hold_is_released_when_the_driver_fails():
    cl, ad = _cluster()

    @holds_pool(open_ended=True)
    def driver(*, executor):
        _tick(ad, 4, ad.workers)
        raise RuntimeError("diverged")

    try:
        driver(executor=SimpleNamespace(cluster=cl))
    except RuntimeError:
        pass
    assert not cl.dfeols_pool_hold.active
    assert [_tick(ad, 0) for _ in range(3)] == [4, 4, 0]


def test_no_hold_without_an_adaptive_pool():
    # SerialExecutor, a plain Client, executor=None: a no-op
    @holds_pool(open_ended=True)
    def driver(*, executor=None):
        return 1

    assert driver() == 1
    assert driver(executor=SimpleNamespace()) == 1
    with keep_pool(SimpleNamespace(cluster=SimpleNamespace())):
        pass


def test_open_ended_hold_counts_work_to_come_for_replace_ahead(monkeypatch):
    """At the end of one IRLS fit its progress says little work is left; under fit_glm's hold
    a worker about to retire is still replaced ahead, since more fits follow."""
    class Ad:  # replace-ahead's view: planned, then connected after a queue wait
        plan, observed, want = {"w0", "w1"}, set(), 2

        async def safe_target(self):
            return self.want

    now = [0.0]
    ad = Ad()
    cl = SimpleNamespace(_adaptive=ad, dfeols_lifetime=(LIFE, STAG))
    cmod._pool_hold(cl)
    cmod._replace_ahead(cl, max_workers=2, prior_wait=1800, clock=lambda: now[0], max_spares=2)
    tgt = lambda: asyncio.run(ad.safe_target())  # noqa: E731
    assert tgt() == 2
    now[0] = 600.0  # both connect after a 10 min wait
    ad.observed = {"w0", "w1"}
    assert tgt() == 2
    now[0] = 600.0 + LIFE - STAG - 200  # inside the lead
    monkeypatch.setattr(progress, "WORK_LEFT", (now[0], 120.0))
    ex = SimpleNamespace(cluster=cl)
    with keep_pool(ex, open_ended=False):  # a fit on its own: its report is the work
        assert tgt() == 2
    with keep_pool(ex, open_ended=True):  # fit_glm: more fits follow
        assert tgt() == 4
        with keep_pool(ex, open_ended=False):
            assert tgt() == 4
    assert tgt() == 2


def test_the_io_ceiling_still_clips_a_held_pool():
    """Held at 4 with a ceiling of 3: nothing cancelled, a worker retiring is not replaced."""
    ad = FakeAdaptive(4)
    cl = SimpleNamespace(_adaptive=ad, dfeols_lifetime=(LIFE, STAG))
    cmod._pool_hold(cl)
    cmod._replace_ahead(cl, max_workers=4, prior_wait=1800, max_spares=2)
    ceil = cmod._pool_ceiling(cl, {"min_workers": 1}, passes=lambda: None)
    ceil.ceiling = 3
    with keep_pool(SimpleNamespace(cluster=cl)):
        assert _tick(ad, 4, ad.workers) == 4
        assert _tick(ad, 1, ["w0"]) == 4
        ad.workers.discard("w3")
        assert _tick(ad, 1, ["w0"]) == 3
        assert _tick(ad, 0) == 3


def test_executor_installs_the_hold_under_replace_ahead(monkeypatch, tmp_path):
    from dataclasses import replace

    import dfeols

    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    p = replace(dfeols.profile("local", scratch=str(tmp_path)), scheduler="slurm", interface=None)
    cl = cmod.make_cluster(p)
    try:
        cl.adapt(minimum_jobs=0, maximum_jobs=1)
        hold = cmod._pool_hold(cl)
        cmod._replace_ahead(cl, 1, 1800)
        assert cl.dfeols_pool_hold is hold
        ex = dfeols.DaskExecutor(client=None)
        ex.cluster = cl
        with ex.keep_pool():
            assert hold.active and hold.open_ended
        assert not hold.active
    finally:
        cl.close()


def test_keeping_idle_workers_is_a_debug_line(caplog):
    """Holding idle workers between passes is routine on a long fit (OSCER 36606965: a line
    every few minutes among fit_glm's iteration lines): debug, not info."""
    import logging

    hold = cmod.PoolHold()
    hold.enter()
    with caplog.at_level(logging.INFO, logger="dfeols"):
        assert hold.target(10) == 10
        assert hold.target(4) == 10  # holds 6
    assert not [r for r in caplog.records if "idle worker" in r.getMessage()]
    with caplog.at_level(logging.DEBUG, logger="dfeols"):
        hold.held = 0
        hold.target(4)
    assert any("idle worker" in r.getMessage() for r in caplog.records)


def test_every_multi_pass_driver_holds_the_pool():
    """dd106a4 put a new function between fit's @holds_pool and fit, so from 2026-12-04 fit
    stopped holding the pool: OSCER 37006892 (H L3, round 1) had ~19 queued worker jobs withdrawn,
    some after 13 h in the queue, and sat with no workers."""
    import dfeols
    from dfeols import dthazard, glm

    for f, open_ended in ((dfeols.fit, False), (dfeols.prep, False), (glm.fit_glm, True),
                          (dthazard.lpm_dthazard, True)):
        assert getattr(f, "dfeols_holds_pool", None) is open_ended, f.__name__


def test_fit_holds_the_pool_while_it_runs(monkeypatch):
    from dfeols import estimate

    hold = cmod.PoolHold()
    ex = SimpleNamespace(cluster=SimpleNamespace(dfeols_pool_hold=hold))
    seen = []

    def opened(path):
        seen.append(hold.active)
        raise RuntimeError("stop here")

    monkeypatch.setattr(estimate.Dataset, "open", staticmethod(opened))
    try:
        estimate.fit("nowhere", "y ~ x", executor=ex)
    except RuntimeError:
        pass
    assert seen == [True] and not hold.active
