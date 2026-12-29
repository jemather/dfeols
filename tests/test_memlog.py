"""dfeols.memlog: a worker's memory in its own log."""

import time

import pytest

distributed = pytest.importorskip("distributed")


def test_memory_lines_from_a_worker(capfd):
    from distributed import Client, LocalCluster

    from dfeols.memlog import MemoryLog

    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as lc, \
            Client(lc) as c:
        c.register_plugin(MemoryLog(every=0.5, sample=0.1), name=MemoryLog.name)
        fut = c.submit(time.sleep, 1.2, key="dfeols-r1-test-7", pure=False)
        fut.result()
        time.sleep(0.6)
        c.unregister_worker_plugin(MemoryLog.name)
    err = capfd.readouterr().err
    got = [x for x in err.splitlines() if "dfeols memory:" in x]
    assert len(got) >= 2
    assert all("rss " in x and " GB" in x and "event loop last ran" in x for x in got)
    assert any("running dfeols-r1-test-7 for" in x for x in got)
    assert any("dask holds" in x and "spilled" in x for x in got)


def test_memory_lines_count_a_held_result(capfd):
    """A worker holding a result still says what Dask holds (the size was read from the wrong
    place, which raised whenever there was a result, and the line lost that part)."""
    import numpy as np
    from distributed import Client, LocalCluster

    from dfeols.memlog import MemoryLog

    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as lc, \
            Client(lc) as c:
        fut = c.submit(np.ones, 30_000_000, key="dfeols-r1-test-held", pure=False)  # 0.24 GB
        from distributed import wait

        wait(fut)
        c.register_plugin(MemoryLog(every=0.3, sample=0.1), name=MemoryLog.name)
        time.sleep(1.0)
        c.unregister_worker_plugin(MemoryLog.name)
    got = [x for x in capfd.readouterr().err.splitlines() if "dfeols memory:" in x]
    assert got and all("dask holds 0.2 GB in 1 results" in x for x in got), got


def test_off_unless_asked(monkeypatch):
    from dfeols.memlog import ENV, MemoryLog

    monkeypatch.delenv(ENV, raising=False)
    m = MemoryLog()
    m.setup(object())
    assert not hasattr(m, "_thread")


def test_register_ignores_a_client_without_plugins():
    from dfeols.memlog import register

    register(object())


def test_worker_jobs_ask_for_memory_lines(tmp_path):
    from dfeols.cluster import _env_lines
    from dfeols.site import Profile

    p = Profile(name="t", scheduler="slurm", queue=None, account=None, project=None,
                scratch=str(tmp_path), prologue=[], interface=None, extra_directives=[],
                env={}, worker={}, coordinator={})
    assert "export DFEOLS_MEMORY_LOG_S=60" in _env_lines(p, 1, "32GB", worker=True)
    assert not any("DFEOLS_MEMORY_LOG_S" in x for x in _env_lines(p, 1, "32GB"))
