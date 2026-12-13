"""A local cluster's workers get the profile's thread counts and Polars memory budget, not the
coordinator's environment (36695563: 16 local workers on a 256 GB node took the job's
POLARS_MAX_THREADS=64 and the node's RAM, and D5 price's prep encode ran them out of memory)."""

import os

import dfeols
from dfeols.cluster import local_worker_env, make_cluster


def _worker_view():
    import polars as pl

    keys = ("POLARS_MAX_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_OVERRIDE_TOTAL_MEMORY_MB")
    return {**{k: os.environ.get(k) for k in keys}, "pool": pl.thread_pool_size()}


def test_local_worker_env_values():
    env = local_worker_env(4, "12GB")
    assert env["POLARS_MAX_THREADS"] == "4" and env["RAYON_NUM_THREADS"] == "4"
    assert env["NUMBA_NUM_THREADS"] == "1" and env["OMP_NUM_THREADS"] == "1"
    assert env["POLARS_OVERRIDE_TOTAL_MEMORY_MB"] == str(int(12e9 * 0.9 / 2**20))


def test_local_workers_ignore_coordinator_threads(monkeypatch, tmp_path):
    from distributed import Client

    monkeypatch.setenv("DFEOLS_CONFIG", str(tmp_path / "none.toml"))
    monkeypatch.setenv("POLARS_MAX_THREADS", "7")  # the coordinator's, as a job script sets it
    monkeypatch.setenv("NUMBA_NUM_THREADS", "7")
    p = dfeols.profile("local", scratch=str(tmp_path)).with_overrides(cores=3, memory="2GB")
    cl = make_cluster(p)
    try:
        cl.scale(1)
        with Client(cl) as c:
            c.wait_for_workers(1, timeout=120)
            got = c.submit(_worker_view, pure=False).result(timeout=120)
    finally:
        cl.close()
    assert got == {
        "POLARS_MAX_THREADS": "3",
        "NUMBA_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "POLARS_OVERRIDE_TOTAL_MEMORY_MB": str(int(2e9 * 0.9 / 2**20)),
        "pool": 3,
    }
    assert os.environ["POLARS_MAX_THREADS"] == "7"  # the coordinator's own is left alone
