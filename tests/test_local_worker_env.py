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


SCRIPT = '''
import os
import polars as pl  # at the top, as job drivers do: spawn re-imports this file in each worker

import dfeols
from dfeols.cluster import make_cluster


def view():
    import polars as pl
    return os.environ.get("POLARS_MAX_THREADS"), pl.thread_pool_size()


if __name__ == "__main__":
    from distributed import Client

    p = dfeols.profile("local", scratch=os.environ["SCRATCH_DIR"]).with_overrides(cores=3, memory="2GB")
    cl = make_cluster(p)
    try:
        cl.scale(1)
        with Client(cl) as c:
            c.wait_for_workers(1, timeout=120)
            print("WORKER", *c.submit(view, pure=False).result(timeout=120))
            print("COORDINATOR", os.environ.get("POLARS_MAX_THREADS"), pl.thread_pool_size())
    finally:
        cl.close()
'''


def test_worker_threads_when_main_imports_polars(tmp_path):
    """Spawn re-imports the coordinator's main script in each worker before the Nanny's env is
    applied, so a script that imports Polars at the top fixed the worker's Polars pool from the
    job's POLARS_MAX_THREADS (37039437: 64 threads on 16 local workers; D5 price's encode went
    over 16 GiB a worker). The variables must already be set when the worker process spawns."""
    import subprocess
    import sys

    script = tmp_path / "driver.py"
    script.write_text(SCRIPT)
    env = {**os.environ, "POLARS_MAX_THREADS": "7", "SCRATCH_DIR": str(tmp_path),
           "DFEOLS_CONFIG": str(tmp_path / "none.toml")}
    out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True,
                         timeout=300, cwd=tmp_path)
    lines = dict(line.split(" ", 1) for line in out.stdout.splitlines() if line.startswith(("WORKER", "COORDINATOR")))
    assert lines.get("WORKER") == "3 3", out.stdout + out.stderr[-3000:]
    assert lines.get("COORDINATOR") == "7 7"  # the coordinator's own environment is restored
