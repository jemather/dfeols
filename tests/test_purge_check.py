"""fit warns when the site may purge the shards before it ends (profile scratch_purge_days;
OSCER 36737422, 2026-12-10: H L3 lost its shards at CG start)."""

import logging
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from dfeols import estimate
from simdata import sim_panel

warnings.filterwarnings("ignore")
DAY = 86400.0


@pytest.fixture
def ds(tmp_path):
    data = sim_panel().drop_nulls().filter(pl.col("eng").is_finite())
    return dfeols.prep(data, shard_dir=tmp_path / "shards", partition="id_a",
                       fixed_effects=["spell", "week"], clusters=["id_a"], target_rows=3000)


@pytest.fixture(autouse=True)
def fresh():
    estimate._purge_warned.clear()
    yield
    estimate._purge_warned.clear()


def _age(ds, days):
    t = time.time() - days * DAY
    for sh in ds.shards:
        for f in sh["files"]:
            os.utime(ds.root / f, (t, t))


def _ex(tmp_path, days=14):
    return SimpleNamespace(profile=SimpleNamespace(name="oscer", scratch=str(tmp_path), scratch_purge_days=days))



def test_old_shards_warn_and_fresh_ones_do_not(ds, tmp_path):
    plan = SimpleNamespace()
    assert estimate._shards_purge_check(plan, ds, _ex(tmp_path), "t", runs=[]) is None  # just written
    _age(ds, 13.5)  # purge in half a day, inside the day's slack
    msg = estimate._shards_purge_check(plan, ds, _ex(tmp_path), "t", runs=[])
    assert msg and "14 days" in msg and "scratch_purge_days" in msg and "'oscer'" in msg
    assert estimate._shards_purge_check(plan, ds, _ex(tmp_path), "t", runs=[]) is None  # once a dataset


def test_the_last_fits_wall_time_counts(ds, tmp_path, monkeypatch):
    _age(ds, 10)  # 4 days left
    monkeypatch.setattr(estimate, "_fe_key", lambda plan, ds: "k")
    plan = SimpleNamespace()
    assert estimate._shards_purge_check(plan, ds, _ex(tmp_path), "t", runs=[{"fe_key": "k", "seconds": DAY}]) is None
    msg = estimate._shards_purge_check(plan, ds, _ex(tmp_path), "t", runs=[{"fe_key": "k", "seconds": 3.5 * DAY}])
    assert msg and "last fit of these FEs took" in msg


def test_past_the_purge_date(ds, tmp_path):
    _age(ds, 20)
    msg = estimate._shards_purge_check(SimpleNamespace(), ds, _ex(tmp_path), "t", runs=[])
    assert msg and "is past" in msg


@pytest.mark.parametrize("ex", [
    SimpleNamespace(),  # no profile (SerialExecutor, a plain client)
    SimpleNamespace(profile=SimpleNamespace(name="local", scratch=None, scratch_purge_days=14)),
    SimpleNamespace(profile=SimpleNamespace(name="x", scratch="/nonexistent-scratch", scratch_purge_days=14)),
])
def test_no_check_without_a_purging_scratch(ds, tmp_path, ex):
    _age(ds, 30)
    assert estimate._shards_purge_check(SimpleNamespace(), ds, ex, "t", runs=[]) is None
    assert estimate._shards_purge_check(SimpleNamespace(), ds, _ex(tmp_path, days=None), "t", runs=[]) is None


def test_not_on_the_scratch_filesystem(ds, tmp_path, monkeypatch):
    _age(ds, 30)
    real = Path.stat

    def stat(self, *a, **k):
        st = real(self, *a, **k)
        if self == Path(tmp_path / "elsewhere"):
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev + 1) + tuple(st)[3:])
        return st

    (tmp_path / "elsewhere").mkdir()
    monkeypatch.setattr(Path, "stat", stat)
    ex = SimpleNamespace(profile=SimpleNamespace(name="x", scratch=str(tmp_path / "elsewhere"), scratch_purge_days=14))
    assert estimate._shards_purge_check(SimpleNamespace(), ds, ex, "t", runs=[]) is None


def test_fit_logs_the_warning_and_still_fits(ds, tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("DFEOLS_TIMINGS", str(tmp_path / "timings"))
    _age(ds, 13.9)
    ex = dfeols.SerialExecutor()
    ex.profile = SimpleNamespace(name="oscer", scratch=str(tmp_path), scratch_purge_days=14)
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        res = dfeols.fit(ds, "eng ~ feat | spell + week", executor=ex, workdir=str(tmp_path / "run"),
                        log_every=1e9, record=False)
    assert any("site purges scratch files 14 days" in r.getMessage() for r in caplog.records)
    assert res.coef().shape[0] == 1
