"""Each fit owns its run folder (estimate._lock_run): two fits of the same model at once, even
with different vcovs, which share the default folder runs/<spec id>, must not share or delete
each other's checkpoints and result.json (code review of 0.9.0, finding 2)."""

import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from dfeols import estimate
from dfeols.lock import DirLock, LockedError
from simdata import sim_panel

warnings.filterwarnings("ignore")
FML = "eng ~ posts + feat | spell + week"


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return dfeols.prep(
        sim_panel().drop_nulls(),
        shard_dir=tmp_path_factory.mktemp("shards"),
        partition="id_a",
        fixed_effects=["spell", "week"],
        clusters=["id_a"],
        target_rows=3000,
    )


def _runs(ds):
    return sorted(p for p in (Path(ds.root) / "runs").iterdir() if p.is_dir())


def _default_folder(ds):
    """The default run folder of FML, from a first fit; no lock is left behind."""
    dfeols.fit(ds, FML, log_every=1e9, record=False)
    (wd,) = [p for p in _runs(ds) if "." not in p.name]
    assert not (wd.parent / f"{wd.name}.lock").exists()
    return wd


def test_busy_default_folder_gets_its_own(ds):
    wd = _default_folder(ds)
    ref = dfeols.fit(ds, FML, vcov="hetero", log_every=1e9, record=False)
    before = (wd / "result.json").read_bytes()
    with DirLock(wd, heartbeat=estimate.RUN_LOCK_BEAT, stale=estimate.RUN_LOCK_STALE):  # another fit
        r = dfeols.fit(ds, FML, vcov="hetero", log_every=1e9, record=False)
    alt = [p for p in _runs(ds) if p.name.startswith(wd.name + ".")]
    assert len(alt) == 1 and (alt[0] / "result.json").exists()
    assert (wd / "result.json").read_bytes() == before  # the holder's folder untouched
    np.testing.assert_allclose(r.vcov(), ref.vcov(), rtol=1e-12)


def test_busy_explicit_workdir_raises(ds, tmp_path, monkeypatch):
    monkeypatch.setattr(estimate, "RUN_LOCK_STALE", 0.6)
    monkeypatch.setattr(estimate, "RUN_LOCK_BEAT", 0.2)
    wd = tmp_path / "run"
    wd.mkdir()
    with DirLock(wd, heartbeat=0.2, stale=0.6):
        with pytest.raises(LockedError):
            dfeols.fit(ds, FML, workdir=wd, log_every=1e9, record=False)
    assert not (wd / "result.json").exists()


def test_overlapping_fits_different_vcovs(ds):
    """Two threads, same formula, different vcovs, started together: both finish, each with
    the vcov it asked for, equal to the same fit run alone."""
    alone = {
        v: dfeols.fit(ds, FML, vcov=v, cluster="id_a" if v == "CRV1" else None, log_every=1e9, record=False)
        for v in ("iid", "CRV1")
    }
    out, errs = {}, []
    go = threading.Barrier(2)

    def run(v):
        try:
            go.wait()
            out[v] = dfeols.fit(
                ds, FML, vcov=v, cluster="id_a" if v == "CRV1" else None, log_every=1e9, record=False
            )
        except Exception as e:  # pragma: no cover - reported below
            errs.append(e)

    ts = [threading.Thread(target=run, args=(v,)) for v in ("iid", "CRV1")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
    for v in alone:
        np.testing.assert_allclose(out[v].coef(), alone[v].coef(), rtol=1e-12)
        np.testing.assert_allclose(out[v].vcov(), alone[v].vcov(), rtol=1e-10)
    assert not list(Path(ds.root, "runs").glob("*.lock"))  # every lock released
