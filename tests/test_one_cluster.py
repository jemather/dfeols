"""CRV1 with one cluster: nan standard errors and a warning, not ZeroDivisionError after the
fit (2026-12-26: a small x:i(c) dataset whose rows were all in one store)."""

import logging

import numpy as np
import polars as pl
import pytest

import dfeols


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(5)
    n = 4_000
    d = {"c": rng.integers(0, 5, n), "t": rng.integers(0, 20, n), "x": rng.normal(size=n)}
    d["store"] = np.full(n, 7)
    d["g"] = d["t"] % 2
    d["y"] = d["x"] * (1 + d["c"]) + rng.normal(size=n)
    return pl.DataFrame(d)


def test_fit_one_cluster(frame, tmp_path, caplog):
    ds = dfeols.prep(frame, shard_dir=tmp_path / "s", partition="g", fixed_effects=["c", "t"],
                     clusters=["store"])
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        res = dfeols.fit(ds, "y ~ x:i(c) | c + t", cluster="store", vcov=["hetero", "CRV1"],
                         workdir=str(tmp_path / "wd"))  # fmt: skip
    assert "CRV1 needs at least 2 clusters, got 1" in caplog.text
    ref = dfeols.fit(ds, "y ~ x:i(c) | c + t", vcov="hetero", record=False, workdir=str(tmp_path / "wd2"))
    np.testing.assert_allclose(res.coef(), ref.coef(), rtol=1e-12)
    assert np.isnan(res.vcov(type="CRV1")).all()
    assert np.isfinite(res.vcov(type="hetero")).all()
    t = res.tidy(type="CRV1")
    assert len(t) == 5 and t["Std. Error"].isna().all() and t["Pr(>|t|)"].isna().all()
    assert "nan" in res.summary(type="CRV1").lower()


def test_record_one_cluster(frame, tmp_path):
    """The estimation record of such a fit is written and has no validation errors."""
    import estrec as estimation

    ds = dfeols.prep(frame, shard_dir=tmp_path / "s", partition="g", fixed_effects=["c", "t"],
                     clusters=["store"])  # fmt: skip
    res = dfeols.fit(ds, "y ~ x:i(c) | c + t", cluster="store", workdir=str(tmp_path / "wd"))
    path = tmp_path / "rec.json"
    res.write_estimation(path)
    rec = estimation.read(path, nonfinite="string")
    bad = [i for i in estimation.validate(rec, base_dir=path.parent) if i.level == "error"]
    assert not bad, "\n".join(map(str, bad))
