"""Sessions: permutation inference (Session.permute). Each draw's placebo coefficient and t
statistic must equal pyfixest on the data with that draw's treatment built in memory from
the same seed; draws must not depend on the batching; strata, unbalanced paths and a
treatment that varies within a unit are handled or refused with the reason."""

import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import dfeols
from dfeols.formula import pyfixest_tol_kwargs
from dfeols.permute import donors, p_value
from dfeols.session import Session

pf = pytest.importorskip("pyfixest")
warnings.filterwarnings("ignore")

U, T, R = 60, 12, 3  # units, times, rows per unit-time


def _data(seed=0):
    rng = np.random.default_rng(seed)
    u = np.repeat(np.arange(U), T * R)
    t = np.tile(np.repeat(np.arange(T), R), U)
    adopt = np.where(rng.uniform(size=U) < 0.4, rng.integers(3, T, U), T + 1)  # never: T + 1
    d = (t >= adopt[u]).astype(float)
    x = rng.normal(size=len(u))
    y = 0.3 * d + 0.5 * x + rng.normal(size=U)[u] + rng.normal(size=T)[t] + rng.normal(size=len(u)) * (1 + d)
    return pl.DataFrame({"unit": u, "t": t, "region": u % 3, "d": d, "x": x, "y": y})


@pytest.fixture(scope="module")
def data():
    return _data()


@pytest.fixture(scope="module")
def ds(data, tmp_path_factory):
    return dfeols.prep(
        data,
        shard_dir=tmp_path_factory.mktemp("shards"),
        partition="unit",
        fixed_effects=["unit", "t"],
        clusters=["unit"],
        target_rows=400,
    )


def _start(name, ds, tmp_path, **kw):
    return Session.start(
        name,
        ds.root,
        "unit + t",
        ["y", "d", "x"],
        cluster="unit",
        poll=0.05,
        progress=False,
        root=tmp_path / "s",
        demeaned=tmp_path / "dm",
        **kw,
    )


def _placebo(data, seed, k, within=None, time=True):
    """Draw k's placebo treatment, built in memory as the session builds it."""
    units = np.sort(data["unit"].unique().to_numpy())
    strata = np.zeros(len(units), np.int64)
    if within:
        st = data.group_by("unit").agg(pl.col(within).first()).sort("unit")
        strata = st[within].rank("dense").to_numpy().astype(np.int64) - 1
    dn = donors(strata, seed, range(k, k + 1))[:, 0]
    if time:
        P = data.group_by("unit", "t").agg(pl.col("d").first()).sort("unit", "t")
        Pm = P["d"].to_numpy().reshape(len(units), T)
        return Pm[dn[data["unit"].to_numpy()], data["t"].to_numpy()]
    P = data.group_by("unit").agg(pl.col("d").first()).sort("unit")["d"].to_numpy()
    return P[dn[data["unit"].to_numpy()]]


def _pf(data, dk, vcov):
    pdf = data.with_columns(dk=pl.Series(dk)).to_pandas()
    return pf.feols("y ~ dk + x | unit + t", data=pdf, vcov=vcov, **pyfixest_tol_kwargs(1e-13))


@pytest.mark.parametrize("spec", [{}, {"max_dummy_levels": 5, "iter_tol": 1e-13}], ids=["dense", "iterate"])
def test_draws_match_pyfixest(data, ds, tmp_path, spec):
    with _start("p", ds, tmp_path, **spec) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        p = s.permute(m, "d", draws=5, by="unit", time="t", seed=7, batch=2)
    assert p.K == 5 and p.units == U and p.stat == "t" and p.vcov == "CRV1"
    for k in range(5):
        r = _pf(data, _placebo(data, 7, k), {"CRV1": "unit"})
        np.testing.assert_allclose(p.coefs["y"][k], r.coef()["dk"], rtol=1e-7)
        np.testing.assert_allclose(p.draws["y"][k], r.tstat()["dk"], rtol=1e-6)
    obs = _pf(data, data["d"].to_numpy(), {"CRV1": "unit"})
    np.testing.assert_allclose(p.observed["y"]["stat"], obs.tstat()["dk"], rtol=1e-6)
    assert p.p_value["y"] == p_value(np.array(p.draws["y"]), p.observed["y"]["stat"])
    assert len(p.timing["batches"]) == 3
    assert "permutation test" in p.summary()
    assert not list((tmp_path / "s" / "p" / "permutations").glob("run-*"))  # draws not kept


def test_coef_and_hetero_and_batching(data, ds, tmp_path):
    with _start("q", ds, tmp_path) as s:
        m = s.fit("y ~ d + x", vcov="hetero")
        a = s.permute(m, "d", draws=4, by="unit", time="t", seed=3, batch=4, stat="coef")
        b = s.permute(m, "d", draws=4, by="unit", time="t", seed=3, batch=1, stat="t")
        c = s.permute(m, "d", draws=4, by="unit", time="t", within="region", seed=3, batch=3)
    np.testing.assert_allclose(a.draws["y"], a.coefs["y"])
    np.testing.assert_allclose(a.coefs["y"], b.coefs["y"], rtol=1e-10)  # same draws, any batch
    for k in range(4):
        r = _pf(data, _placebo(data, 3, k), "hetero")
        np.testing.assert_allclose(b.draws["y"][k], r.tstat()["dk"], rtol=1e-6)
        rc = _pf(data, _placebo(data, 3, k, within="region"), "hetero")
        np.testing.assert_allclose(c.coefs["y"][k], rc.coef()["dk"], rtol=1e-7)
    # within strata: every donor is in its unit's region
    dn = donors(np.arange(U) % 3, 3, range(4))
    assert ((dn % 3) == (np.arange(U) % 3)[:, None]).all()


def test_refusals(data, tmp_path_factory, tmp_path):
    # unbalanced: drop unit 0's last periods; a unit whose donor is unit 0 has no value there
    d2 = data.filter(~((pl.col("unit") == 0) & (pl.col("t") >= T - 3)))
    ds2 = dfeols.prep(
        d2,
        shard_dir=tmp_path_factory.mktemp("shards2"),
        partition="unit",
        fixed_effects=["unit", "t"],
        clusters=["unit"],
        target_rows=400,
    )
    with Session.start(
        "r",
        ds2.root,
        "unit + t",
        ["y", "d", "x"],
        cluster="unit",
        poll=0.05,
        progress=False,
        root=tmp_path / "s",
        demeaned=tmp_path / "dm",
    ) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        with pytest.raises(Exception, match="donor is not observed"):
            s.permute(m, "d", draws=40, by="unit", time="t", seed=1, batch=40)
        with pytest.raises(Exception, match="varies within unit"):
            s.permute(m, "d", draws=2, by="unit", seed=1)  # d changes over time: needs time=
        with pytest.raises(Exception, match="not built yet"):
            s.permute(m, "d", draws=2)
        with pytest.raises(Exception, match="not a regressor"):
            s.permute(m, "y", draws=2, by="unit")
