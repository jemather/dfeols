"""fit_glm(cells=True) (Decisions 2026-12-28): the sample collapsed to one row per cell (every FE
code, cluster, regressor and partition column), fitted with the cell's prior weight and mean
outcome. Separation and singletons count rows, and so do N, the df and the small-sample factors.
HC1 uses each cell's sums of pw^2 y^2, pw^2 y and pw^2, and the Poisson deviance and
log-likelihood add each cell's constant. So the fit equals the row fit (itself checked against
pyfixest and fixest in test_glm.py): coefficients, iid / hetero / CRV1 (one- and two-way) and
their df, N, separated rows, deviance, log-likelihood, FE values; Poisson and cloglog, with
and without weights, crossing FEs dense and sparse."""

import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import estrec as estimation

import dfeols
from dfeols.formula import fe_column

warnings.filterwarnings("ignore")
VC = ["CRV1", "hetero", "iid"]


def _panel(seed=3, n_units=240, periods=6):
    """Several rows per unit x period x regressor value; a few all-zero units (separated), rare
    site levels with one row (singletons) or one cell of several rows (kept)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        for t in range(periods):
            rows += [(u, t)] * int(rng.integers(1, 6))
    unit, t = (np.array(v) for v in zip(*rows))
    n = len(unit)
    g = rng.choice([2, 3, 4, 99], n_units)[unit]
    treat = (t >= g).astype(float)
    age = rng.integers(0, 3, n)
    x2 = rng.integers(0, 3, n).astype(float)
    site = rng.integers(0, 12, n)
    site[rng.choice(n, 3, replace=False)] = 50 + np.arange(3)  # one row each: singletons
    site[(unit == 7) & (t == 2)] = 60  # one cell, several rows: not a singleton
    ue = 0.4 * rng.normal(size=n_units)[unit]
    mu = np.exp(-0.3 + ue + 0.1 * t + 0.4 * treat + 0.2 * x2 - 0.1 * age)
    mu[unit % 37 == 5] = 1e-9  # all-zero units: separated
    y = rng.poisson(mu).astype(float)
    p = -np.expm1(-np.exp(-1.2 + ue + 0.5 * treat + 0.15 * x2))
    ev = (rng.uniform(size=n) < p).astype(float)
    ev[unit % 41 == 3] = 1.0  # all-one units: separated (cloglog)
    wt = rng.choice([1.0, 2.0, 0.5], n)
    return pl.DataFrame({"unit": unit, "t": t, "site": site, "age": age, "treat": treat, "x2": x2, "y": y,
                         "ev": ev, "wt": wt})  # fmt: skip


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return dfeols.prep(_panel(), shard_dir=tmp_path_factory.mktemp("sh"), partition="unit",
                       fixed_effects=["unit", "t", "site"], clusters=["unit", "t"], target_rows=1500)  # fmt: skip


KW = dict(log_every=1e9, record=False, tol=1e-12, beta_tol=None, adaptive_tol=False, fe_tol=1e-13, iter_tol=1e-13)


def _both(ds, tmp_path, fml, family="poisson", **kw):
    a = dfeols.fit_glm(ds, fml, family, workdir=tmp_path / "rows", **KW, **kw)
    b = dfeols.fit_glm(ds, fml, family, workdir=tmp_path / "cells", cells=True, **KW, **kw)
    return a, b


def _same(a, b, rtol=1e-7):
    assert a.N == b.N and a.coefnames == b.coefnames
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=rtol, atol=1e-10)
    oa, ob = a.outcomes[next(iter(a.outcomes))], b.outcomes[next(iter(b.outcomes))]
    assert set(oa["vcov"]) == set(ob["vcov"])
    for t in oa["vcov"]:
        np.testing.assert_allclose(b.vcov(type=t), a.vcov(type=t), rtol=rtol * 10, atol=1e-14)
        assert oa["vcov"][t][1] == ob["vcov"][t][1], t
    ga, gb = a.options["glm"], b.options["glm"]
    assert ga["separated_rows"] == gb["separated_rows"]
    np.testing.assert_allclose(gb["deviance"], ga["deviance"], rtol=1e-9)
    if ga["log_lik"] is not None:
        np.testing.assert_allclose(gb["log_lik"], ga["log_lik"], rtol=1e-10)
    assert a.N_dropped == b.N_dropped
    assert gb["cells"]["cells"] < gb["cells"]["rows"]


@pytest.mark.parametrize(
    "fml,kw",
    [
        ("y ~ treat + x2 + i(age) | unit + t", dict(cluster="unit", vcov=VC)),
        ("y ~ treat + x2 | unit + t + site", dict(cluster="unit+t", vcov=["CRV1", "hetero"])),
        ("y ~ treat + x2 | unit + t", dict(cluster="t", vcov=VC, weights="wt")),
        ("y ~ treat + x2 + i(age) | unit + site", dict(cluster="unit", vcov=VC, crossing_fe="sparse")),
        ("y ~ treat + x2", dict(vcov=["hetero", "iid"], subset="t > 0")),
    ],
)
def test_poisson_cells_equal_rows(ds, tmp_path, fml, kw):
    a, b = _both(ds, tmp_path, fml, **kw)
    assert a.options["glm"]["separated_rows"] > 0 or "|" not in fml
    _same(a, b)


@pytest.mark.parametrize("kw", [dict(cluster="unit", vcov=VC), dict(cluster="unit", vcov=VC, weights="wt")])
def test_cloglog_cells_equal_rows(ds, tmp_path, kw):
    a, b = _both(ds, tmp_path, "ev ~ treat + x2 | unit + t", "cloglog", **kw)
    assert a.options["glm"]["separated_rows"] > 0
    # both converge to the same deviance (13 digits); cloglog's is flat there, so b agrees to
    # its convergence error, as in test_glm's comparison with fixest
    _same(a, b, rtol=1e-6)


def test_singletons_count_rows(ds, tmp_path):
    """site 50-52 have one row each and are dropped; site 60 is one cell of several rows and
    is kept, as on the rows."""
    a, b = _both(ds, tmp_path, "y ~ treat | site", vcov="iid", separation=True)
    _same(a, b)
    a, b = _both(ds, tmp_path / "k", "y ~ treat | site", vcov="iid", separation=True, drop_singletons=False)
    _same(a, b)


def test_fixef_and_record(ds, tmp_path):
    a, b = _both(ds, tmp_path, "y ~ treat + x2 | unit + t", cluster="unit", fixef=True)
    _same(a, b)
    for fe in ("unit", "t"):
        ta, tb = (r.fixef_table(fe).sort(fe_column(fe)) for r in (a, b))
        assert ta[fe_column(fe)].to_list() == tb[fe_column(fe)].to_list()
        np.testing.assert_allclose(tb["value"].to_numpy(), ta["value"].to_numpy(), rtol=1e-6, atol=1e-8)
    r = dfeols.fit_glm(ds, "y ~ treat + x2 | unit + t", "poisson", cluster="unit", cells=True, weights="wt",
                       workdir=tmp_path / "rec", log_every=1e9)  # fmt: skip
    assert "cells=True" in r.run["call"] and "weights='wt'" in r.run["call"]
    rec = r.to_estimation()
    issues = [i for i in estimation.validate(rec) if i.level != "info"]
    assert not issues, "\n".join(map(str, issues))
    assert rec["metrics"]["nobs"] == r.N and "cells" in rec["structures"]["numerics"]["algorithm"]


@pytest.mark.parametrize("kw", [dict(cluster="unit"), dict(cluster="t", weights="wt", subset="t > 0")])
def test_predict_equals_rows(ds, tmp_path, kw):
    """predict= with cells=True: each estimation row gets its cell's xb, d, eta and mu and its own
    y - mu; the same rows and values as the row fit's predictions (separated rows left out)."""
    out = {}
    for cells in (False, True):
        pdir = tmp_path / f"p{cells}"
        dfeols.fit_glm(ds, "y ~ treat + x2 + i(age) | unit + t", "poisson", cells=cells, predict=str(pdir),
                       predict_keep=["__row", "unit", "y"], workdir=tmp_path / str(cells), **KW, **kw)  # fmt: skip
        out[cells] = pl.read_parquet(pdir / "*.parquet").sort("unit", "__row")
    a, b = out[False], out[True]
    assert a.height == b.height and a["unit"].to_list() == b["unit"].to_list()
    assert a["__row"].to_list() == b["__row"].to_list()
    for c in ("xb", "d", "eta", "mu", "resid"):
        np.testing.assert_allclose(b[c].to_numpy(), a[c].to_numpy(), rtol=1e-7, atol=1e-9, err_msg=c)
    np.testing.assert_allclose(b["resid"].to_numpy(), (b["y"] - b["mu"]).to_numpy(), rtol=0, atol=1e-12)
