"""fit(cells=True, vcov="hetero") (Decisions 2026-12-28): HC1 on the cells. When every regressor is
constant within them (treatment and covariates at the unit x period level, rows below it),
each cell's sums of w^2 d and w^2 d d' (d: the row's deviation from the cell mean) and of w^2
give sum_i w_i^2 e_i^2, with no pass over the rows; when one varies, one pass over the rows
nets each of the FEs by its cell's FE part. Either way HC1 equals the row path's: OLS and IV,
weights, cells merged across shards (no FE nested in the partition), alongside one- and
two-way CRV1."""

import warnings

import numpy as np
import polars as pl
import pytest

import dfeols

warnings.filterwarnings("ignore")


def _panel(seed=5, n_units=200, periods=6):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        for t in range(periods):
            rows += [(u, t)] * int(rng.integers(1, 7))
    unit, t = (np.array(v) for v in zip(*rows))
    n = len(unit)
    ut = unit * periods + t
    cell = lambda v: v[ut]  # a value per unit x period
    k = n_units * periods
    treat = cell((rng.uniform(size=k) < 0.4).astype(float))
    xc = cell(rng.normal(size=k))
    z = cell(rng.normal(size=k))
    d = 0.6 * z + 0.3 * xc + cell(rng.normal(size=k))
    region = unit % 9
    rt = region * periods + t
    kr = 9 * periods  # and per region x period, for cells keyed by it
    tr, xr, zr = ((rng.uniform(size=kr) < 0.5).astype(float)[rt], rng.normal(size=kr)[rt], rng.normal(size=kr)[rt])
    dr = 0.7 * zr + 0.3 * xr + rng.normal(size=kr)[rt]
    y = (0.5 * treat + 0.2 * xc + 0.4 * d + 0.3 * tr + 0.2 * xr + 0.5 * dr + rng.normal(size=n) * (1 + treat)
         + 0.3 * rng.normal(size=n_units)[unit])  # fmt: skip
    return pl.DataFrame({"unit": unit, "t": t, "region": region, "rt": rt, "treat": treat, "xc": xc, "z": z,
                         "d": d, "tr": tr, "xr": xr, "zr": zr, "dr": dr, "y": y, "y2": y + rng.normal(size=n),
                         "wt": rng.choice([0.5, 1.0, 2.0], n)})  # fmt: skip


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return dfeols.prep(_panel(), shard_dir=tmp_path_factory.mktemp("sh"), partition="unit",
                       fixed_effects=["unit", "t", "region", "rt"], clusters=["unit", "t", "region"],
                       target_rows=1500)  # fmt: skip


@pytest.mark.parametrize(
    "f, kw",
    [
        ("y ~ treat + xc | unit + t", dict(cluster="unit")),
        ("y + y2 ~ treat + xc | unit + t", dict(cluster="unit+t", weights="wt")),
        ("y ~ tr + xr | region + t", dict(cluster="region")),  # no FE nested: cells merged across shards
        ("y ~ tr + xr | region + t", dict(cluster="region+t", weights="wt")),
        ("y ~ xc | unit + t | d ~ z", dict(cluster="unit")),
        ("y ~ xr | region + t | dr ~ zr", dict(cluster="region", estimator="liml", weights="wt")),
    ],
)
def test_hc1_on_cells_equals_rows(ds, f, kw):
    opts = dict(vcov=["hetero", "CRV1", "iid"], log_every=1e9, record=False, iter_tol=1e-13, fe_tol=1e-13, **kw)
    a = dfeols.fit(ds, f, cells=True, **opts)
    b = dfeols.fit(ds, f, **opts)
    assert a.options["cells_solve"]["hc1"] == ("rows" if "wt |" in f or "~ wt" in f else "cells")
    assert a.options["crossing_fe"] == "cells" and a.options["cells_solve"]["cells"] < a.N / 2
    assert a.N == b.N and a.coefnames == b.coefnames
    for y in a.outcomes:
        np.testing.assert_allclose(a.coef(y), b.coef(y), rtol=1e-9, atol=1e-12)
        for v in ("hetero", "CRV1", "iid"):
            np.testing.assert_allclose(a.vcov(y, v), b.vcov(y, v), rtol=1e-8, atol=1e-15)
            assert a.outcomes[y]["vcov"][v][1] == b.outcomes[y]["vcov"][v][1]
    if b.iv:
        for ea, eb in zip(a.iv["first_stage"]["per_endogenous"], b.iv["first_stage"]["per_endogenous"]):
            for sa, sb in zip(ea["f_stat"], eb["f_stat"]):
                assert sa["name"] == sb["name"]
                np.testing.assert_allclose(sa["statistic"], sb["statistic"], rtol=1e-8)


@pytest.mark.parametrize(
    "f, kw",
    [
        ("y ~ treat + wt | unit + t", dict(cluster="unit")),  # wt varies within unit x t cells
        ("y ~ treat + wt | region + t", dict(cluster="region", weights="wt")),  # cells merged across shards
        ("y + y2 ~ xc + wt | unit + t", dict(cluster="unit+t")),
        ("y ~ wt | unit + t | d ~ z", dict(cluster="unit", estimator="liml")),
        ("y ~ xr | region + t | dr ~ wt", dict(cluster="region")),  # the instrument varies
    ],
)
def test_hc1_rows_pass_when_a_regressor_varies(ds, f, kw):
    """A regressor varying within the cells: HC1 takes one pass over the rows, each netted of
    the FEs by its cell's FE part, and equals the row path's."""
    test_hc1_on_cells_equals_rows(ds, f, kw)


def test_every_regressor_absorbed(ds):
    """CRV1 on the cells with every regressor collinear with the FEs (k = 0) no longer fails."""
    a = dfeols.fit(ds, "y ~ tr | rt", cluster="region", cells=True, log_every=1e9, record=False)
    b = dfeols.fit(ds, "y ~ tr | rt", cluster="region", log_every=1e9, record=False)
    assert a.coefnames == b.coefnames == [] and a.collinear == b.collinear == ["tr"] and a.N == b.N
