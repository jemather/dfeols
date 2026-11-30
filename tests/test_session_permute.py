"""Sessions: permutation inference (Session.permute), placebo dates (Session.placebo) and
negative-control calibration (Session.calibrate). Each draw's placebo coefficient and t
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
from dfeols.calibrate import empirical_null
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
    z = np.random.default_rng(seed + 100).normal(size=(3, len(u)))  # negative-control outcomes
    return pl.DataFrame(
        {"unit": u, "t": t, "region": u % 3, "d": d, "x": x, "y": y, "z1": z[0], "z2": z[1], "z3": z[2]}
    )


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


# ------------------------------------------------------------- attribute permutation


def _match_data(seed=0):
    """Umpires and pitchers with races; the treatment is the race match (Parsons et al. 2011)."""
    rng = np.random.default_rng(seed)
    nu, npi, n = 30, 40, 3000
    ur = rng.integers(1, 4, nu)
    pr = rng.integers(1, 4, npi)
    um = rng.integers(0, nu, n)
    pi = rng.integers(0, npi, n)
    upm = (ur[um] == pr[pi]).astype(float)
    x = rng.normal(size=n)
    y = 0.2 * upm + 0.3 * x + rng.normal(size=nu)[um] + rng.normal(size=npi)[pi] + rng.normal(size=n)
    return pl.DataFrame(
        {
            "umpire": um,
            "pitcher": pi,
            "ump_race": ur[um],
            "pitcher_race": pr[pi],
            "upm": upm,
            "x": x,
            "y": y,
            "c": np.arange(n) % 4,  # a factor: the model's stored formula has i() expanded
        }
    )


def test_attribute_permutation(tmp_path):
    data = _match_data()
    ds = dfeols.prep(
        data,
        shard_dir=tmp_path / "shards",
        partition="umpire",
        fixed_effects=["umpire", "pitcher"],
        clusters=["umpire"],
        target_rows=500,
    )
    kw = dict(poll=0.05, progress=False, root=tmp_path / "s", demeaned=tmp_path / "dm")
    with Session.start("a", ds.root, "umpire + pitcher", ["y", "upm", "x", "c"], cluster="umpire", **kw) as s:
        m = s.fit("y ~ upm + x", cluster="umpire")
        mi = s.fit("y ~ upm + x + i(c)", vcov="hetero")
        pi = s.permute(
            mi,
            "upm",
            draws=1,
            by="umpire",
            attribute="ump_race",
            expression="ump_race == pitcher_race",
            seed=5,
        )
        p = s.permute(
            m,
            "upm",
            draws=4,
            by="umpire",
            attribute="ump_race",
            expression="ump_race == pitcher_race",
            seed=5,
            batch=3,
        )
        with pytest.raises(Exception, match="must reproduce the treatment"):
            s.permute(
                m, "upm", draws=2, by="umpire", attribute="ump_race", expression="ump_race != pitcher_race"
            )
        with pytest.raises(Exception, match="needs expression="):
            s.permute(m, "upm", draws=2, by="umpire", attribute="ump_race")
        with pytest.raises(Exception, match="varies within"):
            s.permute(
                m,
                "upm",
                draws=2,
                by="umpire",
                attribute="pitcher_race",
                expression="ump_race == pitcher_race",
            )
    assert p.attribute == "ump_race" and "ump_race == pitcher_race" in p.summary()
    units = np.sort(data["umpire"].unique().to_numpy())
    race = data.group_by("umpire").agg(pl.col("ump_race").first()).sort("umpire")["ump_race"].to_numpy()
    for k in range(4):
        dn = donors(np.zeros(len(units), np.int64), 5, range(k, k + 1))[:, 0]
        uk = (race[dn[data["umpire"].to_numpy()]] == data["pitcher_race"].to_numpy()).astype(float)
        pdf = data.with_columns(dk=pl.Series(uk)).to_pandas()
        r = pf.feols(
            "y ~ dk + x | umpire + pitcher", data=pdf, vcov={"CRV1": "umpire"}, **pyfixest_tol_kwargs(1e-13)
        )
        np.testing.assert_allclose(p.coefs["y"][k], r.coef()["dk"], rtol=1e-6)
        np.testing.assert_allclose(p.draws["y"][k], r.tstat()["dk"], rtol=1e-6)
        np.testing.assert_allclose(p.ses["y"][k], r.se()["dk"], rtol=1e-6)
        if k == 0:
            ri = pf.feols(
                "y ~ dk + x + i(c) | umpire + pitcher", data=pdf, vcov="hetero", **pyfixest_tol_kwargs(1e-13)
            )
            np.testing.assert_allclose(pi.draws["y"][0], ri.tstat()["dk"], rtol=1e-6)


# ------------------------------------------------------------- placebo dates


def test_placebo_matches_pyfixest(data, ds, tmp_path):
    with _start("pl", ds, tmp_path) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        pb = s.placebo(m, "d", unit="unit", time="t", shifts=[-2, 3, -1], batch=2)
        with pytest.raises(Exception, match="distinct nonzero"):
            s.placebo(m, "d", unit="unit", time="t", shifts=[0])
    assert pb.shifts == [-2, 3, -1] and pb.units == U
    P = data.group_by("unit", "t").agg(pl.col("d").first()).sort("unit", "t")["d"].to_numpy().reshape(U, T)
    u, t = data["unit"].to_numpy(), data["t"].to_numpy()
    for i, sh in enumerate(pb.shifts):
        dk = P[u, np.clip(t - sh, 0, T - 1)]
        pdf = data.with_columns(dk=pl.Series(dk)).to_pandas()
        r = pf.feols(
            "y ~ d + x + dk | unit + t", data=pdf, vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13)
        )
        np.testing.assert_allclose(pb.coef["y"][i], r.coef()["dk"], rtol=1e-6)
        np.testing.assert_allclose(pb.se["y"][i], r.se()["dk"], rtol=1e-6)
        assert pb.edge_cells[str(sh)] == U * abs(sh)  # balanced: |shift| times per unit past the end
    assert "shift -2" in pb.summary()
    assert len(pb.controls()) == 3


def test_placebo_refuses_gaps(data, tmp_path_factory, tmp_path):
    d2 = data.filter(~((pl.col("unit") == 0) & (pl.col("t") == 5)))  # a hole inside unit 0's path
    ds2 = dfeols.prep(
        d2,
        shard_dir=tmp_path_factory.mktemp("shards3"),
        partition="unit",
        fixed_effects=["unit", "t"],
        clusters=["unit"],
        target_rows=400,
    )
    with _start("g", ds2, tmp_path) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        with pytest.raises(Exception, match="not observed"):
            s.placebo(m, "d", unit="unit", time="t", shifts=[-1])


# ------------------------------------------------------------- calibration


def test_empirical_null_recovers_mu_tau():
    rng = np.random.default_rng(1)
    n = 4000
    se = rng.uniform(0.05, 0.2, n)
    b = 0.1 + rng.normal(size=n) * 0.3 + rng.normal(size=n) * se
    f = empirical_null(b, se)
    assert abs(f["mu"] - 0.1) < 0.03 and abs(f["tau"] - 0.3) < 0.02 and f["lr_p"] < 1e-10
    b0 = rng.normal(size=n) * se  # no systematic error
    f0 = empirical_null(b0, se)
    assert f0["tau"] < 0.02 and f0["lr_p"] > 0.01


def test_calibrate_session(data, ds, tmp_path):
    with Session.start(
        "c2",
        ds.root,
        "unit + t",
        ["y", "d", "x", "z1", "z2", "z3"],
        cluster="unit",
        poll=0.05,
        progress=False,
        root=tmp_path / "s",
        demeaned=tmp_path / "dm2",
    ) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        pb = s.placebo(m, "d", unit="unit", time="t", shifts=[-2, -3])
        with pytest.warns(UserWarning, match="negative controls"):
            c = s.calibrate(m, "d", outcomes=["z1", "z2", "z3"], placebos=pb, controls=[("ext", 0.01, 0.05)])
    assert c.n == 6 and [x[0] for x in c.controls][:3] == ["z1", "z2", "z3"]
    pdf = data.to_pandas()
    for i, z in enumerate(["z1", "z2", "z3"]):
        r = pf.feols(f"{z} ~ d + x | unit + t", data=pdf, vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13))
        np.testing.assert_allclose(c.controls[i][1], r.coef()["d"], rtol=1e-6)
        np.testing.assert_allclose(c.controls[i][2], r.se()["d"], rtol=1e-6)
    f = empirical_null([x[1] for x in c.controls], [x[2] for x in c.controls])
    assert c.mu == f["mu"] and c.tau == f["tau"]
    assert c.widened["se"] >= c.se and c.shifted["coef"] == c.coef - c.mu
    assert "calibrated" in c.summary()
    c2 = type(c).load(c.save(tmp_path / "cal.json"))
    assert c2.tau == c.tau
