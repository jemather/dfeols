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
from dfeols.calibrate import calibrate, empirical_null, joint_null
from dfeols.formula import pyfixest_tol_kwargs
from dfeols.permute import _row_values, donors, p_value, row_split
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
        {
            "rid": np.arange(len(u)),
            "unit": u,
            "t": t,
            "region": u % 3,
            "w": ((u + t) % 2).astype(float),
            "d": d,
            "x": x,
            "y": y,
            "z1": z[0],
            "z2": z[1],
            "z3": z[2],
        }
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
        with pytest.raises(Exception, match="distinct values"):
            s.permute(m, "x", draws=2)  # continuous: rows need by=
        with pytest.raises(Exception, match="needs by="):
            s.permute(m, "d", draws=2, time="t")
        with pytest.raises(Exception, match="not a regressor"):
            s.permute(m, "y", draws=2, by="unit")


# ------------------------------------------------------------- joint permutation


def test_joint_permutation_matches_pyfixest(data, ds, tmp_path):
    """d and its interactions (a created d * w, and d:i(region)) permuted together; each
    draw's terms match pyfixest with them rebuilt from the draw."""
    with _start("j", ds, tmp_path) as s:
        s.add_variable("d_w", "d * w")
        m = s.fit("y ~ d + d_w + x", cluster="unit")
        p = s.permute(
            m, "d", draws=4, by="unit", time="t", seed=7, batch=3, interactions={"d_w": "d * w"}, test="d_w"
        )
        mi = s.fit("y ~ d + d:i(region, ref=0) + x", vcov="hetero")
        q = s.permute(mi, "d", draws=3, by="unit", time="t", seed=8, batch=2)
        with pytest.raises(Exception, match="built on 'd'"):
            s.permute(m, "d", draws=2, by="unit", time="t", seed=1)
        with pytest.raises(Exception, match="must reproduce the regressor"):
            s.permute(m, "d", draws=2, by="unit", time="t", seed=1, interactions={"d_w": "d * x"})
        with pytest.raises(Exception, match="neither the treatment"):
            s.permute(m, "d", draws=2, by="unit", time="t", interactions={"d_w": "d * w"}, test="x")
    assert p.test == "d_w" and set(p.terms) == {"d", "d_w"} and "jointly with d_w" in p.summary()
    w = data["w"].to_numpy()
    for k in range(4):
        dk = _placebo(data, 7, k)
        pdf = data.with_columns(dk=pl.Series(dk), dkw=pl.Series(dk * w)).to_pandas()
        r = pf.feols(
            "y ~ dk + dkw + x | unit + t", data=pdf, vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13)
        )
        np.testing.assert_allclose(p.coefs["y"][k], r.coef()["dkw"], rtol=1e-7)
        np.testing.assert_allclose(p.draws["y"][k], r.tstat()["dkw"], rtol=1e-6)
        np.testing.assert_allclose(p.terms["d"]["draws"]["y"][k], r.tstat()["dk"], rtol=1e-6)
    obs = pf.feols(
        "y ~ d + d_w + x | unit + t",
        data=data.with_columns(d_w=pl.col("d") * pl.col("w")).to_pandas(),
        vcov={"CRV1": "unit"},
        **pyfixest_tol_kwargs(1e-13),
    )
    np.testing.assert_allclose(p.observed["y"]["stat"], obs.tstat()["d_w"], rtol=1e-6)
    inter = [o for o in q.terms if o != "d"]
    assert inter and all(o.startswith("region::") and o.endswith(":d") for o in inter)
    reg = data["region"].to_numpy()
    for k in range(3):
        dk = _placebo(data, 8, k)
        cols = {
            f"r{o.split('::')[1].split(':')[0]}": dk * (reg == int(o.split("::")[1].split(":")[0]))
            for o in inter
        }
        pdf = data.with_columns(dk=pl.Series(dk), **{c: pl.Series(v) for c, v in cols.items()}).to_pandas()
        r = pf.feols(
            f"y ~ dk + {' + '.join(cols)} + x | unit + t",
            data=pdf,
            vcov="hetero",
            **pyfixest_tol_kwargs(1e-13),
        )
        np.testing.assert_allclose(q.draws["y"][k], r.tstat()["dk"], rtol=1e-6)
        for o, c in zip(inter, cols):
            np.testing.assert_allclose(q.terms[o]["draws"]["y"][k], r.tstat()[c], rtol=1e-6)


# ------------------------------------------------------------- row permutation


def _row_placebo(data, ds, seed, k, within=None):
    """Draw k of the row permutation, built from the shards' rows as the session builds it."""
    shards = [(s["id"], pl.read_parquet(ds.shard_paths(s))) for s in ds.shards]
    vals = np.sort(data["d"].unique().to_numpy())
    keys = np.sort(data[within].unique().to_numpy()) if within else np.zeros(1, np.int64)
    counts = {}
    for sid, df in shards:
        codes = np.searchsorted(keys, df[within].to_numpy()) if within else np.zeros(df.height, int)
        sidx, inv = np.unique(codes, return_inverse=True)
        C = np.zeros((len(sidx), len(vals)), np.int64)
        np.add.at(C, (inv, np.searchsorted(vals, df["d"].to_numpy())), 1)
        counts[sid] = (sidx, C)
    a = {"values": vals, "strata_keys": keys, "counts": counts}
    pz = {"names": ["p"], "within": within, "strata_keys": keys, "values": vals, "seed": seed, "draws": [k]}
    pz["split"] = row_split(a, seed, range(k, k + 1))
    out = np.full(data.height, np.nan)
    for sid, df in shards:
        out[df["rid"].to_numpy()] = _row_values(pz, df, sid)[:, 0]
    return out


def test_row_permutation_matches_pyfixest(data, ds, tmp_path):
    assert len(ds.shards) > 3
    with _start("rows", ds, tmp_path) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        p = s.permute(m, "d", draws=4, seed=11, batch=3)
        w = s.permute(m, "d", draws=3, seed=12, batch=2, within="region", stat="coef")
    assert p.by is None and p.units == data.height and "over 2,160 rows" in p.summary()
    for k in range(4):
        dk = _row_placebo(data, ds, 11, k)
        assert dk.sum() == data["d"].sum() and not np.array_equal(dk, data["d"].to_numpy())
        r = _pf(data, dk, {"CRV1": "unit"})
        np.testing.assert_allclose(p.coefs["y"][k], r.coef()["dk"], rtol=1e-7)
        np.testing.assert_allclose(p.draws["y"][k], r.tstat()["dk"], rtol=1e-6)
    reg = data["region"].to_numpy()
    for k in range(3):
        dk = _row_placebo(data, ds, 12, k, within="region")
        for g in range(3):  # each region keeps its own treated count
            assert dk[reg == g].sum() == data["d"].to_numpy()[reg == g].sum()
        np.testing.assert_allclose(w.coefs["y"][k], _pf(data, dk, "iid").coef()["dk"], rtol=1e-7)


def test_row_split_is_uniform():
    """Every row is treated with probability (treated / rows), shard sizes and order aside,
    and pairs of rows on different shards are treated together as often as on one shard."""
    sizes = {0: 5, 3: 3, 7: 4}  # 12 rows, 5 treated
    a = {
        "values": np.array([0.0, 1.0]),
        "strata_keys": np.zeros(1, np.int64),
        "counts": {
            0: (np.array([0]), np.array([[5, 0]])),
            3: (np.array([0]), np.array([[0, 3]])),
            7: (np.array([0]), np.array([[2, 2]])),
        },
    }
    K = 6000
    split = row_split(a, 5, range(K))
    pz = {
        "names": [f"p{k}" for k in range(K)],
        "values": a["values"],
        "strata_keys": a["strata_keys"],
        "seed": 5,
        "draws": list(range(K)),
        "split": split,
    }
    D = np.vstack([_row_values(pz, pl.DataFrame({"i": np.arange(n)}), sid) for sid, n in sizes.items()])
    assert (D.sum(0) == 5).all()
    np.testing.assert_allclose(D.mean(1), 5 / 12, atol=4 * np.sqrt(5 / 12 * 7 / 12 / K))
    both = (D[:, None, :] * D[None, :, :]).mean(2)[~np.eye(12, dtype=bool)]
    np.testing.assert_allclose(both, 5 / 12 * 4 / 11, atol=4 * np.sqrt(0.15 * 0.85 / K))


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


def _with_adopt(data):
    """The fixture's adoption time per unit (never: far off, beyond any shift), the treatment's
    formula's input."""
    first = data.filter(pl.col("d") == 1).group_by("unit").agg(pl.col("t").min().alias("adopt"))
    return data.join(first, on="unit", how="left").with_columns(pl.col("adopt").fill_null(10_000))


def test_placebo_expression_matches_paths_and_gaps(data, tmp_path_factory, tmp_path):
    da = _with_adopt(data)
    # a hole inside unit 0's path (and unit 5's), which the path version refuses
    gaps = da.filter(
        ~(((pl.col("unit") == 0) & (pl.col("t") == 5)) | ((pl.col("unit") == 5) & (pl.col("t") == 8)))
    )
    shifts = [-2, -1, 3]
    for name, df in (("bal", da), ("gap", gaps)):
        ds2 = dfeols.prep(
            df,
            shard_dir=tmp_path_factory.mktemp(f"shards_{name}"),
            partition="unit",
            fixed_effects=["unit", "t"],
            clusters=["unit"],
            target_rows=400,
        )
        with _start(f"e{name}", ds2, tmp_path / name) as s:
            m = s.fit("y ~ d + x", cluster="unit")
            pe = s.placebo(m, "d", unit="unit", time="t", shifts=shifts, expression="t >= adopt")
            with pytest.raises(Exception, match="reproduce"):
                s.placebo(m, "d", unit="unit", time="t", shifts=[-1], expression="t >= adopt + 1")
            with pytest.raises(Exception, match="time column"):
                s.placebo(m, "d", unit="unit", time="t", shifts=[-1], expression="adopt < 99")
            if name == "bal":  # the formula and the paths agree on a balanced panel
                pp = s.placebo(m, "d", unit="unit", time="t", shifts=shifts)
                np.testing.assert_allclose(pe.coef["y"], pp.coef["y"], rtol=1e-10)
                np.testing.assert_allclose(pe.se["y"], pp.se["y"], rtol=1e-10)
        assert pe.expression == "t >= adopt" and "t >= adopt at t - shift" in pe.summary()
        assert pe.edge_cells == {}
        t_, a_ = df["t"].to_numpy(), df["adopt"].to_numpy()
        for i, sh in enumerate(shifts):
            pdf = df.with_columns(dk=pl.Series((t_ - sh >= a_).astype(float))).to_pandas()
            r = pf.feols(
                "y ~ d + x + dk | unit + t", data=pdf, vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13)
            )
            np.testing.assert_allclose(pe.coef["y"][i], r.coef()["dk"], rtol=1e-6)
            np.testing.assert_allclose(pe.se["y"][i], r.se()["dk"], rtol=1e-6)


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


def test_calibrate_headline_and_bias_warning():
    rng = np.random.default_rng(3)
    se = np.full(30, 0.01)
    biased = [(f"z{i}", 0.05 + 0.02 * rng.normal() + 0.01 * rng.normal(), 0.01) for i in range(30)]
    c = calibrate(0.07, 0.01, biased)  # default: shifted headline, no warning
    assert c.headline == "shifted" and c.calibrated is c.shifted and c.mu_biased
    assert "biased on average" in c.summary()
    np.testing.assert_allclose(c.mu_z, c.mu / c.mu_se)
    with pytest.warns(UserWarning, match="biased on average"):
        w = calibrate(0.07, 0.01, biased, shift=False)
    assert w.headline == "widened" and w.calibrated is w.widened
    centred = [(f"z{i}", 0.02 * rng.normal() + 0.01 * rng.normal(), s) for i, s in enumerate(se)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u = calibrate(0.07, 0.01, centred, shift=False)
    assert not u.mu_biased and "biased on average" not in u.summary()


def test_calibrate_flags_near_copies():
    rng = np.random.default_rng(5)
    # 40 placebo-date draws on the same units: their estimates barely move, their SEs are ~0.05
    copies = [(f"F{i}", 0.3 + 0.01 * rng.normal(), 0.047) for i in range(40)]
    with pytest.warns(UserWarning, match="look like draws on the same data"):
        c = calibrate(-0.79, 0.17, copies)
    assert c.near_copies and "worth about one control" in c.summary()
    indep = [(f"z{i}", 0.3 + 0.047 * rng.normal(), 0.047) for i in range(40)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u = calibrate(-0.79, 0.17, indep)
    assert not u.near_copies and "worth about one control" not in u.summary()
    few = copies[:5]  # too few to judge
    with pytest.warns(UserWarning, match="poorly determined"):
        assert not calibrate(-0.79, 0.17, few).near_copies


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
            with pytest.warns(UserWarning, match="taken as independent"):
                c = s.calibrate(
                    m, "d", outcomes=["z1", "z2", "z3"], placebos=pb, controls=[("ext", 0.01, 0.05)]
                )
    assert c.n == 6 and [x[0] for x in c.controls][:3] == ["z1", "z2", "z3"]
    pdf = data.to_pandas()
    for i, z in enumerate(["z1", "z2", "z3"]):
        r = pf.feols(f"{z} ~ d + x | unit + t", data=pdf, vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13))
        np.testing.assert_allclose(c.controls[i][1], r.coef()["d"], rtol=1e-6)
        np.testing.assert_allclose(c.controls[i][2], r.se()["d"], rtol=1e-6)
    assert c.joint == 5  # the outcomes and the placebo dates; "ext" is a number
    assert c.widened["se"] >= c.se and c.shifted["coef"] == c.coef - c.mu
    assert c.headline == "shifted" and c.calibrated is c.shifted
    assert "a sensitivity analysis" in c.summary() and "carries the controls' bias" in c.summary()
    assert "only adds spread" in c.summary() and "caveat:" in c.summary()
    c2 = type(c).load(c.save(tmp_path / "cal.json"))
    assert c2.tau == c.tau


def test_placebo_note_points_to_did2s():
    from dfeols.permute import Placebo

    def pb(coefs):
        return Placebo(
            model="m",
            treatment="D",
            shifts=[-1, -2],
            unit="u",
            time="t",
            vcov="CRV1",
            observed={"y": {"coef": -0.8, "se": 0.17}},
            coef={"y": coefs},
            se={"y": [0.05, 0.06]},
            edge_cells={},
            rows=100,
            units=10,
        )

    s = pb([0.23, 0.33]).summary()
    assert "largest |t| 5.5" in s and "dfeols.did2s" in s
    assert "note:" not in pb([0.05, -0.06]).summary()


def test_influence_gives_crv1_and_cross_covariances(data, ds, tmp_path, tmp_path_factory):
    """A session fit's per-cluster influence: its cross product is the fit's CRV1 vcov, and
    across outcomes the CRV1 covariance of their estimates (var(b1 - b2) is the CRV1 variance
    of the regression of z1 - z2). The same estimate on the data prepared again (other cluster
    codes) is matched by the cluster's values."""
    d2 = data.with_columns(zd=pl.col("z1") - pl.col("z2"))
    ds2 = dfeols.prep(
        d2.sort("unit", descending=True),
        shard_dir=tmp_path_factory.mktemp("shards_rev"),
        partition="unit",
        fixed_effects=["unit", "t"],
        clusters=["unit"],
        target_rows=700,
    )
    kw = dict(cluster="unit", poll=0.05, progress=False, root=tmp_path / "s")
    with Session.start(
        "i1", ds.root, "unit + t", ["y", "d", "x", "z1", "z2"], demeaned=tmp_path / "a", **kw
    ) as s:
        m = s.fit("y ~ d + x", cluster="unit")
        z = s.fit("z1 + z2 ~ d + x", cluster="unit")
        pb = s.placebo(m, "d", unit="unit", time="t", shifts=[-2, -3])
    with Session.start(
        "i2", ds2.root, "unit + t", ["y", "d", "x", "zd"], demeaned=tmp_path / "b", **kw
    ) as s2:
        m2 = s2.fit("y ~ d + x", cluster="unit")
        zd = s2.fit("zd ~ d + x", cluster="unit")
    I = m.influence()
    np.testing.assert_allclose(I.psi["y"].T @ I.psi["y"], m.vcov(), rtol=1e-10)
    Iz = z.influence()
    a, b = Iz.column("d", "z1"), Iz.column("d", "z2")
    v_diff = float((a - b) @ (a - b))
    np.testing.assert_allclose(v_diff, zd.vcov()[0, 0], rtol=1e-8)
    Ip = pb.influences()
    np.testing.assert_allclose(np.sqrt((Ip.psi["y"] ** 2).sum(0)), pb.se["y"], rtol=1e-10)
    # m2 is m on the data prepared again: across datasets, matched by the unit's values
    from dfeols import influence as inf

    P, have = inf.align([I, m2.influence()], [I.column("d"), m2.influence().column("d")])
    assert all(have) and P.shape[0] == U
    np.testing.assert_allclose(P[:, 0], P[:, 1], rtol=1e-8, atol=1e-14)


def test_joint_null_counts_near_copies_once():
    """Controls with equicorrelated noise (rho 0.9, as placebo dates on the same units): mu's
    SE from their covariance matches mu's spread over draws, where the independent fit's is
    far too small; with independent noise the two agree."""
    rng = np.random.default_rng(11)
    n, se, reps = 40, 0.05, 2000
    for rho in (0.9, 0.0):
        C = se**2 * (rho * np.ones((n, n)) + (1 - rho) * np.eye(n))
        L = np.linalg.cholesky(C)
        mus, ses, ind = [], [], []
        for _ in range(reps):
            b = 0.02 + L @ rng.normal(size=n)
            f = joint_null(b, C)
            mus.append(f["mu"])
            ses.append(f["mu_se"])
            ind.append(empirical_null(b, np.full(n, se))["mu_se"])
        sd = np.std(mus)
        assert abs(np.mean(mus) - 0.02) < 4 * sd / np.sqrt(reps)
        assert 0.85 < np.median(ses) / sd < 1.2, (rho, np.median(ses), sd)
        if rho:
            assert np.median(ind) / sd < 0.25  # the independent fit: about 1/sqrt(n rho)
        cover = np.mean(np.abs(np.array(mus) - 0.02) <= 1.96 * np.array(ses))
        assert cover > 0.9


def test_calibrate_cov_shifts_variance():
    """The shifted version's variance: se^2 + tau^2 + se(mu)^2 - 2 cov(b, mu)."""
    n, se = 30, 0.05
    C = se**2 * (0.8 * np.ones((n, n)) + 0.2 * np.eye(n))
    rng = np.random.default_rng(2)
    b = 0.01 + np.linalg.cholesky(C) @ rng.normal(size=n)
    ctl = [(f"F{i}", float(x), se) for i, x in enumerate(b)]
    ct = np.full(n, 0.5 * se * 0.04)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = calibrate(0.1, 0.04, ctl, cov=C, cov_treatment=ct)
    f = joint_null(b, C)
    assert c.mu == f["mu"] and c.mu_se == f["mu_se"] and c.joint == n and not c.near_copies
    want = np.sqrt(0.04**2 + f["tau"] ** 2 + f["mu_se"] ** 2 - 2 * float(f["w"] @ ct))
    np.testing.assert_allclose(c.shifted["se"], want)
    assert "from their clusters' scores" in c.summary() and "worth about one control" not in c.summary()
    # without cov: independent, the shifted se still adds mu's se
    with pytest.warns(UserWarning, match="look like draws on the same data"):
        u = calibrate(0.1, 0.04, ctl)
    np.testing.assert_allclose(u.shifted["se"], np.sqrt(0.04**2 + u.tau**2 + u.mu_se**2))


# ------------------------------------------------------------- IV: a permuted instrument


@pytest.fixture(scope="module")
def ivdata(data):
    """d instruments an endogenous e (shares an error with y); w is an exogenous 0/1 regressor."""
    rng = np.random.default_rng(42)
    v = rng.normal(size=data.height)
    e = 0.8 * data["d"].to_numpy() + v + 0.3 * data["x"].to_numpy()
    y = 0.4 * e + 0.5 * data["x"].to_numpy() + 0.2 * data["w"].to_numpy() + 0.7 * v + rng.normal(size=data.height)
    return data.with_columns(e=pl.Series(e), y=pl.Series(y))


@pytest.fixture(scope="module")
def ivds(ivdata, tmp_path_factory):
    return dfeols.prep(ivdata, shard_dir=tmp_path_factory.mktemp("ivshards"), partition="unit",
                       fixed_effects=["unit", "t"], clusters=["unit"], target_rows=400)  # fmt: skip


def _iv_start(name, ds, tmp_path):
    return Session.start(name, ds.root, "unit + t", ["y", "e", "d", "x", "w"], cluster="unit", poll=0.05,
                         progress=False, root=tmp_path / "s", demeaned=tmp_path / "dm")  # fmt: skip


@pytest.mark.parametrize("vcov", ["CRV1", "hetero"])
def test_iv_instrument_permutation_matches_pyfixest(ivdata, ivds, tmp_path, vcov):
    """Permuting the instrument d: each draw refits 2SLS with the placebo instrument; the test is
    on the endogenous regressor e (the default with one), as pyfixest's IV on that draw's data."""
    pv = {"CRV1": "unit"} if vcov == "CRV1" else "hetero"
    with _iv_start("iv", ivds, tmp_path) as s:
        m = s.fit("y ~ x | e ~ d", cluster="unit", vcov=vcov)
        p = s.permute(m, "d", draws=4, by="unit", time="t", seed=5, batch=3)
    assert p.test == "e" and p.vcov == vcov
    for k in range(4):
        pdf = ivdata.with_columns(dk=pl.Series(_placebo(ivdata, 5, k))).to_pandas()
        r = pf.feols("y ~ x | unit + t | e ~ dk", data=pdf, vcov=pv, **pyfixest_tol_kwargs(1e-13))
        np.testing.assert_allclose(p.coefs["y"][k], r.coef()["e"], rtol=1e-6)
        np.testing.assert_allclose(p.draws["y"][k], r.tstat()["e"], rtol=1e-5)
    pdf = ivdata.to_pandas()
    obs = pf.feols("y ~ x | unit + t | e ~ d", data=pdf, vcov=pv, **pyfixest_tol_kwargs(1e-13))
    np.testing.assert_allclose(p.observed["y"]["stat"], obs.tstat()["e"], rtol=1e-5)
    assert p.p_value["y"] == p_value(np.array(p.draws["y"]), p.observed["y"]["stat"])


def test_iv_liml_and_exogenous_permutation(ivdata, ivds, tmp_path):
    """LIML: draws equal dfeols.fit(estimator="liml") on the draw's data. An exogenous regressor
    of an IV model (w) permuted: tested on its own coefficient, as for OLS, e reported too."""
    with _iv_start("ivl", ivds, tmp_path) as s:
        m = s.fit("y ~ x + w | e ~ d", cluster="unit", estimator="liml")
        p = s.permute(m, "d", draws=3, by="unit", time="t", seed=9, batch=2)
        m2 = s.fit("y ~ x + w | e ~ d", cluster="unit")
        q = s.permute(m2, "w", draws=3, by="unit", time="t", seed=4, batch=3)
        with pytest.raises(Exception, match="endogenous"):
            s.permute(m2, "e", draws=2, by="unit", time="t")
        with pytest.raises(Exception, match="endogenous"):
            s.placebo(m2, "e", unit="unit", time="t", shifts=[-1])
    for k in range(3):
        dk = ivdata.with_columns(dk=pl.Series(_placebo(ivdata, 9, k)))
        dsk = dfeols.prep(dk, shard_dir=tmp_path / f"sh{k}", partition="unit", fixed_effects=["unit", "t"],
                          clusters=["unit"], target_rows=400)  # fmt: skip
        r = dfeols.fit(dsk, "y ~ x + w | unit + t | e ~ dk", cluster="unit", estimator="liml",
                       workdir=str(tmp_path / f"f{k}"), log_every=1e9, record=False, fe_tol=1e-13)  # fmt: skip
        j = r.coefnames.index("e")
        np.testing.assert_allclose(p.coefs["y"][k], r.coef()[j], rtol=1e-6)
        np.testing.assert_allclose(p.draws["y"][k], r.coef()[j] / np.sqrt(r.vcov()[j, j]), rtol=1e-5)
    # w's path permuted by unit: its draws as pyfixest's IV with that draw's w
    units = np.sort(ivdata["unit"].unique().to_numpy())
    dn = donors(np.zeros(len(units), np.int64), 4, range(3))
    P = ivdata.group_by("unit", "t").agg(pl.col("w").first()).sort("unit", "t")["w"].to_numpy().reshape(len(units), T)
    assert q.test == "w"
    for k in range(3):
        wk = P[dn[ivdata["unit"].to_numpy(), k], ivdata["t"].to_numpy()]
        pdf = ivdata.with_columns(wk=pl.Series(wk)).to_pandas()
        r = pf.feols("y ~ x + wk | unit + t | e ~ d", data=pdf, vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13))
        np.testing.assert_allclose(q.coefs["y"][k], r.coef()["wk"], rtol=1e-6)
        np.testing.assert_allclose(q.draws["y"][k], r.tstat()["wk"], rtol=1e-5)


@pytest.mark.parametrize("estimator", ["2sls", "liml"])
def test_iv_placebo_matches(ivdata, ivds, tmp_path, estimator):
    """Placebo dates of an IV model: the instrument d's lead is one more exogenous regressor,
    the real d instrumenting e; its coefficient and CRV1 SE equal pyfixest's IV with the lead
    built in memory (LIML: fit(estimator="liml") on that data). The observed estimate is e's;
    each shift's per-cluster influence reproduces its SE. A shifted exogenous regressor (w)
    likewise, its own estimate observed."""
    with _iv_start("ivp", ivds, tmp_path) as s:
        m = s.fit("y ~ x + w | e ~ d", cluster="unit", estimator=estimator)
        pb = s.placebo(m, "d", unit="unit", time="t", shifts=[-2, -1], batch=1)
        pw = s.placebo(m, "w", unit="unit", time="t", shifts=[-1], batch=1) if estimator == "2sls" else None
    j = m.coefnames.index("e")
    assert pb.estimate == "e" and pb.observed["y"]["coef"] == pytest.approx(float(m.coef()[j]))
    assert "y: e " in pb.summary()
    u, t = ivdata["unit"].to_numpy(), ivdata["t"].to_numpy()
    f = "y ~ x + w + lead | unit + t | e ~ d"
    for col, res_ in [("d", pb)] + ([("w", pw)] if pw else []):
        P = ivdata.group_by("unit", "t").agg(pl.col(col).first()).sort("unit", "t")[col].to_numpy().reshape(U, T)
        for i, sh in enumerate(res_.shifts):
            lead = P[u, np.clip(t - sh, 0, T - 1)]
            dk = ivdata.with_columns(lead=pl.Series(lead))
            if estimator == "2sls":
                r = pf.feols(f, data=dk.to_pandas(), vcov={"CRV1": "unit"}, **pyfixest_tol_kwargs(1e-13))
                b, se = r.coef()["lead"], r.se()["lead"]
            else:
                dsk = dfeols.prep(dk, shard_dir=tmp_path / f"sh{i}", partition="unit", fixed_effects=["unit", "t"],
                                  clusters=["unit"], target_rows=400)  # fmt: skip
                r = dfeols.fit(dsk, "y ~ x + w + lead | unit + t | e ~ d", cluster="unit", estimator="liml",
                               workdir=str(tmp_path / f"f{i}"), log_every=1e9, record=False, fe_tol=1e-13)  # fmt: skip
                jl = r.coefnames.index("lead")
                b, se = r.coef()[jl], np.sqrt(r.vcov()[jl, jl])
            np.testing.assert_allclose(res_.coef["y"][i], b, rtol=1e-6)
            np.testing.assert_allclose(res_.se["y"][i], se, rtol=1e-6)
    Ip = pb.influences()
    np.testing.assert_allclose(np.sqrt((Ip.psi["y"] ** 2).sum(0)), pb.se["y"], rtol=1e-10)
    if pw:
        assert pw.observed["y"]["coef"] == pytest.approx(float(m.coef()[m.coefnames.index("w")]))
