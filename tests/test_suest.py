"""dfeols.suest: joint CRV1 covariance of separately fitted models from fit(scores=True).

1. Two OLS equations fitted separately, then suest, equal the same two equations in one
   stack (the sandwich, net of each fit's small-sample factor).
2. Each diagonal block is the fit's own CRV1 vcov; scores=True leaves the fit unchanged,
   with the cluster nested in the partition (its score sums kept on purpose) or crossing it.
3. OLS + just-identified IV with absorbed FEs: the joint V equals a numpy sandwich of the
   influence functions; the delta-method SE of a product matches a cluster bootstrap.
4. Fits on different prepared data and overlapping rows (clusters missing from one fit)
   are matched by the cluster's values.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from simdata import sim_panel

warnings.filterwarnings("ignore")


def _prep(df, path, partition, fes, clusters):
    return dfeols.prep(df, shard_dir=path, partition=partition, fixed_effects=fes, clusters=clusters,
                       target_rows=2000)  # fmt: skip


@pytest.fixture(scope="module")
def panel():
    d = sim_panel(seed=3, missing=0.0)
    rng = np.random.default_rng(7)
    n = d.height
    d = d.sort("spell", "week").with_columns(lfeat=pl.col("feat").shift(1).over("spell"))
    risk = (rng.uniform(size=n) < 0.8).astype(np.int64)
    unf = 0.02 - 0.03 * d["feat"].to_numpy() + rng.normal(0, 0.1, n)
    return d.with_columns(risk=pl.Series(risk), unf=pl.Series(unf))


def test_two_ols_equal_stack(panel, tmp_path):
    eqs = [
        dfeols.Equation(1, y="eng", x={"x": "feat", "p": "posts"}, fe=["spell", "week"]),
        dfeols.Equation(
            2, y="unf", x={"x": "lfeat", "p": "posts"}, fe=["id_f", "id_a", "week"], rows=pl.col("risk") == 1
        ),  # fmt: skip
    ]
    st = dfeols.stack(panel, eqs, partition="id_f", keep=["id_a"])
    sdf = st.frame.collect()
    sds = _prep(sdf, tmp_path / "st", "id_f", st.fixed_effects, ["id_a"])
    rs = dfeols.fit(sds, st.formula("x + p"), cluster="id_a", scores=True, log_every=1e9)

    ds = _prep(panel, tmp_path / "sh", "id_f", ["spell", "week", "id_f", "id_a"], ["id_a"])
    kw = dict(cluster="id_a", scores=True, log_every=1e9)
    r1 = dfeols.fit(ds, "eng ~ feat + posts | spell + week", workdir=str(tmp_path / "r1"), **kw)
    r2 = dfeols.fit(ds, "unf ~ lfeat + posts | id_f + id_a + week", subset="risk == 1",
                    workdir=str(tmp_path / "r2"), **kw)  # fmt: skip
    s = dfeols.suest([r1, r2], labels=["a", "b"], cluster="id_a")
    assert s.coefnames == ["a:feat", "a:posts", "b:lfeat", "b:posts"]

    # the stack's coefficients in suest's order: x then p, equation 1 then 2
    ix = np.concatenate([st.coef_index(rs.coefnames, role, k) for k in (1, 2) for role in ("x", "p")])
    np.testing.assert_allclose(s.coef, rs.coef()[ix], rtol=1e-8)
    # the same sandwich: each block net of its fits' small-sample factors
    c = np.repeat([f["factor"] for f in s.fits], [f["k"] for f in s.fits])
    Vs = rs.vcov()[np.ix_(ix, ix)] / rs.influence().factor
    np.testing.assert_allclose(s.vcov / np.sqrt(np.outer(c, c)), Vs, rtol=1e-8, atol=1e-14)
    # and the off-diagonal block is not zero
    assert np.abs(s.block("a", "b")).max() > 1e-3 * np.abs(s.block("a")).max()


@pytest.mark.parametrize("cluster", ["id_f", "id_a"])  # nested in the partition, crossing it
def test_diagonal_blocks_are_own_vcov(panel, tmp_path, cluster):
    ds = _prep(panel, tmp_path / "sh", "id_f", ["spell", "week"], [cluster])
    f1, f2 = "eng ~ feat + posts | spell + week", "eng2 ~ feat | spell"
    plain = dfeols.fit(ds, f1, cluster=cluster, workdir=str(tmp_path / "p"), log_every=1e9)
    assert plain.influence() is None
    r1 = dfeols.fit(ds, f1, cluster=cluster, scores=True, workdir=str(tmp_path / "a"), log_every=1e9)
    r2 = dfeols.fit(ds, f2, cluster=cluster, scores=True, workdir=str(tmp_path / "b"), log_every=1e9)
    np.testing.assert_allclose(r1.coef(), plain.coef(), rtol=1e-12)
    np.testing.assert_allclose(r1.vcov(), plain.vcov(), rtol=1e-10)
    inf = r1.influence()
    assert inf.G == r1.G and len(inf.codes) == r1.G
    s = dfeols.suest([r1, r2], labels=["m1", "m2"])
    np.testing.assert_allclose(s.block("m1"), r1.vcov(), rtol=1e-10)
    np.testing.assert_allclose(s.block("m2"), r2.vcov(), rtol=1e-10)
    t = s.tidy()
    np.testing.assert_allclose(t["Std. Error"].to_numpy()[:2], np.sqrt(np.diag(r1.vcov())), rtol=1e-10)
    # lincom and wald on one fit's coefficients equal that fit's own
    lc = s.lincom({"m1:feat": 1, "m1:posts": -1})
    w = np.array([1.0, -1.0])
    assert lc["se"] == pytest.approx(np.sqrt(w @ r1.vcov() @ w), rel=1e-10)
    wd = s.wald(["m1:feat", "m2:feat"])
    assert wd["q"] == 2 and wd["p"] < 0.05


def _iv_data(G=300, seed=11):
    rng = np.random.default_rng(seed)
    rows = rng.integers(8, 25, G)
    g = np.repeat(np.arange(G), rows)
    n = len(g)
    ug = rng.normal(size=G)[g]
    z = rng.normal(size=n) + 0.3 * ug
    v = rng.normal(size=n) + 0.5 * rng.normal(size=G)[g]
    d = 0.8 * z + v + ug
    # a shock both outcomes share, with a slope on z that varies by cluster (mean zero, so z
    # stays a valid instrument): the two fits' cluster scores are correlated, which the FE
    # does not absorb
    eps = rng.normal(size=G)[g] * z + rng.normal(size=n)
    y1 = 0.5 * d + ug + eps + rng.normal(size=n) * (1 + 0.3 * np.abs(z)) + 0.6 * rng.normal(size=G)[g]
    y2 = -0.7 * d + 0.4 * v + 2 * ug + eps + rng.normal(size=n) + 0.6 * rng.normal(size=G)[g]
    return pl.DataFrame({"g": g, "z": z, "d": d, "y1": y1, "y2": y2, "row": np.arange(n)})


def _dm(x, g):
    """Demean x within groups g (codes 0..)."""
    return x - (np.bincount(g, x) / np.bincount(g))[g]


def _psi_ref(df: pl.DataFrame, iv: bool):
    """Per-cluster influence (unscaled) of y ~ d | g (OLS) or y ~ 1 | g | d ~ z (IV)."""
    g = df["g"].to_numpy()
    _, gc = np.unique(g, return_inverse=True)
    d = _dm(df["d"].to_numpy(), gc)
    y = _dm(df["y2" if iv else "y1"].to_numpy(), gc)
    z = _dm(df["z"].to_numpy(), gc) if iv else d
    b = (z @ y) / (z @ d)
    e = y - d * b
    S = np.bincount(gc, z * e)
    return dict(zip(np.unique(g).tolist(), S / (z @ d))), b


def test_ols_iv_pair_matches_numpy_and_bootstrap(tmp_path):
    df = _iv_data()
    sub = df.filter(pl.col("g") % 4 != 0)  # the IV on fewer clusters, prepped on its own
    ds = _prep(df, tmp_path / "full", "g", ["g"], ["g"])
    dsub = _prep(sub, tmp_path / "sub", "g", ["g"], ["g"])
    kw = dict(cluster="g", scores=True, log_every=1e9)
    ro = dfeols.fit(ds, "y1 ~ d | g", workdir=str(tmp_path / "o"), **kw)
    ri = dfeols.fit(dsub, "y2 ~ 1 | g | d ~ z", workdir=str(tmp_path / "i"), **kw)
    s = dfeols.suest([ro, ri], labels=["ols", "iv"])
    assert s.G == df["g"].n_unique()
    np.testing.assert_allclose(s.block("iv"), ri.vcov(), rtol=1e-10)  # the IV's own CRV1

    # numpy: the same influence functions, scaled by each fit's factor, on the union
    po, bo = _psi_ref(df, iv=False)
    pi, bi = _psi_ref(sub, iv=True)
    np.testing.assert_allclose(s.coef, [bo, bi], rtol=1e-8)
    co, ci = ro.influence().factor, ri.influence().factor
    keys = sorted(po)
    P = np.array([[np.sqrt(co) * po[k], np.sqrt(ci) * pi.get(k, 0.0)] for k in keys])
    np.testing.assert_allclose(s.vcov, P.T @ P, rtol=1e-8)
    assert abs(s.vcov[0, 1]) > 0.05 * np.sqrt(s.vcov[0, 0] * s.vcov[1, 1])

    # delta method for the product against a cluster bootstrap of both fits
    nl = s.nlcom(lambda b: b["ols:d"] * b["iv:d"])
    assert nl["estimate"] == pytest.approx(bo * bi, rel=1e-10)
    rng = np.random.default_rng(5)
    G = df["g"].max() + 1
    gi = df["g"].to_numpy()
    by_g = [np.flatnonzero(gi == k) for k in range(G)]
    cols = {c: df[c].to_numpy() for c in ("d", "z", "y1", "y2")}
    insub = gi % 4 != 0
    draws = []
    for _ in range(400):
        pick = rng.integers(0, G, G)
        idx = np.concatenate([by_g[k] for k in pick])
        newg = np.repeat(np.arange(G), [len(by_g[k]) for k in pick])
        d_, y1_ = _dm(cols["d"][idx], newg), _dm(cols["y1"][idx], newg)
        a = (d_ @ y1_) / (d_ @ d_)
        m = insub[idx]
        _, gs = np.unique(newg[m], return_inverse=True)
        d2, z2, y2 = (_dm(cols[c][idx][m], gs) for c in ("d", "z", "y2"))
        draws.append(a * (z2 @ y2) / (z2 @ d2))
    se_boot = np.std(draws, ddof=1)
    # Monte Carlo error of an SE from 400 draws is about 3.5%; the delta method is first order
    assert nl["se"] == pytest.approx(se_boot, rel=0.15)
    # while treating the fits as independent misses it (0.059 against 0.041 at 2,000 draws)
    a, b = s.coef
    se_indep = np.sqrt(b * b * s.vcov[0, 0] + a * a * s.vcov[1, 1])
    assert se_indep > 1.25 * se_boot


def test_refusals(panel, tmp_path):
    ds = _prep(panel, tmp_path / "sh", "id_f", ["spell", "week"], ["id_a", "id_f"])
    a = dfeols.fit(ds, "eng ~ feat | spell", cluster="id_a", workdir=str(tmp_path / "a"), log_every=1e9)
    b = dfeols.fit(ds, "eng ~ feat | spell", cluster="id_f", scores=True, workdir=str(tmp_path / "b"),
                   log_every=1e9)  # fmt: skip
    c = dfeols.fit(ds, "eng ~ feat | week", cluster="id_a", scores=True, workdir=str(tmp_path / "c"),
                   log_every=1e9)  # fmt: skip
    with pytest.raises(ValueError, match="scores=True"):
        dfeols.suest([a, c])
    with pytest.raises(ValueError, match="different variables"):
        dfeols.suest([b, c])
    with pytest.raises(ValueError, match="one-way"):
        dfeols.fit(ds, "eng ~ feat | spell", cluster="id_a+id_f", scores=True, log_every=1e9)
    with pytest.raises(ValueError, match="CRV1"):
        dfeols.fit(ds, "eng ~ feat | spell", cluster="id_a", vcov="hetero", scores=True, log_every=1e9)


def test_lpm_dthazard_scores(tmp_path):
    # the hazard IV (on its derived sample) with an OLS on the data it came from, matched by
    # the cluster's values; its FD and OLS fits keep their influence too
    from test_dthazard import hazard_panel

    data = hazard_panel(n=1500)
    ds = dfeols.prep(data, shard_dir=tmp_path / "sh", partition="uid", fixed_effects=["t", "uid"],
                     clusters=["uid"], target_rows=2000)  # fmt: skip
    h = dfeols.lpm_dthazard(ds, "y ~ x1 + x2 | t", unit="uid", time="t", cluster="uid", scores=True,
                            workdir=tmp_path / "h", label="hz", log_every=1e9)  # fmt: skip
    r = dfeols.fit(
        ds, "y ~ x1 + x2 | t", cluster="uid", scores=True, workdir=str(tmp_path / "r"), log_every=1e9
    )
    assert h.iv.influence().dataset != r.influence().dataset
    s = dfeols.suest([h, h.ols, r], labels=["iv", "ols", "all"], cluster="uid")
    assert s.coefnames[:2] == ["iv:x1", "iv:x2"]
    np.testing.assert_allclose(s.block("iv"), h.iv.vcov(), rtol=1e-10)
    np.testing.assert_allclose(s.block("ols"), h.ols.vcov(), rtol=1e-10)
    np.testing.assert_allclose(s.block("all"), r.vcov(), rtol=1e-10)
    assert s.G == data["uid"].n_unique() and np.abs(s.block("iv", "all")).max() > 0
    assert h.fd.influence() is not None


def test_lpm_dthazard_cluster_not_unit(tmp_path):
    # cluster c (not the unit, and also an FE): the derived sample keeps c's code column but
    # not c itself, so the fits are matched by code through the sample's parent
    import json

    from dfeols import influence as inf_mod
    from dfeols.prep import Dataset
    from test_dthazard import hazard_panel

    data = hazard_panel(n=1500).with_columns(c=pl.col("uid") // 15)
    ds = dfeols.prep(data, shard_dir=tmp_path / "sh", partition="c", fixed_effects=["t", "c", "uid"],
                     clusters=["c"], target_rows=2000)  # fmt: skip
    kw = dict(cluster="c", scores=True, log_every=1e9)
    a = dfeols.fit(ds, "x1 ~ x2 | uid + t", workdir=str(tmp_path / "a"), **kw)
    h = dfeols.lpm_dthazard(ds, "y ~ x1 + x2 | c + t", unit="uid", time="t", workdir=tmp_path / "h",
                            label="hz", **kw)  # fmt: skip
    ia, ih = a.influence(), h.iv.influence()
    assert ia.dataset != ih.dataset and "c" not in Dataset.open(ih.root).columns
    s = dfeols.suest([a, h], labels=["a", "h"], cluster="c")
    np.testing.assert_allclose(s.block("a"), a.vcov(), rtol=1e-10)
    np.testing.assert_allclose(s.block("h"), h.iv.vcov(), rtol=1e-10)
    # equal to stacking the two by code
    n = int(max(ia.codes.max(), ih.codes.max())) + 1
    P = np.zeros((n, 3))
    P[ia.codes, :1] = ia.psi[next(iter(ia.psi))]
    P[ih.codes, 1:] = ih.psi[next(iter(ih.psi))]
    np.testing.assert_allclose(s.vcov, P.T @ P, rtol=1e-12, atol=0)
    assert np.abs(s.block("a", "h")).max() > 0 and s.G == data["c"].n_unique()

    # a sample built before the parent's sha was recorded: matched by its folder's key
    mp = Path(ih.root) / "dfeols_meta.json"
    m = json.loads(mp.read_text())
    m["dthazard"].pop("parent_meta_sha256")
    mp.write_text(json.dumps(m))
    assert inf_mod.code_source(ih.root, ih.dataset)[0] == ia.dataset
    # a parent re-prepared since: no common coding, and a clear error instead of a wrong match
    m["dthazard"]["parent_meta_sha256"] = "0" * 64
    mp.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="keeps 'c'"):
        dfeols.suest([a, h], labels=["a", "h"], cluster="c")
