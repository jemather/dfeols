"""dfeols.did2s: Gardner's two-stage DiD equals an exact dense computation of the same
estimator (pyfixest's formulas, every FE a dummy column), and pyfixest's did2s up to its
own FE-recovery error (about 1e-6: pyfixest's fixef() is iterative)."""

import functools
import importlib
import json
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest

import dfeols
from dfeols.formula import pyfixest_tol_kwargs

warnings.filterwarnings("ignore")


def _panel(seed=3, n_units=400, periods=12, unbalanced=False):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), periods)
    t = np.tile(np.arange(periods), n_units)
    cohorts = [0, 4, 7, 9] + (
        [-1, 1] if unbalanced else []
    )  # -1: treated from the start; 1: one untreated row
    g = rng.choice(cohorts, n_units)
    G = g[unit]
    D = (((G > 0) & (t >= G)) | (G == -1)).astype(np.int64)
    rel = np.where(G > 0, t - G, -1).astype(np.float64)
    y = (
        rng.normal(size=n_units)[unit]
        + 0.1 * t
        + (1 + 0.2 * np.clip(rel, 0, None)) * D
        + rng.normal(size=len(t))
    )
    df = pl.DataFrame(
        {
            "unit": unit,
            "time": t,
            "D": D,
            "y": y,
            "rel": rel,
            "state": unit % 20,
            "w": rng.uniform(0.5, 2, len(t)),
            "x": rng.normal(size=len(t)),
        }
    )
    if unbalanced:
        df = df.filter(pl.Series(rng.uniform(size=df.height) > 0.1))
    return df


def _exact(pdf, x2, cluster, weights=None, covs=(), drop_singletons=False, fes=("unit", "time")):
    """The estimator with dense dummies: stage 1 on the untreated rows (less singletons if
    drop_singletons), rows whose FE sum stage 1 doesn't identify left out (with two FEs: the
    unit or period has no stage-1 row, or they sit in different components). Returns
    (b, V, N, n_not_identified)."""
    unit, time = pdf["unit"].to_numpy(), pdf["time"].to_numpy()
    s1 = pdf["D"].to_numpy() == 0
    while drop_singletons:
        cu = pd.Series(unit[s1]).value_counts()
        ct = pd.Series(time[s1]).value_counts()
        drop = s1 & (
            (pd.Series(unit).map(cu).fillna(0).to_numpy() < 2)
            | (pd.Series(time).map(ct).fillna(0).to_numpy() < 2)
        )
        if not drop.any():
            break
        s1 &= ~drop
    imp = np.isin(unit, unit[s1]) & np.isin(time, time[s1])
    # unit and period in one connected component of the stage-1 graph: else alpha + lambda is
    # fixed only by each component's normalisation
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    uc, tc = pd.factorize(unit)[0], pd.factorize(time)[0]
    U, T = uc.max() + 1, tc.max() + 1
    g = sp.coo_matrix((np.ones(s1.sum()), (uc[s1], U + tc[s1])), shape=(U + T, U + T))
    lab = connected_components(g, directed=False)[1]
    imp &= lab[uc] == lab[U + tc]
    # any number of FEs: the row's dummies in the row space of stage 1's (a null-space test)
    import scipy.linalg as sla

    D = np.hstack([np.eye(c.max() + 1)[c] for c in (pd.factorize(pdf[f])[0] for f in fes)])
    nul = sla.null_space(D[s1])
    est = np.abs(D @ nul).max(1) < 1e-8 if nul.size else np.ones(len(D), bool)
    if len(fes) == 2:
        assert (est == imp).all()  # the component test is exact with two FEs
    imp = est
    pdf, x2, s1 = pdf[imp], np.asarray(x2, float)[imp], s1[imp]
    x2 = x2[:, np.abs(x2).sum(0) > 0]  # event times with no row left: dropped (collinear), as fixest
    n = len(pdf)
    w = pdf[weights].to_numpy(float) if weights else np.ones(n)
    uc, tc = pd.factorize(pdf["unit"])[0], pd.factorize(pdf["time"])[0]
    blocks = [pdf[list(covs)].to_numpy(float)] if covs else []
    X1 = np.hstack([*blocks, np.eye(uc.max() + 1)[uc], np.eye(tc.max() + 1)[tc][:, 1:]]
                   + [np.eye(c.max() + 1)[c][:, 1:] for c in (pd.factorize(pdf[f])[0] for f in fes[2:])])
    sw = np.sqrt(w)
    th = np.linalg.lstsq(X1[s1] * sw[s1, None], pdf["y"].to_numpy(float)[s1] * sw[s1], rcond=None)[0]
    yt = pdf["y"].to_numpy(float) - X1 @ th
    B = np.linalg.inv(x2.T @ (w[:, None] * x2))
    b = B @ (x2.T @ (w * yt))
    e2 = yt - x2 @ b
    X10 = X1 * s1[:, None]
    Gam = np.linalg.lstsq(X10.T @ (w[:, None] * X10), X1.T @ (w[:, None] * x2), rcond=None)[0]
    s = w[:, None] * x2 * e2[:, None] - (w * np.where(s1, yt, 0.0))[:, None] * (X10 @ Gam)
    def meat(codes):
        cl = pd.factorize(codes)[0]
        S = np.zeros((cl.max() + 1, x2.shape[1]))
        np.add.at(S, cl, s)
        return S.T @ S

    if "+" in cluster:  # two-way: M_a + M_b - M_ab
        a, b_ = (pdf[c.strip()].astype(str) for c in cluster.split("+"))
        M = meat(a) + meat(b_) - meat(a + "|" + b_)
    else:
        M = meat(pdf[cluster])
    return b, B @ M @ B, n, int((~imp).sum())


def _split_panel(seed=13, n_units=200, periods=10):
    """Two groups of units whose untreated rows use disjoint period codes (two components of
    the stage-1 graph), and treated rows of some units coded with the other group's periods:
    their unit and period are both estimated, but in different components."""
    df = _panel(seed=seed, n_units=n_units, periods=periods)
    grp = pl.col("unit") % 2
    swap = (pl.col("D") == 1) & (pl.col("unit") % 5 == 0)
    return df.with_columns(time=pl.when(swap).then(1 - grp).otherwise(grp) * 100 + pl.col("time"))


def _x2(pdf, second):
    if second == "~ D":
        return pdf[["D"]].to_numpy(float)
    rel = pdf["rel"].to_numpy()
    return np.column_stack([(rel == v).astype(float) for v in sorted(set(rel) - {-1.0})])


def _prep(df, path, partition="unit"):
    return dfeols.prep(
        df, shard_dir=path, partition=partition, fixed_effects=["unit", "time"], clusters=["unit", "state", "time"],
        target_rows=1200,
    )  # fmt: skip


@pytest.fixture(scope="module")
def balanced(tmp_path_factory):
    df = _panel()
    return df, _prep(df, tmp_path_factory.mktemp("bal"))


@pytest.fixture(scope="module")
def unbalanced(tmp_path_factory):
    df = _panel(seed=7, unbalanced=True)
    return df, _prep(df, tmp_path_factory.mktemp("unbal"))


CASES = [
    ("~ 0 | unit + time", "~ D", "unit", None),
    ("~ 0 | unit + time", "~ i(rel, ref=-1.0)", "unit", None),
    ("~ 0 | unit + time", "~ D", "state", "w"),  # a cluster crossing the partition
    ("~ x | unit + time", "~ D", "unit", "w"),  # a first-stage covariate
]


def _check(r, pdf, first, second, cluster, weights, rtol=1e-10):
    b, V, N, noid = _exact(pdf, _x2(pdf, second), cluster, weights, ("x",) if "x |" in first else ())
    assert r.N == N
    assert r.run["n_not_identified"] == noid
    np.testing.assert_allclose(r.coef(), b, rtol=rtol, atol=1e-12)
    np.testing.assert_allclose(r.vcov(), V, rtol=rtol, atol=1e-12 * np.abs(V).max())


@pytest.mark.parametrize("crossing_fe", ["auto", "dense"])
@pytest.mark.parametrize("first,second,cluster,weights", CASES)
def test_equals_exact(balanced, executor, first, second, cluster, weights, crossing_fe, tmp_path):
    df, ds = balanced
    r = dfeols.did2s(ds, "y", first, second, "D", cluster, weights=weights, crossing_fe=crossing_fe,
                     executor=executor, workdir=str(tmp_path), log_every=1e9)  # fmt: skip
    _check(r, df.to_pandas(), first, second, cluster, weights)
    assert r.vcov_default == "gmm"
    assert r.tidy().shape[0] == len(r.coefnames)


@pytest.mark.parametrize("level_space_gb", [None, 0])  # level space; a pass over the shards per CG step
@pytest.mark.parametrize("first,second,cluster,weights", CASES)
def test_conjugate_gradient(unbalanced, executor, first, second, cluster, weights, level_space_gb, tmp_path):
    """Plan C: Gamma's columns join stage 1's CG run (fit(_cg_rhs=)); the covariate block by
    Frisch-Waugh-Lovell from that run. Equal to the exact computation to CG's tolerance."""
    df, ds = unbalanced
    r = dfeols.did2s(ds, "y", first, second, "D", cluster, weights=weights, crossing_fe="iterate",
                     iter_tol=1e-13, level_space_gb=level_space_gb, executor=executor, workdir=str(tmp_path),
                     log_every=1e9)  # fmt: skip
    assert r.run["did2s"]["stage1"]["crossing_path"] == "iterate"
    _check(r, df.to_pandas(), first, second, cluster, weights, rtol=1e-8)


def test_record(unbalanced, tmp_path):
    """The record validates against estrec's schemas (core, inference/0.1, did/0.1, did2s/0.1)."""
    import estrec

    df, ds = unbalanced
    r = dfeols.did2s(ds, "y", "~ x | unit + time", "~ i(rel, ref=-1.0)", "D", "state", weights="w",
                     workdir=str(tmp_path), log_every=1e9)  # fmt: skip
    path = tmp_path / "result.estrec.json"
    rec = estrec.read(path) if hasattr(estrec, "read") else __import__("json").loads(path.read_text())
    errors = [i for i in estrec.validate(rec, base_dir=tmp_path) if i.level == "error"]
    assert not errors, errors
    assert rec["meta"]["profiles"] == ["inference/0.1", "did/0.1", "did2s/0.1"]
    assert rec["meta"]["estimator"] == {"family": "did", "method": "did2s"}
    vc = rec["structures"]["vcov"][0]
    assert vc["type"] == "two_stage_gmm" and vc["cluster"] == ["state"] and vc["ssc"]["formula"] == "none"
    assert rec["specification"]["did"] == {"time": "time", "unit": "unit", "treatment": "D", "panel": True,
                                           "comparison": "untreated", "covariates": ["x"]}  # fmt: skip
    assert rec["metrics"]["n_not_identified"] == r.run["n_not_identified"] > 0
    assert rec["metrics"]["nobs"] == r.N and rec["metrics"]["df_residual"] == r.N - len(r.coefnames)
    rows = {p["term"]: p for p in rec["parameters"]}
    assert rows["rel::0.0"]["did"] == {"type": "event", "event_time": 0}
    np.testing.assert_allclose([rows[t]["std_error"] for t in r.coefnames], np.sqrt(np.diag(r.vcov())))
    simple = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", "unit", workdir=str(tmp_path / "s"),
                          log_every=1e9)  # fmt: skip
    rec2 = __import__("json").loads((tmp_path / "s" / "result.estrec.json").read_text())
    assert rec2["parameters"][0]["did"] == {"type": "simple"}
    assert rec2["metrics"]["n_units"] == simple.run["n_units"] > 0
    # structures.did: units and rows by first treated period, from the data
    first = df.filter(pl.col("D") == 1).group_by("unit").agg(pl.col("time").min().alias("c"))
    by = df.join(first, on="unit", how="left").group_by("c").agg(pl.col("unit").n_unique(), pl.len())
    never = {None: {"never_treated": True}}
    rows = by.iter_rows()
    want = sorted(({"cohort": c, "n_units": n, "n_rows": m, **never.get(c, {})} for c, n, m in rows),
                  key=lambda c: (c["cohort"] is not None, c["cohort"]))  # fmt: skip
    assert rec["structures"]["did"] == {"kind": "object", "cohorts": want}
    assert want[0]["cohort"] is None and len(want) > 2


@pytest.mark.parametrize("first,second,cluster,weights", CASES[:3])
def test_unbalanced_drops_and_counts(unbalanced, first, second, cluster, weights, tmp_path):
    """Always-treated units, and units whose one untreated row is a singleton, can't be
    imputed: dropped from stage 2 and counted (Stata's e(N_noid))."""
    df, ds = unbalanced
    r = dfeols.did2s(
        ds, "y", first, second, "D", cluster, weights=weights, workdir=str(tmp_path), log_every=1e9
    )
    assert r.run["n_not_identified"] > 0
    _check(r, df.to_pandas(), first, second, cluster, weights)


@pytest.mark.parametrize("second", ["~ D", "~ i(rel, ref=-1.0)"])
def test_vs_pyfixest(balanced, second, tmp_path):
    pf = pytest.importorskip("pyfixest")
    mod = importlib.import_module("pyfixest.did.did2s")
    df, ds = balanced
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", second, "D", "unit", workdir=str(tmp_path), log_every=1e9)
    orig = mod.feols
    mod.feols = functools.partial(orig, **pyfixest_tol_kwargs(1e-13))
    try:
        m = pf.did2s(df.to_pandas(), yname="y", first_stage="~ 0 | unit + time", second_stage=second,
                     treatment="D", cluster="unit")  # fmt: skip
    finally:
        mod.feols = orig
    t = m.tidy()
    assert list(r.coefnames) == [str(c) for c in t.index]
    np.testing.assert_allclose(r.coef(), t["Estimate"].to_numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r.tidy()["Std. Error"].to_numpy(), t["Std. Error"].to_numpy(), rtol=1e-5)
    np.testing.assert_allclose(
        r.tidy()["Pr(>|t|)"].to_numpy(), t["Pr(>|t|)"].to_numpy(), rtol=1e-3, atol=1e-8
    )


def test_boolean_treatment(tmp_path):
    df = _panel(seed=11, n_units=150).with_columns(pl.col("D").cast(pl.Boolean))
    ds = _prep(df, tmp_path / "sh")
    r = dfeols.did2s(
        ds, "y", "~ 0 | unit + time", "~ D", "D", "unit", workdir=str(tmp_path / "r"), log_every=1e9
    )
    pdf = df.with_columns(pl.col("D").cast(pl.Int64)).to_pandas()
    _check(r, pdf, "~ 0 | unit + time", "~ D", "unit", None)


@pytest.mark.parametrize("crossing_fe", ["auto", "iterate"])
def test_no_fe_nested_in_partition(crossing_fe, tmp_path):
    """Partitioned by state: unit and time both cross the shards (dense dummies, or CG)."""
    df = _panel(seed=5, n_units=120)
    ds = _prep(df, tmp_path / "sh", partition="state")
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", "state", crossing_fe=crossing_fe,
                     iter_tol=1e-13, workdir=str(tmp_path / "r"), log_every=1e9)  # fmt: skip
    _check(r, df.to_pandas(), "~ 0 | unit + time", "~ D", "state", None, rtol=1e-8)


@pytest.mark.parametrize("crossing_fe", ["auto", "dense", "iterate"])
def test_disconnected_components(crossing_fe, tmp_path):
    """Rows whose unit and period sit in different components of the stage-1 FE graph can't be
    imputed (D9 R0 with spec^state^year: 1,497 components, 126 such rows; CG stalled on them):
    dropped and counted, on every crossing-FE path."""
    df = _split_panel()
    ds = _prep(df, tmp_path / "sh")
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", "unit", crossing_fe=crossing_fe,
                     iter_tol=1e-13, workdir=str(tmp_path / "r"), log_every=1e9)  # fmt: skip
    assert r.run["n_cross_component"] > 0
    assert r.run["did2s"]["fe_components"] == 2
    _check(r, df.to_pandas(), "~ 0 | unit + time", "~ D", "unit", None, rtol=1e-8)


def _singleton_panel():
    """_panel with treated units divisible by 7 cut to their last untreated row: 82 units whose
    one untreated row pins their FE (singletons in stage 1)."""
    df = _panel(seed=5, unbalanced=True)
    last0 = df.filter(pl.col("D") == 0).group_by("unit").agg(pl.col("time").max().alias("t0"))
    ever = df.group_by("unit").agg(pl.col("D").max().alias("ever"))
    df = df.join(last0, on="unit", how="left").join(ever, on="unit")
    cut = (pl.col("unit") % 7 == 0) & (pl.col("ever") == 1) & (pl.col("D") == 0)
    cut &= pl.col("time") != pl.col("t0")
    return df.filter(~cut).drop("t0", "ever").sort("unit", "time")


# R did2s 1.2.1 (fixest 0.14.2) on _singleton_panel(), y ~ D, first stage ~ 0 | unit + time
# (scripts/did2s_vs_r.py on valiant): N 3292; b, SE clustered by unit and by state.
R_SINGLETON = {
    "N": 3292,
    "b": 1.65408759041035,
    "se": {"unit": 0.0842105987133824, "state": 0.0768867859496953},
}


@pytest.mark.parametrize("crossing_fe", ["auto", "dense", "iterate"])
@pytest.mark.parametrize("cluster", ["unit", "state"])
def test_singletons_kept(crossing_fe, cluster, tmp_path):
    """Stage 1 keeps singletons by default, as R's did2s: a unit with one untreated row is
    imputable. On D9 (0.004% tier) dropping them lost 1,105 of 8,085 stage-2 rows."""
    df = _singleton_panel()
    ds = _prep(df, tmp_path / "sh")
    kw = dict(crossing_fe=crossing_fe, iter_tol=1e-13, log_every=1e9)
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", cluster, workdir=str(tmp_path / "r"), **kw)
    _check(r, df.to_pandas(), "~ 0 | unit + time", "~ D", cluster, None, rtol=1e-8)
    assert r.N == R_SINGLETON["N"]
    np.testing.assert_allclose(r.coef()[0], R_SINGLETON["b"], rtol=1e-8)  # fixest's fixef is iterative
    np.testing.assert_allclose(np.sqrt(r.vcov()[0, 0]), R_SINGLETON["se"][cluster], rtol=1e-8)
    # drop_singletons=True: those units' rows are not identified (pyfixest's did2s does this)
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", cluster, drop_singletons=True,
                     workdir=str(tmp_path / "rd"), **kw)  # fmt: skip
    pdf = df.to_pandas()
    b, V, N, noid = _exact(pdf, pdf[["D"]].to_numpy(float), cluster, drop_singletons=True)
    assert (r.N, r.run["n_not_identified"]) == (N, noid) and N < R_SINGLETON["N"]
    np.testing.assert_allclose(r.coef(), b, rtol=1e-8)
    np.testing.assert_allclose(r.vcov(), V, rtol=1e-8)


def _three_fe_panel(seed=11, n=25, T=14):
    """Accounts entering at different weeks, every one converting 1-3 weeks after entry, with
    FEs unit, week and tenure (weeks since entry, capped): 7 treated rows have every level in
    stage 1, in one component, but an FE sum stage 1 doesn't identify (CG stalled on them)."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n), T)
    t = np.tile(np.arange(T), n)
    entry = rng.integers(0, 6, n)[unit]
    G = np.where(rng.uniform(size=n) < 1.0, rng.integers(1, 4, n), 999)[unit] + entry
    ten = np.minimum(t - entry, rng.integers(4, 9))
    D = (t >= G).astype(np.int64)
    y = rng.normal(size=n)[unit] + 0.1 * t + 0.3 * ten + D + rng.normal(size=n * T)
    df = pl.DataFrame({"unit": unit, "time": t, "ten": ten, "D": D, "y": y, "state": unit % 7,
                       "w": rng.uniform(0.5, 2, n * T), "x": rng.normal(size=n * T)})  # fmt: skip
    return df.filter(pl.Series(t >= entry))


@pytest.mark.parametrize("partition", ["unit", "state"])
@pytest.mark.parametrize("crossing_fe,level_space_gb", [("auto", None), ("dense", None), ("iterate", None), ("iterate", 0)])
@pytest.mark.parametrize("first,weights", [("~ 0 | unit + time + ten", None), ("~ x | unit + time + ten", "w")])
def test_fe_sum_not_identified(partition, crossing_fe, level_space_gb, first, weights, tmp_path):
    """Three FEs: rows whose levels are all in stage 1 and connected, but whose FE sum stage 1
    doesn't identify (their imputed outcome would depend on the solver's normalisation), are
    not identified on every path, and the estimate equals the exact one without them."""
    df = _three_fe_panel()
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition=partition, fixed_effects=["unit", "time", "ten"],
                     clusters=["unit", "state"], target_rows=100)  # fmt: skip
    r = dfeols.did2s(ds, "y", first, "~ D", "D", "unit", weights=weights, crossing_fe=crossing_fe,
                     level_space_gb=level_space_gb, iter_tol=1e-10, workdir=str(tmp_path / "r"), log_every=1e9)  # fmt: skip
    pdf = df.to_pandas()
    covs = ("x",) if "x |" in first else ()
    b, V, N, noid = _exact(pdf, pdf[["D"]].to_numpy(float), "unit", weights, covs, fes=("unit", "time", "ten"))
    assert (r.N, r.run["n_not_identified"]) == (N, noid)
    assert r.run["n_fe_sum_not_identified"] == 7
    if crossing_fe == "auto" and partition == "unit":
        assert r.run["did2s"]["stage1"]["crossing_path"] == "sparse"
    chk = r.run["did2s"]["fe_sum_check"]
    assert chk["stage1_max"] < 1e-10 and chk["flagged_min"] > 1e-1
    np.testing.assert_allclose(r.coef(), b, rtol=1e-8)
    np.testing.assert_allclose(r.vcov(), V, rtol=1e-7)


def test_fe_sum_check_two_fes_off(balanced, tmp_path):
    """With two FEs the component check is exact: no null-space check (and no extra CG)."""
    _, ds = balanced
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", "unit", workdir=str(tmp_path), log_every=1e9)
    assert r.run["did2s"]["fe_sum_check"] is None and r.run["n_fe_sum_not_identified"] == 0


def test_errors(balanced, tmp_path):
    _, ds = balanced
    with pytest.raises(ValueError, match="not a first-stage FE"):
        dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D", "D", "unit", time="year", workdir=str(tmp_path))
    with pytest.raises(ValueError, match="no fixed effects"):
        dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ D | time", "D", "unit", workdir=str(tmp_path))
    with pytest.raises(ValueError, match="needs fixed effects"):
        dfeols.did2s(ds, "y", "~ x", "~ D", "D", "unit", workdir=str(tmp_path))


def test_constant_untreated_outcome_no_warning(unbalanced, tmp_path):
    # cms_partd_did2s S1b (OSCER 36593636): brand_share is 1 on every untreated row, so stage 1's
    # within TSS is 0; its R2 is nan, without numpy's 0/0 RuntimeWarning
    df, _ = unbalanced
    d = df.with_columns(yc=pl.when(pl.col("D") == 0).then(1.0).otherwise(pl.col("y")))
    ds = _prep(d, tmp_path / "shards")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = dfeols.did2s(ds, "yc", "~ 0 | unit + time", "~ D", "D", "unit", workdir=str(tmp_path / "fit"),
                         log_every=1e9)  # fmt: skip
    s1 = __import__("json").loads((tmp_path / "fit" / "stage1" / "result.json").read_text())
    assert np.isnan(next(iter(s1["outcomes"].values()))["r2_within"]) and np.isfinite(r.coef()).all()


@pytest.mark.parametrize("cluster", ["unit + time", "state + time"])  # nested + crossing; both crossing
@pytest.mark.parametrize("crossing_fe", ["dense", "iterate"])
def test_two_way_clustering(unbalanced, cluster, crossing_fe, tmp_path):
    """Two-way clustering: B (M_a + M_b - M_ab) B, against the dense estimator's own scores."""
    df, ds = unbalanced
    kw = dict(crossing_fe=crossing_fe, iter_tol=1e-13, workdir=str(tmp_path), log_every=1e9)
    r = dfeols.did2s(ds, "y", "~ 0 | unit + time", "~ i(rel, ref=-1.0)", "D", cluster, weights="w", **kw)
    _check(r, df.to_pandas(), "~ 0 | unit + time", "~ i(rel, ref=-1.0)", cluster, "w",
           rtol=1e-10 if crossing_fe == "dense" else 1e-7)  # fmt: skip
    a, b = (c.strip() for c in cluster.split("+"))
    assert set(r.run["n_clusters"]) == {a, b} and r.G == min(r.run["n_clusters"].values())
    import estrec

    rec = json.loads((tmp_path / "result.estrec.json").read_text())
    assert not [i for i in estrec.validate(rec, base_dir=tmp_path) if i.level == "error"]
    vc = rec["structures"]["vcov"][0]
    assert vc["cluster"] == [a, b] and vc["n_clusters"] == r.run["n_clusters"] and vc["n_clusters_min"] == r.G



@pytest.mark.parametrize("crossing_fe", ["dense", "iterate"])
@pytest.mark.parametrize("unit", [None, "unit"])
def test_second_nested_fe_absorbed_as_crossing(crossing_fe, unit, tmp_path):
    """unit + time + state^time with shards by state: unit and state^time are both nested in
    the partition; the unit is solved per unit, state^time as a crossing FE. Equal to the
    dense estimator (any number of FEs: the null-space test)."""
    df = _panel(seed=7, unbalanced=True).with_columns(st=pl.col("state") * 100 + pl.col("time"))
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="state", fixed_effects=["unit", "time", "st"],
                     clusters=["unit", "state"], target_rows=1200)  # fmt: skip
    assert ds.fes["unit"]["nested_in_partition"] and ds.fes["st"]["nested_in_partition"]
    first = "~ 0 | unit + time + st"
    r = dfeols.did2s(ds, "y", first, "~ i(rel, ref=-1.0)", "D", "state", weights="w", unit=unit, time="time",
                     crossing_fe=crossing_fe, iter_tol=1e-13, workdir=str(tmp_path / "r"), log_every=1e9)  # fmt: skip
    pdf = df.to_pandas()
    b, V, N, noid = _exact(pdf, _x2(pdf, "~ i(rel, ref=-1.0)"), "state", "w", fes=("unit", "time", "st"))
    assert r.N == N and r.run["n_not_identified"] == noid
    rtol = 1e-9 if crossing_fe == "dense" else 1e-7
    np.testing.assert_allclose(r.coef(), b, rtol=rtol, atol=1e-10)
    np.testing.assert_allclose(r.vcov(), V, rtol=rtol, atol=1e-10 * np.abs(V).max())
    ab = r.run["did2s"]["stage1"]["absorption"]
    assert ab["unit"]["nested_in_partition"] and not ab["st"]["nested_in_partition"]
    assert ab["st"]["method"].startswith("crossing")


def test_second_nested_fe_with_hash_ids_refused(tmp_path):
    """A nested FE with hash ids (distributed prep) has no dense codes for the crossing paths."""
    df = _panel(seed=7, n_units=100).with_columns(st=pl.col("state") * 100 + pl.col("time"))
    src = tmp_path / "src.parquet"
    df.write_parquet(src)
    ds = dfeols.prep(str(src), shard_dir=tmp_path / "sh", partition="state", fixed_effects=["unit", "time", "st"],
                     clusters=["state"], target_rows=1200, executor=dfeols.SerialExecutor(), hash_levels=0)  # fmt: skip
    if ds.fes["st"].get("id") != "hash":
        pytest.skip("prep did not hash st")
    with pytest.raises(NotImplementedError, match="hash ids"):
        dfeols.did2s(ds, "y", "~ 0 | unit + time + st", "~ D", "D", "state", workdir=str(tmp_path / "r"),
                     log_every=1e9)  # fmt: skip
