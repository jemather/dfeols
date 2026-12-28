"""dfeols.did_imputation (Borusyak, Jaravel and Spiess): equal to an exact dense computation
of the estimator and its Theorem 3 variance (every FE a dummy column), and to R's
didimputation where Rscript and the package are installed."""

import json
import shutil
import subprocess
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest

import dfeols

warnings.filterwarnings("ignore")


def _panel(seed=11, n_units=400, periods=12):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), periods)
    t = np.tile(np.arange(1, periods + 1), n_units)
    g = rng.choice([0, 1, 4, 6, 8, 12], n_units)  # 0: never treated; 1: always (not identified)
    G = g[unit]
    D = ((G > 0) & (t >= G)).astype(float)
    y = (
        rng.normal(size=n_units)[unit]
        + 0.1 * t
        + (1 + 0.2 * np.clip(t - G, 0, None) + 0.3 * (G == 4)) * D
        + rng.normal(size=len(t))
    )
    df = pl.DataFrame({
        "unit": unit, "year": t, "g": G, "y": y, "state": unit % 30, "w": rng.uniform(0.5, 2, len(t)),
        "x": rng.normal(size=len(t)),
    })  # fmt: skip
    return df.filter(pl.Series(rng.uniform(size=df.height) > 0.1))


def _exact(d, horizons=None, weights=None, cluster="unit", covs=(), r_weights=False):
    """(estimates, standard errors, N, not identified, horizons kept). v0 = -W0 Z0 (Z0'W0 Z0)^-1
    Z1'w1; `r_weights` scales Z by w as R's didimputation does (the same without weights)."""
    t, g = d["year"].to_numpy(), d["g"].to_numpy()
    D = (g > 0) & (t >= g)
    s1 = ~D
    imp = np.isin(d["unit"].to_numpy(), d["unit"].to_numpy()[s1]) & np.isin(t, t[s1])
    noid = int((~imp).sum())
    d, D, s1, g, t = d[imp], D[imp], s1[imp], g[imp], t[imp]
    n = len(d)
    w = d[weights].to_numpy(float) if weights else np.ones(n)
    uc, tc = pd.factorize(d["unit"])[0], pd.factorize(d["year"])[0]
    blocks = [d[list(covs)].to_numpy(float)] if covs else []
    Z = np.hstack([*blocks, np.eye(uc.max() + 1)[uc], np.eye(tc.max() + 1)[tc][:, 1:]])
    y = d["y"].to_numpy(float)
    sw = np.sqrt(w)
    adj = y - Z @ np.linalg.lstsq(Z[s1] * sw[s1, None], y[s1] * sw[s1], rcond=None)[0]
    rel = t - g
    hs = list(horizons) if horizons is not None else [None]
    wtr = np.column_stack([(D if h is None else D & (rel == h)) * w for h in hs]).astype(float)
    keep = wtr.sum(0) > 0
    wtr = wtr[:, keep] / wtr[:, keep].sum(0)
    if r_weights:
        Zw = Z * w[:, None]
        v = -Zw @ np.linalg.lstsq(Zw[s1].T @ Zw[s1], Zw[D].T @ wtr[D], rcond=None)[0]
    else:
        v = -(w[:, None] * Z) @ np.linalg.lstsq(Z[s1].T @ (w[s1, None] * Z[s1]), Z[D].T @ wtr[D], rcond=None)[0]
    v[D] = wtr[D]
    grp = pd.factorize(pd.Series(list(zip(g, rel))))[0]
    if "+" in cluster:  # two-way: the squared cluster sums of a and b less those of a&b
        a, b_ = (d[c.strip()].astype(str) for c in cluster.split("+"))
        cls = [(pd.factorize(a)[0], 1), (pd.factorize(b_)[0], 1), (pd.factorize(a + "|" + b_)[0], -1)]
    else:
        cls = [(pd.factorize(d[cluster])[0], 1)]
    se = []
    for j in range(v.shape[1]):
        num = np.bincount(grp, weights=v[:, j] ** 2 * adj * D)
        den = np.bincount(grp, weights=v[:, j] ** 2 * D)
        e = adj - np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)[grp] * D
        se.append(np.sqrt(sum(sg * (np.bincount(cl, weights=v[:, j] * e) ** 2).sum() for cl, sg in cls)))
    return wtr.T @ adj, np.array(se), n, noid, [h for h, k in zip(hs, keep) if k]


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    df = _panel()
    ds = dfeols.prep(df, shard_dir=tmp_path_factory.mktemp("imp"), partition="unit",
                     fixed_effects=["unit", "year"], clusters=["unit", "state", "year"], target_rows=1200)  # fmt: skip
    return df, ds


CASES = [
    dict(),
    dict(horizon=True),
    dict(horizon=True, weights="w", cluster="state"),  # a cluster crossing the partition
    dict(horizon=[0, 1, 2], first_stage="~ x | unit + year"),
    dict(horizon=True, cluster="unit + year"),  # two-way
    dict(weights="w", cluster="state + year"),  # two-way, both crossing the partition
]


def _run(ds, tmp_path, **kw):
    kw = {"first_stage": "~ 0 | unit + year", "cluster": "unit", "log_every": 1e9, **kw}
    return dfeols.did_imputation(ds, "y", cohort="g", period="year", workdir=str(tmp_path / "r"), **kw)


def _check(r, df, kw, rtol=1e-10):
    hz = kw.get("horizon")
    b, se, N, noid, kept = _exact(
        df.to_pandas(), None if hz is None else (range(12) if hz is True else hz), kw.get("weights"),
        kw.get("cluster", "unit"), ("x",) if "x |" in kw.get("first_stage", "") else (),
    )  # fmt: skip
    assert r.N == N and r.run["n_not_identified"] == noid
    assert r.coefnames == (["ATT"] if hz is None else [f"year::{h}" for h in kept])
    np.testing.assert_allclose(r.coef(), b, rtol=rtol)
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), se, rtol=rtol)


@pytest.mark.parametrize("crossing_fe", ["auto", "dense"])
@pytest.mark.parametrize("kw", CASES)
def test_equals_exact(panel, executor, kw, crossing_fe, tmp_path):
    df, ds = panel
    r = _run(ds, tmp_path, executor=executor, crossing_fe=crossing_fe, record=False, **kw)
    _check(r, df, kw)
    assert r.vcov_default == "gmm" and r.options["estimator"] == "did_imputation"


@pytest.mark.parametrize("kw", CASES[1:3])
def test_conjugate_gradient(panel, kw, tmp_path):
    df, ds = panel
    r = _run(ds, tmp_path, crossing_fe="iterate", iter_tol=1e-13, record=False, **kw)
    _check(r, df, kw, rtol=1e-8)


def test_point_estimates_are_did2s(panel, tmp_path):
    """The horizons' estimates are did2s's second stage on the treated rows' dummies."""
    df, ds = panel
    r = _run(ds, tmp_path, horizon=True, record=False)
    df2 = df.with_columns(
        D=((pl.col("g") > 0) & (pl.col("year") >= pl.col("g"))).cast(pl.Int64),
        rel=pl.when((pl.col("g") > 0) & (pl.col("year") >= pl.col("g"))).then(pl.col("year") - pl.col("g")).otherwise(-1),
    )
    ds2 = dfeols.prep(df2, shard_dir=tmp_path / "ds2", partition="unit", fixed_effects=["unit", "year"],
                      clusters=["unit"], target_rows=1200)  # fmt: skip
    g = dfeols.did2s(ds2, "y", "~ 0 | unit + year", "~ i(rel, ref=-1)", "D", "unit", workdir=str(tmp_path / "g"),
                     record=False, log_every=1e9)  # fmt: skip
    np.testing.assert_allclose(r.coef(), g.coef(), rtol=1e-10)
    assert not np.allclose(np.diag(r.vcov()), np.diag(g.vcov()), rtol=1e-3)  # another residual


def test_pretrends(panel, tmp_path):
    """The leads: the first stage plus lead dummies on the untreated rows, as a fit of the
    same regression with the dummies as columns."""
    df, ds = panel
    r = _run(ds, tmp_path, horizon=True, pretrends=3, record=False)
    pt = r.run["did_imputation"]["pretrends"]
    assert pt["terms"] == ["year::-3", "year::-2", "year::-1"]
    un = df.filter((pl.col("year") < pl.col("g")) | (pl.col("g") <= 0)).with_columns(
        [((pl.col("g") > 0) & (pl.col("year") - pl.col("g") == k)).cast(pl.Float64).alias(f"l{-k}") for k in (-3, -2, -1)]
    )
    ds2 = dfeols.prep(un, shard_dir=tmp_path / "un", partition="unit", fixed_effects=["unit", "year"],
                      clusters=["unit"], target_rows=1200)  # fmt: skip
    ref = dfeols.fit(ds2, "y ~ l3 + l2 + l1 | unit + year", cluster="unit", drop_singletons=False,
                     workdir=str(tmp_path / "ref"), record=False, log_every=1e9)  # fmt: skip
    assert pt["N"] == ref.N
    np.testing.assert_allclose(pt["estimate"], ref.coef(), rtol=1e-9)
    np.testing.assert_allclose(pt["std_error"], np.sqrt(np.diag(ref.vcov())), rtol=1e-9)
    assert abs(pt["wald"]["F"] - ref.wald(["l3", "l2", "l1"])["F"]) < 1e-8 and pt["wald"]["q"] == 3
    assert dfeols.Result.load(tmp_path / "r" / "pretrends" / "result.json").coefnames == pt["terms"]


def test_record(panel, tmp_path):
    import estrec

    df, ds = panel
    for kw, kind in ((dict(), "simple"), (dict(horizon=True, pretrends=[-2, -1]), "event")):
        r = _run(ds, tmp_path / kind, **kw)
        rec = json.loads((tmp_path / kind / "r" / "result.estrec.json").read_text())
        assert not [m for m in estrec.validate(rec) if m.level in ("error", "warning")]
        assert rec["meta"]["estimator"] == {"family": "did", "method": "imputation"}
        assert rec["meta"]["profiles"] == ["inference/0.1", "did/0.1"]
        did = rec["specification"]["did"]
        assert did["time"] == "year" and did["cohort"] == "g" and did["comparison"] == "untreated"
        assert "treatment" not in did and did["unit"] == "unit"
        assert {p["did"]["type"] for p in rec["parameters"]} == {kind}
        assert rec["structures"]["vcov"][0]["type"] == "influence_function"
        assert rec["specification"]["call"].startswith("dfeols.did_imputation(ds, 'y', cohort='g', period='year'")
        assert rec["metrics"]["n_not_identified"] == r.run["n_not_identified"] > 0
        if kind == "event":
            # every horizon has a row; those with no identified treated row are marked dropped
            assert [p["did"]["event_time"] for p in rec["parameters"]] == r.run["did_imputation"]["horizons"]
            assert sum("dropped" in p for p in rec["parameters"]) == len(rec["parameters"]) - len(r.coefnames)
            (t,) = [t for t in rec["tests"] if t["category"] == "pretrend"]
            assert t["df1"] == 2 and 0 <= t["p_value"] <= 1


def test_errors(panel, tmp_path):
    df, ds = panel
    with pytest.raises(KeyError):
        dfeols.did_imputation(ds, "y", cohort="nope", period="year", first_stage="~ 0 | unit + year", cluster="unit")
    with pytest.raises(ValueError, match="horizon"):
        _run(ds, tmp_path, horizon=[40])
    with pytest.raises(ValueError, match="pretrends"):
        _run(ds, tmp_path, pretrends=[1])


def _has_r() -> bool:
    if shutil.which("Rscript") is None:
        return False
    r = subprocess.run(["Rscript", "-e", "library(didimputation); library(jsonlite)"], capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _has_r(), reason="needs Rscript with didimputation and jsonlite")
def test_vs_r_didimputation(panel, tmp_path):
    """R didimputation 0.5.1: estimates to 1e-6 (its imputation is iterative), standard errors
    and pre-trends to 1e-6 without weights. With weights its standard errors scale Z by w,
    not by sqrt(w): they equal that variant of the exact computation, not Theorem 3's."""
    df, ds = panel
    df.write_csv(tmp_path / "p.csv")
    script = f"""
    suppressMessages({{library(didimputation); library(jsonlite)}})
    d <- read.csv("{tmp_path}/p.csv")
    f <- function(o) list(names = as.character(o$term), b = o$estimate, se = o$std.error)
    out <- list(att = f(did_imputation(d, "y", "g", "year", "unit")),
                hor = f(did_imputation(d, "y", "g", "year", "unit", horizon = TRUE, pretrends = -3:-1)),
                w = f(did_imputation(d, "y", "g", "year", "unit", horizon = TRUE, wname = "w")))
    write_json(out, "{tmp_path}/r.json", digits = 15, auto_unbox = TRUE, na = "null")
    """
    subprocess.run(["Rscript", "-e", script], check=True, capture_output=True)
    R = json.loads((tmp_path / "r.json").read_text())

    def table(o):
        names = o["names"] if isinstance(o["names"], list) else [o["names"]]
        return {("ATT" if n == "treat" else f"year::{n}"): (b, s)
                for n, b, s in zip(names, np.atleast_1d(o["b"]), np.atleast_1d(o["se"])) if b is not None}  # fmt: skip

    a = _run(ds, tmp_path / "a", record=False)
    ref = table(R["att"])
    np.testing.assert_allclose(a.coef(), [ref["ATT"][0]], rtol=1e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), [ref["ATT"][1]], rtol=1e-6)
    h = _run(ds, tmp_path / "h", horizon=True, pretrends=3, record=False)
    ref = table(R["hor"])
    np.testing.assert_allclose(h.coef(), [ref[n][0] for n in h.coefnames], rtol=1e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(h.vcov())), [ref[n][1] for n in h.coefnames], rtol=1e-6)
    pt = h.run["did_imputation"]["pretrends"]
    np.testing.assert_allclose(pt["estimate"], [ref[n][0] for n in pt["terms"]], rtol=1e-6)
    np.testing.assert_allclose(pt["std_error"], [ref[n][1] for n in pt["terms"]], rtol=1e-6)
    w = _run(ds, tmp_path / "w", horizon=True, weights="w", record=False)
    ref = table(R["w"])
    np.testing.assert_allclose(w.coef(), [ref[n][0] for n in w.coefnames], rtol=1e-6)
    r_se = _exact(df.to_pandas(), range(12), "w", r_weights=True)[1]
    np.testing.assert_allclose([ref[n][1] for n in w.coefnames], r_se, rtol=1e-6)
    assert not np.allclose(np.sqrt(np.diag(w.vcov())), r_se, rtol=1e-3)
