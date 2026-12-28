"""dfeols.etwfe (Wooldridge's extended TWFE): equal to the same regression with the dummies
and demeaned covariates built by hand as columns, averaged here over the treated rows; and to
R's etwfe and emfx where Rscript and the packages are installed."""

import json
import shutil
import subprocess
import warnings

import numpy as np
import polars as pl
import pytest

import dfeols
from dfeols.etwfe import design

warnings.filterwarnings("ignore")

NEVER = 2012  # treated after the data end: the reference cohort
YEARS = list(range(2000, 2012))


def _panel(seed=5, n_units=500, never=True):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), len(YEARS))
    t = np.tile(YEARS, n_units)
    g = rng.choice([2003, 2006, 2008, 2000] + ([NEVER] if never else [2010]), n_units)
    G = g[unit]
    D = (t >= G).astype(float)
    x = rng.normal(size=len(t)) + 0.3 * (G == 2006)
    y = (
        rng.normal(size=n_units)[unit]
        + 0.1 * (t - 2000)
        + 0.5 * x
        + (1 + 0.2 * np.clip(t - G, 0, None) + 0.3 * (G == 2003) + 0.4 * x) * D
        + rng.normal(size=len(t))
    )
    df = pl.DataFrame({
        "unit": unit, "year": t, "g": G, "y": y, "state": unit % 25, "w": rng.uniform(0.5, 2, len(t)), "x": x,
    })  # fmt: skip
    return df.filter(pl.Series(rng.uniform(size=df.height) > 0.1))


def _prep(df, path):
    return dfeols.prep(df, shard_dir=path, partition="unit", fixed_effects=["unit", "year", "g"],
                       clusters=["unit", "state"], target_rows=1500)  # fmt: skip


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    df = _panel()
    return df, _prep(df, tmp_path_factory.mktemp("etwfe"))


def _manual(df, cgroup="notyet", gref=NEVER, tref=2000, covariate=True):
    """(frame with the dummies, {dummy: (cohort, period)}, treated-row mask name)."""
    g, t = pl.col("g"), pl.col("year")
    df = df.with_columns(x_dm=pl.col("x") - pl.col("x").mean().over("g"))
    if cgroup == "notyet":
        treated = (t >= g) & (g != gref)
        cell = treated & (t != tref)
    else:
        treated = (t != g - 1) & (g != gref)
        cell = treated
    pairs = df.filter(cell).select("g", "year").unique().sort("g", "year")
    cols, exprs = {}, []
    for c, p in pairs.iter_rows():
        n = f"d_{c}_{p}"
        cols[n] = (c, p)
        on = (g == c) & (t == p)
        exprs.append(on.cast(pl.Float64).alias(n))
        if covariate:
            exprs.append((on.cast(pl.Float64) * pl.col("x_dm")).alias(n + "_x"))
    return df.with_columns(exprs).with_columns(treated=treated), cols


def _reference(mdf, cols, tmp_path, covariate=True, gref=NEVER, tref=2000, **kw):
    ds = _prep(mdf, tmp_path / "manual")
    # the covariate's own terms first, as etwfe orders them: which of a collinear set is dropped
    # follows the order (an always-treated cohort's last cells are not identified)
    terms = ["x", f"x:i(g, ref={gref})", f"x:i(year, ref={tref})"] if covariate else []
    terms += list(cols) + ([n + "_x" for n in cols] if covariate else [])
    return dfeols.fit(ds, f"y ~ {' + '.join(terms)} | unit + year", workdir=str(tmp_path / "manual_fit"),
                      record=False, log_every=1e9, **kw)  # fmt: skip


def _averages(ref, cols, mdf, agg, covariate=True, cgroup="notyet"):
    """{name: (estimate, variance)}: the average over the rows of each group of the row's
    effect, cell coefficient + slope x demeaned covariate; rows count equally."""
    pos = {n: i for i, n in enumerate(ref.coefnames)}
    rows = mdf.filter(pl.col("treated") & ((pl.col("year") >= pl.col("g")) if (cgroup == "never" and agg != "event") else True))
    if cgroup == "never" and agg == "event":
        rows = mdf.filter(pl.col("g") != NEVER)
    key = {"simple": pl.lit("ATT"), "group": pl.format("g::{}", "g"), "calendar": pl.format("year::{}", "year"),
           "event": pl.format("event::{}", pl.col("year") - pl.col("g"))}[agg]  # fmt: skip
    rows = rows.with_columns(key=key)
    out = {}
    for (k,), grp in rows.group_by("key"):
        a = np.zeros(len(ref.coefnames))
        for n in cols:
            if n in pos:
                a[pos[n]] = grp[n].sum() / grp.height
            if covariate and n + "_x" in pos:
                a[pos[n + "_x"]] = grp[n + "_x"].sum() / grp.height
        if a.any():
            out[k] = (a @ ref.coef(), a @ ref.vcov() @ a)
    return out


def _check(r, want, rtol=1e-9):
    assert sorted(r.coefnames) == sorted(want)
    np.testing.assert_allclose(r.coef(), [want[n][0] for n in r.coefnames], rtol=rtol, atol=1e-11)
    np.testing.assert_allclose(np.diag(r.vcov()), [want[n][1] for n in r.coefnames], rtol=rtol)


@pytest.mark.parametrize("agg", ["simple", "group", "calendar", "event"])
@pytest.mark.parametrize("kw", [dict(cluster="unit"), dict(cluster="state", weights="w")])
def test_equals_manual(panel, executor, kw, agg, tmp_path):
    df, ds = panel
    r = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", agg=agg, executor=executor,
                     workdir=str(tmp_path / "e"), log_every=1e9, **kw)  # fmt: skip
    mdf, cols = _manual(df)
    ref = _reference(mdf, cols, tmp_path, **kw)
    assert r.N == ref.N and r.run["etwfe"]["gref"] == NEVER and r.run["etwfe"]["tref"] == 2000
    _check(r, _averages(ref, cols, mdf, agg))


@pytest.mark.parametrize("crossing_fe", ["dense", "sparse", "iterate"])
def test_no_covariate_every_path(panel, crossing_fe, tmp_path):
    df, ds = panel
    r = dfeols.etwfe(ds, "y ~ 1 | unit + year", cohort="g", period="year", agg=None, cluster="unit",
                     crossing_fe=crossing_fe, iter_tol=1e-13, workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    mdf, cols = _manual(df, covariate=False)
    ref = _reference(mdf, cols, tmp_path, covariate=False, cluster="unit")
    assert r.coefnames == [f".Dtreat:g::{c}:year::{p}" for c, p in cols.values()]
    rtol = 1e-7 if crossing_fe == "iterate" else 1e-9
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=rtol, atol=1e-9)
    np.testing.assert_allclose(r.vcov(), ref.vcov(), rtol=rtol, atol=1e-9 * np.abs(ref.vcov()).max())


@pytest.mark.parametrize("agg", ["simple", "event"])
def test_never_treated_controls(panel, agg, tmp_path):
    df, ds = panel
    r = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", cgroup="never", agg=agg,
                     cluster="unit", workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    mdf, cols = _manual(df, cgroup="never")
    ref = _reference(mdf, cols, tmp_path, cluster="unit")
    _check(r, _averages(ref, cols, mdf, agg, cgroup="never"))
    if agg == "event":
        assert "event::-1" not in r.coefnames and "event::-2" in r.coefnames  # leads, less the reference


def test_no_never_treated_cohort(tmp_path):
    """Not-yet-treated controls with every cohort treated: the last cohort is the reference
    and its periods from its treatment on leave the sample."""
    df = _panel(never=False)
    ds = _prep(df, tmp_path / "ds")
    r = dfeols.etwfe(ds, "y ~ 1 | unit + year", cohort="g", period="year", cluster="unit",
                     workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    assert r.run["etwfe"]["gref"] == 2010 and r.run["etwfe"]["cut"] == 2010
    cut = df.filter(pl.col("year") < 2010)
    assert r.N == cut.height
    mdf, cols = _manual(cut, gref=2010, covariate=False)
    ref = _reference(mdf, cols, tmp_path, covariate=False, cluster="unit")
    _check(r, _averages(ref, cols, mdf, "simple", covariate=False))


def test_aggregate_without_refit_and_record(panel, tmp_path):
    import estrec

    df, ds = panel
    r = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", cluster="unit",
                     workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    rec = json.loads((tmp_path / "e" / "result.estrec.json").read_text())
    assert not [m for m in estrec.validate(rec) if m.level in ("error", "warning")]
    assert rec["meta"]["estimator"] == {"family": "did", "method": "extended_twfe"}
    assert rec["meta"]["profiles"][:2] == ["inference/0.1", "did/0.1"]
    did = rec["specification"]["did"]
    assert did["comparison"] == "not_yet_treated" and did["cohort"] == "g" and did["covariates"] == ["x"]
    assert [p["did"] for p in rec["parameters"]] == [{"type": "simple"}]
    assert rec["specification"]["call"].startswith("dfeols.etwfe(ds, 'y ~ x | unit + year', cohort='g', period='year'")
    assert rec["metrics"]["df_model"] > 50  # the regression's coefficients, not the one row
    for agg, kind in (("group", "group"), ("calendar", "calendar"), ("event", "event"), (None, "att_gt")):
        a = dfeols.etwfe_aggregate(dfeols.Result.load(tmp_path / "e" / "result.json"), agg)
        full = a.to_estimation()
        assert {p["did"]["type"] for p in full["parameters"] if "did" in p} == {kind}
    ev = dfeols.etwfe_aggregate(r, "event")
    assert ev.coefnames[0] == "event::0" and len(ev.coefnames) == 12
    assert abs(ev.wald([{"event::0": 1, "event::1": -1}])["F"]) >= 0


def test_design_and_errors(panel, tmp_path):
    pairs = [(c, p) for c in (3, 5, 9) for p in range(1, 8)]
    d = design(pairs)
    assert d["gref"] == 9 and d["tref"] == 1 and d["cut"] is None
    assert (3, 3) in d["cells"] and (3, 2) not in d["cells"] and all(c != 9 for c, _ in d["cells"])
    n = design(pairs, "never")
    assert (3, 1) in n["cells"] and (3, 2) not in n["cells"]
    last = design([(c, p) for c in (3, 5) for p in range(1, 8)])
    assert last["gref"] == 5 and last["cut"] == 5 and all(p < 5 for _, p in last["treated"])
    with pytest.raises(ValueError, match="never-treated"):
        design([(c, p) for c in (3, 5) for p in range(1, 8)], "never")
    df, ds = panel
    with pytest.raises(NotImplementedError):
        dfeols.etwfe(ds, "y ~ i(state) | unit + year", cohort="g", period="year", workdir=str(tmp_path))
    with pytest.raises(ValueError, match="agg="):
        dfeols.etwfe(ds, "y ~ 1 | unit + year", cohort="g", period="year", agg="period",
                     workdir=str(tmp_path / "x"), log_every=1e9)  # fmt: skip


def _has_r() -> bool:
    if shutil.which("Rscript") is None:
        return False
    r = subprocess.run(["Rscript", "-e", "library(etwfe); library(jsonlite)"], capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _has_r(), reason="needs Rscript with etwfe, marginaleffects and jsonlite")
@pytest.mark.parametrize("spec", ["cohort_fe", "unit_fe_never", "unit_fe_weights"])
def test_vs_r_etwfe(panel, spec, tmp_path):
    """R etwfe 0.6.2 and emfx: the regression's coefficients and names to 1e-8; every emfx
    average to 1e-8, its standard error to 1e-5 (marginaleffects differentiates numerically)."""
    df, ds = panel
    df.write_csv(tmp_path / "p.csv")
    r_call, f, kw = {
        "cohort_fe": ("etwfe(y ~ x, tvar = year, gvar = g, data = d, vcov = ~state)", "y ~ x | g + year",
                      dict(cluster="state")),
        "unit_fe_never": ('etwfe(y ~ x, tvar = year, gvar = g, data = d, ivar = unit, cgroup = "never", vcov = ~unit)',
                          "y ~ x | unit + year", dict(cluster="unit", cgroup="never")),
        "unit_fe_weights": ("etwfe(y ~ 0, tvar = year, gvar = g, data = d, ivar = unit, vcov = ~unit, weights = ~w)",
                            "y ~ 1 | unit + year", dict(cluster="unit", weights="w")),
    }[spec]  # fmt: skip
    script = f"""
    suppressMessages({{library(etwfe); library(jsonlite)}})
    d <- read.csv("{tmp_path}/p.csv")
    m <- {r_call}
    col <- c(simple = NA, group = "g", calendar = "year", event = "event")
    out <- list()
    for (ty in names(col)) {{
      e <- emfx(m, type = ty)
      out[[ty]] <- list(names = if (ty == "simple") "ATT" else as.character(e[[col[[ty]]]]), b = e$estimate, se = e$std.error)
    }}
    ct <- fixest::coeftable(m)
    out$cells <- list(names = rownames(ct), b = unname(ct[, 1]), se = unname(ct[, 2]), N = nobs(m))
    write_json(out, "{tmp_path}/r.json", digits = 15, auto_unbox = TRUE, na = "null")
    """
    subprocess.run(["Rscript", "-e", script], check=True, capture_output=True)
    R = json.loads((tmp_path / "r.json").read_text())
    r = dfeols.etwfe(ds, f, cohort="g", period="year", agg=None, drop_singletons=False,
                     workdir=str(tmp_path / "e"), log_every=1e9, **kw)  # fmt: skip
    ref = dict(zip(R["cells"]["names"], zip(R["cells"]["b"], R["cells"]["se"])))
    assert r.N == R["cells"]["N"] and sorted(r.coefnames) == sorted(ref)
    np.testing.assert_allclose(r.coef(), [ref[n][0] for n in r.coefnames], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), [ref[n][1] for n in r.coefnames], rtol=1e-8)
    pre = {"simple": "", "group": "g::", "calendar": "year::", "event": "event::"}
    for agg in pre:
        a = dfeols.etwfe_aggregate(r, agg)
        names = R[agg]["names"] if isinstance(R[agg]["names"], list) else [R[agg]["names"]]
        ref = {("ATT" if agg == "simple" else pre[agg] + n): (b, s)
               for n, b, s in zip(names, np.atleast_1d(R[agg]["b"]), np.atleast_1d(R[agg]["se"]))}  # fmt: skip
        # R also lists rows with no coefficient behind them, as zeros
        assert all(ref[n][0] == 0 for n in ref if n not in a.coefnames)
        np.testing.assert_allclose(a.coef(), [ref[n][0] for n in a.coefnames], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), [ref[n][1] for n in a.coefnames], rtol=1e-5)


def _poisson_panel(seed=7, n_units=500):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), len(YEARS))
    t = np.tile(YEARS, n_units)
    g = rng.choice([2003, 2006, 2008, NEVER], n_units)
    G = g[unit]
    D = (t >= G).astype(float)
    x = rng.normal(size=len(t)) * 0.5 + 0.2 * (G == 2006)
    mu = np.exp(0.5 + 0.3 * rng.normal(size=n_units)[unit] + 0.05 * (t - 2000) + 0.2 * x
                + (0.3 + 0.05 * np.clip(t - G, 0, None) + 0.1 * x) * D)  # fmt: skip
    df = pl.DataFrame({"unit": unit, "year": t, "g": G, "y": rng.poisson(mu).astype(float), "x": x,
                       "state": unit % 25, "w": 0.5 + (unit % 7) / 3})  # fmt: skip
    return df.filter(pl.Series(rng.uniform(size=df.height) > 0.1))


@pytest.fixture(scope="module")
def ppanel(tmp_path_factory):
    df = _poisson_panel()
    return df, _prep(df, tmp_path_factory.mktemp("etwfe_p"))


@pytest.mark.parametrize("agg", ["simple", "group", "calendar", "event"])
def test_poisson_equals_manual(ppanel, executor, agg, tmp_path):
    """family="poisson": fit_glm with the cohort and period as dummies (no FEs), and each
    average of exp(eta) - exp(eta0) over the treated rows, with the delta method's variance,
    computed here from fit_glm on the dummies built by hand."""
    df, ds = ppanel
    r = dfeols.etwfe(ds, "y ~ x", cohort="g", period="year", family="poisson", agg=agg, cluster="unit",
                     executor=executor, workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    mdf, cols = _manual(df)
    ref_ds = _prep(mdf, tmp_path / "manual")
    terms = ["x", f"x:i(g, ref={NEVER})", "x:i(year, ref=2000)"] + list(cols) + [n + "_x" for n in cols]
    terms += [f"i(g, ref={NEVER})", "i(year, ref=2000)"]
    ref = dfeols.fit_glm(ref_ds, f"y ~ {' + '.join(terms)}", "poisson", cluster="unit",
                         workdir=str(tmp_path / "m"), log_every=1e9)  # fmt: skip
    b = dict(zip(ref.coefnames, ref.coef()))
    pos = {n: i for i, n in enumerate(ref.coefnames)}
    names = list(ref.coefnames)
    rows = mdf.filter(pl.col("treated"))

    def X(frame, zero_cells):
        cols_ = []
        for n in names:
            if n == "Intercept":
                cols_.append(np.ones(frame.height))
            elif n in frame.columns:
                cols_.append(np.zeros(frame.height) if (zero_cells and n.startswith("d_")) else frame[n].to_numpy())
            else:  # i() terms
                lhs, _, lev = n.rpartition("::")
                var, xv = (lhs, None) if ":" not in lev else (lhs, lev.split(":")[1])
                lev = lev.split(":")[0]
                col = (frame[var].cast(pl.Int64) == int(lev)).cast(pl.Float64).to_numpy()
                cols_.append(col * frame["x"].to_numpy() if n.endswith(":x") else col)
        return np.column_stack(cols_)

    key = {"simple": pl.lit("ATT"), "group": pl.format("g::{}", "g"), "calendar": pl.format("year::{}", "year"),
           "event": pl.format("event::{}", pl.col("year") - pl.col("g"))}[agg]  # fmt: skip
    want = {}
    beta = np.array([b[n] for n in names])
    for (k,), grp in rows.with_columns(key=key).group_by("key"):
        X1, X0 = X(grp, False), X(grp, True)
        e1, e0 = np.exp(X1 @ beta), np.exp(X0 @ beta)
        grad = (e1[:, None] * X1 - e0[:, None] * X0).mean(0)
        if grad.any():
            want[k] = ((e1 - e0).mean(), grad @ ref.vcov() @ grad)
    _check(r, want, rtol=1e-7)


def test_poisson_record(ppanel, tmp_path):
    """family="poisson" writes a record claiming did/0.1 and glm/0.1, with fit_glm's
    deviance and log-likelihood and the averaged effects as rows."""
    import estrec

    df, ds = ppanel
    r = dfeols.etwfe(ds, "y ~ x", cohort="g", period="year", family="poisson", agg="event", cluster="unit",
                     workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    rec = json.loads((tmp_path / "e" / "result.estrec.json").read_text())
    assert not [m for m in estrec.validate(rec, base_dir=tmp_path / "e") if m.level in ("error", "warning")]
    assert rec["meta"]["estimator"] == {"family": "did", "method": "extended_twfe", "distribution": "poisson",
                                        "link": "log"}  # fmt: skip
    assert {"inference/0.1", "did/0.1", "glm/0.1"} <= set(rec["meta"]["profiles"])
    assert "linear-fe/0.1" not in rec["meta"]["profiles"]
    g = r.options["glm"]
    assert rec["metrics"]["deviance"] == pytest.approx(g["deviance"])
    assert rec["metrics"]["log_lik"] == pytest.approx(g["log_lik"])
    assert "r2" not in rec["metrics"] and "rss" not in rec["metrics"]
    assert rec["structures"]["numerics"]["converged"] is True
    assert [p["term"] for p in rec["parameters"]] == list(r.coefnames)
    assert {p["did"]["type"] for p in rec["parameters"]} == {"event"}
    assert np.allclose([p["estimate"] for p in rec["parameters"]], r.coef(), rtol=1e-12)
    assert rec["specification"]["call"].startswith("dfeols.etwfe(ds, 'y ~ x', cohort='g', period='year', "
                                                   "family='poisson'")  # fmt: skip


def test_poisson_errors(ppanel, tmp_path):
    df, ds = ppanel
    with pytest.raises(ValueError, match="no FE part"):
        dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", family="poisson", workdir=str(tmp_path))


@pytest.mark.parametrize("formula,kw", [("y ~ 1", dict(cluster="state")),
                                        ("y ~ 1", dict(cluster="state", weights="w"))])
def test_poisson_cells_equal_rows(ppanel, formula, kw, tmp_path):
    """family="poisson", cells=True: fit_glm on the cohort x period x cluster cells; the
    regression, every average and their SEs equal the rows' fit (tol 1e-14: the SEs come from
    the last step's weights, so they carry the last step's size)."""
    df, ds = ppanel
    out = {}
    for cells in (False, True):
        r = dfeols.etwfe(ds, formula, cohort="g", period="year", family="poisson", agg=None, cells=cells,
                         workdir=str(tmp_path / str(cells)), log_every=1e9, record=False, tol=1e-14,
                         beta_tol=None, adaptive_tol=False, fe_tol=1e-13, **kw)  # fmt: skip
        out[cells] = r
    a, b = out[False], out[True]
    assert b.N == a.N and b.coefnames == a.coefnames
    assert b.options["glm"]["cells"]["cells"] < b.N
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-7, atol=1e-10)
    scale = lambda V: 1e-7 * np.abs(np.diag(V)).max()  # off-diagonals near 0: relative to the diagonal
    np.testing.assert_allclose(b.vcov(), a.vcov(), rtol=1e-6, atol=scale(a.vcov()))
    for agg in ("simple", "event"):
        ea, eb = dfeols.etwfe_aggregate(a, agg), dfeols.etwfe_aggregate(b, agg)
        np.testing.assert_allclose(eb.coef(), ea.coef(), rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(eb.vcov(), ea.vcov(), rtol=1e-6, atol=scale(ea.vcov()))


def test_poisson_predict(ppanel, tmp_path):
    """predict= with family="poisson": fit_glm's prediction files; mu = exp(xb + d), and with the
    cohort and period dummies in the model each cohort's and each period's y - mu sums to 0."""
    df, ds = ppanel
    r = dfeols.etwfe(ds, "y ~ x", cohort="g", period="year", family="poisson", workdir=str(tmp_path / "e"),
                     log_every=1e9, record=False, predict=str(tmp_path / "p"), predict_keep=["g", "year"])  # fmt: skip
    P = pl.read_parquet(tmp_path / "p" / "*.parquet")
    assert P.height == r.N
    np.testing.assert_allclose(np.exp((P["xb"] + P["d"]).to_numpy()), P["mu"].to_numpy(), rtol=1e-12)
    e = P["resid"].to_numpy()
    for c in ("g", "year"):
        _, g = np.unique(P[c].to_numpy(), return_inverse=True)
        assert np.abs(np.bincount(g, weights=e)).max() < 1e-6 * np.abs(e).sum()


@pytest.mark.skipif(not _has_r(), reason="needs Rscript with etwfe, marginaleffects and jsonlite")
@pytest.mark.parametrize("formula,weights", [("y ~ x", None), ("y ~ 1", None), ("y ~ x", "w")])
def test_poisson_vs_r_etwfe(ppanel, formula, weights, tmp_path):
    """R etwfe(family = "poisson") and emfx: coefficients to 1e-8, every average to 1e-8 and
    its standard error to 1e-5 (marginaleffects differentiates numerically). With weights the
    fit is weighted and the averages are not (emfx's, as for the linear model)."""
    df, ds = ppanel
    df.write_csv(tmp_path / "p.csv")
    rf = "y ~ x" if formula == "y ~ x" else "y ~ 0"
    script = f"""
    suppressMessages({{library(etwfe); library(jsonlite)}})
    d <- read.csv("{tmp_path}/p.csv")
    m <- etwfe({rf}, tvar = year, gvar = g, data = d, family = "poisson", vcov = ~unit{", weights = ~w" if weights else ""})
    col <- c(simple = NA, group = "g", calendar = "year", event = "event")
    out <- list()
    for (ty in names(col)) {{
      e <- emfx(m, type = ty)
      out[[ty]] <- list(names = if (ty == "simple") "ATT" else as.character(e[[col[[ty]]]]), b = e$estimate, se = e$std.error)
    }}
    ct <- fixest::coeftable(m)
    out$cells <- list(names = rownames(ct), b = unname(ct[, 1]), se = unname(ct[, 2]))
    write_json(out, "{tmp_path}/r.json", digits = 15, auto_unbox = TRUE, na = "null")
    """
    subprocess.run(["Rscript", "-e", script], check=True, capture_output=True)
    R = json.loads((tmp_path / "r.json").read_text())
    r = dfeols.etwfe(ds, formula, cohort="g", period="year", family="poisson", agg=None, cluster="unit",
                     weights=weights, workdir=str(tmp_path / "e"), log_every=1e9)  # fmt: skip
    ref = {n.replace("(Intercept)", "Intercept"): (b, s) for n, b, s in zip(R["cells"]["names"], R["cells"]["b"], R["cells"]["se"])}
    assert sorted(r.coefnames) == sorted(ref)
    np.testing.assert_allclose(r.coef(), [ref[n][0] for n in r.coefnames], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), [ref[n][1] for n in r.coefnames], rtol=1e-8)
    pre = {"simple": "", "group": "g::", "calendar": "year::", "event": "event::"}
    for agg in pre:
        a = dfeols.etwfe_aggregate(r, agg)
        names = R[agg]["names"] if isinstance(R[agg]["names"], list) else [R[agg]["names"]]
        ref = {("ATT" if agg == "simple" else pre[agg] + n): (b, s)
               for n, b, s in zip(names, np.atleast_1d(R[agg]["b"]), np.atleast_1d(R[agg]["se"]))}  # fmt: skip
        assert all(ref[n][0] == 0 for n in ref if n not in a.coefnames)
        np.testing.assert_allclose(a.coef(), [ref[n][0] for n in a.coefnames], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), [ref[n][1] for n in a.coefnames], rtol=1e-5)


@pytest.mark.parametrize("agg", [None, "simple", "event"])
@pytest.mark.parametrize("kw", [dict(cluster="unit"), dict(vcov="iid", weights="w")])
def test_cells_equals_rows(panel, kw, agg, tmp_path):
    df, ds = panel
    a = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", agg=agg, workdir=str(tmp_path / "r"),
                     log_every=1e9, record=False, **kw)  # fmt: skip
    b = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", agg=agg, workdir=str(tmp_path / "c"),
                     log_every=1e9, record=False, cells=True, **kw)  # fmt: skip
    assert a.N == b.N and a.coefnames == b.coefnames
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(b.vcov(), a.vcov(), rtol=1e-9, atol=1e-12 * np.abs(a.vcov()).max())


def test_predict(panel, tmp_path):
    """predict=: x'b + FE part + residual is y on every row of the sample."""
    df, ds = panel
    keep = ["unit", "year"]
    r = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="g", period="year", cluster="unit",
                     workdir=str(tmp_path / "e"), log_every=1e9, record=False,
                     predict=str(tmp_path / "p"), predict_keep=keep)  # fmt: skip
    P = pl.read_parquet(tmp_path / "p" / "*.parquet")
    assert P.height == r.N
    y = P.join(df.select(*keep, "y"), on=keep)
    np.testing.assert_allclose((y["xb"] + y["d"] + y["resid"]).to_numpy(), y["y"].to_numpy(), atol=1e-9)
