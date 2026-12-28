"""dfeols.sunab and dfeols.eventstudy: equal to the same regression with the dummies built by
hand as columns of the data (`dfeols.fit`, itself checked against pyfixest elsewhere) and
aggregated here; and to fixest's `sunab()` where Rscript and fixest are installed."""

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import dfeols
from dfeols.event import design

warnings.filterwarnings("ignore")

STATA = "/usr/local/stata18/stata-mp"
NEVER, LATE, ALWAYS = 9999, 2012, 2000  # never treated; treated after the data end; from its start
YEARS = list(range(2000, 2012))


def _panel(seed=5, n_units=500, always=True):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), len(YEARS))
    t = np.tile(YEARS, n_units)
    g = rng.choice([NEVER, 2003, 2006, 2008, LATE] + ([ALWAYS] if always else []), n_units)
    G = g[unit]
    D = (t >= G).astype(float)
    y = (
        rng.normal(size=n_units)[unit]
        + 0.1 * (t - 2000)
        + (1 + 0.2 * np.clip(t - G, 0, None) + 0.3 * (G == 2003)) * D
        + rng.normal(size=len(t))
    )
    df = pl.DataFrame({
        "unit": unit, "year": t, "g": G, "y": y, "y2": y + rng.normal(size=len(t)), "state": unit % 25,
        "w": rng.uniform(0.5, 2, len(t)), "x": rng.normal(size=len(t)),
    })  # fmt: skip
    return df.filter(pl.Series(rng.uniform(size=df.height) > 0.1))


def _manual(df, ref_p=(-1,), ref_c=(), pooled=False, window=None):
    """The dummies as columns: (frame, {column: (relative period, cohort)}), built from the
    rules directly: cohorts not among the periods and cohorts seen only before treatment are
    controls; sunab drops always-treated cohorts' rows."""
    rel = pl.col("year") - pl.col("g")
    seen = df.filter(pl.col("g").is_in(YEARS)).group_by("g").agg(lo=rel.min(), hi=rel.max())
    control = set(seen.filter(pl.col("hi") < 0)["g"]) if not pooled else set()
    always = set(seen.filter(pl.col("lo") >= 0)["g"])
    if not pooled:
        df = df.filter(~pl.col("g").is_in(sorted(always)))
    treated = sorted(set(df["g"].unique()) & set(YEARS) - control - set(ref_c))
    cols = {}
    b = rel.clip(*window) if window else rel
    pairs = df.filter(pl.col("g").is_in(treated)).select(b=b, g="g").unique().sort("b", "g")
    for r_, c in pairs.iter_rows():
        if r_ in ref_p:
            continue
        name = f"d_{r_}".replace("-", "m") + ("" if pooled else f"_{c}")
        if name not in cols:
            cols[name] = (r_, None if pooled else c)
    exprs = [
        (pl.col("g").is_in(treated) & (b == r_) & (pl.lit(True) if c is None else pl.col("g") == c))
        .cast(pl.Float64)
        .alias(n)
        for n, (r_, c) in cols.items()
    ]
    return df.with_columns(exprs), cols


def _prep(df, path, partition="unit"):
    return dfeols.prep(df, shard_dir=path, partition=partition, fixed_effects=["unit", "year"],
                       clusters=["unit", "state"], target_rows=1500)  # fmt: skip


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    df = _panel()
    return df, _prep(df, tmp_path_factory.mktemp("event"))


def _reference(df, cols, tmp_path, formula="y ~ x | unit + year", **kw):
    ds = _prep(df, tmp_path / "manual")
    lhs, rhs = formula.split("~")
    head, fe = rhs.split("|")
    terms = [] if head.strip() in ("1", "0") else [head.strip()]
    f = f"{lhs.strip()} ~ {' + '.join(terms + list(cols))} | {fe.strip()}"
    return dfeols.fit(ds, f, workdir=str(tmp_path / "manual_fit"), record=False, log_every=1e9, **kw)


def _aggregated(ref, cols, df, agg, weights=None, y=None):
    """(names, b, V): the hand-built fit's dummies averaged with their (weighted) row shares."""
    pos = {n: i for i, n in enumerate(ref.coefnames)}
    w = df[weights].to_numpy() if weights else np.ones(df.height)
    share = {n: float((df[n].to_numpy() * w).sum()) for n in cols if n in pos}
    groups = {}
    for n, (r_, c) in cols.items():
        if n not in pos:
            continue
        if agg == "period":
            groups.setdefault(f"year::{r_}", []).append(n)
        elif r_ >= 0:
            groups.setdefault("ATT" if agg == "att" else f"cohort::{c}", []).append(n)
    names = [n for n in ref.coefnames if n not in cols] + list(groups)
    A = np.zeros((len(names), len(ref.coefnames)))
    for i, n in enumerate(names):
        if n in pos:
            A[i, pos[n]] = 1
        else:
            s = np.array([share[m] for m in groups[n]])
            A[i, [pos[m] for m in groups[n]]] = s / s.sum()
    return names, A @ ref.coef(y), A @ ref.vcov(y) @ A.T


def _close(r, names, b, V, rtol=1e-9, y=None):
    assert sorted(r.coefnames) == sorted(names)
    o = [r.coefnames.index(n) for n in names]
    np.testing.assert_allclose(r.coef(y)[o], b, rtol=rtol, atol=1e-11)
    np.testing.assert_allclose(r.vcov(y)[np.ix_(o, o)], V, rtol=rtol, atol=1e-11 * np.abs(V).max())


CASES = [
    dict(cluster="unit"),
    dict(cluster="state", weights="w"),  # a cluster crossing the partition
    dict(vcov="hetero"),
]


@pytest.mark.parametrize("agg", ["period", "att", "cohort"])
@pytest.mark.parametrize("kw", CASES)
def test_sunab_equals_manual(panel, executor, kw, agg, tmp_path):
    df, ds = panel
    r = dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", agg=agg, executor=executor,
                     workdir=str(tmp_path / "s"), log_every=1e9, **kw)  # fmt: skip
    mdf, cols = _manual(df)
    ref = _reference(mdf, cols, tmp_path, **kw)
    assert r.N == ref.N
    _close(r, *_aggregated(ref, cols, mdf, agg, kw.get("weights")))
    info = r.run["sunab"]
    assert info["never_treated"] == [LATE, NEVER] and info["always_treated"] == [ALWAYS]
    assert info["n_always_treated_dropped"] == df.filter(pl.col("g") == ALWAYS).height
    assert r.tidy().shape[0] == len(r.coefnames)


@pytest.mark.parametrize("crossing_fe", ["dense", "sparse", "iterate"])
def test_sunab_cells_every_path(panel, crossing_fe, tmp_path):
    """agg=None: every cohort x period coefficient, named as fixest names them."""
    df, ds = panel
    r = dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", agg=None, cluster="unit",
                     crossing_fe=crossing_fe, iter_tol=1e-13, workdir=str(tmp_path / "s"), log_every=1e9)  # fmt: skip
    mdf, cols = _manual(df)
    ref = _reference(mdf, cols, tmp_path, cluster="unit")
    names = ["x"] + [f"year::{r_}:cohort::{c}" for r_, c in cols.values()]
    assert r.coefnames == names
    rtol = 1e-7 if crossing_fe == "iterate" else 1e-9
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=rtol, atol=1e-9)
    np.testing.assert_allclose(r.vcov(), ref.vcov(), rtol=rtol, atol=1e-9 * np.abs(ref.vcov()).max())


def test_sunab_references_and_outcomes(panel, tmp_path):
    """ref_c, several ref_p (with .F), two outcomes, no covariate."""
    df, ds = panel
    r = dfeols.sunab(ds, "y + y2 ~ 1 | unit + year", cohort="g", period="year", ref_p=[".F", -1], ref_c=2008,
                     cluster="unit", workdir=str(tmp_path / "s"), log_every=1e9)  # fmt: skip
    assert r.run["sunab"]["ref_p"] == [-8, -1] and r.run["sunab"]["ref_c"] == [2008]
    mdf, cols = _manual(df, ref_p=(-8, -1), ref_c=(2008,))
    ref = _reference(mdf, cols, tmp_path, formula="y + y2 ~ 1 | unit + year", cluster="unit")
    for y in ("y", "y2"):
        _close(r, *_aggregated(ref, cols, mdf, "period", y=y), y=y)


def test_sunab_aggregate_without_refit(panel, tmp_path):
    df, ds = panel
    kw = dict(cohort="g", period="year", cluster="unit", log_every=1e9)
    r = dfeols.sunab(ds, "y ~ x | unit + year", workdir=str(tmp_path / "a"), **kw)
    att = dfeols.sunab_aggregate(dfeols.Result.load(tmp_path / "a" / "result.json"), "att")
    direct = dfeols.sunab(ds, "y ~ x | unit + year", agg="att", workdir=str(tmp_path / "b"), **kw)
    assert att.coefnames == direct.coefnames == ["x", "ATT"]
    np.testing.assert_allclose(att.coef(), direct.coef(), rtol=1e-12)
    np.testing.assert_allclose(att.vcov(), direct.vcov(), rtol=1e-12)
    shares = r.run["sunab"]["shares"]["year::0"]
    assert abs(sum(shares.values()) - 1) < 1e-12 and len(shares) == 3
    cells = dfeols.sunab_aggregate(r, None)
    assert len(cells.coefnames) == 1 + len(r.run["sunab"]["cells"])


@pytest.mark.parametrize("window", [None, (-3, 4)])
def test_eventstudy_equals_manual(panel, executor, window, tmp_path):
    df, ds = panel
    r = dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="g", period="year", window=window, cluster="unit",
                          executor=executor, workdir=str(tmp_path / "s"), log_every=1e9)  # fmt: skip
    mdf, cols = _manual(df, pooled=True, window=window)
    ref = _reference(mdf, cols, tmp_path, cluster="unit")
    assert r.N == ref.N == df.height  # always-treated rows stay
    assert r.coefnames == ["x"] + [f"year::{r_}" for r_, _ in cols.values()]
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(r.vcov(), ref.vcov(), rtol=1e-9, atol=1e-11 * np.abs(ref.vcov()).max())
    if window:
        assert r.coefnames[1] == "year::-3" and r.coefnames[-1] == "year::4"


def test_event_tests_and_wald(panel, tmp_path):
    df, ds = panel
    r = dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="g", period="year", cluster="unit",
                          workdir=str(tmp_path / "s"), log_every=1e9)  # fmt: skip
    t = dfeols.event_tests(r)
    leads = [n for n in r.coefnames if n.startswith("year::-")]
    i = [r.coefnames.index(n) for n in leads]
    b, V = r.coef()[i], r.vcov()[np.ix_(i, i)]
    W = float(b @ np.linalg.solve(V, b))
    assert t["leads"]["q"] == len(leads) and abs(t["leads"]["wald"] - W) < 1e-9 * W
    assert t["lags"]["p"] < 1e-10  # the effect is there
    assert abs(r.wald([{"year::0": 1, "year::1": -1}], r=0.0)["F"] - r.wald([{"year::1": 1, "year::0": -1}])["F"]) < 1e-9
    with pytest.raises(KeyError):
        r.wald(["nope"])


def test_record(panel, tmp_path):
    import estrec

    df, ds = panel
    for agg, kind in (("period", "event"), ("att", "simple"), ("cohort", "group"), (None, "att_gt")):
        wd = tmp_path / str(agg)
        dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", agg=agg, cluster="unit",
                     workdir=str(wd), log_every=1e9)  # fmt: skip
        rec = json.loads((wd / "result.estrec.json").read_text())
        assert not [m for m in estrec.validate(rec) if m.level in ("error", "warning")]
        assert rec["meta"]["estimator"] == {"family": "did", "method": "sun_abraham"}
        assert rec["meta"]["profiles"][:2] == ["inference/0.1", "did/0.1"]
        assert rec["specification"]["did"] == {
            "time": "year", "unit": "unit", "cohort": "g", "panel": True, "comparison": "never_treated"}  # fmt: skip
        assert rec["specification"]["call"].startswith("dfeols.sunab(ds, 'y ~ x | unit + year', cohort='g'")
        kinds = [p["did"]["type"] for p in rec["parameters"] if "did" in p]
        assert kinds and set(kinds) == {kind} and "did" not in rec["parameters"][0]
        assert rec["specification"]["sample"]["dropped"]["always_treated"] > 0
        assert rec["metrics"]["df_model"] == 1 + len(rec["extensions"]["dfeols"]["sunab"]["cells"])
        cohorts = rec["structures"]["did"]["cohorts"]
        assert sum(c["n_rows"] for c in cohorts) == df.height
        assert [c["cohort"] for c in cohorts if c.get("never_treated")] == [LATE, NEVER]
    wd = tmp_path / "es"
    dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="g", period="year", cluster="unit", window=(-3, 4),
                      workdir=str(wd), log_every=1e9)  # fmt: skip
    rec = json.loads((wd / "result.estrec.json").read_text())
    assert not [m for m in estrec.validate(rec) if m.level in ("error", "warning")]
    assert "linear-fe/0.1" in rec["meta"]["profiles"]
    assert rec["specification"]["call"].startswith("dfeols.eventstudy(ds, ")


def test_design_rules():
    pairs = [(c, p) for c in (0, 3, 5, 9, 1) for p in range(1, 8)] + [(7, p) for p in range(1, 7)]
    d = design(pairs)
    # 0 and 9 are not periods; 7 is seen only before its treatment; 1 only from its treatment on
    assert d["never"] == [0, 7, 9] and d["always"] == [1]
    assert {c for c, _, _ in d["cells"]} == {3, 5}
    assert -1 not in d["rel"] and d["first"] == -6 and d["last"] == 6
    p = design(pairs, pooled=True, window=(-2, 2))
    # pooled: 7's rows are leads and 1's are lags; 9 is not a period, so a control
    assert p["rel"] == [-2, 0, 1, 2] and {c for c, _, _ in p["cells"]} == {1, 3, 5, 7}
    assert len(p["labels"]) == 4 and p["never"] == [0, 9]
    with pytest.raises(ValueError, match="no cohort value is among the periods"):
        design([(0, 1), (0, 2)])
    with pytest.raises(ValueError, match="ref_c"):
        design(pairs, ref_c=4)


def test_errors(panel, tmp_path):
    df, ds = panel
    with pytest.raises(KeyError):
        dfeols.sunab(ds, "y ~ x | unit + year", cohort="nope", period="year", workdir=str(tmp_path))
    with pytest.raises(NotImplementedError):
        dfeols.sunab(ds, "y ~ 1 | unit + year | x ~ w", cohort="g", period="year", workdir=str(tmp_path))
    ds2 = _prep(df.with_columns(g=pl.col("g") + 0.5), tmp_path / "frac")
    with pytest.raises(Exception, match="whole numbers"):
        dfeols.sunab(ds2, "y ~ x | unit + year", cohort="g", period="year", workdir=str(tmp_path / "w"))
    with pytest.raises(ValueError, match="agg="):
        dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", agg="calendar",
                     workdir=str(tmp_path / "x"), log_every=1e9)  # fmt: skip


def _has_fixest() -> bool:
    if shutil.which("Rscript") is None:
        return False
    r = subprocess.run(["Rscript", "-e", "library(fixest); library(jsonlite)"], capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _has_fixest(), reason="needs Rscript with fixest and jsonlite")
@pytest.mark.parametrize("weights", [None, "w"])
def test_vs_fixest(weights, tmp_path):
    """fixest's sunab(): every aggregation, and the cohort x period coefficients, to 1e-8.
    Without an always-treated cohort: fixest keeps such a cohort's rows as controls (and drops
    one unrelated row), dfeols drops them."""
    df = _panel(always=False)
    ds = _prep(df, tmp_path / "ds")
    df.write_csv(tmp_path / "panel.csv")
    wt = ", weights = ~w" if weights else ""
    script = f"""
    suppressMessages(library(fixest)); library(jsonlite)
    d <- read.csv("{tmp_path}/panel.csv")
    m <- feols(y ~ x + sunab(g, year) | unit + year, d, cluster = ~state{wt})
    f <- function(ct) list(names = rownames(ct), b = unname(ct[, 1]), se = unname(ct[, 2]))
    out <- list(period = f(coeftable(m)), att = f(coeftable(summary(m, agg = "att"))),
                cohort = f(coeftable(summary(m, agg = "cohort"))), none = f(coeftable(summary(m, agg = FALSE))),
                N = nobs(m))
    write_json(out, "{tmp_path}/fixest.json", digits = 15, auto_unbox = TRUE)
    """
    subprocess.run(["Rscript", "-e", script], check=True, capture_output=True)
    fx = json.loads((tmp_path / "fixest.json").read_text())
    for agg in ("period", "att", "cohort", None):
        r = dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", agg=agg, cluster="state",
                         weights=weights, workdir=str(tmp_path / f"s{agg}"), log_every=1e9)  # fmt: skip
        ref = fx[agg or "none"]
        assert r.N == fx["N"] and r.coefnames == ref["names"]
        np.testing.assert_allclose(r.coef(), ref["b"], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), ref["se"], rtol=1e-8)


def test_share_variance(panel, tmp_path):
    """share_variance=True: each aggregate's variance gains d' Cov(s) d, with Cov(s) the
    shares' robust covariance from a regression of cohort dummies on the group's rows."""
    df, ds = panel
    for weights in (None, "w"):
        kw = dict(cohort="g", period="year", cluster="unit", weights=weights, log_every=1e9)
        r = dfeols.sunab(ds, "y ~ x | unit + year", share_variance=True, workdir=str(tmp_path / f"s{weights}"), **kw)
        f = dfeols.sunab_aggregate(r, "period", share_variance=False)
        assert r.coefnames == f.coefnames and np.allclose(r.coef(), f.coef(), rtol=1e-14)
        cells = dfeols.sunab_aggregate(r, None)
        mdf, cols = _manual(df)
        # the share regression done directly, on the sample's rows of treated cohorts
        rows = mdf.filter(pl.col("g").is_in([c for _, c in cols.values()]))
        w = rows[weights].to_numpy() if weights else np.ones(rows.height)
        extra = {}
        for rel in sorted({r_ for r_, _ in cols.values()}):
            names = [n for n, (r_, _) in cols.items() if r_ == rel]
            at = rows.select(pl.any_horizontal([pl.col(n) == 1 for n in names])).to_series().to_numpy()
            D = rows.filter(pl.Series(at)).select(names).to_numpy()
            wa = w[at]
            s = (wa @ D) / wa.sum()
            E = D - s
            C = (E * wa[:, None] ** 2).T @ E / wa.sum() ** 2
            d = np.array([cells.coef()[cells.coefnames.index(f"year::{rel}:cohort::{cols[n][1]}")] for n in names])
            extra[f"year::{rel}"] = d @ C @ d
        i = [r.coefnames.index(n) for n in extra]
        np.testing.assert_allclose(np.diag(r.vcov())[i] - np.diag(f.vcov())[i], list(extra.values()), rtol=1e-9, atol=1e-20)
        off = r.vcov() - f.vcov()
        np.fill_diagonal(off, 0)
        assert np.abs(off).max() == 0  # groups share no rows: no covariance added
        assert r.run["sunab"]["share_variance"] and "share_variance=True" in r.run["call"]
        rec = json.loads((tmp_path / f"s{weights}" / "result.estrec.json").read_text())
        assert any(m["code"] == "share_variance" for m in rec["meta"]["messages"])


def _has_stata() -> bool:
    return Path(STATA).exists() and Path("/usr/local/ado/e/eventstudyinteract.ado").exists()


@pytest.mark.skipif(not _has_stata(), reason="needs Stata 18 with eventstudyinteract and avar")
@pytest.mark.parametrize("weights", [None, "w"])
def test_vs_eventstudyinteract(panel, weights, tmp_path):
    """Stata's eventstudyinteract (Sun's own), on the sample without the always-treated cohort
    as Sun and Abraham say: N equal; estimates to 1e-5 (reghdfe's tolerance); standard errors
    to 1e-6 with share_variance=True."""
    df, ds = panel
    df.write_csv(tmp_path / "p.csv")
    leads, lags = range(8, 1, -1), range(0, 9)
    dums = [f"g_m{k}" for k in leads] + [f"g_{k}" for k in lags]
    aw = " [aw=w]" if weights else ""
    gen = "\n".join([f"gen g_m{k} = rel == -{k}" for k in leads] + [f"gen g_{k} = rel == {k}" for k in lags])
    do = f"""
    import delimited using "{tmp_path}/p.csv", clear
    drop if g == 2000
    gen ctrl = (g == 9999 | g == 2012)
    gen first = g if !ctrl
    gen rel = year - first
    {gen}
    eventstudyinteract y {' '.join(dums)}{aw}, absorb(unit year) cohort(first) control_cohort(ctrl) covariates(x) vce(cluster unit)
    matrix b = e(b_iw)
    matrix V = e(V_iw)
    file open fh using "{tmp_path}/s.csv", write replace
    forvalues j = 1/`=colsof(b)' {{
        file write fh %21.15g (b[1,`j']) "," %21.15g (sqrt(V[`j',`j'])) _n
    }}
    file write fh (e(N)) ",0" _n
    file close fh
    """
    (tmp_path / "s.do").write_text(do)
    subprocess.run([STATA, "-q", "-b", "do", "s.do"], cwd=tmp_path, check=True, capture_output=True)
    rows = [[float(v) for v in line.split(",")] for line in (tmp_path / "s.csv").read_text().splitlines() if line.strip()]
    *est, (N, _) = rows
    r = dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", cluster="unit", weights=weights,
                     share_variance=True, workdir=str(tmp_path / "d"), log_every=1e9)  # fmt: skip
    names = [f"year::-{k}" for k in leads] + [f"year::{k}" for k in lags]
    i = [r.coefnames.index(n) for n in names]
    assert r.N == N
    np.testing.assert_allclose(r.coef()[i], [b for b, _ in est], rtol=1e-5)
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov()))[i], [s for _, s in est], rtol=1e-6)


@pytest.mark.parametrize("kw", [dict(agg=None, cluster="unit"),
                                dict(agg="att", cluster="state", weights="w", share_variance=True),
                                dict(agg="cohort", vcov="iid")])  # fmt: skip
def test_sunab_cells_equals_rows(panel, kw, tmp_path):
    """cells=True: the same coefficients, vcov, cell weights and sums of w^2 (share variance)."""
    df, ds = panel
    a = dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", workdir=str(tmp_path / "r"),
                     log_every=1e9, record=False, **kw)  # fmt: skip
    b = dfeols.sunab(ds, "y ~ x | unit + year", cohort="g", period="year", workdir=str(tmp_path / "c"),
                     log_every=1e9, record=False, cells=True, **kw)  # fmt: skip
    assert a.N == b.N and a.coefnames == b.coefnames
    _close(b, a.coefnames, a.coef(), a.vcov(), rtol=1e-9)
    ca, cb = a.run["sunab"]["cells"], b.run["sunab"]["cells"]
    np.testing.assert_allclose([c["weight"] for c in cb], [c["weight"] for c in ca], rtol=1e-12)
    np.testing.assert_allclose([c["weight2"] for c in cb], [c["weight2"] for c in ca], rtol=1e-12)
    assert b.run["sunab"]["n_always_treated_dropped"] == a.run["sunab"]["n_always_treated_dropped"] > 0


def test_eventstudy_cells_equals_rows(panel, tmp_path):
    df, ds = panel
    kw = dict(cluster="state", weights="w", window=(-3, 3), log_every=1e9, record=False)
    a = dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="g", period="year", workdir=str(tmp_path / "r"), **kw)
    b = dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="g", period="year", workdir=str(tmp_path / "c"),
                          cells=True, **kw)  # fmt: skip
    assert a.N == b.N
    _close(b, a.coefnames, a.coef(), a.vcov(), rtol=1e-9)


def test_sunab_predict_equals_manual(panel, tmp_path):
    """predict=: each row's x'b, FE part and residual, as the hand-built dummies' fit."""
    df, ds = panel
    mdf, cols = _manual(df)
    keep = ["unit", "year"]
    _reference(mdf, cols, tmp_path, cluster="unit", predict=str(tmp_path / "pm"), predict_keep=keep)
    for fn, extra in ((dfeols.sunab, {"agg": None}), (dfeols.eventstudy, {})):
        r = fn(ds, "y ~ x | unit + year", cohort="g", period="year", cluster="unit",
               workdir=str(tmp_path / fn.__name__), log_every=1e9, record=False,
               predict=str(tmp_path / f"p_{fn.__name__}"), predict_keep=keep, **extra)  # fmt: skip
        P = pl.read_parquet(tmp_path / f"p_{fn.__name__}" / "*.parquet").sort(keep)
        assert P.height == r.N
        if fn is dfeols.sunab:
            Q = pl.read_parquet(tmp_path / "pm" / "*.parquet").sort(keep)
            for c in ("xb", "d", "resid"):
                np.testing.assert_allclose(P[c].to_numpy(), Q[c].to_numpy(), rtol=1e-9, atol=1e-10)
        y = P.join(df.select(*keep, "y"), on=keep)
        np.testing.assert_allclose((y["xb"] + y["d"] + y["resid"]).to_numpy(), y["y"].to_numpy(), atol=1e-9)
