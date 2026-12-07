"""dfeols.sunab and dfeols.eventstudy: equal to the same regression with the dummies built by
hand as columns of the data (`dfeols.fit`, itself checked against pyfixest elsewhere) and
aggregated here; and to fixest's `sunab()` where Rscript and fixest are installed."""

import json
import shutil
import subprocess
import warnings

import numpy as np
import polars as pl
import pytest

import dfeols
from dfeols.event import design

warnings.filterwarnings("ignore")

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
