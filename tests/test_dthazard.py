"""lpm_dthazard: the Farbmacher-Tauchmann discrete-time hazard IV (docs/design/hazard.md).

The reference sample is built here independently (pandas, per-unit shifts) and fitted by
pyfixest's IV; dfeols must match it, count every dropped row by reason, and keep the
algebra of the paper (b_FD = G b_IV exactly, just identified), except that an i() level seen
only as a predecessor keeps its instrument (overidentified; the references are then a pure
normalisation)."""

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from dfeols.dthazard import DROP_REASONS, lpm_dthazard
from dfeols.formula import pyfixest_tol_kwargs

pf = pytest.importorskip("pyfixest")
warnings.filterwarnings("ignore")

TOL = dict(rtol=1e-8, atol=1e-10)


def hazard_panel(n=3000, T=6, seed=1, movers=0.0, gaps=0.0, missing=0.0):
    """The paper's section 4 DGP (stationary x1, a_i ~ U(-.05, .05), alpha = .1, b = 1) plus a
    random-walk x2 (b = .5), a group g (fixed per unit unless movers > 0), time effects; rows
    after the event are not generated. gaps drops random non-first rows, missing blanks x1."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a = rng.uniform(-0.05, 0.05)
        g = int(rng.integers(0, 4))
        x2 = a + 0.1
        for t in range(1, T + 1):
            if t > 1 and rng.random() < movers:
                g = int(rng.integers(0, 4))
            x1 = a + 0.165 + 0.07 * rng.beta(0.2, 0.2)
            x2 = x2 + 0.05 * (rng.beta(0.2, 0.2) - 0.5)
            p = 0.1 + a + x1 - 0.165 + 0.5 * (x2 - 0.1) + 0.01 * (t % 2) + 0.005 * g
            y = int(rng.random() < p)
            rows.append((i, t, g, x1, x2, y))
            if y:
                break
    df = pl.DataFrame(rows, schema=["uid", "t", "g", "x1", "x2", "y"], orient="row")
    if gaps:
        df = df.filter((pl.col("t") == 1) | (pl.Series(rng.random(df.height)) >= gaps))
    if missing:
        df = df.with_columns(
            pl.when(pl.Series(rng.random(df.height)) < missing).then(None).otherwise(pl.col("x1")).alias("x1")
        )
    start = np.random.default_rng(seed + 100).integers(50, 55, n)
    age = start[df["uid"].to_numpy()] + df["t"].to_numpy() - 1
    return df.with_columns(gt=pl.col("g") * 100 + pl.col("t"), age=pl.Series(age))


def reference_sample(df: pl.DataFrame, j: int, terms=("x1", "x2")):
    """The estimation sample built the slow, obvious way: per unit, a row is kept if the
    rows t-1..t-j exist with complete regressors and the row itself is complete."""
    pdf = df.sort(["uid", "t"]).to_pandas()
    w = [(-1) ** k * math.comb(j, k) for k in range(j + 1)]
    out, why = [], dict.fromkeys(DROP_REASONS, 0)
    for _, u in pdf.groupby("uid", sort=False):
        u = u.reset_index(drop=True)
        tt = u["t"].tolist()
        for r in range(len(u)):
            own = all(np.isfinite(u.loc[r, c]) for c in terms) and not np.isnan(u.loc[r, "y"])
            if not own:
                why["missing"] += 1
            elif r < j:
                why["first_periods"] += 1
            elif tt[r] - tt[r - j] != j:
                why["gap"] += 1
            elif not all(np.isfinite(u.loc[r - k, c]) for k in range(1, j + 1) for c in terms):
                why["missing_lag"] += 1
            else:
                row = u.loc[r].to_dict()
                for c in terms:
                    row[f"D{j}_{c}"] = sum(w[k] * u.loc[r - k, c] for k in range(j + 1))
                out.append(row)
    import pandas as pd

    return pd.DataFrame(out), why


@pytest.fixture(scope="module")
def data():
    return hazard_panel()


@pytest.fixture(scope="module")
def ds(data, tmp_path_factory):
    return dfeols.prep(
        data,
        shard_dir=tmp_path_factory.mktemp("hz"),
        partition="uid",
        fixed_effects=["t", "g^t", "uid", "g"],
        clusters=["uid", "g"],
        target_rows=2000,
    )


def _check(r, m, names):
    t = m.tidy()
    ours = r.tidy()
    np.testing.assert_allclose(ours["Estimate"], t.loc[names, "Estimate"], **TOL)
    np.testing.assert_allclose(ours["Std. Error"], t.loc[names, "Std. Error"], rtol=1e-8)
    assert r.N == m._N


@pytest.mark.parametrize("fe", ["", "t", "g^t"])
@pytest.mark.parametrize("j", [1, 2])
@pytest.mark.parametrize("vcov,cluster", [("hetero", None), ("CRV1", "uid")])
def test_matches_pyfixest_on_hand_built_sample(ds, data, tmp_path, fe, j, vcov, cluster):
    fe_part = f" | {fe}" if fe else ""
    h = lpm_dthazard(
        ds,
        f"y ~ x1 + x2{fe_part}",
        unit="uid",
        time="t",
        diff=j,
        vcov=vcov,
        cluster=cluster,
        workdir=tmp_path,
        log_every=1e9,
    )
    ref, why = reference_sample(data, j)
    assert {k: v for k, v in h.sample["dropped"].items()} == {
        k: v for k, v in why.items() if k != "after_event"
    }
    pv = {"CRV1": "uid"} if vcov == "CRV1" else vcov
    pfe = f" | {fe}" if fe else ""
    tol = pyfixest_tol_kwargs(1e-13)
    # two endogenous: dfeols.fit (checked against fixest in test_iv) on the hand-built sample
    rds = dfeols.prep(
        pl.from_pandas(ref),
        shard_dir=tmp_path / "ref",
        partition="uid",
        fixed_effects=["t", "g^t"],
        clusters=["uid"],
        target_rows=100_000,
    )
    r = dfeols.fit(
        rds,
        f"y ~ 1{pfe} | x1 + x2 ~ D{j}_x1 + D{j}_x2",
        vcov=vcov,
        cluster=cluster,
        log_every=1e9,
        workdir=tmp_path / "rfit",
        record=False,
    )
    np.testing.assert_allclose(h.iv.coef(), r.coef(), **TOL)
    np.testing.assert_allclose(h.iv.vcov(), r.vcov(), rtol=1e-8, atol=1e-14)
    assert h.iv.N == r.N
    m = pf.feols(f"y ~ D{j}_x1 + D{j}_x2{pfe}", data=ref, vcov=pv, **tol)
    _check(h.fd, m, h.fd.coefnames)
    m = pf.feols(f"y ~ x1 + x2{pfe}", data=ref, vcov=pv, **tol)
    _check(h.ols, m, h.ols.coefnames)
    # one endogenous: pyfixest directly
    h1 = lpm_dthazard(
        ds,
        f"y ~ x1{fe_part}",
        unit="uid",
        time="t",
        diff=j,
        vcov=vcov,
        cluster=cluster,
        workdir=tmp_path / "one",
        log_every=1e9,
    )
    ref1, _ = reference_sample(data, j, terms=("x1",))
    m = pf.feols(f"y ~ 1{pfe} | x1 ~ D{j}_x1", data=ref1, vcov=pv, **tol)
    _check(h1.iv, m, h1.iv.coefnames)


def test_reduced_form_is_G_times_b(ds, tmp_path):
    """Just identified: the first-difference (reduced form) coefficients equal G b_IV."""
    h = lpm_dthazard(ds, "y ~ x1 + x2 | t", unit="uid", time="t", workdir=tmp_path, log_every=1e9)
    b = dict(zip(h.iv.coefnames, h.iv.coef()))
    fd = dict(zip(h.fd.coefnames, h.fd.coef()))
    for inst in ("D1_x1", "D1_x2"):
        assert fd[inst] == pytest.approx(sum(h.G[e][inst] * b[e] for e in ("x1", "x2")), rel=1e-9, abs=1e-12)


def test_gaps_and_missing_are_dropped_and_counted(tmp_path):
    df = hazard_panel(n=1500, seed=3, gaps=0.15, missing=0.05)
    ds = dfeols.prep(df, shard_dir=tmp_path / "s", partition="uid", fixed_effects=["t"], target_rows=1500)
    h = lpm_dthazard(ds, "y ~ x1 + x2 | t", unit="uid", time="t", workdir=tmp_path / "w", log_every=1e9)
    ref, why = reference_sample(df, 1)
    assert why["gap"] > 0 and why["missing_lag"] > 0 and why["missing"] > 0
    assert h.sample["dropped"] == {k: v for k, v in why.items() if k != "after_event"}
    assert h.sample["rows_built"] == len(ref) == df.height - sum(why.values())
    s = h.summary()
    h1 = lpm_dthazard(ds, "y ~ x1 | t", unit="uid", time="t", workdir=tmp_path / "w1", log_every=1e9)
    ref1, _ = reference_sample(df, 1, terms=("x1",))
    m = pf.feols("y ~ 1 | t | x1 ~ D1_x1", data=ref1, vcov="hetero", **pyfixest_tol_kwargs(1e-13))
    _check(h1.iv, m, h1.iv.coefnames)
    for reason in ("gap", "missing_lag", "first_periods"):
        assert reason in s


def test_movers_warn_fixed_groups_do_not(tmp_path, ds):
    h = lpm_dthazard(ds, "y ~ x1 | g^t", unit="uid", time="t", workdir=tmp_path / "a", log_every=1e9)
    assert h.fe_checks["g^t"]["ambiguous_rows"] == 0 and not h.warnings
    df = hazard_panel(n=1500, seed=4, movers=0.3)
    ds2 = dfeols.prep(df, shard_dir=tmp_path / "s", partition="uid", fixed_effects=["g^t"], target_rows=1500)
    h = lpm_dthazard(ds2, "y ~ x1 | g^t", unit="uid", time="t", workdir=tmp_path / "b", log_every=1e9)
    c = h.fe_checks["g^t"]
    assert c["ambiguous_rows"] > 0 and 0 < c["ambiguous_share"] <= 1
    assert any("move between groups" in w for w in h.warnings)


def test_after_event_rows(tmp_path):
    df = hazard_panel(n=500, seed=5)
    extra = df.filter(pl.col("y") == 1).head(7).with_columns(pl.col("t") + 1, y=pl.lit(0, dtype=pl.Int64))
    df2 = pl.concat([df, extra])
    ds = dfeols.prep(df2, shard_dir=tmp_path / "s", partition="uid", fixed_effects=["t"], target_rows=1000)
    with pytest.raises(ValueError, match="7 rows come after"):
        lpm_dthazard(ds, "y ~ x1 | t", unit="uid", time="t", workdir=tmp_path / "w", log_every=1e9)
    h = lpm_dthazard(
        ds, "y ~ x1 | t", unit="uid", time="t", after_event="drop", workdir=tmp_path / "w2", log_every=1e9
    )
    assert h.sample["dropped"]["after_event"] == 7


def test_refusals(ds, data, tmp_path):
    with pytest.raises(ValueError, match="within estimator"):
        lpm_dthazard(ds, "y ~ x1 | uid", unit="uid", time="t", workdir=tmp_path)
    with pytest.raises(ValueError, match="IV part"):
        lpm_dthazard(ds, "y ~ 1 | x1 ~ x2", unit="uid", time="t", workdir=tmp_path)
    with pytest.raises(ValueError, match="constant"):
        lpm_dthazard(ds, "y ~ 0 + x1", unit="uid", time="t", workdir=tmp_path)
    with pytest.raises(ValueError, match="nothing to instrument"):
        lpm_dthazard(ds, "y ~ x1", unit="uid", time="t", levels=["x1"], workdir=tmp_path)
    by_g = dfeols.prep(data, shard_dir=tmp_path / "g", partition="g", fixed_effects=["t"], target_rows=5000)
    with pytest.raises(ValueError, match="partition='uid'"):
        lpm_dthazard(by_g, "y ~ x1", unit="uid", time="t", workdir=tmp_path)
    bad = data.with_columns(y=pl.col("y") * 2)
    dsb = dfeols.prep(bad, shard_dir=tmp_path / "b", partition="uid", fixed_effects=["t"], target_rows=5000)
    with pytest.raises(ValueError, match="other than 0 and 1"):
        lpm_dthazard(dsb, "y ~ x1", unit="uid", time="t", workdir=tmp_path)


def test_levels_instrument_themselves(ds, data, tmp_path):
    h = lpm_dthazard(
        ds, "y ~ x1 + x2 | t", unit="uid", time="t", levels=["x2"], workdir=tmp_path, log_every=1e9
    )
    ref, _ = reference_sample(data, 1)
    m = pf.feols("y ~ x2 | t | x1 ~ D1_x1", data=ref, vcov="hetero", **pyfixest_tol_kwargs(1e-13))
    _check(h.iv, m, h.iv.coefnames)
    assert list(h.G) == ["x1"]


def test_sample_reused(ds, tmp_path, caplog):
    lpm_dthazard(ds, "y ~ x1 + x2", unit="uid", time="t", workdir=tmp_path / "a", log_every=1e9)
    with caplog.at_level("INFO", logger="dfeols"):
        lpm_dthazard(ds, "y ~ x1 + x2", unit="uid", time="t", workdir=tmp_path / "b", log_every=1e9)
    assert "sample reused" in caplog.text
    msgs = [r.getMessage() for r in caplog.records]
    plan = [m for m in msgs if m.startswith("lpm_dthazard ") and ": plan" in m][-1]
    assert "already built" in plan and "1st difference" in plan, plan  # the plan says it is reused
    assert "dthazard:iv" in plan and "dthazard:fd" in plan and "dthazard:ols" in plan, plan


def test_record_validates_and_carries_the_sample_rules(ds, tmp_path):
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    lpm_dthazard(ds, "y ~ x1 + x2 | t", unit="uid", time="t", cluster="uid", workdir=tmp_path, log_every=1e9)
    path = tmp_path / "result.estrec.json"
    rec = est.read(path, nonfinite="string")
    bad = [i for i in est.validate(rec, base_dir=tmp_path) if i.level != "info"]
    assert not bad, "\n".join(map(str, bad))
    assert "iv/0.1" in rec["meta"]["profiles"]
    sp = rec["specification"]
    assert sp["call"].startswith("dfeols.lpm_dthazard(ds, 'y ~ x1 + x2 | t', unit='uid', time='t', diff=1")
    assert "hazard" in sp["sample"]["restriction"]
    assert sp["sample"]["dropped"]["first_periods"] > 0
    assert sp["instruments"] == ["D1_x1", "D1_x2"]
    hz = rec["extensions"]["dfeols"]["dthazard"]
    assert hz["diff"] == 1 and set(hz["G"]) == {"x1", "x2"}
    assert set(hz["comparison"]) == {"first_differences", "pooled_ols"}
    assert "first_periods" in hz["drop_reasons"]


def test_monte_carlo_sanity(tmp_path):
    """Stationary x (paper Table 1, first row): b_IV near 1, b_FD near 1/2, b_OLS above 1."""
    rng = np.random.default_rng(7)
    n, T = 40_000, 5
    a = rng.uniform(-0.05, 0.05, n)
    x = a[:, None] + 0.165 + 0.07 * rng.beta(0.2, 0.2, (n, T))
    u = rng.random((n, T))
    ev = u < (0.1 + a[:, None] + x)
    first = np.where(ev.any(1), ev.argmax(1), T - 1)
    keep = np.arange(T)[None, :] <= first[:, None]
    ii, tt = np.nonzero(keep)
    df = pl.DataFrame({"uid": ii, "t": tt + 1, "x": x[ii, tt], "y": ev[ii, tt].astype(np.int64)})
    ds = dfeols.prep(df, shard_dir=tmp_path / "s", partition="uid", target_rows=50_000)
    h = lpm_dthazard(ds, "y ~ x", unit="uid", time="t", workdir=tmp_path / "w", log_every=1e9)
    b, se = h.iv.coef()[-1], np.sqrt(h.iv.vcov()[-1, -1])
    assert abs(b - 1) < 4 * se
    assert abs(h.fd.coef()[-1] - 0.5) < 4 * np.sqrt(h.fd.vcov()[-1, -1])
    assert h.ols.coef()[-1] > 1.2


def _with_dummies(df: pl.DataFrame, cat: str, cont: str | None = None) -> tuple[pl.DataFrame, dict]:
    """One 0/1 column per level of `cat` (times `cont` if given), named safely."""
    names = {}
    for lv in sorted(df[cat].unique().to_list()):
        name = f"{cat}_{lv}" + (f"_x_{cont}" if cont else "")
        e = (pl.col(cat) == lv).cast(pl.Float64)
        df = df.with_columns((e * pl.col(cont) if cont else e).alias(name))
        names[lv] = name
    return df, names


@pytest.mark.parametrize("j", [1, 2])
@pytest.mark.parametrize("term,ref", [("i(age, ref=53)", 53), ("i(age)", None)])
def test_i_terms_match_hand_built_dummies(ds, data, tmp_path, j, term, ref):
    """i(age): dummies instrumented by their own Δ^j; the youngest ages occur only in
    units' first periods, so they drop out (as age 53 does in the paper's Table 3)."""
    h = lpm_dthazard(
        ds, f"y ~ x1 + {term} | g", unit="uid", time="t", diff=j, workdir=tmp_path / "h", log_every=1e9
    )
    df, names = _with_dummies(data, "age")
    ref_df, _ = reference_sample(df, j, terms=("x1", *names.values()))
    present = sorted(lv for lv, n in names.items() if ref_df[n].abs().sum() > 0)
    est = [lv for lv in present if lv != ref] if ref is not None else present[1:]
    assert min(names) not in present  # the youngest age is excluded
    assert any("never occur" in w for w in h.warnings)
    endog = ["x1", *(names[lv] for lv in est)]
    rds = dfeols.prep(
        pl.from_pandas(ref_df),
        shard_dir=tmp_path / "r",
        partition="uid",
        fixed_effects=["g"],
        target_rows=10**6,
    )
    r = dfeols.fit(
        rds,
        f"y ~ 1 | g | {' + '.join(endog)} ~ {' + '.join(f'D{j}_{e}' for e in endog)}",
        vcov="hetero",
        log_every=1e9,
        workdir=tmp_path / "rf",
        record=False,
    )
    assert h.iv.coefnames == ["x1", *(f"age::{lv}" for lv in est)]
    np.testing.assert_allclose(h.iv.coef(), r.coef(), **TOL)
    np.testing.assert_allclose(h.iv.vcov(), r.vcov(), rtol=1e-8, atol=1e-14)
    assert h.iv.N == r.N


def test_continuous_by_factor_term(ds, data, tmp_path):
    """x1:i(g): one slope per group, each instrumented by Δ(x1 1[g = L])."""
    h = lpm_dthazard(ds, "y ~ x1:i(g) | t", unit="uid", time="t", workdir=tmp_path / "h", log_every=1e9)
    df, names = _with_dummies(data, "g", "x1")
    ref_df, _ = reference_sample(df, 1, terms=tuple(names.values()))
    rds = dfeols.prep(
        pl.from_pandas(ref_df),
        shard_dir=tmp_path / "r",
        partition="uid",
        fixed_effects=["t"],
        target_rows=10**6,
    )
    endog = list(names.values())
    r = dfeols.fit(
        rds,
        f"y ~ 1 | t | {' + '.join(endog)} ~ {' + '.join('D1_' + e for e in endog)}",
        vcov="hetero",
        log_every=1e9,
        workdir=tmp_path / "rf",
        record=False,
    )
    assert h.iv.coefnames == [f"g::{lv}:x1" for lv in names]
    np.testing.assert_allclose(h.iv.coef(), r.coef(), **TOL)
    np.testing.assert_allclose(h.iv.vcov(), r.vcov(), rtol=1e-8, atol=1e-14)


def test_i_term_record_validates(ds, tmp_path):
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    lpm_dthazard(ds, "y ~ x1 + i(age, ref=53)", unit="uid", time="t", workdir=tmp_path, log_every=1e9)
    rec = est.read(tmp_path / "result.estrec.json", nonfinite="string")
    bad = [i for i in est.validate(rec, base_dir=tmp_path) if i.level != "info"]
    assert not bad, "\n".join(map(str, bad))
    assert rec["extensions"]["dfeols"]["dthazard"]["excluded_levels"] == {"i(age, ref=53)": ["50"]}


def test_record_first_stage_vcovs_as_a_table(ds, tmp_path):
    """The first stages' k x k vcovs (k**3 numbers) are not in extensions.dfeols.first_stage,
    which keeps their standard errors; they are structures.first_stage_vcov, one table per
    vcov type, spilled beside the record when large. first_stage_vcov=False leaves them out."""
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    h = lpm_dthazard(
        ds, "y ~ x1:i(g) | t", unit="uid", time="t", cluster="uid", workdir=tmp_path, log_every=1e9
    )
    rec = est.read(tmp_path / "result.estrec.json")
    bad = [i for i in est.validate(rec, base_dir=tmp_path) if i.level != "info"]
    assert not bad, "\n".join(map(str, bad))
    fs = rec["extensions"]["dfeols"]["first_stage"]
    assert fs["vcov"] == "structures.first_stage_vcov"
    per = h.iv.iv["first_stage"]["per_endogenous"]
    for e, src in zip(fs["per_endogenous"], per):
        assert "vcov" not in e and set(e["std_error"]) == set(src["vcov"])
        for t, V in src["vcov"].items():
            np.testing.assert_allclose(e["std_error"][t], np.sqrt(np.diag(V)), rtol=1e-15)
    tables = {t["type"]: t for t in rec["structures"]["first_stage_vcov"]}
    assert set(tables) == {"CRV1"}  # cluster="uid": the default vcov only
    tab = tables["CRV1"]
    insts = per[0]["instruments"]
    n = len(insts)
    assert tab["columns"] == ["endogenous", "instrument", *insts] and len(tab["rows"]) == len(per) * n
    for l, src in enumerate(per):
        rows = tab["rows"][l * n : (l + 1) * n]
        block = np.array([row[2:] for row in rows])
        assert {row[0] for row in rows} == {src["endogenous"]} and [row[1] for row in rows] == insts
        np.testing.assert_array_equal(block, np.asarray(src["vcov"]["CRV1"]))
    out = h.iv.write_estimation(
        tmp_path / "nofs.estrec.json", first_stage_vcov=False, first_stage_params=False
    )
    r2 = out["y"]
    assert "first_stage_vcov" not in r2["structures"]
    assert r2["extensions"]["dfeols"]["first_stage"]["vcov"] == "omitted"
    assert not [p for p in r2["parameters"] if p.get("component") == "first_stage"]
    assert [p for p in rec["parameters"] if p.get("component") == "first_stage"]


def test_oversized_record_is_written_trimmed_and_warned(ds, tmp_path, monkeypatch):
    """A record over estrec's size limit is written without its optional sections (first-stage
    parameter rows first), says what it left out, and lpm_dthazard warns; a record that
    can't be written at all is a warning too, not only a log line."""
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    import estrec.records as er

    full = lpm_dthazard(ds, "y ~ x1:i(g) | t", unit="uid", time="t", workdir=tmp_path / "a", log_every=1e9)
    size = (tmp_path / "a" / "result.estrec.json").stat().st_size
    monkeypatch.setattr(er, "FAIL_BYTES", size - 1000)
    h = lpm_dthazard(ds, "y ~ x1:i(g) | t", unit="uid", time="t", workdir=tmp_path / "b", log_every=1e9)
    assert "record_iv" in h.files
    rec = est.read(tmp_path / "b" / "result.estrec.json")
    cut = rec["extensions"]["dfeols"]["trimmed"]
    assert cut and cut[0].startswith("parameters: first-stage rows")
    assert not [p for p in rec["parameters"] if p.get("component") == "first_stage"]
    assert [p["term"] for p in rec["parameters"]] == list(full.iv.coefnames)
    msg = [m for m in rec["meta"]["messages"] if m.get("code") == "record_trimmed"]
    assert len(msg) == 1 and "left out: parameters: first-stage rows" in msg[0]["message"]
    bad = [i for i in est.validate(rec, base_dir=tmp_path / "b") if i.level == "error"]
    assert not bad, "\n".join(map(str, bad))
    assert any("written trimmed" in w and "result.estrec.json" in w for w in h.warnings)
    assert not any("written trimmed" in w for w in full.warnings)

    monkeypatch.setattr(er, "FAIL_BYTES", 100)  # nothing fits: no record, and a warning says so
    h = lpm_dthazard(ds, "y ~ x1:i(g) | t", unit="uid", time="t", workdir=tmp_path / "c", log_every=1e9)
    assert "record_iv" not in h.files and not (tmp_path / "c" / "result.estrec.json").exists()
    assert any(w.startswith("no result estimation record") for w in h.warnings)


def test_time_dummies_exact_first_stage(ds, tmp_path):
    """i(t): in the t >= 2 sample the wave dummies are spanned by their own differences, so
    their first stages fit exactly (no F tests, exact_fit); x's coefficient equals the fit
    with t absorbed as a FE (the equivalence in docs/design/hazard.md)."""
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    h = lpm_dthazard(ds, "y ~ x1 + i(t)", unit="uid", time="t", workdir=tmp_path / "a", log_every=1e9)
    fs = {e["endogenous"]: e for e in h.iv.iv["first_stage"]["per_endogenous"]}
    assert all(fs[f"t::{k}"].get("exact_fit") for k in (3, 4, 5)) and not fs["x1"].get("exact_fit")
    assert fs["x1"]["f_stat"] and fs["x1"]["vcov"]
    # round 2 builds first-stage meats only for the non-exact first stage (x1)
    assert all(not fs[f"t::{k}"]["vcov"] for k in (3, 4, 5))
    h2 = lpm_dthazard(ds, "y ~ x1 | t", unit="uid", time="t", workdir=tmp_path / "b", log_every=1e9)
    assert h.iv.coef()[h.iv.coefnames.index("x1")] == pytest.approx(h2.iv.coef()[0], rel=1e-9)
    assert h.summary()
    rec = est.read(tmp_path / "a" / "result.estrec.json", nonfinite="string")
    bad = [i for i in est.validate(rec, base_dir=tmp_path / "a") if i.level != "info"]
    assert not bad, "\n".join(map(str, bad))


def test_time_invariant_fe_is_reported(ds, tmp_path):
    """g is fixed per unit: its cell is its own predecessor, so absorbing it is not the
    differenced-dummies estimator (that would drop it); reported, with a warning."""
    h = lpm_dthazard(ds, "y ~ x1 | g", unit="uid", time="t", workdir=tmp_path, log_every=1e9)
    c = h.fe_checks["g"]
    assert c["same_cell_share"] == 1.0 and c["ambiguous_rows"] == 0
    assert any("does not move with time" in w for w in h.warnings)
    h2 = lpm_dthazard(ds, "y ~ x1 | g^t", unit="uid", time="t", workdir=tmp_path / "b", log_every=1e9)
    assert h2.fe_checks["g^t"]["same_cell_rows"] == 0


def test_fd_and_ols_records_and_estimates_files(ds, tmp_path):
    """FD and pooled OLS get their own records (same hazard sample rules as the IV record);
    estimates.csv holds every coefficient of every fit, first_stage_G.csv the G matrix;
    the short summary shows main terms side by side and counts the i() levels."""
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    fml = "y ~ x1 + i(t)"
    h = lpm_dthazard(ds, fml, unit="uid", time="t", cluster="uid", workdir=tmp_path, log_every=1e9)
    assert set(h.files) == {"record_iv", "record_fd", "record_ols", "estimates", "first_stage_G"}
    main = est.read(tmp_path / "result.estrec.json", nonfinite="string")
    for name, r in (("fd", h.fd), ("ols", h.ols)):
        path = tmp_path / f"{name}.estrec.json"
        rec = est.read(path, nonfinite="string")
        bad = [i for i in est.validate(rec, base_dir=tmp_path) if i.level != "info"]
        assert not bad, "\n".join(map(str, bad))
        assert rec["specification"]["call"] == main["specification"]["call"]
        assert rec["specification"]["sample"]["dropped"]["first_periods"] > 0
        hz = rec["extensions"]["dfeols"]["dthazard"]
        assert hz["main_record"] == "result.estrec.json" and hz["role"] in ("first_differences", "pooled_ols")
        # D1_t_1 (wave 1, seen only as a predecessor) is in FD but spanned: dropped as collinear
        pars = [p for p in rec["parameters"] if "component" not in p and "dropped" not in p]
        assert [p["term"] for p in pars] == list(r.coefnames)
        np.testing.assert_allclose([p["estimate"] for p in pars], r.coef(), rtol=1e-12)
    e = pl.read_csv(tmp_path / "estimates.csv")
    assert e.height == len(h.iv.coefnames) + len(h.fd.coefnames) + len(h.ols.coefnames)
    for k, r in (("iv", h.iv), ("fd", h.fd), ("ols", h.ols)):
        sub = e.filter(pl.col("estimator") == k)
        assert sub["term"].to_list() == list(r.coefnames)
        np.testing.assert_allclose(sub["coef"].to_numpy(), r.coef(), rtol=1e-12)
        np.testing.assert_allclose(sub["se"].to_numpy(), np.sqrt(np.diag(r.vcov())), rtol=1e-12)
    fdx = e.filter((pl.col("estimator") == "fd") & (pl.col("term") == "D1_x1"))
    assert fdx["regressor"].item() == "x1"
    g = pl.read_csv(tmp_path / "first_stage_G.csv")
    assert g.height == sum(len(v) for v in h.G.values())
    s = h.summary()
    assert "x1" in s and "t::3" not in s and "i() coefficients, not shown" in s
    assert "first stage G" in s and str(tmp_path / "estimates.csv") in s
    assert "t::3" in h.summary(full=True)


def tenure_panel(n=1500, T=12, seed=0):
    """Spells with tenure (level 0 only in a spell's first period, so never in the sample) and a
    cumulative-exposure category cf that moves with x: the setting where dropping tenure 0's
    instrument made the estimates depend on the reference (fpp, 2026-12-30)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s_ in range(n):
        a, xc = s_ % 20, 0.0
        for t in range(T):
            x = rng.random() * (1 + 0.5 * (a % 3))
            xc += x
            ten, cf = min(t, 7), min(int(xc / 1.2), 5)
            y = int(rng.random() < 0.02 + 0.03 * x * (1 + 0.1 * ten - 0.05 * cf) + 0.005 * a / 20)
            rows.append((s_, t, a, x, ten, cf, y))
            if y:
                break
    return pl.DataFrame(rows, schema=["spell", "week", "grp", "x", "ten", "cf", "y"], orient="row")


@pytest.fixture(scope="module")
def ten_ds(tmp_path_factory):
    return dfeols.prep(
        tenure_panel(),
        shard_dir=tmp_path_factory.mktemp("ten"),
        partition="spell",
        fixed_effects=["grp", "ten", "cf"],
        clusters=["grp"],
        target_rows=5000,
    )


def _hz(ds, f, wd):
    h = lpm_dthazard(
        ds, f, unit="spell", time="week", cluster="grp", workdir=wd, compare=False, log_every=1e9
    )
    return h, dict(zip(h.iv.coefnames, h.iv.coef()))


def test_reference_is_a_normalisation_with_two_sets(ten_ds, tmp_path):
    """x:i(ten) + x:i(cf, ref=r): tenure 0's instrument is kept, so moving cf's reference
    only relabels (the cf 3-2 contrast is the same both ways; F&T's rule gave -0.023 vs -0.026)."""
    fml = "y ~ x:i(ten) + x:i(cf, ref={}) | grp + ten + cf"
    h2, b2 = _hz(ten_ds, fml.format(2), tmp_path / "a")
    _, b3 = _hz(ten_ds, fml.format(3), tmp_path / "b")
    assert b2["cf::3:x"] == pytest.approx(-b3["cf::2:x"], rel=1e-9)
    for lv in range(1, 8):
        # moving the reference adds a constant to the ten slopes and takes it from the cf slopes
        assert b2[f"ten::{lv}:x"] + b2["cf::0:x"] == pytest.approx(
            b3[f"ten::{lv}:x"] + b3["cf::0:x"], abs=1e-10
        )
    assert h2.options["extra_instruments"] == ["D1_ten_0_x_x"]
    assert (
        "D1_ten_0_x_x" in h2.iv.iv["instruments"] and len(h2.iv.iv["instruments"]) == len(h2.iv.coefnames) + 1
    )
    assert any("kept as extra instruments" in w for w in h2.warnings)
    assert "extra: D1_ten_0_x_x" in h2.summary(full=True)


def test_reference_is_a_normalisation_with_one_set(ten_ds, tmp_path):
    """x + i(ten, ref=r): even one dummy set depended on its reference under F&T's rule."""
    _, b1 = _hz(ten_ds, "y ~ x + i(ten, ref=1) | grp + cf", tmp_path / "a")
    _, b5 = _hz(ten_ds, "y ~ x + i(ten, ref=5) | grp + cf", tmp_path / "b")
    assert b1["x"] == pytest.approx(b5["x"], rel=1e-9)
    assert b1["ten::3"] - b1["ten::2"] == pytest.approx(b5["ten::3"] - b5["ten::2"], abs=1e-10)
    assert b1["ten::5"] == pytest.approx(-b5["ten::1"], rel=1e-9)


def test_extra_instrument_equals_explicit_2sls(ten_ds, tmp_path):
    """The IV is fit's 2SLS with the extra instrument written out; F&T's just-identified fit
    (without it) differs here, which is why it is kept."""
    h, b = _hz(ten_ds, "y ~ x + i(ten, ref=1) | grp + cf", tmp_path / "h")
    sds = dfeols.Dataset.open(h.dataset)
    own = [f"D1_ten_{lv}" for lv in range(2, 8)]
    endog = "x + i(ten, ref=1)"
    kw = dict(cluster="grp", vcov="CRV1", log_every=1e9, record=False)
    assert h.options["extra_instruments"] == ["D1_ten_0"]
    r = dfeols.fit(
        sds, f"y ~ 1 | grp + cf | {endog} ~ D1_x + {' + '.join(own)} + D1_ten_0", workdir=tmp_path / "r", **kw
    )
    np.testing.assert_allclose(h.iv.coef(), r.coef(), rtol=1e-10)
    np.testing.assert_allclose(h.iv.vcov(), r.vcov(), rtol=1e-8)
    ft = dfeols.fit(
        sds, f"y ~ 1 | grp + cf | {endog} ~ D1_x + {' + '.join(own)}", workdir=tmp_path / "f", **kw
    )
    assert np.max(np.abs(ft.coef() - h.iv.coef())) > 1e-6
