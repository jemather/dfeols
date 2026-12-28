"""dfeols.fit_glm: Poisson equals pyfixest's fepois, cloglog equals R fixest's feglm."""

import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from simdata import sim_panel

pf = pytest.importorskip("pyfixest")
warnings.filterwarnings("ignore")
TOL = dict(rtol=1e-6, atol=1e-9)


@pytest.fixture(scope="module")
def data():
    d = sim_panel(seed=2, missing=0.0)
    rng = np.random.default_rng(1)
    a = d["id_a"].to_numpy()
    ae = 0.3 * rng.normal(size=a.max() + 1)[a]
    feat = d["feat"].to_numpy()
    cnt = rng.poisson(np.exp(-1 + 0.5 * feat + ae))
    p = -np.expm1(-np.exp(-1.5 + 0.6 * feat + ae))
    exit_ = (rng.uniform(size=len(p)) < p).astype(float)
    return d.with_columns(cnt=pl.Series(cnt.astype(float)), exit=pl.Series(exit_))


@pytest.fixture(scope="module")
def ds(data, tmp_path_factory):
    return dfeols.prep(
        data, shard_dir=tmp_path_factory.mktemp("sh"), partition="id_a",
        fixed_effects=["spell", "week", "id_f"], clusters=["id_a"], target_rows=3000,
    )  # fmt: skip


@pytest.mark.parametrize(
    "fml,kw",
    [
        ("cnt ~ feat + posts | spell + week", {}),
        ("cnt ~ feat + posts | spell + id_f", {"crossing_fe": "sparse"}),
        ("cnt ~ feat + posts | spell + id_f", {"crossing_fe": "iterate", "iter_tol": 1e-12}),
    ],
)
def test_poisson_equals_fepois(ds, data, tmp_path, fml, kw):
    vc = ["CRV1", "hetero", "iid"]
    r = dfeols.fit_glm(ds, fml, "poisson", cluster="id_a", vcov=vc, workdir=tmp_path, log_every=1e9, **kw)
    g = r.options["glm"]
    assert g["converged"] and g["separated_rows"] > 0
    for v, pv in [("CRV1", {"CRV1": "id_a"}), ("hetero", "hetero"), ("iid", "iid")]:
        m = pf.fepois(fml, data=data.to_pandas(), vcov=pv, iwls_tol=1e-12, fixef_tol=1e-13)
        assert r.N == m._N
        np.testing.assert_allclose(r.coef(), m.coef().to_numpy(), **TOL)
        np.testing.assert_allclose(np.sqrt(np.diag(r.vcov(type=v))), m.se().to_numpy(), rtol=1e-5)
    assert list(r.outcomes) == ["cnt"] and r.formula == fml
    assert not (tmp_path / "side0").exists()  # sidecars removed


def _fixest(csv, fml, family):
    code = f"""
suppressMessages(library(fixest)); suppressMessages(library(jsonlite))
d <- read.csv("{csv}")
m <- feglm({fml}, data = d, family = {family}, cluster = ~id_a, glm.tol = 1e-12, fixef.tol = 1e-11)
cat(toJSON(list(b = unname(coef(m)), se = unname(se(m)), n = nobs(m)), digits = NA))
"""
    out = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, timeout=300)
    if out.returncode:
        pytest.skip(f"R fixest not usable: {out.stderr[-300:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="needs R with fixest")
def test_cloglog_equals_fixest(ds, data, tmp_path):
    fml = "exit ~ feat + posts | spell + week"
    r = dfeols.fit_glm(ds, fml, "cloglog", cluster="id_a", workdir=tmp_path, tol=1e-12, log_every=1e9)
    assert r.options["glm"]["converged"]
    csv = tmp_path / "d.csv"
    data.select("exit", "feat", "posts", "spell", "week", "id_a").write_csv(csv)
    ref = _fixest(csv, fml, 'binomial(link = "cloglog")')
    assert r.N == ref["n"][0]
    np.testing.assert_allclose(r.coef(), ref["b"], **TOL)
    np.testing.assert_allclose(np.sqrt(np.diag(r.vcov())), ref["se"], rtol=1e-5)


def test_bad_outcome_and_options(ds, tmp_path):
    with pytest.raises(ValueError, match="0 or 1"):
        dfeols.fit_glm(ds, "cnt ~ feat | spell", "cloglog", workdir=tmp_path, log_every=1e9)
    with pytest.raises(KeyError, match="weights"):
        dfeols.fit_glm(ds, "cnt ~ feat | spell", "poisson", weights="nope", workdir=tmp_path)
    with pytest.raises(ValueError, match="negative"):
        dfeols.fit_glm(ds, "cnt ~ feat | spell", "poisson", weights="feat", workdir=tmp_path, log_every=1e9)
    with pytest.raises(ValueError, match="family"):
        dfeols.fit_glm(ds, "cnt ~ feat | spell", "logit", workdir=tmp_path)



def test_singletons_and_separation_iterate_jointly(tmp_path):
    """A singleton drop can leave an FE group with only zeros; that group must go too, as in
    fixest (Weidner & Zylkin Table 4, isic 10, kept 8 extra rows before this was one loop).

    Group a=0 has rows (b=0, y=1), (b=1, y=0), (b=1, y=0). b=0 is a singleton; once it goes, a=0
    is all zeros and is separated, so N = 400 (a=1..100, each with b=1..4 and y >= 1)."""
    rng = np.random.default_rng(3)
    a = np.r_[0, 0, 0, np.repeat(np.arange(1, 101), 4)]
    b = np.r_[0, 1, 1, np.tile(np.arange(1, 5), 100)]
    x = rng.normal(size=len(a))
    y = np.r_[1.0, 0.0, 0.0, 1.0 + rng.poisson(np.exp(0.3 * x[3:]))]
    df = pl.DataFrame({"a": a, "b": b, "x": x, "y": y})
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="a", fixed_effects=["a", "b"], target_rows=200)
    r = dfeols.fit_glm(ds, "y ~ x | a + b", "poisson", workdir=tmp_path / "w", log_every=1e9)
    assert r.N == 400
    m = pf.fepois("y ~ x | a + b", data=df.filter(pl.col("a") > 0).to_pandas(), iwls_tol=1e-12, fixef_tol=1e-13)
    np.testing.assert_allclose(r.coef(), m.coef().to_numpy(), **TOL)


def test_separation_with_hash_ids(tmp_path):
    """Distributed prep gives FEs with many levels 64-bit hash ids (UInt64). The separation scan
    must match them against the dropped levels exactly: comparing uint64 with int64 went through
    float64, ids >= 2**63 were never removed and the loop ran forever (OSCER job 36480215).

    40 all-zero groups of a (y = 0) and a singleton a^b in every group are separated; of the
    ~180 hashed ids dropped, about half are >= 2**63."""
    rng = np.random.default_rng(5)
    na, nz = 140, 40
    a = np.repeat(np.arange(na), 5)
    b = np.tile([0, 0, 1, 1, 9], na)  # b = 9 is a singleton in every group
    x = rng.normal(size=len(a))
    y = np.where(a < nz, 0.0, 1.0 + rng.poisson(np.exp(0.3 * x)))
    df = pl.DataFrame({"a": a, "b": b, "x": x, "y": y})
    (tmp_path / "raw").mkdir()
    df.write_parquet(tmp_path / "raw" / "p.parquet")
    src = str(tmp_path / "raw" / "*.parquet")
    kw = dict(partition="a", fixed_effects=["a", "a^b"], target_rows=200)
    dense = dfeols.prep(src, shard_dir=tmp_path / "dense", **kw)
    hashed = dfeols.prep(src, shard_dir=tmp_path / "hash", executor=dfeols.SerialExecutor(), hash_levels=0, **kw)
    assert any(m.get("id") == "hash" for m in hashed.fes.values())
    ra = dfeols.fit_glm(dense, "y ~ x | a + a^b", "poisson", workdir=tmp_path / "wa", log_every=1e9)
    rb = dfeols.fit_glm(hashed, "y ~ x | a + a^b", "poisson", workdir=tmp_path / "wb", log_every=1e9)
    assert ra.N == rb.N == 4 * (na - nz)
    assert rb.options["glm"]["separation_passes"] == ra.options["glm"]["separation_passes"]
    np.testing.assert_allclose(rb.coef(), ra.coef(), rtol=1e-9)


def test_warm_start_and_step_halving(data, tmp_path, monkeypatch):
    """The IRLS warm start (worker._warm_start) only moves the demeaning's starting point, so
    the fit equals a cold one; and a step that raises the deviance is halved back (glm
    shard_glm_halve) and the fit still converges to the same estimates."""
    from dfeols import glm as G
    from dfeols import worker as Wk

    ds2 = dfeols.prep(
        data, shard_dir=tmp_path / "sh", partition="id_a", fixed_effects=["spell", "week"],
        clusters=["id_a"], target_rows=3000,
    )  # fmt: skip
    fml = "cnt ~ feat + posts | spell + week"
    kw = dict(cluster="id_a", log_every=1e9, fe_method="iterate", fe_tol=1e-13, tol=1e-12)
    warm = dfeols.fit_glm(ds2, fml, "poisson", workdir=tmp_path / "w", keep_sidecars=True, **kw)
    assert list((tmp_path / "w" / "side1").glob("warm-*.npz")), "round 1 saved no warm start"
    monkeypatch.setattr(G, "_WARM", False)
    cold = dfeols.fit_glm(ds2, fml, "poisson", workdir=tmp_path / "c", **kw)
    np.testing.assert_allclose(warm.coef(), cold.coef(), rtol=1e-9)
    assert warm.options["glm"]["step_halvings"] == [0] * warm.options["glm"]["iterations"]
    monkeypatch.setattr(G, "_WARM", True)

    # a bad second step: eta overshoots by 4x the change, which raises the deviance
    real, calls = Wk._write_glm_step, {"n": 0}

    def overshoot(plan, shard_id, df, n0, eta, xb):
        calls["n"] += 1
        if 13 <= calls["n"] <= 24:  # the shards' writes in iteration 2 (12 shards or fewer)
            prev = pl.read_parquet(Wk.sidecar_path(plan.sidecar_dir, shard_id), columns=[G.ETA])[G.ETA]
            p = prev.to_numpy()[df["__row"].to_numpy()]
            eta = p + 5.0 * (eta - p)
        return real(plan, shard_id, df, n0, eta, xb)

    monkeypatch.setattr(Wk, "_write_glm_step", overshoot)
    nshards = len(ds2.shards)
    calls["n"] = 12 - nshards  # so iteration 2's writes are calls 13 .. 12 + nshards
    bad = dfeols.fit_glm(ds2, fml, "poisson", workdir=tmp_path / "b", **kw)
    h = bad.options["glm"]["step_halvings"]
    assert h[1] > 0 and bad.options["glm"]["converged"], h
    np.testing.assert_allclose(bad.coef(), cold.coef(), rtol=1e-8)


def test_plan_and_one_progress_for_the_glm_passes(ds, tmp_path, caplog):
    """fit_glm's block (docs/design/log_output.md, Ted 2026-12-22: one design with OLS, less
    prose): a banner, the data line, a short plan, the rows after separation, a table row an
    iteration under one header, and the done line. The IRLS steps' fits say nothing at INFO
    (BYZ 37164698 printed iteration 1's header and plan in each of five fits); a second fit
    of the same model says 'plan: as for <label>', and its own rerun quotes the last run."""
    import logging

    from dfeols import glm

    glm._PLANS_SAID.clear()
    fml = "cnt ~ feat + posts | spell + week"
    kw = dict(cluster="id_a", workdir=tmp_path / "g", label="pois", log_every=1e9)
    with caplog.at_level(logging.INFO, logger="dfeols"):
        r = dfeols.fit_glm(ds, fml, **kw)
    msgs = [r.getMessage() for r in caplog.records]
    assert f"── pois: poisson {fml}" in msgs, msgs
    plan = next(m for m in msgs if m.startswith("plan\n"))
    heads = [i.split(":")[0] for i in plan.split("\n")[1:]]
    assert heads == ["  - separation", "  - IRLS", "  - a step that raises the deviance is shortened (FE blocks, then halving)"], plan
    assert all(len(i) <= 100 for i in plan.split("\n")), plan
    assert not [r for r in caplog.records if getattr(r, "dfeols_run", None)], msgs  # no progress rows
    assert any(m.startswith("rows: ") and "separated" in m for m in msgs), msgs
    n = r.options["glm"]["iterations"]
    assert sum(m == glm._ITER_HEADER for m in msgs) == 1, msgs
    its = [m for m in msgs if m[:4].strip().isdigit()]
    assert [int(m.split()[0]) for m in its] == list(range(1, n + 1)), its  # one row each
    assert all(len(m) <= 100 for m in its), its
    assert not [m for m in msgs if m.startswith(("fit pois", "pois:it"))], msgs  # the steps' fits are quiet
    assert any(m.startswith("done pois: feat ") and f"{n} iterations" in m for m in msgs), msgs
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dfeols"):
        dfeols.fit_glm(ds, fml, **dict(kw, workdir=tmp_path / "g2", label="pois2"))
    assert "plan: as for pois" in [r.getMessage() for r in caplog.records]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dfeols"):
        dfeols.fit_glm(ds, fml, **kw)
    plan = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("plan\n"))
    assert "last run: " in plan and "iterations" in plan, plan


def _chains(seed=7, na=150):
    """Groups of a (the partition) with b nested in a (a^b) and c crossing them. Separation
    comes in chains: in a < 30, a^b = (a, 9) is a singleton holding the group's only y > 0, so
    once it goes the rest of a is all zeros; a in [30, 40) has y = 0 throughout; c = 99 is a
    crossing singleton whose drop leaves its row's a^b group a singleton in turn."""
    rng = np.random.default_rng(seed)
    a = np.repeat(np.arange(na), 6)
    b = np.tile([0, 0, 1, 1, 2, 9], na)
    c = rng.integers(0, 5, size=len(a))
    x = rng.normal(size=len(a))
    y = 1.0 + rng.poisson(np.exp(0.3 * x))
    y[(a < 30) & (b != 9)] = 0.0
    y[(a >= 30) & (a < 40)] = 0.0
    b[(a == 50) & (b == 2)] = 3  # rows (50, 3) and (50, 2) singletons of a^b...
    c[np.flatnonzero((a == 60) & (b == 2))[0]] = 99  # ...and a crossing singleton
    yb = (y > np.median(y)).astype(float)
    yb[(a >= 100) & (a < 110)] = 1.0  # all-1 groups for the binary family
    return pl.DataFrame({"a": a, "b": b, "c": c, "x": x, "y": y, "yb": yb})


@pytest.mark.parametrize("hashed", [False, True])
@pytest.mark.parametrize(
    "fml,family,one_pass",
    [
        ("y ~ x | a + a^b", "poisson", True),
        ("yb ~ x | a + a^b", "cloglog", True),
        ("y ~ x | a + a^b + c", "poisson", False),
    ],
)
def test_separation_within_shards_equals_the_coordinator_loop(tmp_path, monkeypatch, hashed, fml, family, one_pass):
    """FEs nested in the partition are separated within each shard, to convergence, and only
    their dropped levels come back (BACI BYZ p1: 10-14 passes of ~25-30 s, all in the coordinator
    gathering ~70M levels). Same rows, coefficients and SEs as the coordinator's loop; with every
    FE nested it takes one pass, and crossing FEs still go through the coordinator."""
    from dfeols import glm

    df = _chains()
    (tmp_path / "raw").mkdir()
    df.write_parquet(tmp_path / "raw" / "p.parquet")
    kw = dict(partition="a", fixed_effects=["a", "a^b", "c"], target_rows=200)
    if hashed:
        kw.update(executor=dfeols.SerialExecutor(), hash_levels=0)
    ds = dfeols.prep(str(tmp_path / "raw" / "*.parquet"), shard_dir=tmp_path / "sh", **kw)
    assert ds.fes["a^b"]["nested_in_partition"] and not ds.fes["c"]["nested_in_partition"]
    assert len(ds.shards) > 3
    fit = lambda w: dfeols.fit_glm(ds, fml, family, workdir=tmp_path / w, log_every=1e9, tol=1e-12)  # noqa: E731
    r_local = fit("local")
    monkeypatch.setattr(glm, "_LOCAL_SEPARATION", False)
    r_coord = fit("coord")
    gl, gc = r_local.options["glm"], r_coord.options["glm"]
    assert r_local.N == r_coord.N and gl["separated_rows"] == gc["separated_rows"] > 0
    assert (gl["separation_passes"] == 1) if one_pass else (gl["separation_passes"] <= gc["separation_passes"])
    assert gc["separation_passes"] > 1
    np.testing.assert_allclose(r_local.coef(), r_coord.coef(), rtol=1e-10)
    np.testing.assert_allclose(r_local.vcov(), r_coord.vcov(), rtol=1e-8)
    if not hashed and family == "poisson":
        m = pf.fepois(fml, data=df.to_pandas(), iwls_tol=1e-12, fixef_tol=1e-13)
        assert r_local.N == m._N
        np.testing.assert_allclose(r_local.coef(), m.coef().to_numpy(), **TOL)


def test_separate_local_against_a_brute_force_loop():
    from dfeols.glm import _bad_groups, _separate_local

    rng = np.random.default_rng(11)
    n = 4000
    ids = {"f": rng.integers(0, 600, n).astype(np.int64), "g": rng.integers(0, 900, n).astype(np.int64)}
    y = np.where(rng.uniform(size=n) < 0.6, 0.0, rng.poisson(2.0, n).astype(float))
    for binary in (False, True):
        yy = (y > 0).astype(float) if binary else y
        alive = rng.uniform(size=n) < 0.95
        ref = alive.copy()
        while True:  # the coordinator's rule, one FE at a time, on the whole rows
            drop = np.zeros(n, bool)
            for c in ids:
                u, inv = np.unique(ids[c][ref], return_inverse=True)
                bad = _bad_groups(np.bincount(inv, weights=yy[ref]), np.bincount(inv), binary, True)
                drop[np.flatnonzero(ref)[bad[inv]]] = True
            if not drop.any():
                break
            ref &= ~drop
        got = alive.copy()
        dead = _separate_local(ids, yy, got, ["f", "g"], binary, True)
        assert (got == ref).all() and got.sum() < alive.sum()
        # the dropped levels give the same rows back (as the write pass applies them), and each
        # is one that lost all its rows (a level emptied by the other FE's drops is not listed)
        again = alive & ~np.isin(ids["f"], dead["f"]) & ~np.isin(ids["g"], dead["g"])
        assert (again == got).all()
        for c in ids:
            gone = np.setdiff1d(np.unique(ids[c][alive]), np.unique(ids[c][got]))
            assert np.isin(dead[c], gone).all() and len(dead[c])


def test_block_halving(tmp_path, monkeypatch):
    """Every FE nested in the partition (a product-level gravity shape): a step that overshoots
    in a few blocks is shortened in those blocks only (glm.shard_glm_block_halve), the others
    keep their full step, and the fit converges to the global-halving estimates."""
    from dfeols import glm as G
    from dfeols import worker as Wk

    rng = np.random.default_rng(7)
    nk, ni, nt = 30, 6, 12  # 12 years: each pair-product FE has 12 cells, so demeaning converges
    k, i, j, t = (a.ravel() for a in np.meshgrid(np.arange(nk), np.arange(ni), np.arange(ni), np.arange(nt), indexing="ij"))
    keep = i != j
    k, i, j, t = k[keep], i[keep], j[keep], t[keep]
    x = (rng.random(len(k)) < 0.4).astype(float)
    mu = np.exp(1.0 + 0.3 * x + rng.normal(0, 0.5, nk)[k] + 0.2 * rng.normal(size=len(k)))
    v = rng.poisson(mu).astype(float)
    src = tmp_path / "src.parquet"
    pl.DataFrame({"k": k, "i": i, "j": j, "t": t, "x": x, "v": v, "pair": i * 10 + j}).write_parquet(src)
    ds = dfeols.prep(str(src), shard_dir=tmp_path / "sh", partition="k",
                     fixed_effects=["i^k^t", "j^k^t", "i^j^k"], clusters=["pair"], target_rows=3000)  # fmt: skip
    fml = "v ~ x | i^k^t + j^k^t + i^j^k"
    kw = dict(cluster="pair", log_every=1e9, fe_tol=1e-11, tol=1e-10)
    ref = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "g0", halving="global", **kw)
    assert ref.options["glm"]["halving"] == "global"

    # iteration 2 overshoots in the FE part of two products only, eta = xb + d_prev + 6 (d - d_prev),
    # which iteration 2 still accepts (its deviance is below iteration 1's) and iteration 3 pays for
    real, done = Wk._write_glm_step, set()
    bad_k = {3, 17}
    files = {s["id"]: ds.shard_paths(s) for s in ds.shards}

    def overshoot(plan, shard_id, df, n0, eta, xb):
        # iteration 2 is the first to write side0; later even iterations are left alone
        if plan.glm["out"].endswith("side0") and shard_id not in done:
            done.add(shard_id)
            prev = pl.read_parquet(Wk.sidecar_path(plan.sidecar_dir, shard_id), columns=[G.ETA, G.XB])
            rows = df["__row"].to_numpy()
            ep, xp = prev[G.ETA].to_numpy()[rows], prev[G.XB].to_numpy()[rows]
            m = np.isin(pl.read_parquet(files[shard_id], columns=["k"])["k"].to_numpy()[rows], list(bad_k))
            eta = eta.copy()
            eta[m] = xb[m] + (ep[m] - xp[m]) + 6.0 * ((eta[m] - xb[m]) - (ep[m] - xp[m]))
        return real(plan, shard_id, df, n0, eta, xb)

    monkeypatch.setattr(Wk, "_write_glm_step", overshoot)
    glob_ = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "g", halving="global", **kw)
    done.clear()
    blk = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "b", **kw)
    g, b = glob_.options["glm"], blk.options["glm"]
    assert b["halving"] == "block" and g["converged"] and b["converged"]
    assert any(g["step_halvings"]) and not any(g["block_halvings"]), g
    hit = [n for n in b["block_halvings"] if n]
    assert hit and all(n <= len(bad_k) for n in hit) and not any(b["step_halvings"]), b
    # glm_path.json: every iteration's b and deviance, and which blocks were shortened (37198478)
    path = json.loads((tmp_path / "b" / G.PATH_FILE).read_text())
    its = path["iterations"]
    assert [p["iteration"] for p in its] == list(range(1, b["iterations"] + 1))
    assert path["coefnames"] == ["x"] and len(b["coef_path"]) == b["iterations"]
    short = [p for p in its if p["block_halved"]]
    assert short and all({h["k"] for h in p["blocks"]} <= bad_k for p in short), short
    assert all(len(p["blocks"]) == min(p["block_halved"], G.BLOCK_RECORD_MAX) for p in short)
    assert all(0 <= h["s"] < 1 and h["dev_full"] > h["dev_before"] for p in short for h in p["blocks"])
    assert its[-1]["b"] == pytest.approx(list(blk.coef()), rel=1e-12)
    # the blocks with a shorter step lose less than a halved step does
    first = next(i for i, n in enumerate(b["block_halvings"]) if n)
    assert b["deviance_history"][first] < g["deviance_history"][first], (b, g)
    np.testing.assert_allclose(blk.coef(), ref.coef(), rtol=1e-7)
    np.testing.assert_allclose(glob_.coef(), ref.coef(), rtol=1e-7)
    np.testing.assert_allclose(np.sqrt(np.diag(blk.vcov())), np.sqrt(np.diag(ref.vcov())), rtol=1e-6)
    assert blk.N == ref.N


def test_block_halving_needs_nested_fes(data, tmp_path):
    ds2 = dfeols.prep(data, shard_dir=tmp_path / "sh", partition="id_a", fixed_effects=["spell", "week"],
                      clusters=["id_a"], target_rows=3000)  # fmt: skip
    with pytest.raises(ValueError, match="nested in the partition"):
        dfeols.fit_glm(ds2, "cnt ~ feat | spell + week", "poisson", workdir=tmp_path / "w", halving="block")




def _glm_rows(ds, r, fml):
    """Each row's linear predictor from fit_glm(fixef=True)'s values, x'b + sum of FE values,
    and which rows have a value for every level (the GLM's sample: separated levels have
    none), over the shards' rows in order."""
    from dfeols.formula import fe_column

    xs = [v.strip() for v in fml.split("~")[1].split("|")[0].split("+")]
    fes = [t.strip() for t in fml.split("|")[1].split("+")]
    rows = pl.read_parquet([p for s in ds.shards for p in ds.shard_paths(s)])
    eta = rows.select(xs).to_numpy() @ r.coef()
    ok = np.ones(len(eta), bool)
    for fe in fes:
        t = r.fixef_table(fe).select(fe_column(fe), "value")
        v = rows.select(fe_column(fe)).join(t, on=fe_column(fe), how="left", maintain_order="left")["value"]
        ok &= v.is_not_null().to_numpy()
        eta = eta + v.fill_null(0.0).to_numpy()
    return rows, eta, ok, xs, fes


@pytest.mark.parametrize(
    "fml,family,kw",
    [
        ("cnt ~ feat + posts | spell + week", "poisson", {}),
        ("cnt ~ feat + posts | spell + id_f", "poisson", {"crossing_fe": "sparse"}),
        ("cnt ~ feat + posts | spell + id_f", "poisson", {"crossing_fe": "iterate", "iter_tol": 1e-12}),
        ("exit ~ feat + posts | spell + week", "cloglog", {}),
    ],
)
def test_fixef_eta_and_scores(ds, tmp_path, fml, family, kw):
    """fit_glm(fixef=True): x'b plus the FE values is the converged fit's own eta, row by row,
    on exactly the GLM's rows; so the GLM score in every FE level is as small as the
    regressors' (both are IRLS's convergence: Poisson sum of y - mu, cloglog (y - mu) mu'/V)."""
    from dfeols.formula import fe_column
    from dfeols.glm import ETA, FAMILIES

    r = dfeols.fit_glm(ds, fml, family, workdir=tmp_path, fixef=True, tol=1e-12, fe_tol=1e-13, log_every=1e9,
                       keep_sidecars=True, **kw)  # fmt: skip
    assert (tmp_path / "fixef").is_dir() and r.fixef_dir == str(tmp_path / "fixef")
    assert r.run["fixef"]["refit"] and not (tmp_path / "fixef_eta").exists()
    rows, eta, ok, xs, fes = _glm_rows(ds, r, fml)
    side = tmp_path / f"side{r.options['glm']['iterations'] % 2}"
    own = pl.read_parquet([side / f"part-{s['id']:05d}.parquet" for s in ds.shards])[ETA]
    assert ok.sum() == r.N and np.array_equal(ok, own.is_not_null().to_numpy())
    np.testing.assert_allclose(eta[ok], own.to_numpy()[ok], rtol=0, atol=1e-9)

    fam = FAMILIES[family]
    rows, eta = rows.filter(pl.Series(ok)), eta[ok]
    mu = fam.linkinv(eta)
    score = (y := rows[fml.split("~")[0].strip()].to_numpy()) - mu
    score = score * fam.mu_eta(eta) / fam.variance(mu)
    bound = max(np.abs(rows.select(xs).to_numpy().T @ score).max(), 1e-9 * np.abs(score).sum())
    for fe in fes:
        g = np.unique(rows[fe_column(fe)].to_numpy(), return_inverse=True)[1]
        assert np.abs(np.bincount(g, weights=score)).max() < 10 * bound, fe
    assert len(y) == r.N
    for fe in fes:  # the crossing FEs also in memory, as fit's
        if fe in r.fixef:
            t = r.fixef_table(fe)
            np.testing.assert_allclose(r.fixef[fe][list(r.outcomes)[0]][t[fe_column(fe)].to_numpy()],
                                       t["value"].to_numpy())  # fmt: skip


def test_fixef_needs_fes_glm(ds, tmp_path):
    with pytest.raises(ValueError, match="fixed effects"):
        dfeols.fit_glm(ds, "cnt ~ feat", "poisson", workdir=tmp_path, fixef=True)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="needs R with fixest")
@pytest.mark.parametrize("family", ["poisson", "cloglog"])
def test_fixef_vs_fixest_glm(ds, data, tmp_path, family):
    """fixest's fixef() on fepois / feglm(cloglog), moved to dfeols's reference levels (a
    constant per component between the two FEs), equals fit_glm's values."""
    y = "cnt" if family == "poisson" else "exit"
    fml = f"{y} ~ feat + posts | spell + week"
    csv = tmp_path / "d.csv"
    data.select(y, "feat", "posts", "spell", "week").write_csv(csv)
    fam = "poisson" if family == "poisson" else 'binomial(link = "cloglog")'
    code = f"""
suppressMessages({{library(fixest); library(jsonlite)}})
d <- read.csv("{csv}")
m <- feglm({fml}, data = d, family = {fam}, glm.tol = 1e-12, fixef.tol = 1e-11, notes = FALSE)
fe <- fixef(m, notes = FALSE)
write_json(lapply(fe, function(v) list(level = I(as.numeric(names(v))), value = I(unname(v)))),
           "{tmp_path / "fe.json"}", digits = NA)
"""
    out = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, timeout=300)
    if out.returncode:
        pytest.skip(f"R fixest not usable: {out.stderr[-300:]}")
    fx = json.loads((tmp_path / "fe.json").read_text())
    R = {k: dict(zip(v["level"], v["value"])) for k, v in fx.items()}
    # adaptive_tol=False: the IRLS path fixest takes. Both stop by the same deviance rule with
    # cloglog's FE values still ~5e-6 from the optimum; adaptive_tol takes another path to a
    # closer stop (1e-6 from a fit run to tol 1e-16), which differs from fixest's by ~6e-6.
    # This test is about the FE normalisation, so it follows fixest's path.
    kw = dict(fixef=True, tol=1e-12, fe_tol=1e-13, log_every=1e9, adaptive_tol=False)
    r = dfeols.fit_glm(ds, fml, family, workdir=tmp_path / "w", **kw)
    tabs = {n: r.fixef_table(n) for n in ("spell", "week")}
    assert len(tabs["spell"]) == len(R["spell"]) and len(tabs["week"]) == len(R["week"])
    t2 = tabs["week"].sort("__fe__week")
    ref = {c: R["week"][float(p["week"][0])] for (c,), p in t2.group_by("component", maintain_order=True)}
    for n, sign in (("spell", 1.0), ("week", -1.0)):
        t = tabs[n]
        want = np.array([R[n][float(lv)] + sign * ref[c] for lv, c in zip(t[n], t["component"])])
        np.testing.assert_allclose(t["value"].to_numpy(), want, atol=1e-6)


def _fe_separated_panel(seed=7):
    """Rows separated by two FEs together, which no all-zero group shows (Correia, Guimaraes &
    Zylkin 2019): in each partition p, cell (i=1, j=1) is positive, (i=1, j=2) is zero, and
    j=1 meets no other i. z = 1[i=1] - 1[j=1] is 0 on every positive row and 1 on the (1, 2)
    zeros, so their Poisson mean is 0 at the MLE; every i, j group still has positive rows.
    Other cells (i in 2..5, j in 2..5) are ordinary. Cells repeat over t = 0..3."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(30):
        for t in range(4):
            rows.append((p, 1, 1, t, 1))
            rows.append((p, 1, 2, t, 0))
            for i in range(2, 6):
                for j in range(2, 6):
                    rows.append((p, i, j, t, 2))
    p, i, j, t, kind = map(np.array, zip(*rows))
    x = rng.normal(size=len(p))
    mu = np.exp(0.4 * x + 0.2 * i - 0.1 * j)
    y = np.where(kind == 0, 0.0, np.where(kind == 1, 1.0 + rng.poisson(mu), rng.poisson(mu)).astype(float))
    df = pl.DataFrame({"p": p, "i": i, "j": j, "t": t, "x": x, "y": y, "sep": kind == 0})
    return df.with_columns(pi=pl.col("p") * 10 + pl.col("i"), pj=pl.col("p") * 10 + pl.col("j"))


def test_coefficient_rule_ends_fe_separation_creep(tmp_path, caplog):
    """With rows separated by FEs together the deviance creeps down as their means go to 0; with
    a deviance tolerance it cannot reach in time, the coefficient rule stops the fit, warns, and
    b equals the fit without the separated rows (the MLE's limit)."""
    df = _fe_separated_panel()
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="p", fixed_effects=["pi", "pj"],
                     target_rows=2000)  # fmt: skip
    kw = dict(workdir=tmp_path / "w", log_every=1e9, tol=1e-14, maxiter=25, separation=True)
    from dfeols import glm

    glm._SEP_HINT_SAID[0] = False  # the hint is said once a process
    with caplog.at_level("WARNING", logger="dfeols"):
        r = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", **kw)
    g = r.options["glm"]
    assert g["converged"] and g["stopped_by"] == "coefficients" and g["iterations"] < 25
    assert "converged by the coefficients" in caplog.text and "separation='lp'" in caplog.text
    clean = df.filter(~pl.col("sep")).to_pandas()
    m = pf.fepois("y ~ x | pi + pj", data=clean, iwls_tol=1e-12, fixef_tol=1e-13)
    np.testing.assert_allclose(r.coef(), m.coef().to_numpy(), rtol=1e-6)
    assert r.N == len(df)  # the separated rows are still counted
    r0 = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", beta_tol=None, **dict(kw, workdir=tmp_path / "w0"))
    assert not r0.options["glm"]["converged"] and r0.options["glm"]["stopped_by"] is None


def test_separation_lp_drops_fe_combination_rows(tmp_path):
    """separation='lp' finds exactly the rows separated by the FEs together: N without them,
    converged by the deviance rule, b equal to pyfixest on the data without them."""
    df = _fe_separated_panel()
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="p", fixed_effects=["pi", "pj"],
                     target_rows=2000)  # fmt: skip
    r = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", separation="lp", workdir=tmp_path / "w",
                       log_every=1e9)  # fmt: skip
    g = r.options["glm"]
    clean = df.filter(~pl.col("sep"))
    m = pf.fepois("y ~ x | pi + pj", data=clean.to_pandas(), iwls_tol=1e-12, fixef_tol=1e-13)
    assert g["lp_separated_rows"] == int(df["sep"].sum()) and r.N == m._N
    assert g["converged"] and g["stopped_by"] == "deviance"
    np.testing.assert_allclose(r.coef(), m.coef().to_numpy(), **TOL)


def test_separation_auto_is_lp_where_it_applies(tmp_path, caplog):
    """separation="auto" runs the exact check for Poisson with every FE nested in the
    partition (same fit as "lp"), and the group check otherwise; the default is the group
    check. A coefficient-rule stop after the exact check is logged as information, not as a
    warning."""
    df = _fe_separated_panel()
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="p", fixed_effects=["pi", "pj"],
                     target_rows=2000)  # fmt: skip
    r0 = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", workdir=tmp_path / "w0", log_every=1e9)
    assert r0.options["glm"]["separation"] is True and r0.options["glm"]["lp_separated_rows"] is None
    r = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", workdir=tmp_path / "w", log_every=1e9,
                       separation="auto")  # fmt: skip
    g = r.options["glm"]
    assert g["separation"] == "lp" and g["lp_separated_rows"] == int(df["sep"].sum())
    assert r.N == len(df) - int(df["sep"].sum())
    with caplog.at_level("WARNING", logger="dfeols"):
        r1 = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", workdir=tmp_path / "w1", log_every=1e9,
                            tol=1e-15, maxiter=40, separation="auto")  # fmt: skip
    if r1.options["glm"]["stopped_by"] == "coefficients":
        assert "coefficient rule" not in caplog.text
    np.testing.assert_allclose(r1.coef(), r.coef(), rtol=1e-6)
    # an FE not nested in the partition: the group check only
    ds2 = dfeols.prep(df, shard_dir=tmp_path / "sh2", partition="p", fixed_effects=["pi", "t"],
                      target_rows=2000)  # fmt: skip
    r2 = dfeols.fit_glm(ds2, "y ~ x | pi + t", "poisson", workdir=tmp_path / "w2", log_every=1e9,
                        separation="auto")  # fmt: skip
    assert r2.options["glm"]["separation"] is True and r2.options["glm"]["lp_separated_rows"] is None
    # the cloglog family: the group check only
    df3 = df.with_columns(yb=(pl.col("y") > 1).cast(pl.Float64))
    ds3 = dfeols.prep(df3, shard_dir=tmp_path / "sh3", partition="p", fixed_effects=["pi", "pj"],
                      target_rows=2000)  # fmt: skip
    r3 = dfeols.fit_glm(ds3, "yb ~ x | pi + pj", "cloglog", workdir=tmp_path / "w3", log_every=1e9,
                        separation="auto")  # fmt: skip
    assert r3.options["glm"]["separation"] is True


def test_lp_separated_against_brute_force():
    """_lp_separated on random small three-FE panels: every row it flags has a certificate
    (checked by an independent LP per row: max z_i with z = D g, z = 0 on positives, z >= 0
    on zeros, z_i <= 1), and every row it keeps has none."""
    import scipy.sparse as sp
    from scipy.optimize import linprog

    from dfeols.glm import _lp_separated

    rng = np.random.default_rng(11)
    for _ in range(6):
        n = 120
        f1, f2, f3 = rng.integers(0, 8, n), rng.integers(0, 8, n), rng.integers(0, 12, n)
        y = np.where(rng.uniform(size=n) < 0.55, 0.0, 1.0 + rng.poisson(1.0, n))
        ids = {"a": f1, "b": f2 + 100, "c": f3 + 1000}
        got = _lp_separated(ids, y, np.ones(n, bool), ["a", "b", "c"])
        D = sp.hstack([sp.csr_matrix((np.ones(n), (np.arange(n), np.unique(v, return_inverse=True)[1])))
                       for v in ids.values()]).tocsr()  # fmt: skip
        k = D.shape[1]
        pos, zr = np.flatnonzero(y > 0), np.flatnonzero(y <= 0)
        for i in zr:
            c = -D[i].toarray().ravel()
            res = linprog(
                c, A_ub=sp.vstack([-D[zr], D[i]]), b_ub=np.r_[np.zeros(len(zr)), 1.0], A_eq=D[pos],
                b_eq=np.zeros(len(pos)), bounds=[(None, None)] * k, method="highs",
            )  # fmt: skip
            assert res.status == 0
            assert got[i] == (-res.fun > 1e-6), i
        assert not got[pos].any()


def test_record_poisson_validates_and_equals_fepois(ds, data, tmp_path):
    """fit_glm writes a glm/0.1 record: distribution and link, deviance and log-likelihood
    equal to pyfixest's fepois, the separated rows counted apart from missing ones, IRLS
    convergence in numerics, the fit_glm call; record=False writes none."""
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    fml = "cnt ~ feat + posts | spell + week"
    r = dfeols.fit_glm(ds, fml, "poisson", cluster="id_a", vcov=["CRV1", "iid"], workdir=tmp_path,
                       label="pois", log_every=1e9)  # fmt: skip
    p = tmp_path / "result.estrec.json"
    rec = est.read(p, nonfinite="string")
    bad = [i for i in est.validate(rec, base_dir=tmp_path) if i.level != "info"]
    assert not bad, "\n".join(map(str, bad))
    assert rec["meta"]["profiles"][:2] == ["inference/0.1", "glm/0.1"]
    assert "linear-fe/0.1" not in rec["meta"]["profiles"]
    want = {"family": "glm", "distribution": "poisson", "link": "log", "method": "irls"}
    assert rec["meta"]["estimator"] == want
    assert rec["meta"]["title"] == "pois"
    m = pf.fepois(fml, data=data.to_pandas(), vcov={"CRV1": "id_a"}, iwls_tol=1e-12, fixef_tol=1e-13)
    mt = rec["metrics"]
    assert mt["nobs"] == m._N
    np.testing.assert_allclose(mt["log_lik"], m._loglik, rtol=1e-7)
    np.testing.assert_allclose(mt["deviance"], float(m.deviance), rtol=1e-7)
    assert not {"rss", "r2", "sigma", "sum_weights"} & set(mt)
    g = r.options["glm"]
    dropped = rec["specification"]["sample"]["dropped"]
    assert mt["n_separated"] == dropped["separated"] == g["separated_rows"] > 0
    assert dropped["missing"] == 0  # no missing values in these data: separated rows aren't missing
    assert mt["nobs_full"] == data.height
    num = rec["structures"]["numerics"]
    assert num["converged"] is True and num["iterations"] == g["iterations"]
    assert num["algorithm"].startswith("IRLS")
    assert rec["specification"]["call"].startswith(f"dfeols.fit_glm(ds, {fml!r}, 'poisson', cluster='id_a'")
    iid = next(v for v in rec["structures"]["vcov"] if v["type"] == "iid")
    assert "dispersion 1" in iid["ssc"]["formula"]
    np.testing.assert_allclose([x["estimate"] for x in rec["parameters"]], m.coef().to_numpy(), rtol=1e-6)

    dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "n", record=False, log_every=1e9)
    assert not (tmp_path / "n" / "result.estrec.json").exists()


def test_record_cloglog_log_lik_is_minus_half_deviance(ds, tmp_path):
    est = pytest.importorskip("estrec")
    pytest.importorskip("jsonschema")
    dfeols.fit_glm(ds, "exit ~ feat + posts | spell", "cloglog", cluster="id_a", workdir=tmp_path,
                   log_every=1e9)
    rec = est.read(tmp_path / "result.estrec.json", nonfinite="string")
    bad = [i for i in est.validate(rec, base_dir=tmp_path) if i.level != "info"]
    assert not bad, "\n".join(map(str, bad))
    e = rec["meta"]["estimator"]
    assert e["distribution"] == "binomial" and e["link"] == "cloglog"
    assert rec["metrics"]["log_lik"] == pytest.approx(-rec["metrics"]["deviance"] / 2, rel=1e-12)


def test_adaptive_tol(ds):
    """adaptive_tol: early IRLS steps solve the FEs loosely (from 1e-4), only steps whose
    weights and solve were both at the targets can stop the loop, and the fit equals the one
    without it to its convergence; without FEs nothing is loosened."""
    fml = "cnt ~ feat + posts | spell + id_f"
    kw = dict(crossing_fe="iterate", iter_tol=1e-10, tol=1e-10, log_every=1e9)
    a = dfeols.fit_glm(ds, fml, "poisson", adaptive_tol=True, **kw)
    b = dfeols.fit_glm(ds, fml, "poisson", adaptive_tol=False, **kw)
    ga, gb = a.options["glm"], b.options["glm"]
    assert ga["converged"] and gb["converged"]
    assert ga["inner_tols"][0] == (1e-4, 1e-4)
    assert ga["inner_tols"][-2:] == [(1e-10, 1e-10)] * 2
    assert all(t == (1e-10, 1e-10) for t in gb["inner_tols"])
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-6)
    np.testing.assert_allclose(np.diag(a.vcov()), np.diag(b.vcov()), rtol=1e-5)
    c = dfeols.fit_glm(ds, "cnt ~ feat + posts", "poisson", log_every=1e9)
    assert all(t == (1e-10, 1e-8) for t in c.options["glm"]["inner_tols"])
    # "auto": the first step loose; on after it only if the crossing CG ran with a pass per step
    lv = dfeols.fit_glm(ds, fml, "poisson", **kw).options["glm"]
    assert lv["inner_tols"][0] == (1e-4, 1e-4) and not lv["adaptive_tol_used"]
    assert all(t == (1e-10, 1e-10) for t in lv["inner_tols"][1:])
    ps = dfeols.fit_glm(ds, fml, "poisson", level_space_gb=0, **kw).options["glm"]
    assert ps["adaptive_tol_used"] and ps["inner_tols"][1] != (1e-10, 1e-10)


def test_separation_ir_fe_combination(tmp_path):
    """separation='ir' (iterative rectifier) finds the rows separated by the FEs together, as
    the exact LP does: the same N and coefficients."""
    df = _fe_separated_panel()
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="p", fixed_effects=["pi", "pj"],
                     target_rows=2000)  # fmt: skip
    r = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", separation="ir", workdir=tmp_path / "w",
                       log_every=1e9)  # fmt: skip
    lp = dfeols.fit_glm(ds, "y ~ x | pi + pj", "poisson", separation="lp", workdir=tmp_path / "wl",
                        log_every=1e9)  # fmt: skip
    g = r.options["glm"]
    assert g["ir_separated_rows"] == int(df["sep"].sum()) and r.N == lp.N
    assert g["converged"] and g["stopped_by"] == "deviance"
    np.testing.assert_allclose(r.coef(), lp.coef(), **TOL)


def _regressor_separated_panel(seed=7):
    """Poisson panel with a dummy d that is 1 only on some y = 0 rows (those rows are separated
    by d: its coefficient runs to -inf), and a crossing FE."""
    rng = np.random.default_rng(seed)
    n_i, T = 300, 5
    i = np.repeat(np.arange(n_i), T)
    j = rng.integers(0, 25, len(i))
    x = rng.normal(size=len(i))
    y = rng.poisson(np.exp(0.3 * x + 0.4 * rng.normal(size=n_i)[i] + 0.3 * rng.normal(size=25)[j])).astype(float)
    d = np.zeros(len(i))
    d[rng.choice(np.flatnonzero(y == 0), 9, replace=False)] = 1.0
    return pl.DataFrame({"i": i, "j": j, "x": x, "d": d, "y": y})


@pytest.mark.parametrize("fes,part", [(["i"], "i"), (["i", "j"], "i")])
def test_separation_ir_regressor(tmp_path, fes, part):
    """A regressor that separates: the group check keeps the rows (and d runs off); 'ir' drops
    exactly them, d is then collinear (all 0), and x equals pyfixest on the data without them;
    with a crossing FE (j) the rectifier's fits run on the CG path."""
    df = _regressor_separated_panel()
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition=part, fixed_effects=fes, target_rows=500)
    f = f"y ~ x + d | {' + '.join(fes)}"
    r = dfeols.fit_glm(ds, f, "poisson", separation="ir", workdir=tmp_path / "w", log_every=1e9)
    g = r.options["glm"]
    assert g["ir_separated_rows"] == int(df["d"].sum())
    clean = df.filter(pl.col("d") == 0).to_pandas()
    m = pf.fepois(f"y ~ x | {' + '.join(fes)}", data=clean, iwls_tol=1e-12, fixef_tol=1e-13)
    assert r.N == m._N
    np.testing.assert_allclose(r.coef()[r.coefnames.index("x")], m.coef()["x"], rtol=1e-6)
    assert "d" in r.collinear


def test_separation_ir_none_and_cloglog(tmp_path):
    """No separation: 'ir' drops nothing and the fit equals the group check's; cloglog refuses."""
    df = _regressor_separated_panel().with_columns(d=pl.lit(0.0))
    ds = dfeols.prep(df, shard_dir=tmp_path / "sh", partition="i", fixed_effects=["i"], target_rows=500)
    a = dfeols.fit_glm(ds, "y ~ x | i", "poisson", separation="ir", workdir=tmp_path / "w", log_every=1e9)
    b = dfeols.fit_glm(ds, "y ~ x | i", "poisson", workdir=tmp_path / "w2", log_every=1e9)
    assert a.options["glm"]["ir_separated_rows"] == 0 and a.N == b.N
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)
    with pytest.raises(ValueError, match="poisson"):
        dfeols.fit_glm(ds, "y ~ x | i", "cloglog", separation="ir", workdir=tmp_path / "w3")


def test_block_shortened_steps_count_toward_convergence(tmp_path, monkeypatch):
    """Block halving keeps the step's coefficients, so a block-shortened step counts toward the
    coefficient rule: a fit can stop on one. Before, it could not, and a fit where some blocks are
    shortened every step (FE-combination separation: the BYZ jackknife's six subpanels, OSCER
    37198478 / 37255547, ~150 products every step with b settled to 1e-16) ran to maxiter. Here
    product 3's FE step overshoots 6x every iteration."""
    from dfeols import glm as G
    from dfeols import worker as Wk

    rng = np.random.default_rng(11)
    nk, ni, nt = 20, 6, 12
    k, i, j, t = (a.ravel() for a in np.meshgrid(np.arange(nk), np.arange(ni), np.arange(ni), np.arange(nt), indexing="ij"))
    keep = i != j
    k, i, j, t = k[keep], i[keep], j[keep], t[keep]
    x = (rng.random(len(k)) < 0.4).astype(float)
    v = rng.poisson(np.exp(1.0 + 0.3 * x + rng.normal(0, 0.5, nk)[k] + 0.2 * rng.normal(size=len(k)))).astype(float)
    src = tmp_path / "src.parquet"
    pl.DataFrame({"k": k, "i": i, "j": j, "t": t, "x": x, "v": v, "pair": i * 10 + j}).write_parquet(src)
    ds = dfeols.prep(str(src), shard_dir=tmp_path / "sh", partition="k",
                     fixed_effects=["i^k^t", "j^k^t", "i^j^k"], clusters=["pair"], target_rows=3000)  # fmt: skip
    fml = "v ~ x | i^k^t + j^k^t + i^j^k"
    kw = dict(cluster="pair", log_every=1e9, fe_tol=1e-11, tol=1e-10, maxiter=40)
    ref = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "g0", **kw)

    real = Wk._write_glm_step
    files = {s["id"]: ds.shard_paths(s) for s in ds.shards}
    seen = {}

    def overshoot(plan, shard_id, df, n0, eta, xb):  # product 3's FE step x 6, every iteration
        prevp = Wk.sidecar_path(plan.sidecar_dir, shard_id)
        seen[shard_id] = seen.get(shard_id, 0) + 1
        if seen[shard_id] > 1 and prevp.exists():
            prev = pl.read_parquet(prevp, columns=[G.ETA, G.XB])
            rows = df["__row"].to_numpy()
            ep, xp = prev[G.ETA].to_numpy()[rows], prev[G.XB].to_numpy()[rows]
            m = pl.read_parquet(files[shard_id], columns=["k"])["k"].to_numpy()[rows] == 3
            if np.isfinite(ep[m]).all():
                eta = eta.copy()
                eta[m] = xb[m] + (ep[m] - xp[m]) + 6.0 * ((eta[m] - xb[m]) - (ep[m] - xp[m]))
        return real(plan, shard_id, df, n0, eta, xb)

    monkeypatch.setattr(Wk, "_write_glm_step", overshoot)
    r = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "b", **kw)
    g = r.options["glm"]
    assert g["converged"] and g["stopped_by"] == "coefficients", g
    assert g["block_halvings"][-1] > 0 and not any(g["step_halvings"]), g  # stopped on a shortened step
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-6)


def test_block_with_a_huge_step_is_not_stuck(tmp_path, monkeypatch, caplog):
    """A block whose FE step has a huge entry (rows at the Poisson mean's floor: z - eta =
    (y - mu) / eps) overflows at every fraction down to 2^-12. With only those it took s = 0,
    which leaves it where it was, so the next step was the same: stuck for good, and the fit
    still stopped as converged (BYZ jackknife d1 B x B, 37264370: product 890130 at s = 0 from
    iteration 6, deviance 3.7% above 9954c4d's fit). Fractions scaled to the step's largest entry
    (BLOCK_SCALED) move it. Here product 3's FE step is 1e8 times its IRLS step, every iteration."""
    import logging

    from dfeols import glm as G
    from dfeols import worker as Wk

    rng = np.random.default_rng(11)
    nk, ni, nt = 20, 6, 12
    k, i, j, t = (a.ravel() for a in np.meshgrid(np.arange(nk), np.arange(ni), np.arange(ni), np.arange(nt), indexing="ij"))
    keep = i != j
    k, i, j, t = k[keep], i[keep], j[keep], t[keep]
    x = (rng.random(len(k)) < 0.4).astype(float)
    v = rng.poisson(np.exp(1.0 + 0.3 * x + rng.normal(0, 0.5, nk)[k] + 0.2 * rng.normal(size=len(k)))).astype(float)
    src = tmp_path / "src.parquet"
    pl.DataFrame({"k": k, "i": i, "j": j, "t": t, "x": x, "v": v, "pair": i * 10 + j}).write_parquet(src)
    ds = dfeols.prep(str(src), shard_dir=tmp_path / "sh", partition="k",
                     fixed_effects=["i^k^t", "j^k^t", "i^j^k"], clusters=["pair"], target_rows=3000)  # fmt: skip
    fml = "v ~ x | i^k^t + j^k^t + i^j^k"
    kw = dict(cluster="pair", log_every=1e9, fe_tol=1e-11, tol=1e-10, maxiter=40)
    ref = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "g0", **kw)

    real = Wk._write_glm_step
    files = {s["id"]: ds.shard_paths(s) for s in ds.shards}
    seen = {}

    def huge(plan, shard_id, df, n0, eta, xb):
        prevp = Wk.sidecar_path(plan.sidecar_dir, shard_id)
        seen[shard_id] = seen.get(shard_id, 0) + 1
        if seen[shard_id] > 1 and prevp.exists():
            prev = pl.read_parquet(prevp, columns=[G.ETA, G.XB])
            rows = df["__row"].to_numpy()
            ep, xp = prev[G.ETA].to_numpy()[rows], prev[G.XB].to_numpy()[rows]
            m = pl.read_parquet(files[shard_id], columns=["k"])["k"].to_numpy()[rows] == 3
            if np.isfinite(ep[m]).all():
                eta = eta.copy()
                eta[m] = xb[m] + (ep[m] - xp[m]) + 1e8 * ((eta[m] - xb[m]) - (ep[m] - xp[m]))
        return real(plan, shard_id, df, n0, eta, xb)

    monkeypatch.setattr(Wk, "_write_glm_step", huge)
    # the ladder alone (as before): product 3 is stuck at iteration 1's FEs, and the fit says so
    monkeypatch.setattr(G, "BLOCK_SCALED", (0, 1))
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        old = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "old", **kw)
    go = old.options["glm"]
    assert [h["k"] for h in go["frozen_blocks"]] == [3], go["frozen_blocks"]
    assert go["deviance"] > ref.options["glm"]["deviance"] * (1 + 1e-6), (go["deviance"], ref.options["glm"])
    assert any("took no FE step" in m and "k=3" in m for m in caplog.messages), caplog.messages

    seen.clear()
    monkeypatch.setattr(G, "BLOCK_SCALED", (5, -40))
    r = dfeols.fit_glm(ds, fml, "poisson", workdir=tmp_path / "new", **kw)
    g = r.options["glm"]
    path = json.loads((tmp_path / "new" / G.PATH_FILE).read_text())["iterations"]
    assert any(p["block_scaled"] for p in path), path
    s3 = [h["s"] for p in path for h in p["blocks"] if h["k"] == 3]
    assert len(s3) == g["iterations"] - 1 and all(0 < s < 0.5**G.BLOCK_HALVINGS for s in s3), s3
    assert g["converged"] and not g["frozen_blocks"], g
    assert g["deviance"] == pytest.approx(ref.options["glm"]["deviance"], rel=1e-9)
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-6)


@pytest.fixture(scope="module")
def wdata(data):
    rng = np.random.default_rng(4)
    fw = rng.integers(1, 4, data.height).astype(float)
    cw = rng.uniform(0.3, 3.0, data.height)
    cw[rng.uniform(size=data.height) < 0.02] = 0.0  # weight 0: not in the sample
    return data.with_columns(fw=pl.Series(fw), cw=pl.Series(cw))


def _wprep(df, path):
    return dfeols.prep(df, shard_dir=path, partition="id_a", fixed_effects=["spell", "week", "id_a"],
                       clusters=["id_a"], target_rows=3000)  # fmt: skip


def test_weights_equal_repeated_rows(wdata, tmp_path):
    """Whole-number weights: the coefficients, deviance and log-likelihood of the same fit on
    each row repeated that many times (singletons kept: a row of weight 2 is not one, its two
    copies are), on the global and the block halving paths."""
    dup = wdata.select(pl.all().repeat_by(pl.col("fw").cast(pl.Int64)).explode())
    ds, dd = _wprep(wdata, tmp_path / "w"), _wprep(dup, tmp_path / "d")
    for fml in ("cnt ~ feat + posts | spell + week", "cnt ~ feat + posts | id_a"):
        kw = dict(cluster="id_a", tol=1e-12, drop_singletons=False, log_every=1e9)
        rw = dfeols.fit_glm(ds, fml, "poisson", weights="fw", workdir=tmp_path / "rw", **kw)
        rd = dfeols.fit_glm(dd, fml, "poisson", workdir=tmp_path / "rd", **kw)
        gw, gd = rw.options["glm"], rd.options["glm"]
        assert gw["converged"] and rw.options["weights"] == "fw"
        np.testing.assert_allclose(rw.coef(), rd.coef(), rtol=1e-9)
        np.testing.assert_allclose(gw["deviance"], gd["deviance"], rtol=1e-9)
        np.testing.assert_allclose(gw["log_lik"], gd["log_lik"], rtol=1e-9)
        # one-way CRV1: the copies share their cluster, so only the small-sample factor's N differs
        k = len(rw.coefnames)
        ratio = rw.vcov(type="CRV1") / rd.vcov(type="CRV1")
        np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-6)
        assert 1 <= ratio[0, 0] < 1 + 50 * k / rw.N


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="needs R with fixest")
@pytest.mark.parametrize("family,y,rfam", [("poisson", "cnt", "poisson()"),
                                           ("cloglog", "exit", 'binomial(link = "cloglog")')])  # fmt: skip
def test_weights_equal_fixest(wdata, tmp_path, family, y, rfam):
    """Non-integer weights (and some 0): coefficients, deviance and the CRV1, hetero and iid
    SEs equal fixest's feglm(weights =); Poisson's log-likelihood too (R's binomial takes
    weights as trial counts, so its log-likelihood is not comparable)."""
    ds = _wprep(wdata, tmp_path / "w")
    fml = f"{y} ~ feat + posts | spell + week"
    vc = ["CRV1", "hetero", "iid"]
    r = dfeols.fit_glm(ds, fml, family, cluster="id_a", vcov=vc, weights="cw", workdir=tmp_path / "r",
                       tol=1e-12, log_every=1e9)  # fmt: skip
    csv = tmp_path / "d.csv"
    wdata.select("cnt", "exit", "feat", "posts", "spell", "week", "id_a", "cw").write_csv(csv)
    code = f"""
suppressMessages(library(fixest)); suppressMessages(library(jsonlite))
d <- read.csv("{csv}")
m <- feglm({fml}, data = d, family = {rfam}, weights = ~cw, glm.tol = 1e-12, fixef.tol = 1e-11)
cat(toJSON(list(b = unname(coef(m)), n = nobs(m), dev = deviance(m), ll = as.numeric(logLik(m)),
  CRV1 = unname(se(m, cluster = ~id_a)), hetero = unname(se(m, vcov = "hetero")),
  iid = unname(se(m, vcov = "iid"))), digits = NA))
"""
    out = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, timeout=300)
    if out.returncode:
        pytest.skip(f"R fixest not usable: {out.stderr[-300:]}")
    ref = json.loads(out.stdout.strip().splitlines()[-1])
    assert r.N == ref["n"][0] < wdata.height
    np.testing.assert_allclose(r.coef(), ref["b"], **TOL)
    np.testing.assert_allclose(r.options["glm"]["deviance"], ref["dev"][0], rtol=1e-8)
    if family == "poisson":
        np.testing.assert_allclose(r.options["glm"]["log_lik"], ref["ll"][0], rtol=1e-8)
    for v in vc:
        np.testing.assert_allclose(np.sqrt(np.diag(r.vcov(type=v))), ref[v], rtol=1e-5)


@pytest.mark.parametrize("halving", ["block", "global"])
def test_weights_step_control_equals_repeated_rows(tmp_path, monkeypatch, halving):
    """The step control with weights: a forced overshoot (as test_block_halving) takes the same
    path as on each row repeated its weight's times: deviance every iteration, the blocks
    shortened, the halvings, and the estimate."""
    from dfeols import glm as G
    from dfeols import worker as Wk

    rng = np.random.default_rng(7)
    nk, ni, nt = 20, 5, 12
    k, i, j, t = (a.ravel() for a in np.meshgrid(np.arange(nk), np.arange(ni), np.arange(ni), np.arange(nt), indexing="ij"))
    keep = i != j
    k, i, j, t = k[keep], i[keep], j[keep], t[keep]
    x = (rng.random(len(k)) < 0.4).astype(float)
    mu = np.exp(1.0 + 0.3 * x + rng.normal(0, 0.5, nk)[k] + 0.2 * rng.normal(size=len(k)))
    df = pl.DataFrame({"k": k, "i": i, "j": j, "t": t, "x": x, "v": rng.poisson(mu).astype(float),
                       "pair": i * 10 + j, "fw": rng.integers(1, 4, len(k)).astype(float)})  # fmt: skip
    dup = df.select(pl.all().repeat_by(pl.col("fw").cast(pl.Int64)).explode())
    fes = ["i^k^t", "j^k^t", "i^j^k"]
    dss = [dfeols.prep(d_, shard_dir=tmp_path / n, partition="k", fixed_effects=fes, clusters=["pair"],
                       target_rows=3000) for d_, n in ((df, "w"), (dup, "d"))]  # fmt: skip
    fml = "v ~ x | i^k^t + j^k^t + i^j^k"
    # every step solved at the target (adaptive_tol's loose early steps stop at different points
    # on the two layouts)
    kw = dict(cluster="pair", log_every=1e9, fe_tol=1e-12, tol=1e-10, halving=halving, drop_singletons=False,
              adaptive_tol=False)  # fmt: skip
    real, done, bad_k = Wk._write_glm_step, set(), {3, 11}

    def overshoot(plan, shard_id, df_, n0, eta, xb):  # iteration 2 overshoots in two products' FE part
        if plan.glm["out"].endswith("side0") and (plan.sidecar_dir, shard_id) not in done:
            done.add((plan.sidecar_dir, shard_id))
            prev = pl.read_parquet(Wk.sidecar_path(plan.sidecar_dir, shard_id), columns=[G.ETA, G.XB])
            rows = df_["__row"].to_numpy()
            ep, xp = prev[G.ETA].to_numpy()[rows], prev[G.XB].to_numpy()[rows]
            m = np.isin(df_["k"].to_numpy(), list(bad_k)) if "k" in df_.columns else None
            if m is None:
                return real(plan, shard_id, df_, n0, eta, xb)
            eta = eta.copy()
            eta[m] = xb[m] + (ep[m] - xp[m]) + 6.0 * ((eta[m] - xb[m]) - (ep[m] - xp[m]))
        return real(plan, shard_id, df_, n0, eta, xb)

    monkeypatch.setattr(Wk, "_write_glm_step", overshoot)
    rw = dfeols.fit_glm(dss[0], fml, "poisson", weights="fw", workdir=tmp_path / "rw", **kw)
    rd = dfeols.fit_glm(dss[1], fml, "poisson", workdir=tmp_path / "rd", **kw)
    gw, gd = rw.options["glm"], rd.options["glm"]
    assert gw["halving"] == halving and gw["converged"] and gd["converged"]
    assert any(gw["step_halvings"]) if halving == "global" else any(gw["block_halvings"])
    assert gw["step_halvings"] == gd["step_halvings"] and gw["block_halvings"] == gd["block_halvings"]
    np.testing.assert_allclose(gw["deviance_history"], gd["deviance_history"], rtol=1e-9)
    np.testing.assert_allclose(rw.coef(), rd.coef(), rtol=1e-9)


@pytest.mark.parametrize("weights", [None, "cw"])
def test_predict_scores_vanish_and_equal_fixest(wdata, tmp_path, weights):
    """predict=: xb + d = eta, mu = exp(eta), resid = y - mu on the estimation rows; the
    (weighted) Poisson first-order conditions hold (each FE level's and each regressor's sum
    of w (y - mu) is 0); and eta and mu equal fixest's predict()."""
    ds = _wprep(wdata, tmp_path / "w")
    fml = "cnt ~ feat + posts | spell + week"
    keep = ["__row", "spell", "week", "feat", "posts", "cnt", "cw"]
    r = dfeols.fit_glm(ds, fml, "poisson", cluster="id_a", weights=weights, workdir=tmp_path / "r", tol=1e-12,
                       fe_tol=1e-12, predict=str(tmp_path / "p"), predict_keep=keep, log_every=1e9)  # fmt: skip
    P = pl.read_parquet(tmp_path / "p" / "*.parquet")
    assert P.height == r.N and {"xb", "d", "eta", "mu", "resid"} <= set(P.columns)
    np.testing.assert_allclose(P["xb"] + P["d"], P["eta"], rtol=1e-12)
    np.testing.assert_allclose(np.exp(P["eta"].to_numpy()), P["mu"].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose((P["cnt"] - P["mu"]).to_numpy(), P["resid"].to_numpy(), atol=1e-12)
    b = dict(zip(r.coefnames, r.coef()))
    np.testing.assert_allclose(P["xb"].to_numpy(), b["feat"] * P["feat"] + b["posts"] * P["posts"], rtol=1e-10)
    w = P["cw"].to_numpy() if weights else np.ones(P.height)
    s = w * P["resid"].to_numpy()
    scale = np.abs(s).sum()
    for fe in ("spell", "week"):
        _, g = np.unique(P[fe].to_numpy(), return_inverse=True)
        assert np.abs(np.bincount(g, weights=s)).max() < 1e-7 * scale
    for x in ("feat", "posts"):
        assert abs((s * P[x].to_numpy()).sum()) < 1e-7 * scale
    if shutil.which("Rscript") is None:
        return
    csv = tmp_path / "d.csv"
    wdata.with_row_index("rid").select("rid", "cnt", "feat", "posts", "spell", "week", "cw").write_csv(csv)
    wt = ", weights = ~cw" if weights else ""
    code = f"""
suppressMessages(library(fixest)); suppressMessages(library(jsonlite))
d <- read.csv("{csv}")
m <- fepois({fml}, data = d{wt}, glm.tol = 1e-12, fixef.tol = 1e-11)
o <- obs(m)
cat(toJSON(list(rid = d$rid[o], eta = unname(predict(m, type = "link")), mu = unname(predict(m))), digits = NA))
"""
    out = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True, timeout=300)
    if out.returncode:
        pytest.skip(f"R fixest not usable: {out.stderr[-300:]}")
    ref = json.loads(out.stdout.strip().splitlines()[-1])
    # the rows by their position: the shards hold data's rows in order within each id_a
    ids = wdata.with_row_index("rid").select("rid", "spell", "week", "feat", "cnt")
    R = pl.DataFrame({"rid": ref["rid"], "eta_r": ref["eta"], "mu_r": ref["mu"]}).join(ids, on="rid")
    J = P.join(R, on=["spell", "week", "feat", "cnt"], how="inner")
    assert J.height == P.height == R.height
    np.testing.assert_allclose(J["eta"], J["eta_r"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(J["mu"], J["mu_r"], rtol=1e-6)
