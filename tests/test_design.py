"""AAIW (2020) design-based variances: the estimator against the paper's closed forms
(Section 5's design), and the sharded sums against the in-memory estimator."""

import json

import numpy as np
import polars as pl
import pytest

from dfeols.design import blend, combine, delta_z, share_table


def test_delta_z_matches_aaiw_section5():
    """Y = U theta + xi, theta ~ N(Z'psi, s2), U, xi, Z ~ N(0, 1): Gamma = 1,
    D^ehw = 1 + 3(psi'psi + s2), D^cond = 1 + 2(psi'psi + s2), D^Z = 1 + 2 psi'psi + 3 s2."""
    rng = np.random.default_rng(0)
    N, psi, s2 = 400_000, 2.0, 1.0
    z = rng.normal(size=N)
    theta = psi * z + np.sqrt(s2) * rng.normal(size=N)
    U, xi = rng.normal(size=N), rng.normal(size=N)
    Y = U * theta + xi
    Zm = np.column_stack([np.ones(N), z])
    b = np.linalg.lstsq(np.column_stack([U, Zm]), Y, rcond=None)[0]
    xh = U - Zm @ np.linalg.lstsq(Zm, U, rcond=None)[0]
    e = Y - np.column_stack([U, Zm]) @ b
    s = (xh * e)[:, None]
    ehw = delta_z(s, None)[0, 0] / N
    dz = delta_z(s, Zm)[0, 0] / N
    np.testing.assert_allclose(ehw, 1 + 3 * (psi**2 + s2), rtol=0.03)
    np.testing.assert_allclose(dz, 1 + 2 * psi**2 + 3 * s2, rtol=0.03)
    assert dz < ehw
    # constant effects (Theorem 4): D^Z = D^ehw
    Y0 = U * 0.5 + xi
    e0 = Y0 - np.column_stack([U, Zm]) @ np.linalg.lstsq(np.column_stack([U, Zm]), Y0, rcond=None)[0]
    s0 = (xh * e0)[:, None]
    np.testing.assert_allclose(delta_z(s0, Zm), delta_z(s0, None), rtol=1e-3)


def test_combine_equals_stratum_projection():
    """Shards' per-stratum score sums give the projection on the strata's dummies, with
    strata crossing shards; an FE nested in the strata spans them, one that is not does not."""
    rng = np.random.default_rng(1)
    n, k, ny = 3000, 2, 2
    g = rng.integers(0, 7, n)  # strata
    fe_in = g * 10 + rng.integers(0, 3, n)  # nested in g
    fe_out = rng.integers(0, 20, n)  # crosses g
    X, E = rng.normal(size=(n, k)), rng.normal(size=(n, ny)) * (1 + g[:, None])
    shard = rng.integers(0, 4, n)
    res = []
    for h in range(4):
        m = shard == h
        raw = pl.DataFrame({"g": g[m], "fi": fe_in[m], "fo": fe_out[m]})
        cols, ss = {}, np.zeros((ny, k, k))
        for j in range(ny):
            S = X[m] * E[m, j : j + 1]
            ss[j] = S.T @ S
            cols |= {f"s{j}_{c}": S[:, c] for c in range(k)}
        cells = raw.select("g").with_columns(pl.Series(a, v) for a, v in cols.items())
        cells = cells.group_by("g").agg(pl.len().alias("n"), *(pl.col(a).sum() for a in cols))
        pairs = [raw.select(["fi", "g"]).unique(), raw.select(["fo", "g"]).unique()]
        res.append({"n": int(m.sum()), "ss": ss, "cells": cells, "pairs": pairs})
    out = combine(res, ["g"], [["fi"], ["fo"]], ny, k)
    D = (g[:, None] == np.arange(7)[None, :]).astype(float)
    for j in range(ny):
        S = X * E[:, j : j + 1]
        np.testing.assert_allclose(out["z"][j], delta_z(S, D), rtol=1e-9)
        np.testing.assert_allclose(out["ehw"][j], S.T @ S, rtol=1e-12)
    assert out["strata"] == 7 and out["spanned"] == [True, False]


def test_blend_and_share_table():
    Vc, Ve = np.diag([1.0, 4.0]), np.diag([2.0, 9.0])
    np.testing.assert_allclose(blend(Vc, Ve, "causal", 0.25), 0.25 * Vc + 0.75 * Ve)
    np.testing.assert_allclose(blend(Vc, Ve, "descriptive", 1.0), 0 * Ve)
    assert blend(Vc, Ve, "causal_sample", None) is Vc
    with pytest.raises(ValueError, match="sample_share"):
        blend(Vc, Ve, "causal", None)
    t = share_table(Vc, Ve, 1)
    np.testing.assert_allclose(t["causal"], np.sqrt([9, 7.75, 6.5, 5.25, 4]))
    np.testing.assert_allclose(t["descriptive"], np.sqrt([9, 6.75, 4.5, 2.25, 0]))


# ------------------------------------------------------------------ in a session

U, T = 60, 8


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(5)
    u = np.repeat(np.arange(U), T)
    t = np.tile(np.arange(T), U)
    region = u % 4
    d = (rng.uniform(size=len(u)) < 0.4).astype(float)  # row-level assignment
    x = rng.normal(size=len(u))
    effect = 1 + 1.5 * region  # varies by region: D^Z < D^ehw
    y = effect * d + 0.5 * x + rng.normal(size=U)[u] + rng.normal(size=T)[t] + rng.normal(size=len(u))
    g = rng.integers(0, 5, len(u))  # strata the FEs do not span
    return pl.DataFrame({"unit": u, "t": t, "region": region, "g": g, "d": d, "x": x, "y": y})


def _twoway(v, u, t):
    """Exact unit and time demeaning on a balanced panel."""
    m = v.reshape(U, T)
    return (m - m.mean(1, keepdims=True) - m.mean(0, keepdims=True) + m.mean()).ravel()


def test_session_design_vcovs(panel, tmp_path):
    import dfeols
    from dfeols.session import Session

    ds = dfeols.prep(
        panel, shard_dir=tmp_path / "shards", partition="unit", fixed_effects=["unit", "t"], target_rows=100
    )
    with Session.start(
        "dz",
        ds.root,
        "unit + t",
        ["y", "d", "x"],
        poll=0.05,
        progress=False,
        root=tmp_path / "s",
        demeaned=tmp_path / "dm",
    ) as s:
        m = s.fit(
            "y ~ d + x",
            vcov=["hetero", "causal_sample", "causal", "descriptive"],
            treatments="d",
            attributes="region",
            sample_share=0.3,
        )
        one = s.fit("y ~ d + x", vcov=["hetero", "causal_sample"], treatments="d")
        r = s.refit(m, vcov="causal", sample_share=0.6)
        off = s.refit(m, vcov="causal_sample", attributes="g")
        own = s.refit(m, vcov="causal_sample", attributes="unit")  # an FE's own column
        with pytest.raises(Exception, match="needs treatments"):
            s.fit("y ~ d + x", vcov="causal_sample")
        with pytest.raises(Exception, match="sample_share"):
            s.fit("y ~ d + x", vcov="causal", treatments="d")
        with pytest.raises(Exception, match="involves the treatment"):
            s.fit("y ~ d + x", vcov="causal_sample", treatments="d", attributes="d")
    u, t = panel["unit"].to_numpy(), panel["t"].to_numpy()
    X = np.column_stack([_twoway(panel[c].to_numpy(), u, t) for c in ("d", "x")])
    yd = _twoway(panel["y"].to_numpy(), u, t)
    b = np.linalg.solve(X.T @ X, X.T @ yd)
    e = yd - X @ b
    S = X * e[:, None]
    bread = np.linalg.inv(X.T @ X)
    Vh = m.vcov("y", "hetero")
    c = Vh[0, 0] / (bread @ (S.T @ S) @ bread)[0, 0]
    N = len(yd)
    np.testing.assert_allclose(c, N / (N - 2 - (U + T - 1)), rtol=1e-9)  # hetero's N/(N-K)
    D = (panel["region"].to_numpy()[:, None] == np.arange(4)).astype(float)
    Vcs = c * bread @ delta_z(S, D) @ bread
    np.testing.assert_allclose(m.vcov("y", "causal_sample"), Vcs, rtol=1e-7)
    np.testing.assert_allclose(m.vcov("y", "causal"), 0.3 * Vcs + 0.7 * Vh, rtol=1e-7)
    np.testing.assert_allclose(m.vcov("y", "descriptive"), 0.7 * Vh, rtol=1e-9)
    assert Vcs[0, 0] < Vh[0, 0]  # effects vary by region: narrower
    np.testing.assert_allclose(one.vcov("y", "causal_sample"), one.vcov("y", "hetero"), rtol=1e-9)
    np.testing.assert_allclose(r.vcov("y", "causal"), 0.6 * Vcs + 0.4 * Vh, rtol=1e-7)
    dz = m.options["design"]
    assert dz["strata"] == 4 and dz["spanned_by"] == ["unit"] and not dz["notes"]
    assert "SE of d (y) by sample share" in m.summary()
    assert any("not spanned" in n for n in off.options["design"]["notes"])
    Du = (u[:, None] == np.arange(U)).astype(float)
    np.testing.assert_allclose(own.vcov("y", "causal_sample"), c * bread @ delta_z(S, Du) @ bread, rtol=1e-7)
    assert own.options["design"]["strata"] == U and "unit" in own.options["design"]["spanned_by"]
    rec = m.to_estimation()
    vc = {v["type"]: v for v in rec["structures"]["vcov"]}
    assert {"HC1", "causal_sample", "causal", "descriptive"} <= set(vc)
    assert vc["causal"]["ssc"]["factors"]["sample_share"] == 0.3


# ------------------------------------------------------------------ AAIW (2023), FE-CCV


def test_ccv_factor_and_lambda():
    from dfeols.design import ccv_factor, ccv_lambda, ccv_table

    n = np.array([100, 200, 50])
    assert ccv_factor(n, 0.3 * n) == pytest.approx(1.0)  # one rate: q = 1 gives robust
    assert ccv_lambda(1.0, 1.0) == pytest.approx(0.0)
    w = np.array([0.1, 0.5, 0.9, 0.0])
    g = w * (1 - w)
    c = ccv_factor(np.full(4, 10), 10 * w)
    assert c == pytest.approx(g.mean() ** 2 / (g * g).mean())
    assert ccv_lambda(c, 0.4) == pytest.approx(1 - 0.4 * c)
    assert np.isnan(ccv_factor([5, 5], [0, 5]))
    with pytest.raises(ValueError, match="cluster_share"):
        ccv_lambda(c, None)
    tab = ccv_table(np.diag([4.0, 1]), np.diag([1.0, 1]), c, 0)
    assert tab["lambda"][0] == 1 and tab["CCV"][0] == pytest.approx(2.0)
    assert tab["CCV"][-1] == pytest.approx(np.sqrt(1 + 3 * (1 - c)))


M_CL, N_M = 30, 80


@pytest.fixture(scope="module")
def clustered():
    rng = np.random.default_rng(11)
    st = np.repeat(np.arange(M_CL), N_M)
    A = rng.uniform(0.15, 0.85, M_CL)  # clustered assignment probabilities
    d = (rng.uniform(size=len(st)) < A[st]).astype(float)
    tau = 1 + rng.normal(size=M_CL)  # effects vary by cluster
    x = rng.normal(size=len(st))
    y = tau[st] * d + 0.3 * x + rng.normal(size=M_CL)[st] + rng.normal(size=len(st))
    flat = np.zeros(len(st))
    flat[st % 2 == 0] = 1.0  # constant within every cluster
    return pl.DataFrame({"st": st, "half": st % 3, "d": d, "x": x, "y": y, "flat": flat, "two": 2 * d})


def test_session_ccv(clustered, tmp_path):
    import dfeols
    from dfeols.session import Session

    ds = dfeols.prep(
        clustered,
        shard_dir=tmp_path / "shards",
        partition="st",
        fixed_effects=["st"],
        clusters=["st", "half"],
        target_rows=300,
    )
    with Session.start(
        "ccv",
        ds.root,
        "st",
        ["y", "d", "x", "flat", "two"],
        cluster="st",
        poll=0.05,
        progress=False,
        root=tmp_path / "s",
        demeaned=tmp_path / "dm",
    ) as s:
        m = s.fit("y ~ d", vcov=["hetero", "CRV1", "CCV"], cluster="st", treatments="d", cluster_share=0.5)
        only = s.fit("y ~ d", vcov="CCV", cluster="st", treatments="d", cluster_share=1.0)
        r = s.refit(m, vcov="CCV", cluster_share=0.2)  # treatments and cluster from m
        out = s.fit("y ~ d + x", vcov="CCV", cluster="st", treatments="d", cluster_share=0.5)
        with pytest.raises(Exception, match="cluster_share"):
            s.fit("y ~ d", vcov="CCV", cluster="st", treatments="d")
        with pytest.raises(Exception, match="needs cluster"):
            s.fit("y ~ d", vcov="CCV", treatments="d", cluster_share=0.5)
        with pytest.raises(Exception, match="binary"):
            s.fit("y ~ two", vcov="CCV", cluster="st", treatments="two", cluster_share=0.5)
        with pytest.raises(Exception, match="one treatment"):
            s.fit("y ~ d + x", vcov="CCV", cluster="st", treatments=["d", "x"], cluster_share=0.5)
        with pytest.raises(Exception, match="constant within every"):
            s.fit("y ~ d + flat", vcov="CCV", cluster="st", treatments="flat", cluster_share=0.5)
    st = clustered["st"].to_numpy()
    w = clustered.group_by("st").agg(pl.col("d").mean())["d"].to_numpy()
    g = w * (1 - w)
    c = g.mean() ** 2 / (g * g).mean()
    Vh, Vc = m.vcov("y", "hetero"), m.vcov("y", "CRV1")
    for res, q in ((m, 0.5), (r, 0.2)):
        lam = 1 - q * c
        np.testing.assert_allclose(res.vcov("y", "CCV"), lam * Vc + (1 - lam) * Vh, rtol=1e-9)
        assert res.options["ccv"]["lambda"] == pytest.approx(lam)
    np.testing.assert_allclose(only.vcov("y", "CCV"), (1 - c) * Vc + c * Vh, rtol=1e-9)
    assert set(only.outcomes["y"]["vcov"]) == {"CCV"}
    cv = m.options["ccv"]
    assert cv["clusters"] == M_CL and cv["varying"] == M_CL and not cv["notes"]
    assert any("besides d" in n for n in out.options["ccv"]["notes"])
    assert "SE of d (y) by cluster share" in m.summary()
    assert len(st) == m.N
    rec = json.loads(next((tmp_path / "s").rglob("result.estrec.json")).read_text())
    assert rec  # records written
