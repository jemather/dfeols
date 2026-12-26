"""Within-shard demeaning: compiled backend availability and agreement of all paths."""

import numpy as np
import pytest

from dfeols import demean as dm


def _problem(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 200, n)
    b = rng.integers(0, 30, n)
    c = rng.integers(0, 7, n)
    x = rng.normal(size=(n, 3)) + a[:, None] * 0.01 + b[:, None] * 0.1
    w = rng.uniform(0.5, 2.0, n)
    return x, [a, b, c], w


def test_compiled_demeaner_available():
    """pyfixest's demeaner is a private API; fail loudly (e.g. in the nightly
    job against the latest pyfixest) if dfeols can no longer find it."""
    pytest.importorskip("pyfixest")
    assert dm._pf_demean is not None, "pyfixest.core.demean moved; dfeols fell back to NumPy"


@pytest.mark.parametrize("k", [2, 3])
def test_compiled_matches_numpy(k):
    pytest.importorskip("pyfixest")
    x, fes, w = _problem()
    flist = np.column_stack([dm.densify(c)[0] for c in fes[:k]])
    ours, ok1 = dm.demean(x, fes[:k], w, tol=1e-12, method="iterate")
    ref, ok2 = dm._map_numpy(x, flist.astype(np.int64), w, 1e-12, 100_000)
    assert ok1 and ok2
    np.testing.assert_allclose(ours, ref, atol=1e-8)


def test_exact_two_way_matches_iteration():
    x, fes, w = _problem(seed=1)
    exact, _ = dm.demean(x, fes[:2], w, method="exact")
    it, ok = dm.demean(x, fes[:2], w, tol=1e-13, method="iterate")
    assert ok
    np.testing.assert_allclose(exact, it, atol=1e-8)


def test_numpy_fallback_slow_panel():
    """Low mobility, where plain alternating projections crawl: the accelerated fallback
    reaches the exact two-way solution, and agrees with pyfixest with a third FE."""
    rng = np.random.default_rng(3)
    nw, T, nf = 2000, 8, 100
    firm = np.empty((nw, T), np.int64)
    firm[:, 0] = rng.integers(0, nf, nw)
    for t in range(1, T):
        mv = rng.random(nw) < 0.03
        firm[:, t] = np.where(mv, rng.integers(0, nf, nw), firm[:, t - 1])
    wk, fm, yr = np.repeat(np.arange(nw), T), firm.ravel(), np.tile(np.arange(T), nw)
    x = rng.normal(size=(len(wk), 2)) + (wk % 5)[:, None] * 0.3 + (fm % 3)[:, None]
    w = rng.uniform(0.5, 2.0, len(wk))
    flist = np.column_stack([dm.densify(c)[0] for c in (wk, fm)]).astype(np.int64)
    fb, ok = dm._map_numpy(x, flist, w, 1e-12, 100_000)
    assert ok
    np.testing.assert_allclose(fb, dm.exact_two_way(x, wk, fm, w), atol=1e-8)
    if dm._pf_demean is not None:
        flist3 = np.column_stack([flist, yr])
        fb3, ok3 = dm._map_numpy(x, flist3, w, 1e-12, 100_000)
        ref, _ = dm._pf_demean(np.ascontiguousarray(x), flist3.astype(np.uint64), w, 1e-12, 1_000_000)
        assert ok3
        np.testing.assert_allclose(fb3, np.asarray(ref), atol=1e-8)


def test_drop_singletons_when_every_row_is_one():
    keep = dm.drop_singletons([np.arange(5), np.zeros(5, np.int64)])
    assert not keep.any()


def _low_mobility(seed=0, nw=600, T=6, nf=40, move=0.05):
    rng = np.random.default_rng(seed)
    firm = np.empty((nw, T), np.int64)
    firm[:, 0] = rng.integers(0, nf, nw)
    for t in range(1, T):
        mv = rng.random(nw) < move
        firm[:, t] = np.where(mv, rng.integers(0, nf, nw), firm[:, t - 1])
    wk, fm, yr = np.repeat(np.arange(nw), T), firm.ravel(), np.tile(np.arange(T), nw)
    aw, af, ay = rng.normal(size=nw), rng.normal(size=nf), rng.normal(size=T)
    x = 0.5 * aw[wk] + 0.8 * af[fm] + 0.3 * ay[yr] + rng.normal(size=len(wk))
    y = 2.0 * x + aw[wk] + af[fm] + ay[yr] + rng.normal(size=len(wk))
    return y, x, [wk, fm, yr]


def _exact_b(y, x, codes):
    cols = [x[:, None]]
    for k, c in enumerate(codes):
        D = np.zeros((len(c), c.max() + 1))
        D[np.arange(len(c)), c] = 1.0
        cols.append(D if k == 0 else D[:, 1:])
    return np.linalg.lstsq(np.hstack(cols), y, rcond=None)[0][0]


@pytest.mark.parametrize("s", [1.0, 1e-6, 1e-9, 1e6])
def test_rescaled_covariate_three_fes(s):
    """fereg paper, footnote 1: fixest's stopping rule (absolute changes) stopped early on a
    covariate with a tiny scale. Before the fix, x * 1e-9 with three FEs gave b 0.6% off,
    reported converged. Columns are now scaled before iterating."""
    y, x, codes = _low_mobility()
    w = np.ones(len(y))
    info = {}
    Xt, ok = dm.demean(np.column_stack([y, x * s]), codes, w, tol=1e-10, info=info)
    assert ok
    b = (Xt[:, 1] @ Xt[:, 0]) / (Xt[:, 1] @ Xt[:, 1]) * s
    np.testing.assert_allclose(b, _exact_b(y, x, codes), rtol=1e-10)
    assert info["check"].shape == (3, 2) and info["check"].max() <= dm.CHECK_TOL


def test_accuracy_check_compiled_equals_bincount(monkeypatch):
    """The compiled level sums give the statistic the per-column bincounts gave: weights, a
    slope FE's moments, and column blocks (CHECK_BLOCK) of any width."""
    x, fes, w = _problem(seed=5)
    r = x - x.mean(0)
    dense = [dm.densify(c) for c in fes]
    S = np.random.default_rng(1).normal(size=(len(w), 2))
    slopes, icpt = [None, S, None], [True, False, True]

    def ref():
        s = np.maximum(np.sqrt(dm.weighted_ss(x, w)), np.sqrt(dm.weighted_ss(r, w)))
        out = np.zeros((3, x.shape[1]))
        for q, (g, ng) in enumerate(dense):
            terms = ([np.ones(len(g))] if icpt[q] else []) + ([] if slopes[q] is None else list(slopes[q].T))
            for z in terms:
                den = np.sqrt(np.bincount(g, weights=w * z * z, minlength=ng))
                den[den == 0] = 1.0
                for j in range(x.shape[1]):
                    sg = np.bincount(g, weights=r[:, j] * w * z, minlength=ng)
                    out[q, j] = max(out[q, j], (np.abs(sg) / den).max() / s[j])
        return out

    want = ref()
    for block in (1 << 22, 250, 1):  # all columns at once, two a block, one a block
        monkeypatch.setattr(dm, "CHECK_BLOCK", block)
        np.testing.assert_allclose(dm.accuracy_check(r, x, dense, w, slopes, icpt), want, rtol=1e-12, atol=0)
    f_order = np.asfortranarray(r)  # a column-major result is read the same
    np.testing.assert_allclose(dm.accuracy_check(f_order, x, dense, w, slopes, icpt), want, rtol=1e-12)


def test_accuracy_check_statistic():
    """~0 on an exact result; large on a result that is not demeaned; for a slope FE also
    the slope moments."""
    x, fes, w = _problem(seed=2)
    dense = [dm.densify(c) for c in fes[:2]]
    exact = dm.exact_two_way(x, dense[0][0], dense[1][0], w)
    assert dm.accuracy_check(exact, x, dense, w).max() < 1e-12
    assert dm.accuracy_check(x, x, dense, w).max() > 1e-2
    g, ng = dense[0]
    S = np.random.default_rng(0).normal(size=len(g))
    once = dm._one_way(x, g.astype(np.int64), ng, w)  # intercept only: slope moments not zero
    assert dm.accuracy_check(once, x, [dense[0]], w, [S], [True]).max() > 1e-3
    fit, ok = dm.demean(x, [fes[0]], w, slopes=[S[:, None]], intercept=[True])
    assert ok and dm.accuracy_check(fit, x, [dense[0]], w, [S], [True]).max() < 1e-10


def test_failing_check_demeans_again(monkeypatch):
    """A result that fails the check is demeaned again at a tighter tol, and reported."""
    y, x, codes = _low_mobility(seed=1)
    w = np.ones(len(y))
    core = dm._demean_core
    calls = []

    def first_one_sweep(x, fe_codes, w, tol, maxiter, *a, **k):
        calls.append(tol)
        return core(x, fe_codes, w, tol, 1 if len(calls) == 1 else maxiter, *a, **k)

    monkeypatch.setattr(dm, "_demean_core", first_one_sweep)
    info = {}
    Xt, ok = dm.demean(np.column_stack([y, x]), codes, w, tol=1e-10, info=info)
    assert ok and info["retried"] == 2 and len(calls) == 2 and calls[1] < 1e-10
    assert info["check"].max() <= dm.CHECK_TOL
    b = (Xt[:, 1] @ Xt[:, 0]) / (Xt[:, 1] @ Xt[:, 1])
    np.testing.assert_allclose(b, _exact_b(y, x, codes), rtol=1e-10)


def test_fit_reports_fe_check(tmp_path):
    """fit carries the worst check statistic per local FE into Result.run and the record."""
    import polars as pl

    import dfeols

    y, x, (wk, fm, yr) = _low_mobility(seed=3)
    df = pl.DataFrame({"m": 0, "worker": wk, "firm": fm, "year": yr, "y": y, "x": x * 1e-9})
    ds = dfeols.prep(df, shard_dir=tmp_path / "s", partition="m", fixed_effects=["worker", "firm", "year"])
    r = dfeols.fit(ds, "y ~ x | worker + firm + year")
    np.testing.assert_allclose(r.coef()[0] * 1e-9, _exact_b(y, x, [wk, fm, yr]), rtol=1e-10)
    fc = r.run["fe_check"]
    assert set(fc["statistic"]) == {"worker", "firm", "year"}
    assert max(fc["statistic"].values()) <= fc["tolerance"] == dm.CHECK_TOL
    rec = r.to_estimation() if hasattr(r, "to_estimation") else None
    if rec is not None:
        recs = rec if isinstance(rec, list) else [rec]
        assert recs[0]["extensions"]["dfeols"]["fe_check"] == fc


def _disconnected(seed=4, nw=800, T=5, nf=60, move=0.01):
    """Low mobility: the firm graph falls into many components, some single firms."""
    y, x, codes = _low_mobility(seed=seed, nw=nw, T=T, nf=nf, move=move)
    w = np.random.default_rng(seed).uniform(0.5, 2.0, len(y))
    return np.column_stack([y, x, x * x]), codes, w


@pytest.mark.parametrize("nfe", [2, 3])
def test_schur_pcg_matches_iteration(nfe):
    """The Schur PCG (largest FE eliminated, block-Jacobi CG on the rest) gives the same
    residuals as fixest's iteration at a tight tolerance, weighted, with many components."""
    from dfeols.demean_fx import demean_fx

    X, codes, w = _disconnected()
    dense = [dm.densify(c) for c in codes[:nfe]]
    info = {}
    out, ok = dm.schur_pcg(X, dense, w, 1e-12, info=info)
    ref, ok2 = demean_fx(X, [d[0] for d in dense], w, 1e-14, 200_000)
    assert ok and ok2 and info["steps"] > 0
    np.testing.assert_allclose(out, ref, atol=1e-9 * np.abs(X).max())
    assert dm.accuracy_check(out, X, dense, w).max() < 1e-10


def test_auto_two_way_uses_pcg_past_exact_max(monkeypatch):
    """Two FEs: the dense exact solve only up to EXACT_TWO_WAY_MAX levels a component, the PCG
    past it; both agree."""
    X, codes, w = _disconnected(move=0.2)
    exact, _ = dm.demean(X, codes[:2], w, method="exact")
    called = []
    real = dm.schur_pcg
    monkeypatch.setattr(dm, "schur_pcg", lambda *a, **k: called.append(1) or real(*a, **k))
    monkeypatch.setattr(dm, "EXACT_TWO_WAY_MAX", 5)
    out, ok = dm.demean(X, codes[:2], w, tol=1e-12)
    assert ok and called
    np.testing.assert_allclose(out, exact, atol=1e-9 * np.abs(X).max())


def test_pcg_falls_back_to_iteration(monkeypatch):
    """A PCG that does not converge hands the columns to fixest's iteration."""
    X, codes, w = _disconnected()
    monkeypatch.setattr(dm, "PCG_MAXITER", 1)
    info = {}
    out, ok = dm.demean(X, codes, w, tol=1e-12, info=info)
    ref, _ = dm.demean(X, codes, w, tol=1e-12, method="iterate")
    assert ok and info["check"].max() <= dm.CHECK_TOL
    np.testing.assert_allclose(out, ref, atol=1e-9 * np.abs(X).max())


def test_fit_pcg_equals_iterate(tmp_path):
    """fit with three local FEs: fe_method auto (PCG) and iterate give the same estimates."""
    import polars as pl

    import dfeols

    y, x, (wk, fm, yr) = _low_mobility(seed=5, move=0.02)
    df = pl.DataFrame({"m": wk % 3, "worker": wk, "firm": (wk % 3) * 100 + fm, "year": yr, "y": y, "x": x})
    ds = dfeols.prep(df, shard_dir=tmp_path / "s", partition="m", fixed_effects=["worker", "firm", "year"])
    a = dfeols.fit(ds, "y ~ x | worker + firm + year", vcov="hetero")
    b = dfeols.fit(ds, "y ~ x | worker + firm + year", vcov="hetero", fe_method="iterate")
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)
    np.testing.assert_allclose(np.diag(a.vcov()), np.diag(b.vcov()), rtol=1e-8)


def test_schur_pcg_nearly_absorbed_column():
    """A column the FEs nearly absorb (its Schur right-hand side all cancellation) converges at
    the rounding level, as crossing CG does, instead of stalling and falling back to
    alternating projections. The rectifier's columns (glm._ir_separation) are such: weights 1
    and 1e4, and after two deferred corrections u is almost in the FEs' span. Without the
    scale, the second correction's PCG stalled on every seed (relative residual 2e-11 to 0.2)."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        n, L = 3000, 200
        fes = [rng.integers(0, L, n), rng.integers(0, L, n), rng.integers(0, L + 30, n)]
        dense = [dm.densify(c) for c in fes]
        zero = rng.uniform(size=n) < 0.5
        x = rng.normal(size=n)
        w = np.where(zero, 1.0, 1e4)
        u = np.where(zero, -1.0, 0.0)
        for _ in range(3):
            Z = np.column_stack([u, x])
            sc = np.sqrt((w @ (Z * Z)) / w.sum())
            info = {}
            out, ok = dm.schur_pcg(Z / sc, dense, w, 1e-12, info=info)
            assert ok and info["steps"] < dm.PCG_STALL, (seed, info)
            assert dm.accuracy_check(out, Z / sc, dense, w).max() < dm.CHECK_TOL
            ut, xt = out[:, 0] * sc[0], out[:, 1] * sc[1]
            uh = u - (ut - xt * ((xt * w) @ ut / ((xt * w) @ xt)))
            u = np.where(zero, u, u - uh)  # a deferred correction on the weighted rows


def test_schur_pcg_warm_start_stops_on_reference():
    """fit_glm's IRLS warm start passes x - o (o the previous step's FE part), whose x~ equals
    the reference's. The PCG stops on fereg's statistic against the reference's norm: no more
    steps than a cold solve, and the result passes the check at tol. Against the small warm
    input itself (ref=None), the same tol asks far more: more steps than with ref (on BACI R0's
    PPML weights 323 against 164 cold, 2026-12-17)."""
    y, x, codes = _low_mobility(seed=2, nw=800, move=0.03)
    rng = np.random.default_rng(2)
    # FE parts dominate, as in a Poisson fit's working response (BACI: z almost all FE)
    big = 1e3 * (rng.normal(size=codes[0].max() + 1)[codes[0]] + rng.normal(size=codes[1].max() + 1)[codes[1]])
    M = np.column_stack([y + big, x + 0.5 * big])
    dense = [dm.densify(c) for c in codes]
    w1 = np.exp(rng.normal(scale=2.0, size=len(y)))
    w2 = w1 * np.exp(rng.normal(scale=0.05, size=len(y)))  # the next IRLS step's weights
    Mt1, _ = dm.demean(M, codes, w1, tol=1e-13)
    Mw = M - (M - Mt1)
    tol = 1e-8
    cold, warm, warm_ref = {}, {}, {}
    out_c, ok_c = dm.schur_pcg(M, dense, w2, tol, info=cold)
    out_w, ok_w = dm.schur_pcg(Mw, dense, w2, tol, info=warm)
    out_r, ok_r = dm.schur_pcg(Mw, dense, w2, tol, info=warm_ref, ref=M)
    assert ok_c and ok_w and ok_r
    assert warm_ref["steps"] <= cold["steps"] and warm_ref["steps"] < warm["steps"], (cold, warm, warm_ref)
    assert dm.accuracy_check(out_r, M, dense, w2).max() <= tol
    exact, _ = dm.demean(M, codes, w2, tol=1e-14)
    s = np.sqrt((w2 @ (M * M)) / w2.sum())
    assert (np.sqrt((w2 @ ((out_r - exact) ** 2)) / w2.sum()) / s).max() < 1e-5
    info = {}
    out_d, ok_d = dm.demean(Mw, codes, w2, tol=tol, info=info, x_ref=M)
    assert ok_d and info["retried"] == 0
    np.testing.assert_allclose(out_d, out_r, atol=1e-6 * s.max())


def test_retry_follows_demean_env(monkeypatch):
    """With DFEOLS_DEMEAN=fixest the check's retry iterates too; it used to switch to the PCG
    (BACI R0 PPML, 2026-12-17: 2-12 minute IRLS steps in the arm meant to run without it)."""
    y, x, codes = _low_mobility(seed=1)
    w = np.ones(len(y))
    core = dm._demean_core
    calls = []

    def first_one_sweep(x, fe_codes, w, tol, maxiter, *a, **k):
        calls.append(tol)
        return core(x, fe_codes, w, tol, 1 if len(calls) == 1 else maxiter, *a, **k)

    def no_pcg(*a, **k):
        raise AssertionError("schur_pcg called under DFEOLS_DEMEAN=fixest")

    monkeypatch.setattr(dm, "_demean_core", first_one_sweep)
    monkeypatch.setattr(dm, "schur_pcg", no_pcg)
    monkeypatch.setenv("DFEOLS_DEMEAN", "fixest")
    info = {}
    Xt, ok = dm.demean(np.column_stack([y, x]), codes, w, tol=1e-10, info=info)
    assert ok and info["retried"] == 2 and len(calls) == 2
    b = (Xt[:, 1] @ Xt[:, 0]) / (Xt[:, 1] @ Xt[:, 1])
    np.testing.assert_allclose(b, _exact_b(y, x, codes), rtol=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_schur_pcg_margin_below_tol(seed):
    """schur_pcg iterates past tol (PCG_MARGIN): stopping right where fereg's statistic met
    tol left BACI R0 PPML at fe_tol 1e-6 with b 3e-6 and SE 1.4e-5 off fixest. On spread
    weights at tol 1e-6, b without the margin is 2e-10 to 2e-9 off the exact one; with it,
    below 1e-12."""
    y, x, codes = _low_mobility(seed=seed, nw=1500, move=0.02)
    w = np.exp(np.random.default_rng(seed).normal(scale=4.0, size=len(y)))
    M = np.column_stack([y, x])
    ex, _ = dm.demean(M, codes, w, tol=1e-14)
    out, ok = dm.schur_pcg(M, [dm.densify(c) for c in codes], w, 1e-6)
    b = lambda o: (w * o[:, 1]) @ o[:, 0] / ((w * o[:, 1]) @ o[:, 1])  # noqa: E731
    assert ok and abs(b(out) / b(ex) - 1) < 1e-11
