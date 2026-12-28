"""Validate dfeols against pyfixest on simulated panels.

Run:  pytest -q tests/        (add -k dask to run only the Dask tests)
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from dfeols.formula import pyfixest_tol_kwargs
from simdata import sim_panel

pf = pytest.importorskip("pyfixest")
warnings.filterwarnings("ignore")

TOL = dict(rtol=1e-8, atol=1e-10)


def _cw():
    """Carrier x week: a crossing FE with 2,087 levels on sim_panel(), just above
    max_dummy_levels and SPARSE_GRAM_LEVELS (2,000). The dense Grams and condition checks of
    these levels dominate this file's slowest tests, so keep it near the line: with % 100
    (2,949 levels) test_sparse_several_local_fes's fits took 1.6 times as long."""
    import polars as pl

    return (pl.col("id_f") % 70) * 100 + pl.col("week")


@pytest.fixture(scope="module")
def data():
    return sim_panel()


@pytest.fixture(scope="module")
def ds(data, tmp_path_factory):
    root = tmp_path_factory.mktemp("shards")
    return dfeols.prep(
        data,
        shard_dir=root,
        partition="id_a",
        fixed_effects=["spell", "week", "id_a^week", "id_a"],
        clusters=["id_a", "id_f", "week"],
        target_rows=3000,
    )


def _pf_vcov(v, cl):
    return {"CRV1": cl} if v == "CRV1" else v


def _compare(
    ds, data, ours_fml, pf_fml, vcov, cluster=None, weights=None, rename=None, executor=None, y=None
):
    r = dfeols.fit(
        ds, ours_fml, cluster=cluster, vcov=vcov, weights=weights, executor=executor, log_every=1e9
    )
    pdf = data.to_pandas()
    # dfeols uses one common sample across outcomes (listwise deletion)
    pdf = pdf.dropna(subset=list(r.outcomes))
    for v in [vcov] if isinstance(vcov, str) else vcov:
        m = pf.feols(
            pf_fml, data=pdf, vcov=_pf_vcov(v, cluster), weights=weights, **pyfixest_tol_kwargs(1e-13)
        )
        mods = m.all_fitted_models if hasattr(m, "all_fitted_models") else {"": m}
        for mod in mods.values():
            yy = mod._depvar
            t = mod.tidy()
            names = [rename.get(c, c) if rename else c for c in r.coefnames]
            b_pf = t.loc[names, "Estimate"].to_numpy()
            se_pf = t.loc[names, "Std. Error"].to_numpy()
            ours = r.tidy(yy, v)
            np.testing.assert_allclose(ours["Estimate"].to_numpy(), b_pf, **TOL)
            np.testing.assert_allclose(ours["Std. Error"].to_numpy(), se_pf, rtol=1e-8)
            assert r.N == mod._N, (r.N, mod._N)
            # p-values use the same t degrees of freedom
            np.testing.assert_allclose(
                ours["Pr(>|t|)"].to_numpy(), t.loc[names, "Pr(>|t|)"].to_numpy(), rtol=1e-5, atol=1e-12
            )
    return r


def test_one_local_fe_plus_week_dummies(ds, data):
    _compare(
        ds,
        data,
        "eng ~ feat:i(tbin) + posts | spell + week",
        "eng ~ i(tbin, feat) + posts | spell + week",
        ["CRV1", "iid", "hetero"],
        cluster="id_a",
    )


def test_two_local_fes(ds, data):
    # spell and account-week FEs, both nested in id_a (iterative demeaning)
    _compare(
        ds,
        data,
        "eng ~ feat:i(tbin) + posts:i(tbin) | spell + id_a^week",
        "eng ~ i(tbin, feat) + i(tbin, posts) | spell + id_a^week",
        ["CRV1", "iid"],
        cluster="id_a",
    )


def test_exact_two_way_equals_iteration(ds, data):
    # the Schur-complement solver and alternating projections give the same fit
    f = "eng ~ feat:i(tbin) + posts:i(tbin) | spell + id_a^week"
    a = dfeols.fit(ds, f, cluster="id_a", fe_method="exact", log_every=1e9)
    b = dfeols.fit(ds, f, cluster="id_a", fe_method="iterate", log_every=1e9)
    assert a.collinear == b.collinear and a.N == b.N
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-7, atol=1e-14)


@pytest.mark.parametrize("cluster,weights", [("id_a", None), ("id_f", "wt"), ("week", None)])
def test_sparse_crossing_fe_equals_dense(ds, data, cluster, weights):
    # time dummies via per-level sums (no dense dummies) give the same fit
    f = "eng + eng2 ~ feat:i(tbin) + posts | spell + week"
    kw = dict(cluster=cluster, weights=weights, vcov=["CRV1", "hetero", "iid"], log_every=1e9)
    a = dfeols.fit(ds, f, crossing_fe="sparse", **kw)
    b = dfeols.fit(ds, f, crossing_fe="dense", **kw)
    assert a.N == b.N and a.coefnames == b.coefnames and a.fe_levels == b.fe_levels
    for y in ("eng", "eng2"):
        np.testing.assert_allclose(a.coef(y), b.coef(y), rtol=1e-9, atol=1e-12)
        for t in ("CRV1", "hetero", "iid"):
            np.testing.assert_allclose(a.vcov(y, t), b.vcov(y, t), rtol=1e-8, atol=1e-15)
        assert abs(a.outcomes[y]["rss"] - b.outcomes[y]["rss"]) < 1e-8 * b.outcomes[y]["rss"]


def test_sparse_two_crossing_fes(data, tmp_path):
    # regression: the second crossing FE's columns were offset twice ("index exceeds matrix
    # dimension"); the test above has only one crossing FE, whose offset is 0
    ds = dfeols.prep(
        data,
        shard_dir=tmp_path / "s",
        partition="id_a",
        fixed_effects=["spell", "week", "tenure"],
        clusters=["id_a"],
        target_rows=3000,
    )
    f = "eng ~ feat + posts | spell + week + tenure"
    kw = dict(cluster="id_a", vcov=["CRV1", "hetero"], log_every=1e9)
    a = dfeols.fit(ds, f, crossing_fe="sparse", **kw)
    b = dfeols.fit(ds, f, crossing_fe="dense", **kw)
    assert a.N == b.N and a.fe_levels == b.fe_levels
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-9, atol=1e-12)
    for t in ("CRV1", "hetero"):
        np.testing.assert_allclose(a.vcov(None, t), b.vcov(None, t), rtol=1e-8, atol=1e-15)
    m = pf.feols(
        "eng ~ feat + posts | spell + week + tenure",
        data=data.to_pandas(),
        vcov={"CRV1": "id_a"},
        **pyfixest_tol_kwargs(1e-13),
    )
    np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), **TOL)


def test_sparse_crossing_fe_above_max_dummy_levels(data, tmp_path):
    # a crossing FE with 2,087 levels (> max_dummy_levels and SPARSE_GRAM_LEVELS): the sparse
    # path takes it and shards return their Gram matrices sparse (D4: carrier x quarter)

    from dfeols.worker import SPARSE_GRAM_LEVELS

    d = data.with_columns(cw=_cw())
    assert d["cw"].n_unique() > SPARSE_GRAM_LEVELS
    ds = dfeols.prep(
        d,
        shard_dir=tmp_path / "s",
        partition="id_a",
        fixed_effects=["spell", "week", "cw"],
        clusters=["id_a"],
        target_rows=3000,
    )
    f = "eng ~ feat + posts | spell + cw"
    kw = dict(cluster="id_a", vcov=["CRV1", "hetero", "iid"], log_every=1e9)
    a = dfeols.fit(ds, f, **kw)
    assert a.options["crossing_fe"] == "sparse"
    b = dfeols.fit(ds, f, crossing_fe="dense", max_dummy_levels=10_000, **kw)
    assert a.N == b.N and a.fe_levels == b.fe_levels
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-9, atol=1e-12)
    for t in ("CRV1", "hetero", "iid"):
        np.testing.assert_allclose(a.vcov(None, t), b.vcov(None, t), rtol=1e-8, atol=1e-15)
    pdf = d.to_pandas()
    for v in ("CRV1", "hetero"):
        m = pf.feols(f, data=pdf, vcov=_pf_vcov(v, "id_a"), **pyfixest_tol_kwargs(1e-13))
        assert a.N == m._N
        np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), **TOL)
        np.testing.assert_allclose(np.sqrt(np.diag(a.vcov(None, v))), m.se().to_numpy(), rtol=1e-7)
    # with crossing_fe="dense", a crossing FE this large is refused
    with pytest.raises(NotImplementedError, match="crossing_fe='dense'"):
        dfeols.fit(ds, f, crossing_fe="dense", **kw)


@pytest.mark.parametrize(
    "f",
    [
        "eng ~ feat + posts | spell + id_a^week + cw",  # two local FEs crossing within an account
        "eng ~ feat + posts | spell + id_a^week + id_a + cw",  # id_a redundant with both
        "eng ~ feat:i(tbin) + posts | spell + id_a + week",  # spell nested in id_a, few dummies
    ],
)
def test_sparse_several_local_fes(data, tmp_path, f):
    # plan B: several FEs nested in the partition on the sparse path (per-component Schur
    # solves for the dummy block), against dense dummies and pyfixest

    d = data.with_columns(cw=_cw())
    ds = dfeols.prep(
        d,
        shard_dir=tmp_path / "s",
        partition="id_a",
        fixed_effects=["spell", "id_a^week", "id_a", "week", "cw"],
        clusters=["id_a"],
        target_rows=3000,
    )
    kw = dict(cluster="id_a", vcov=["CRV1", "hetero", "iid"], log_every=1e9)
    a = dfeols.fit(ds, f, crossing_fe="sparse", **kw)
    b = dfeols.fit(ds, f, crossing_fe="dense", max_dummy_levels=10_000, **kw)
    assert a.options["crossing_fe"] == "sparse" and b.options["crossing_fe"] == "dense"
    assert a.N == b.N and a.fe_levels == b.fe_levels
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-8, atol=1e-10)
    for t in ("CRV1", "hetero", "iid"):
        np.testing.assert_allclose(a.vcov(None, t), b.vcov(None, t), rtol=1e-7, atol=1e-14)
    m = pf.feols(
        f.replace("feat:i(tbin)", "i(tbin, feat)"),
        data=d.to_pandas(),
        vcov={"CRV1": "id_a"},
        **pyfixest_tol_kwargs(1e-13),
    )
    assert a.N == m._N
    np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov(None, "CRV1"))), m.se().to_numpy(), rtol=1e-7)
    if "cw" in f:  # above max_dummy_levels, auto takes the sparse path
        assert dfeols.fit(ds, f, **kw).options["crossing_fe"] == "sparse"


@pytest.fixture(scope="module")
def ds_cw(data, tmp_path_factory):
    import polars as pl

    d = data.with_columns(cw=_cw(), fw=(pl.col("id_f") % 37) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d,
        shard_dir=tmp_path_factory.mktemp("cw"),
        partition="id_a",
        fixed_effects=["spell", "id_a", "id_a^week", "week", "cw", "fw", "id_f"],
        clusters=["id_a", "week"],
        target_rows=3000,
    )
    return d, ds


@pytest.mark.parametrize(
    "f",
    [
        "eng ~ feat + posts | spell + cw",  # one local FE
        "eng ~ feat + posts | spell + id_a^week + cw",  # two local FEs
        "eng ~ feat + posts | cw + id_f",  # no local FE: 3,800 crossing levels
        "eng ~ feat:i(tbin) + posts | spell + week + id_f",  # two crossing FEs
    ],
)
def test_iterate_crossing_fes(ds_cw, f):
    # plan C: crossing-FE coefficients by conjugate gradient across shards, against pyfixest
    d, ds = ds_cw
    kw = dict(cluster="id_a", vcov=["CRV1", "hetero", "iid"], log_every=1e9)
    a = dfeols.fit(ds, f, crossing_fe="iterate", **kw)
    assert a.options["crossing_fe"] == "iterate"
    pdf = d.to_pandas().dropna(subset=["eng"])
    for v in ("CRV1", "hetero"):
        m = pf.feols(
            f.replace("feat:i(tbin)", "i(tbin, feat)"),
            data=pdf,
            vcov=_pf_vcov(v, "id_a"),
            **pyfixest_tol_kwargs(1e-13),
        )
        assert a.N == m._N
        np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(np.sqrt(np.diag(a.vcov(None, v))), m.se().to_numpy(), rtol=1e-7)


@pytest.mark.parametrize(
    "f", ["eng ~ feat + posts | spell + fw + cw", "eng + eng2 ~ feat + posts | id_a^week + fw + cw"]
)
def test_iterate_level_space_and_fallback(ds_cw, f, monkeypatch):
    # plan C's two modes: A = D~'W D~ summed in round 1 and CG on the coordinator (level space),
    # or a pass per step when A is over level_space_gb (with A's diagonal blocks as block-Jacobi
    # if those fit, else Jacobi), which warns; every mode and preconditioner equals pyfixest
    from dfeols.crossing import NNZ_BYTES, SlowConvergenceWarning

    d, ds = ds_cw
    kw = dict(cluster="id_a", crossing_fe="iterate", log_every=1e9)
    a = dfeols.fit(ds, f, **kw)
    cg = a.options["crossing_cg"]
    # auto: the structural choice (AP-sweep: all blocks exact); A is too small for a trial
    assert (cg["mode"], cg["preconditioner"], cg["passes"]) == ("level", "sgs", 0)
    assert cg["precond_trial"] is None
    # with the trial on (A this small only in tests): Jacobi first, then the structural choice
    import dfeols.crossing as cxm

    monkeypatch.setattr(cxm, "PRECOND_TRIAL_MIN_NNZ", 0)
    t = dfeols.fit(ds, f, **kw, workdir=str(ds.root / "runs" / f"trial_{len(f)}"))
    monkeypatch.undo()
    tr = t.options["crossing_cg"]["precond_trial"]
    assert list(tr)[0] == "jacobi" and set(tr) <= {"jacobi", "sgs"}
    assert t.options["crossing_cg"]["preconditioner"] in tr
    assert sum(cg["block_nnz"]) < cg["A_nnz"]
    mid = (sum(cg["block_nnz"]) + cg["A_nnz"]) // 2 * NNZ_BYTES / 1e9  # blocks fit, A does not
    runs = {"level": a, "trial": t}
    for name, opt, want in [
        ("bjacobi", dict(crossing_precond="bjacobi"), ("level", "bjacobi")),
        ("jacobi", dict(crossing_precond="jacobi"), ("level", "jacobi")),
        ("blocks", dict(level_space_gb=mid), ("pass", "bjacobi")),
        ("off", dict(level_space_gb=0, crossing_precond="jacobi"), ("pass", "jacobi")),
        # two crossing FEs with a pass per step: auto takes their cross-tab
        ("xtab", dict(level_space_gb=0), ("pass", "xtab")),
    ]:
        if want[0] == "pass":
            with pytest.warns(SlowConvergenceWarning, match="convergence may be slow"):
                runs[name] = dfeols.fit(ds, f, **kw, **opt)
        else:
            runs[name] = dfeols.fit(ds, f, **kw, **opt)
        c2 = runs[name].options["crossing_cg"]
        assert (c2["mode"], c2["preconditioner"]) == want
        assert c2["passes"] == (c2["steps"] if want[0] == "pass" else 0)
    assert "nonzeros" in runs["blocks"].options["crossing_cg"]["fallback_reason"]
    assert runs["xtab"].options["crossing_cg"]["xtab_dropped"] is None
    # a cross-tab whose sum would pass a worker's memory is dropped in round 1: Jacobi, same fit
    monkeypatch.setattr(cxm, "XTAB_WORKER_SHARE", 1e-12)
    with pytest.warns(SlowConvergenceWarning):
        runs["xtab_dropped"] = dfeols.fit(ds, f, **kw, level_space_gb=0)
    monkeypatch.undo()
    c2 = runs["xtab_dropped"].options["crossing_cg"]
    assert (c2["mode"], c2["preconditioner"]) == ("pass", "jacobi")
    assert "cross-tabs on a worker needs" in c2["xtab_dropped"]
    # block-Jacobi beats Jacobi on the same passes
    assert runs["blocks"].options["crossing_cg"]["steps"] < runs["off"].options["crossing_cg"]["steps"]
    # and the cross-tab beats it too (23 against 53, 27 against 52)
    assert runs["xtab"].options["crossing_cg"]["steps"] < runs["off"].options["crossing_cg"]["steps"]
    pdf = d.to_pandas().dropna(subset=["eng"])
    for y in f.split("~")[0].split("+"):
        y = y.strip()
        m = pf.feols(
            f"{y} ~ {f.split('~')[1]}", data=pdf, vcov={"CRV1": "id_a"}, **pyfixest_tol_kwargs(1e-13)
        )
        for r in runs.values():
            assert r.N == m._N
            np.testing.assert_allclose(r.coef(y), m.coef().to_numpy(), rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(np.sqrt(np.diag(r.vcov(y))), m.se().to_numpy(), rtol=1e-7)


@pytest.mark.parametrize(
    "f, cl, kw",
    [
        ("eng ~ feat + posts | spell + fw + cw", "id_a", {}),  # crossing FEs coupled, CG in level space
        ("eng ~ feat + posts | id_a + week", "id_a", {}),  # compresses: id_a x week cells
        ("eng ~ feat + posts | week + fw", "week", {}),  # no local FE: cells span shards, merged
        ("eng ~ feat:i(tbin) + posts | spell + week", "week", {}),
        ("eng ~ feat + posts | spell + fw + cw", "id_a", {"level_space_gb": 0}),  # products on the cells
        ("eng + eng2 ~ feat + posts | id_a^week + week + cw", "id_a", {"weights": "wt"}),
    ],
)
def test_cells_against_pyfixest(ds_cw, f, cl, kw):
    # fit(cells=True): the fit from per-cell sums is exact, CRV1 and iid included
    d, ds = ds_cw
    kw = dict(kw)
    if kw.get("level_space_gb") == 0:
        from dfeols.crossing import SlowConvergenceWarning

        with pytest.warns(SlowConvergenceWarning):
            a = dfeols.fit(ds, f, cluster=cl, vcov=["CRV1", "iid"], cells=True, log_every=1e9, **kw)
        assert a.options["cells_solve"]["mode"] == "cells"
    else:
        a = dfeols.fit(ds, f, cluster=cl, vcov=["CRV1", "iid"], cells=True, log_every=1e9, **kw)
    assert a.options["crossing_fe"] == "cells"
    if "id_a + week" in f:
        assert a.options["cells_solve"]["cells"] < a.N / 10
    pdf = d.to_pandas().dropna(subset=["eng"])
    w = kw.get("weights")
    for y in [v.strip() for v in f.split("~")[0].split("+")]:
        rhs = f.split("~")[1].replace("feat:i(tbin)", "i(tbin, feat)")
        for v, pv in [("CRV1", {"CRV1": cl}), ("iid", "iid")]:
            m = pf.feols(f"{y} ~ {rhs}", data=pdf, vcov=pv, weights=w, **pyfixest_tol_kwargs(1e-13))
            assert a.N == m._N
            np.testing.assert_allclose(a.coef(y), m.coef().to_numpy(), rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(np.sqrt(np.diag(a.vcov(y, v))), m.se().to_numpy(), rtol=1e-7)
        b = dfeols.fit(ds, f, cluster=cl, vcov=["CRV1", "iid"], log_every=1e9, weights=w)
        assert a.outcomes[y]["rss"] == pytest.approx(b.outcomes[y]["rss"], rel=1e-9)


def test_cells_limits(ds_cw):
    """HC1 on cells needs the regressors constant within the cells (test_cells_hc1.py): refused
    on id_a x week cells (several rows each); exact on spell x week cells (one row each)."""
    _, ds = ds_cw
    with pytest.raises(NotImplementedError, match="constant within the cells"):
        dfeols.fit(ds, "eng ~ feat | id_a + week", vcov="hetero", cells=True, log_every=1e9)
    with pytest.raises(NotImplementedError, match="constant within the cells"):
        dfeols.fit(ds, "eng ~ posts | id_a + week | feat ~ eng2", vcov="hetero", cells=True, log_every=1e9)
    for f in ("eng ~ feat | spell + week", "eng ~ posts | spell + week | feat ~ eng2"):
        a = dfeols.fit(ds, f, vcov="hetero", cells=True, log_every=1e9, record=False)
        b = dfeols.fit(ds, f, vcov="hetero", log_every=1e9, record=False)
        assert a.options["cells_solve"]["cells"] == a.N
        np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-10)


def _close(a, b, path=""):
    """Every number in two nested results equal to 1e-7 (relative), structure included."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list | tuple) and not (a and isinstance(a[0], int | float)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, int | float | np.ndarray | list) and not isinstance(a, bool):
        np.testing.assert_allclose(
            np.asarray(a, float), np.asarray(b, float), rtol=1e-7, atol=1e-11, err_msg=path
        )
    else:
        assert a == b, path


@pytest.mark.parametrize(
    "f, cl, kw",
    [
        ("eng ~ posts | spell + week | feat ~ tbin + eng2", "id_a", {}),
        ("eng ~ posts | spell + week | feat ~ tbin + eng2", "week", {"estimator": "liml"}),
        ("eng ~ posts | spell + week | feat ~ tbin + eng2", "id_a", {"estimator": "liml", "fuller": 1.0}),
        ("eng ~ posts | id_a + week | feat ~ tbin", "week", {}),  # compresses
        ("eng ~ posts | week + fw | feat ~ tbin + eng2", "week", {"weights": "wt"}),  # cells merged
        ("eng ~ feat + posts | spell + week", "id_a+week", {}),  # two-way: local + crossing
        ("eng ~ feat + posts | week + fw", "id_a+week", {}),  # two-way, no local FE
        ("eng + eng2 ~ feat + posts | spell + fw + cw", "week+id_a", {"weights": "wt"}),
        ("eng ~ posts | spell + week | feat ~ tbin + eng2", "id_a+week", {"estimator": "liml"}),
    ],
)
def test_cells_iv_and_twoway_equal_rows(ds_cw, f, cl, kw):
    """cells=True beyond OLS one-way: IV (2SLS, LIML, Fuller; first stages and overid tests)
    and two-way CRV1 equal the row path's fit, every number of the result."""
    _, ds = ds_cw
    opts = dict(cluster=cl, vcov=["CRV1", "iid"], log_every=1e9, record=False, iter_tol=1e-13, **kw)
    a = dfeols.fit(ds, f, cells=True, **opts)
    b = dfeols.fit(ds, f, **opts)
    assert a.options["crossing_fe"] == "cells"
    assert a.N == b.N and a.G == b.G and a.coefnames == b.coefnames and a.fe_levels == b.fe_levels
    for y in a.outcomes:
        _close(a.outcomes[y], b.outcomes[y], y)
    _close(a.iv, b.iv, "iv")
    if "+" in cl:
        assert a.run["n_clusters"] == b.run["n_clusters"]
        assert a.run["fe_nested_in"] == b.run["fe_nested_in"]


def test_iterate_equals_sparse_two_outcomes(ds_cw):
    _, ds = ds_cw
    f = "eng + eng2 ~ feat + posts | spell + week + id_f"
    kw = dict(cluster="id_a", vcov=["CRV1", "hetero", "iid"], weights="wt", log_every=1e9)
    a = dfeols.fit(ds, f, crossing_fe="iterate", **kw)
    b = dfeols.fit(ds, f, crossing_fe="sparse", **kw)
    assert a.N == b.N and a.fe_levels == b.fe_levels
    for y in ("eng", "eng2"):
        np.testing.assert_allclose(a.coef(y), b.coef(y), rtol=1e-8, atol=1e-10)
        for t in ("CRV1", "hetero", "iid"):
            np.testing.assert_allclose(a.vcov(y, t), b.vcov(y, t), rtol=1e-7, atol=1e-14)
        assert a.outcomes[y]["rss"] == pytest.approx(b.outcomes[y]["rss"], rel=1e-9)


def test_iterate_on_dask_equals_serial(ds_cw):
    # CG blocks go to the workers by scatter, shard state stays in each worker's cache
    distributed = pytest.importorskip("distributed")
    _, ds = ds_cw
    f = "eng ~ feat + posts | cw + id_f"
    kw = dict(cluster="id_a", crossing_fe="iterate", log_every=1e9)
    a = dfeols.fit(ds, f, **kw)
    with distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=False) as lc:
        with distributed.Client(lc) as client:
            ex = dfeols.DaskExecutor(client, tick=0.2)
            ex.scatter_min_bytes = 1  # scatter even this test's small blocks
            b = dfeols.fit(ds, f, executor=ex, workdir=str(ds.root / "runs" / "dask"), **kw)
    assert b.options["crossing_cg"]["steps"] == a.options["crossing_cg"]["steps"]
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)
    np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-9)


@pytest.mark.parametrize("crossing_fe", ["dense", "sparse", "iterate"])
def test_regressor_absorbed_by_crossing_fe_is_dropped(ds_cw, crossing_fe):
    # wk depends only on week, a crossing FE: fixest drops wk; the direct solves used to keep
    # it (dropping a dummy) and report an unidentified coefficient
    import polars as pl

    d, _ = ds_cw
    d = d.with_columns(wk=(pl.col("week") * 0.1) ** 2)
    ds = dfeols.prep(
        d,
        shard_dir=ds_cw[1].root.parent / f"wk_{crossing_fe}",
        partition="id_a",
        fixed_effects=["spell", "week"],
        clusters=["id_a"],
        target_rows=3000,
    )
    f = "eng ~ feat + wk + posts | spell + week"
    a = dfeols.fit(ds, f, cluster="id_a", crossing_fe=crossing_fe, log_every=1e9)
    assert a.collinear == ["wk"] and a.coefnames == ["feat", "posts"]
    m = pf.feols(
        f, data=d.to_pandas().dropna(subset=["eng"]), vcov={"CRV1": "id_a"}, **pyfixest_tol_kwargs(1e-13)
    )
    np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), m.se().to_numpy(), rtol=1e-7)


@pytest.fixture(scope="module")
def ds_absorbed(ds_cw, tmp_path_factory):
    """sp depends only on spell, a local FE; wk only on week, a crossing FE."""
    import polars as pl

    d, _ = ds_cw
    d = d.with_columns(sp=(pl.col("spell") * 0.37 + 1).sqrt(), wk=(pl.col("week") * 1.3).sin())
    ds = dfeols.prep(
        d,
        shard_dir=tmp_path_factory.mktemp("absorbed"),
        partition="id_a",
        fixed_effects=["spell", "week", "id_a^week", "tbin^week"],
        clusters=["id_a"],
        target_rows=3000,
    )
    return d, ds


@pytest.mark.parametrize(
    "kw",
    [{}, {"crossing_fe": "sparse"}, {"crossing_fe": "iterate", "iter_tol": 1e-11}, {"cells": True}],
    ids=["dense", "sparse", "iterate", "cells"],
)
def test_regressor_absorbed_by_local_fe_is_dropped(ds_absorbed, kw):
    # net of spell, sp is rounding noise (~1e-29); tested against that noise it looked
    # independent: kept with b ~ 4e11 (dense, sparse), CG failing to converge (iterate, cells).
    # The test's scale is now each column's sum of squares before the FEs
    d, ds = ds_absorbed
    f = "eng ~ feat + sp + wk + posts | spell + week"
    a = dfeols.fit(ds, f, cluster="id_a", log_every=1e9, **kw)
    assert a.collinear == ["sp", "wk"] and a.coefnames == ["feat", "posts"]
    m = pf.feols(
        "eng ~ feat + posts | spell + week",
        data=d.to_pandas().dropna(subset=["eng"]),
        vcov={"CRV1": "id_a"},
        **pyfixest_tol_kwargs(1e-13),
    )
    np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), m.se().to_numpy(), rtol=1e-7)


@pytest.mark.parametrize("fe_method", ["auto", "iterate"])
def test_crossing_dummies_absorbed_by_local_fes(ds_absorbed, fe_method):
    # sum over tbin of tbin^week = week, which id_a^week absorbs within each shard: some
    # dummies are rounding noise net of the local FEs. They used to be kept (96 of a rank-92
    # block), so b moved 1.5e-6 with 5e-14 changes in the demeaned data
    d, ds = ds_absorbed
    f = "eng ~ feat + posts | spell + id_a^week + tbin^week"
    a = dfeols.fit(ds, f, cluster="id_a", fe_method=fe_method, crossing_fe="dense", log_every=1e9)
    dp = d.to_pandas().dropna(subset=["eng"])
    dp["aw"] = dp.id_a.astype(str) + "_" + dp.week.astype(str)
    dp["tw"] = dp.tbin.astype(str) + "_" + dp.week.astype(str)
    m = pf.feols(
        "eng ~ feat + posts | spell + aw + tw", data=dp, vcov={"CRV1": "id_a"}, **pyfixest_tol_kwargs(1e-13)
    )
    np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), m.se().to_numpy(), rtol=1e-7)


def test_iv_exogenous_absorbed_by_local_fe_is_dropped(ds_absorbed):
    d, ds = ds_absorbed
    a = dfeols.fit(ds, "eng ~ posts + sp | spell + week | feat ~ eng2", cluster="id_a", log_every=1e9)
    b = dfeols.fit(ds, "eng ~ posts | spell + week | feat ~ eng2", cluster="id_a", log_every=1e9)
    assert a.collinear == ["sp"] and a.coefnames == b.coefnames
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-12)
    np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-10)


def test_iterate_auto_and_limits(ds_cw):
    import polars as pl

    d, ds = ds_cw
    kw = dict(cluster="id_a", log_every=1e9)
    # no FE nested in the partition and a crossing FE above max_dummy_levels: auto iterates
    assert dfeols.fit(ds, "eng ~ feat | cw", **kw).options["crossing_fe"] == "iterate"
    # IV there too (2026-11-08): equal to pyfixest
    iv = "eng ~ posts | cw | feat ~ eng2"
    a = dfeols.fit(ds, iv, iter_tol=1e-12, fe_tol=1e-12, **kw)
    assert a.options["crossing_fe"] == "iterate"
    sample = d.filter(pl.col("eng").is_finite()).drop_nulls(["eng", "posts", "feat", "eng2", "cw", "id_a"])
    m = pf.feols(iv, data=sample.to_pandas(), vcov={"CRV1": "id_a"}, **pyfixest_tol_kwargs(1e-12))
    np.testing.assert_allclose(a.coef(), m.coef().to_numpy(), rtol=1e-7)
    np.testing.assert_allclose(np.sqrt(np.diag(a.vcov())), m.se().to_numpy(), rtol=1e-6)
    with pytest.raises(RuntimeError, match="did not converge in 2 steps"):
        dfeols.fit(ds, "eng ~ feat | cw + id_f", crossing_fe="iterate", iter_maxiter=2, **kw)


@pytest.fixture(scope="module")
def singleton_data(data):
    # a crossing FE with many one-row levels; dropping those rows leaves new singletons in
    # spell (local) and tenure, so finding them all takes several passes across shards
    import polars as pl

    rng = np.random.default_rng(7)
    n = data.height
    rare = np.where(rng.random(n) < 0.03, np.arange(n) + 1000, rng.integers(0, 40, n))
    return data.with_columns(rare=pl.Series(rare))


# sparse needs an FE nested in the partition; by week, none is
@pytest.mark.parametrize("partition,crossing_fe", [("id_a", "sparse"), ("id_a", "dense"), ("week", "dense")])
def test_singletons_over_all_fes_match_fixest(singleton_data, tmp_path, partition, crossing_fe):
    # fixest/reghdfe drop singletons in every FE, iterating; dfeols must too, whatever the
    # partition (it used to drop only the local FE's singletons, so N depended on the key)
    ds = dfeols.prep(
        singleton_data,
        shard_dir=tmp_path / "s",
        partition=partition,
        fixed_effects=["spell", "week", "tenure", "rare"],
        clusters=["id_a"],
        target_rows=3000,
    )
    f = "eng ~ feat + posts | spell + tenure + rare"
    r = dfeols.fit(
        ds,
        f,
        cluster="id_a",
        vcov=["CRV1", "hetero"],
        crossing_fe=crossing_fe,
        max_dummy_levels=10_000,
        log_every=1e9,
    )
    pdf = singleton_data.to_pandas()
    for v in ("CRV1", "hetero"):
        vc = _pf_vcov(v, "id_a")
        m = pf.feols(f, data=pdf, vcov=vc, fixef_rm="singleton", **pyfixest_tol_kwargs(1e-13))
        assert r.N == m._N
        np.testing.assert_allclose(r.coef(), m.coef().to_numpy(), **TOL)
        np.testing.assert_allclose(np.sqrt(np.diag(r.vcov(None, v))), m.se().to_numpy(), rtol=1e-7)
    assert r.timing["singleton_passes"] >= 2


def test_exact_two_way_residuals_orthogonal():
    from dfeols.demean import exact_two_way

    rng = np.random.default_rng(1)
    n = 5000
    g = rng.integers(0, 40, n)  # 40 groups (components)
    a = g * 100 + rng.integers(0, 30, n)  # e.g. units within group
    b = g * 100 + rng.integers(0, 12, n)  # e.g. periods within group
    from dfeols.demean import densify

    a, b = densify(a)[0].astype(np.int64), densify(b)[0].astype(np.int64)
    x = rng.normal(size=(n, 3))
    w = rng.uniform(0.5, 2, n)
    r = exact_two_way(x, a, b, w)
    for codes in (a, b):
        for j in range(3):
            assert np.abs(np.bincount(codes, weights=w * r[:, j])).max() < 1e-10


def test_cluster_crossing_partition(ds, data):
    # follower clusters span shards -> per-cluster scores reduced on coordinator
    _compare(
        ds,
        data,
        "eng ~ feat:i(tbin) + posts | spell + week",
        "eng ~ i(tbin, feat) + posts | spell + week",
        "CRV1",
        cluster="id_f",
    )


def test_weights_and_multiple_outcomes(ds, data):
    _compare(
        ds,
        data,
        "eng + eng2 ~ feat:i(tbin) + posts | spell + week",
        "eng + eng2 ~ i(tbin, feat) + posts | spell + week",
        ["CRV1", "hetero"],
        cluster="id_a",
        weights="wt",
    )


def test_no_fe_with_intercept_and_dummies(ds, data):
    _compare(
        ds,
        data,
        "eng ~ feat + posts + i(tbin)",
        "eng ~ feat + posts + i(tbin)",
        ["iid", "hetero", "CRV1"],
        cluster="id_a",
    )


def test_fe_nested_in_cluster_dof(ds, data):
    # account FE nested in account clusters: nonnested small-sample rule
    _compare(
        ds,
        data,
        "eng ~ feat:i(tbin) + posts | id_a + week",
        "eng ~ i(tbin, feat) + posts | id_a + week",
        "CRV1",
        cluster="id_a",
    )


def test_week_cluster_with_global_fe(ds, data):
    # week FE (dummies) nested in week clusters; clusters cross shards
    _compare(
        ds,
        data,
        "eng ~ feat + posts | spell + week",
        "eng ~ feat + posts | spell + week",
        "CRV1",
        cluster="week",
    )


def test_only_dummy_fes(ds, data):
    # FEs that all cross shards: dummies plus a hidden constant, no Intercept reported
    r = _compare(
        ds,
        data,
        "eng ~ feat + posts | week",
        "eng ~ feat + posts | week",
        ["CRV1", "iid", "hetero"],
        cluster="id_a",
    )
    assert "Intercept" not in r.coefnames


def test_no_cache_path(ds, data):
    r1 = dfeols.fit(ds, "eng ~ feat + posts | spell", cluster="id_a", log_every=1e9)
    r2 = dfeols.fit(ds, "eng ~ feat + posts | spell", cluster="id_a", cache=False, log_every=1e9)
    np.testing.assert_allclose(r1.coef(), r2.coef(), rtol=1e-12)
    np.testing.assert_allclose(r1.vcov(), r2.vcov(), rtol=1e-10)


def test_dask_local_cluster(ds, data):
    distributed = pytest.importorskip("distributed")
    with (
        distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as lc,
        distributed.Client(lc) as client,
    ):
        ex = dfeols.DaskExecutor(client, max_workers=2, tick=0.5)
        _compare(
            ds,
            data,
            "eng ~ feat:i(tbin) + posts | spell + week",
            "eng ~ i(tbin, feat) + posts | spell + week",
            ["CRV1", "iid"],
            cluster="id_a",
            executor=ex,
        )
        _compare(
            ds,
            data,
            "eng ~ feat + posts | spell + week",
            "eng ~ feat + posts | spell + week",
            "CRV1",
            cluster="id_f",
            executor=ex,
        )


def test_status_file_and_result_roundtrip(ds, tmp_path):
    r = dfeols.fit(ds, "eng ~ feat + posts | spell", cluster="id_a", workdir=tmp_path, log_every=0)
    import json

    st = json.loads((tmp_path / "status.json").read_text())
    assert [s["stage"] for s in st["stages"]] == ["round1", "round2"]
    assert all(s["finished"] for s in st["stages"])
    r2 = dfeols.Result.load(tmp_path / "result.json")
    np.testing.assert_allclose(r.coef(), r2.coef())
    np.testing.assert_allclose(r.vcov(), r2.vcov())


def test_category_levels_on_workers_and_cached(tmp_path):
    """i() levels are read by executor tasks and cached in the shard folder
    (regression: one coordinator process read the column from all 5,000 shards,
    55 minutes at 1e10 rows before round 1 started)."""
    import json

    from dfeols.estimate import category_levels

    data = sim_panel(n_accounts=30, followers_per=20, weeks=12, seed=3)
    ds = dfeols.prep(
        data, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "week"], target_rows=500
    )
    calls = []

    class Counting(dfeols.SerialExecutor):
        def run(self, fn, tasks, on_result, progress, stage, local_help=False):
            calls.append((stage, len(tasks)))
            return super().run(fn, tasks, on_result, progress, stage, local_help)

    lv = category_levels(ds, ["tbin"], Counting())
    assert lv["tbin"] == sorted(data["tbin"].drop_nulls().unique().to_list())
    assert calls == [("levels", min(len(ds.shards), 4))]
    assert json.loads((ds.root / "_levels" / "tbin.json").read_text())["levels"] == lv["tbin"]
    assert category_levels(ds, ["tbin"], Counting()) == lv and len(calls) == 1  # cached
    r = dfeols.fit(ds, "eng ~ feat:i(tbin) | spell + week", executor=Counting(), log_every=1e9)
    assert calls[1:] and all(stage != "levels" for stage, _ in calls[1:])  # fit reused the cache
    assert len(r.coefnames) == len(lv["tbin"])


@pytest.mark.parametrize(
    "f, kw",
    [
        ("eng ~ feat + posts | spell + fw", {"crossing_fe": "dense"}),
        ("eng ~ feat + posts | spell + fw + week", {"crossing_fe": "sparse"}),
        ("eng + eng2 ~ feat + posts | id_a^week + fw + cw", {"crossing_fe": "iterate", "weights": "wt"}),
        ("eng ~ feat + posts | cw + id_f", {"crossing_fe": "iterate"}),  # no local FE
        ("eng ~ feat + posts | week + fw", {}),  # no local FE, dense dummies
        ("eng ~ feat + posts | spell + fw + cw", {"cells": True}),
    ],
)
def test_r2_within_nets_all_fes(ds_cw, f, kw):
    # r2_within is y net of every FE, as fixest, whichever FEs the partition makes local
    d, ds = ds_cw
    a = dfeols.fit(ds, f, cluster="id_a", vcov="CRV1", log_every=1e9, **kw)
    pdf = d.to_pandas().dropna(subset=["eng"])
    lhs, rhs = f.split("~", 1)
    for y in [v.strip() for v in lhs.split("+")]:
        m = pf.feols(f"{y} ~{rhs}", data=pdf, weights=kw.get("weights"), **pyfixest_tol_kwargs(1e-13))
        assert a.outcomes[y]["r2_within"] == pytest.approx(m._r2_within, rel=1e-8)
    if "cells" in kw or kw.get("crossing_fe") == "iterate":
        return  # no IV there
    # IV: pyfixest reports no within R2; the tss is the OLS fit's
    iv = dfeols.fit(ds, f"{lhs}~ posts |{rhs.split('|')[1]}| feat ~ eng2", log_every=1e9, **kw)
    for y in iv.outcomes:
        assert iv.outcomes[y]["tss"] == pytest.approx(a.outcomes[y]["tss"], rel=1e-10)


def test_cells_worker_memory_has_no_dummies(ds_cw):
    # the cell path never builds dummy columns: on OSCER, 2M-row shards with 71,908 crossing
    # dummies were refused at "4601 GB" (job 35624287) for a task that uses about 2 GB
    from dfeols.estimate import estimate_worker_gb

    _, ds = ds_cw
    p = dfeols.build_plan(ds, "eng ~ feat + posts | spell + fw", cluster="id_a", crossing_fe="dense")
    assert p.n_dummy > 0 and not p.sparse_global
    cells = estimate_worker_gb(p, 2_000_000, len(ds.columns), cells=True)
    assert cells < 3 < estimate_worker_gb(p, 2_000_000, len(ds.columns))
    p.n_dummy = 71_908
    assert estimate_worker_gb(p, 2_000_000, len(ds.columns), cells=True) == cells


def test_singleton_count_with_task_reruns(singleton_data, tmp_path, monkeypatch):
    # a singleton task can run twice (its worker lost after the mask was written): the rerun
    # reads the mask it wrote, so its own "dropped" is 0. The pass's count must not depend on
    # it (H L2: 2,113,976 rows with a pool lost in pass 2, 2,119,054 without)
    import dfeols.estimate as est

    ds = dfeols.prep(
        singleton_data,
        shard_dir=tmp_path / "s",
        partition="id_a",
        fixed_effects=["spell", "week", "tenure", "rare"],
        clusters=["id_a"],
        target_rows=3000,
    )
    f = "eng ~ feat + posts | spell + tenure + rare"
    kw = dict(cluster="id_a", crossing_fe="dense", max_dummy_levels=10_000, log_every=1e9)
    real = est.shard_singletons

    def twice(plan, sid, files, gcount, first):
        real(plan, sid, files, gcount, first)
        return real(plan, sid, files, gcount, first)

    counts = {}
    for name, fn in (("once", real), ("twice", twice)):
        monkeypatch.setattr(est, "shard_singletons", fn)
        monkeypatch.setattr(est, "check_sample", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
        with pytest.raises(RuntimeError, match="stop"):
            dfeols.fit(ds, f, **kw, workdir=str(tmp_path / name))
        rec = json.loads((tmp_path / name / "singletons" / est.SINGLETONS_DONE).read_text())
        counts[name] = (rec["dropped"], rec["passes"])
    assert counts["once"][1] >= 3  # rows dropped after pass 1, where reruns undercounted
    assert counts["twice"] == counts["once"]
    monkeypatch.undo()
    a = dfeols.fit(ds, f, **kw, workdir=str(tmp_path / "once"))
    assert a.timing["singletons_reused"]


def test_singleton_masks_reused_after_a_failed_fit(singleton_data, tmp_path, monkeypatch):
    # a fit that dies after its singleton passes (D11 H L2: 7:21 of passes, then CG failed)
    # leaves the masks and their record; a rerun in the same workdir reuses them, and only
    # for the same spec on the same shards
    import dfeols.estimate as est

    ds = dfeols.prep(
        singleton_data,
        shard_dir=tmp_path / "s",
        partition="id_a",
        fixed_effects=["spell", "week", "tenure", "rare"],
        clusters=["id_a"],
        target_rows=3000,
    )
    f = "eng ~ feat + posts | spell + tenure + rare"
    kw = dict(cluster="id_a", crossing_fe="dense", max_dummy_levels=10_000, log_every=1e9)
    wd = tmp_path / "wd"
    ref = dfeols.fit(ds, f, **kw, workdir=str(tmp_path / "ref"))
    assert ref.timing["singleton_passes"] >= 2 and not ref.timing["singletons_reused"]
    assert not (tmp_path / "ref" / "singletons").exists()  # a finished fit removes them

    def boom(*a, **k):
        raise RuntimeError("killed after the singleton passes")

    monkeypatch.setattr(est, "check_sample", boom)
    with pytest.raises(RuntimeError, match="killed after"):
        dfeols.fit(ds, f, **kw, workdir=str(wd))
    monkeypatch.undo()
    assert (wd / "singletons" / est.SINGLETONS_DONE).exists()
    r = dfeols.fit(ds, f, **kw, workdir=str(wd))
    assert r.timing["singleton_passes"] == 0 and r.timing["singletons_reused"]
    assert r.N == ref.N
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-12)
    # another spec in that workdir: the record does not match, the passes rerun
    monkeypatch.setattr(est, "check_sample", boom)
    with pytest.raises(RuntimeError):
        dfeols.fit(ds, f, **kw, workdir=str(wd))
    monkeypatch.undo()
    g = "eng ~ feat | spell + tenure + rare"
    r2 = dfeols.fit(ds, g, **kw, workdir=str(wd))
    assert r2.timing["singleton_passes"] >= 2 and not r2.timing["singletons_reused"]
    # a record whose masks are partly gone: recomputed
    monkeypatch.setattr(est, "check_sample", boom)
    with pytest.raises(RuntimeError):
        dfeols.fit(ds, f, **kw, workdir=str(wd))
    monkeypatch.undo()
    next((wd / "singletons").glob("shard_*.npy")).unlink()
    r3 = dfeols.fit(ds, f, **kw, workdir=str(wd))
    assert r3.timing["singleton_passes"] >= 2 and r3.N == ref.N


@pytest.mark.parametrize("crossing_fe", ["dense", "iterate"])
def test_a_subset_that_empties_shards(singleton_data, tmp_path, crossing_fe):
    # ZTF base6 diagnose (2026-11-30): subset="fieldid == 221" on objectid shards left most shards
    # with no rows, and the two-way CRV meat (objectid+visit) of an empty shard indexed cls[0]
    # (IndexError in round 2). The fit must equal a fit on the subset's rows prepped on their own.
    import polars as pl

    fes = ["spell", "week", "tenure", "rare"]
    ds = dfeols.prep(
        singleton_data, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=fes,
        clusters=["id_a", "week"], target_rows=3000,
    )  # fmt: skip
    cut = int(singleton_data["id_a"].median())
    sub = singleton_data.filter(pl.col("id_a") < cut)
    ds_sub = dfeols.prep(
        sub, shard_dir=tmp_path / "t", partition="id_a", fixed_effects=fes, clusters=["id_a", "week"],
        target_rows=3000,
    )
    assert len(ds.shards) > len(ds_sub.shards)  # the subset leaves shards empty
    f = "eng ~ feat + posts | spell + tenure + rare"
    kw = dict(cluster="id_a+week", vcov=["CRV1", "hetero"], crossing_fe=crossing_fe, log_every=1e9)
    if crossing_fe == "iterate":
        kw.update(level_space_gb=0, iter_tol=1e-13)
    else:
        kw.update(max_dummy_levels=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # slow-convergence warnings at iter_tol 1e-13
        r = dfeols.fit(ds, f, subset=f"id_a < {cut}", workdir=str(tmp_path / "a"), **kw)
        ref = dfeols.fit(ds_sub, f, workdir=str(tmp_path / "b"), **kw)
    assert r.N == ref.N
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-9)
    for v in ("CRV1", "hetero"):
        np.testing.assert_allclose(r.vcov(type=v), ref.vcov(type=v), rtol=1e-9)


@pytest.mark.parametrize("local", [True, False])
def test_meat_of_an_empty_shard(local):
    # ZTF base6 diagnose: shards a subset emptied reached the CRV meat with no rows, which read
    # cls[0] (IndexError); an empty shard adds nothing to the sandwich
    from types import SimpleNamespace

    from dfeols.worker import _meat

    k, m = 3, 2
    plan = SimpleNamespace(vcov_types=("CRV1", "hetero"), cluster=("a", None, None), cluster_local=local)
    out = {}
    _meat(plan, np.zeros((0, k)), np.zeros((0, m)), np.zeros(0), np.zeros(0, np.int64), out)
    np.testing.assert_array_equal(out["meat_hetero"], np.zeros((m, k, k)))
    if local:
        np.testing.assert_array_equal(out["meat_crv"], np.zeros((m, k, k)))
    else:
        assert out["cluster_codes"].shape == (0,) and out["cluster_scores"].shape == (m, 0, k)


def test_singleton_masks_are_not_reused_across_subsets(singleton_data, tmp_path, monkeypatch):
    # ZTF base6 diagnose: per-field fits shared a workdir; one failed after its singleton passes,
    # and the next field's fit reused its masks (the spec id behind the masks left out the subset),
    # then failed on a mask of the wrong length. A different subset recomputes the masks.
    import dfeols.estimate as est

    ds = dfeols.prep(
        singleton_data, shard_dir=tmp_path / "s", partition="id_a",
        fixed_effects=["spell", "week", "tenure", "rare"], clusters=["id_a"], target_rows=3000,
    )  # fmt: skip
    f = "eng ~ feat + posts | spell + tenure + rare"
    kw = dict(cluster="id_a", crossing_fe="dense", max_dummy_levels=10_000, log_every=1e9)
    wd = tmp_path / "wd"

    def boom(*a, **k):
        raise RuntimeError("killed after the singleton passes")

    monkeypatch.setattr(est, "check_sample", boom)
    with pytest.raises(RuntimeError, match="killed after"):
        dfeols.fit(ds, f, subset="feat > 0", workdir=str(wd), **kw)
    monkeypatch.undo()
    assert (wd / "singletons" / est.SINGLETONS_DONE).exists()
    r = dfeols.fit(ds, f, subset="feat <= 0", workdir=str(wd), **kw)
    ref = dfeols.fit(ds, f, subset="feat <= 0", workdir=str(tmp_path / "ref"), **kw)
    assert not r.timing["singletons_reused"]
    assert r.N == ref.N
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-12)
    # the same subset after a failure still reuses them
    monkeypatch.setattr(est, "check_sample", boom)
    with pytest.raises(RuntimeError):
        dfeols.fit(ds, f, subset="feat <= 0", workdir=str(wd), **kw)
    monkeypatch.undo()
    r2 = dfeols.fit(ds, f, subset="feat <= 0", workdir=str(wd), **kw)
    assert r2.timing["singletons_reused"] and r2.N == ref.N


def test_round1_checkpoint_resumes_a_failed_fit(ds_cw, tmp_path, monkeypatch):
    # plan C with a pass per step saves round 1; a fit that dies after it (D11 H L2: CG failed
    # 2.5 h after round 1) resumes there in the same workdir, with the same result, and only
    # for the same plan; a finished fit removes the checkpoint
    import dfeols.estimate as est
    from dfeols.crossing import SlowConvergenceWarning

    d, ds = ds_cw
    f = "eng ~ feat + posts | spell + fw + cw"
    kw = dict(cluster="id_a", crossing_fe="iterate", level_space_gb=0, log_every=1e9)
    wd = tmp_path / "wd"
    with pytest.warns(SlowConvergenceWarning):
        ref = dfeols.fit(ds, f, **kw, workdir=str(tmp_path / "ref"))
    assert not ref.timing["round1_reused"]
    assert not (tmp_path / "ref" / est.ROUND1_CHECKPOINT).exists()

    real = est._crossing_cg

    def boom(*a, **k):
        raise RuntimeError("killed in CG")

    monkeypatch.setattr(est, "_crossing_cg", boom)
    with pytest.raises(RuntimeError, match="killed in CG"):
        dfeols.fit(ds, f, **kw, workdir=str(wd))
    assert (wd / est.ROUND1_CHECKPOINT).exists()
    import pickle

    with open(wd / est.ROUND1_CHECKPOINT, "rb") as fh:
        saved = pickle.load(fh)
    assert saved["rate"] > 0 and saved["stage2_prior_frac"] > 0  # round 2's ETA on a resume
    assert (wd / "singletons" / est.SINGLETONS_DONE).exists()
    monkeypatch.setattr(est, "_crossing_cg", real)
    with pytest.warns(SlowConvergenceWarning):
        r = dfeols.fit(ds, f, **kw, workdir=str(wd))
    assert r.timing["round1_reused"] and r.timing["singletons_reused"]
    assert r.N == ref.N
    np.testing.assert_allclose(r.coef(), ref.coef(), rtol=1e-10)
    np.testing.assert_allclose(r.vcov(), ref.vcov(), rtol=1e-8)
    assert not (wd / est.ROUND1_CHECKPOINT).exists()
    # a different plan (another FE tolerance) in that workdir does not take it
    monkeypatch.setattr(est, "_crossing_cg", boom)
    with pytest.raises(RuntimeError):
        dfeols.fit(ds, f, **kw, workdir=str(wd))
    monkeypatch.setattr(est, "_crossing_cg", real)
    with pytest.warns(SlowConvergenceWarning):
        r2 = dfeols.fit(ds, f, **kw, fe_tol=1e-11, workdir=str(wd))
    assert not r2.timing["round1_reused"]


def test_keep_checkpoints_leaves_them_for_the_next_fit(ds_cw, tmp_path):
    # keep_checkpoints (Ted 2026-12-07; D11 H L3 deleted 17 h of singletons and round 1 when it
    # finished): the singleton masks, round 1 and the CG solution stay after a finished fit, the
    # next fit in that workdir starts from them with the same result, and one without the
    # option removes them as before
    import dfeols.estimate as est
    from dfeols.crossing import SlowConvergenceWarning

    _, ds = ds_cw
    f = "eng ~ feat + posts | spell + fw + cw"
    kw = dict(cluster="id_a", crossing_fe="iterate", level_space_gb=0, log_every=1e9)
    wd = tmp_path / "wd"
    with pytest.warns(SlowConvergenceWarning):
        a = dfeols.fit(ds, f, **kw, workdir=str(wd), keep_checkpoints=True)
    assert (wd / "singletons" / est.SINGLETONS_DONE).exists()
    assert (wd / est.ROUND1_CHECKPOINT).exists()
    assert (wd / "cg_checkpoint.npz").exists()
    with pytest.warns(SlowConvergenceWarning):
        b = dfeols.fit(ds, f, **kw, workdir=str(wd))
    assert b.timing["singletons_reused"] and b.timing["round1_reused"]
    assert b.N == a.N
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-10)
    np.testing.assert_allclose(b.vcov(), a.vcov(), rtol=1e-8)
    assert not (wd / "singletons").exists()
    assert not (wd / est.ROUND1_CHECKPOINT).exists()
    assert not (wd / "cg_checkpoint.npz").exists()


@pytest.mark.parametrize("dask", [False, True])
def test_reduce_trees_give_the_same_fit(ds_cw, monkeypatch, dask):
    # round 1's per-level sums and cross-tab, and each CG step's sums, in level-range trees
    # (crossing.reduce_trees; D11 H L3 on small workers): the same fit as one tree
    from dfeols.crossing import SlowConvergenceWarning

    _, ds = ds_cw
    f = "eng ~ feat + posts | spell + fw + cw"
    kw = dict(cluster="id_a", crossing_fe="iterate", level_space_gb=0, log_every=1e9)
    with pytest.warns(SlowConvergenceWarning):
        a = dfeols.fit(ds, f, **kw, workdir=str(ds.root / "runs" / f"trees1_{dask}"))
    monkeypatch.setenv("DFEOLS_REDUCE_TREES", "3")
    wd = str(ds.root / "runs" / f"trees3_{dask}")
    if dask:
        distributed = pytest.importorskip("distributed")
        with distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=False) as lc:
            with distributed.Client(lc) as client, pytest.warns(SlowConvergenceWarning):
                b = dfeols.fit(ds, f, executor=dfeols.DaskExecutor(client, tick=0.2), workdir=wd, **kw)
    else:
        with pytest.warns(SlowConvergenceWarning):
            b = dfeols.fit(ds, f, **kw, workdir=wd)
    ca, cb = a.options["crossing_cg"], b.options["crossing_cg"]
    assert ca["preconditioner"] == cb["preconditioner"] == "xtab"
    assert cb["steps"] == ca["steps"]
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-10)
    np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-9)
