"""A wide dense design within the worker memory estimate (OSCER 2026-12-24: x:i(c) with 30
levels of c, 360 regressors, two FEs nested in the shards; the largest shard, 2.6M rows, was
estimated at 32.6 GB, passed the check on 48 GB workers and killed every worker that tried it).
Round 1 held 9 copies of [Y Z] where estimate.worker_gb counts 4: the columns as a list, their
stack, its copy next to Y, and whole-matrix temporaries in the demeaning, the accuracy check
and the cross-products. The kernels now work by column or row blocks (demean.BLOCK_BYTES)."""

import tracemalloc

import numpy as np
import polars as pl
import pytest

import dfeols
from dfeols import demean as dm
from dfeols import estimate as est

LEVELS, SLOPES = 10, 8
XS = [f"x{j}" for j in range(SLOPES)]
FML = "y ~ " + " + ".join(f"{v}:i(c)" for v in XS) + " | c^s + g^t"


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 60_000
    d = {"c": rng.integers(0, LEVELS, n), "s": rng.integers(0, 300, n), "t": rng.integers(0, 40, n)}
    d["g"] = d["s"] % 2
    d["v"] = rng.normal(size=n)
    for v in XS:
        d[v] = rng.normal(size=n)
    d["y"] = d["x0"] * (1 + d["c"]) + rng.normal(size=n)
    d["cnt"] = rng.poisson(np.exp(0.1 * d["x0"] + 0.3 * (d["t"] % 3)))
    return dfeols.prep(
        pl.DataFrame(d),
        shard_dir=tmp_path_factory.mktemp("wide"),
        partition="g",
        fixed_effects=["c^s", "g^t", "t"],
        clusters=["s"],
        target_rows=n,
    )


def _fit(ds, tmp_path, name, **kw):
    return dfeols.fit(ds, FML, cluster="s", vcov=["hetero", "CRV1"], record=False, cache=False,
                      workdir=str(tmp_path / name), **kw)  # fmt: skip


@pytest.mark.parametrize("method", ["auto", "pcg"])
def test_rounds_within_the_estimate(ds, tmp_path, monkeypatch, method):
    monkeypatch.setattr(dm, "BLOCK_BYTES", 2e6)  # blocks small next to this test's [Y Z]
    peaks = {}

    def traced(name):
        fn = getattr(est, name)

        def run(*a, **kw):
            tracemalloc.start()
            try:
                return fn(*a, **kw)
            finally:
                peaks[name] = max(peaks.get(name, 0), tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()

        monkeypatch.setattr(est, name, run)

    traced("shard_round1")
    traced("shard_round2")
    _fit(ds, tmp_path, method, fe_method=method)
    rows = max(s["rows"] for s in ds.shards)
    copy = rows * (1 + LEVELS * SLOPES) * 8
    for name, peak in peaks.items():
        # worker_gb counts 4 copies; measured 2.9 at 300k rows x 360 columns (9.1 before)
        assert peak < 3.5 * copy, f"{name}: {peak / copy:.1f} copies of [Y Z]"


# The other paths, measured whole at 300,000 rows x 200 columns before they worked in blocks
# (2026-12-25, the data project's docs/worker_memory_paths.md): one FE 3.1 copies, the sparse
# crossing-FE path and plan C 6.1 (a CG step 4.1), fe[x] with a second FE 10.1
OTHER_PATHS = {
    "one FE": ("g^t", {}),
    "slope, one FE": ("c^s[v]", {}),
    "slopes, two FEs": ("c^s[v] + g^t", {}),
    "sparse": ("c^s + t", {"crossing_fe": "sparse"}),
    "plan C": ("c^s + t", {"crossing_fe": "iterate"}),
    "plan C, CG steps": ("c^s + t", {"crossing_fe": "iterate", "level_space_gb": 0}),
}


@pytest.mark.parametrize("path", list(OTHER_PATHS))
def test_other_paths_within_the_estimate(ds, tmp_path, monkeypatch, path):
    monkeypatch.setattr(dm, "BLOCK_BYTES", 2e6)
    peaks = {}

    def traced(name):
        fn = getattr(est, name)

        def run(*a, **kw):
            tracemalloc.start()
            try:
                return fn(*a, **kw)
            finally:
                peaks[name] = max(peaks.get(name, 0), tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()

        monkeypatch.setattr(est, name, run)

    for name in ("shard_round1", "shard_round2", "shard_matvec"):
        traced(name)
    fes, kw = OTHER_PATHS[path]
    fml = "y ~ " + " + ".join(f"{v}:i(c)" for v in XS) + " | " + fes
    dfeols.fit(ds, fml, cluster="s", record=False, cache=False, workdir=str(tmp_path / "w"), **kw)
    assert ("shard_matvec" in peaks) == (path == "plan C, CG steps")
    rows = max(s["rows"] for s in ds.shards)
    copy = rows * (1 + LEVELS * SLOPES) * 8
    for name, peak in peaks.items():
        assert peak < 3.5 * copy, f"{name}: {peak / copy:.1f} copies of [Y Z]"


# A fit_glm step: 6.65 copies at 300,000 rows x 200 columns with two local FEs (the warm start
# copied twice, demean's scaled reference); 3.1 + 0.8 GB since. With crossing FEs as
# per-level sums or by conjugate gradient round 2 held 4.0 until the prediction's x'b was taken
# in blocks (worker._reported_xb; 2026-12-26)
@pytest.mark.parametrize("path", ["two FEs", "sparse", "plan C"])
def test_glm_steps_within_the_estimate(ds, tmp_path, monkeypatch, path):
    monkeypatch.setattr(dm, "BLOCK_BYTES", 2e6)
    peaks = {}

    def traced(name):
        fn = getattr(est, name)

        def run(*a, **kw):
            tracemalloc.start()
            try:
                return fn(*a, **kw)
            finally:
                peaks[name] = max(peaks.get(name, 0), tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()

        monkeypatch.setattr(est, name, run)

    for name in ("shard_round1", "shard_round2", "shard_matvec"):
        traced(name)
    fes, kw = {"two FEs": ("c^s + g^t", {}), **OTHER_PATHS}[path]
    fml = "cnt ~ " + " + ".join(f"{v}:i(c)" for v in XS) + " | " + fes
    dfeols.fit_glm(ds, fml, "poisson", cluster="s", record=False, workdir=str(tmp_path / "w"), **kw)
    rows = max(s["rows"] for s in ds.shards)
    copy = rows * (1 + LEVELS * SLOPES) * 8
    for name, peak in peaks.items():
        # 3.5-3.6 here (3.1 with 401 columns: the step's row-length vectors are a larger share
        # with 81)
        assert peak < 3.8 * copy, f"{name}: {peak / copy:.1f} copies of [Y Z]"


def test_blocks_do_not_change_the_results(ds, tmp_path, monkeypatch):
    a = _fit(ds, tmp_path, "whole")
    monkeypatch.setattr(dm, "BLOCK_BYTES", 1e5)  # a few rows, and one column, at a time
    b = _fit(ds, tmp_path, "blocks")
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-10, atol=1e-13)
    for v in ("hetero", "CRV1"):
        np.testing.assert_allclose(b.vcov(type=v), a.vcov(type=v), rtol=1e-9, atol=1e-15)
    truth = 1 + np.arange(LEVELS)  # x0's slope for each level of c
    np.testing.assert_allclose(a.coef()[:LEVELS], truth, atol=0.1)


def test_the_estimate_is_per_path(ds, monkeypatch):
    """estimate_worker_gb counts each path's own copies of [Y Z] (estimate.WORKER_COPIES)."""
    from dataclasses import replace

    rows, n_cols, k = 2_000_000, len(ds.columns), LEVELS * SLOPES
    base = 1.5 + rows * n_cols * 12 / 1e9
    copy = rows * (1 + k) * 8 / 1e9
    plans = {
        "dense": dfeols.build_plan(ds, FML),
        "sparse": dfeols.build_plan(ds, FML.replace("g^t", "t"), crossing_fe="sparse"),
        "plan C": dfeols.build_plan(ds, FML.replace("g^t", "t"), crossing_fe="iterate"),
    }
    assert [est.worker_path(p) for p in plans.values()] == ["dense", "sparse", "sparse"]
    c, fixed = est.WORKER_COPIES["dense"]
    assert est.estimate_worker_gb(plans["dense"], rows, n_cols) == pytest.approx(base + c * copy + fixed)
    c, fixed = est.WORKER_COPIES["sparse"]
    got = est.estimate_worker_gb(plans["plan C"], rows, n_cols)
    assert got == pytest.approx(base + c * copy + fixed + est.iterate_level_gb(plans["plan C"], rows))
    assert est.estimate_worker_gb(plans["sparse"], rows, n_cols) >= base + c * copy + fixed
    glm = replace(plans["dense"], glm_warm=("a", "b"))  # an IRLS step of fit_glm
    assert est.worker_path(glm) == "glm"
    c, fixed = est.WORKER_COPIES["glm"]
    assert est.estimate_worker_gb(glm, rows, n_cols) == pytest.approx(base + c * copy + fixed)
    glm = replace(plans["plan C"], glm_warm=("a", "b"))
    assert est.worker_path(glm) == "glm"
    got = est.estimate_worker_gb(glm, rows, n_cols)
    assert got == pytest.approx(base + c * copy + fixed + est.iterate_level_gb(glm, rows))
    monkeypatch.setenv("DFEOLS_DEMEAN", "pyfixest")
    assert est.worker_path(plans["dense"]) == "dense"  # pyfixest's compiled core
    monkeypatch.setattr(dm, "_pf_demean", None)
    assert est.worker_path(plans["dense"]) == "numpy"
    # the planner's counts give the same figure
    assert est.worker_gb(rows, n_cols, 1, k, 0) == pytest.approx(base + 3.1 * copy + 0.5)


def test_a_cluster_crossing_the_shards_is_counted(tmp_path, monkeypatch):
    """Round 2 returns the score sums of every cluster in the shard when the cluster is not
    nested in the shards (outcomes x clusters x k doubles); the estimate counts them, twice."""
    rng = np.random.default_rng(5)
    n, k = 40_000, 40
    d = {"s": rng.integers(0, 200, n), "t": rng.integers(0, 40, n), "h": rng.integers(0, n // 3, n)}
    d["g"] = d["s"] % 2
    xs = [f"x{j}" for j in range(k)]
    for v in xs:
        d[v] = rng.normal(size=n)
    for j in range(3):
        d[f"y{j}"] = d["x0"] + rng.normal(size=n)
    data = dfeols.prep(pl.DataFrame(d), shard_dir=tmp_path / "shards", partition="g",
                       fixed_effects=["s", "g^t"], clusters=["s", "h"], target_rows=n)  # fmt: skip
    fml = "y0 + y1 + y2 ~ " + " + ".join(xs) + " | s + g^t"
    rows = max(s["rows"] for s in data.shards)
    nested = dfeols.build_plan(data, fml, cluster="s")
    crossing = dfeols.build_plan(data, fml, cluster="h")
    assert nested.cluster_local and not crossing.cluster_local
    assert est.cluster_scores_gb(nested, rows) == 0
    levels = min(rows, crossing.cluster[2])
    want = 2 * 3 * levels * k * 8 / 1e9
    assert est.cluster_scores_gb(crossing, rows) == pytest.approx(want)
    n_cols = len(data.columns)
    gap = est.estimate_worker_gb(crossing, rows, n_cols) - est.estimate_worker_gb(nested, rows, n_cols)
    assert gap == pytest.approx(want)
    assert est.cluster_scores_gb(dfeols.build_plan(data, fml, cluster="h", vcov="iid"), rows) == 0

    monkeypatch.setattr(dm, "BLOCK_BYTES", 2e6)
    peak, sums = {}, {}
    fn = est.shard_round2

    def run(*a, **kw):
        tracemalloc.start()
        try:
            out = fn(*a, **kw)
            sums["bytes"] = max(sums.get("bytes", 0), sum(
                v.nbytes for v in out.values() if getattr(v, "ndim", 0) == 3 and v.shape[2] == k
            ))  # fmt: skip
            return out
        finally:
            peak["r2"] = max(peak.get("r2", 0), tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()

    monkeypatch.setattr(est, "shard_round2", run)
    dfeols.fit(data, fml, cluster="h", record=False, cache=False, workdir=str(tmp_path / "wd"))
    copy = rows * (3 + k) * 8
    # the sums really are that large (most of the shard's clusters x 3 outcomes x k) ...
    assert 0.25 * want * 1e9 < sums["bytes"] <= 0.5 * want * 1e9
    # ... and the task stays within the dense path's copies plus one set of them
    assert peak["r2"] < 3.5 * copy + sums["bytes"], f"{peak['r2'] / copy:.1f} copies of [Y Z]"
