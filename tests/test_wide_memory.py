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
    for v in XS:
        d[v] = rng.normal(size=n)
    d["y"] = d["x0"] * (1 + d["c"]) + rng.normal(size=n)
    return dfeols.prep(
        pl.DataFrame(d),
        shard_dir=tmp_path_factory.mktemp("wide"),
        partition="g",
        fixed_effects=["c^s", "g^t"],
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


def test_blocks_do_not_change_the_results(ds, tmp_path, monkeypatch):
    a = _fit(ds, tmp_path, "whole")
    monkeypatch.setattr(dm, "BLOCK_BYTES", 1e5)  # a few rows, and one column, at a time
    b = _fit(ds, tmp_path, "blocks")
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-10, atol=1e-13)
    for v in ("hetero", "CRV1"):
        np.testing.assert_allclose(b.vcov(type=v), a.vcov(type=v), rtol=1e-9, atol=1e-15)
    truth = 1 + np.arange(LEVELS)  # x0's slope for each level of c
    np.testing.assert_allclose(a.coef()[:LEVELS], truth, atol=0.1)
