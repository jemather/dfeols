"""A regressor or outcome with a large mean next to its spread (x + 1e9 with x 0/1) must fit
as the unshifted one: the collinearity test's scale and the TSS come from per-shard centered
sums merged stably (linalg.merge_centered), not raw sums of squares, which lost every digit and
dropped x + 1e9 as collinear (code review of 0.9.0, finding 1)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import dfeols
from dfeols.linalg import centered_ss, merge_centered, reference_ss, shard_centered_ss

warnings.filterwarnings("ignore")

SHIFT = 1_000_000_000


def _data():
    rows = []
    for u in range(16):
        for t in range(4):
            x = (u + t) % 2
            rows.append((u, t, x, u + 2.0 * x + 0.5 * t + 0.01 * ((u * 7 + t * 3) % 5), 1.0 + (u % 3)))
    return pl.DataFrame(rows, schema=["unit", "t", "x", "y", "wt"], orient="row").with_columns(
        xs=pl.col("x") + SHIFT, ys=pl.col("y") + 1e7
    )


@pytest.fixture(scope="module", params=[64, 32, 16], ids=["1shard", "2shards", "4shards"])
def ds(request, tmp_path_factory):
    return dfeols.prep(
        _data(),
        shard_dir=tmp_path_factory.mktemp("shards"),
        partition="unit",
        fixed_effects=["unit", "t"],
        clusters=["unit"],
        target_rows=request.param,
    )


def _fit(ds, tmp_path, formula, **kw):
    return dfeols.fit(ds, formula, workdir=tmp_path, log_every=1e9, record=False, **kw)


@pytest.mark.parametrize("weights", [None, "wt"])
@pytest.mark.parametrize("fe", ["unit", "unit + t"], ids=["local", "local+crossing"])
def test_shifted_regressor_kept(ds, tmp_path, weights, fe):
    a = _fit(ds, tmp_path / "a", f"y ~ x | {fe}", weights=weights)
    b = _fit(ds, tmp_path / "b", f"y ~ xs | {fe}", weights=weights)
    assert b.coefnames == ["xs"]
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-6)


def test_shifted_outcome_r2(ds, tmp_path):
    a = _fit(ds, tmp_path / "a", "y ~ x")
    b = _fit(ds, tmp_path / "b", "ys ~ x")
    np.testing.assert_allclose(b.outcomes["ys"]["r2"], a.outcomes["y"]["r2"], rtol=1e-7)


def test_session_shifted_regressor(ds, tmp_path):
    from dfeols.session import Session

    roots = {"root": tmp_path / "sessions", "demeaned": tmp_path / "demeaned"}
    with Session.start("shift", ds.root, "unit", ["y", "x", "xs"], poll=0.05, **roots) as s:
        a = s.fit("y ~ x")
        b = s.fit("y ~ xs")
    assert b.coefnames == ["xs"]
    np.testing.assert_allclose(b.coef(), a.coef(), rtol=1e-6)


def test_merge_matches_unshifted():
    """Merged over 7 shards, a column shifted by 1e9 has the unshifted column's centered sum of
    squares; the raw-sums formula (reference_ss) does not come close."""
    rng = np.random.default_rng(0)
    B = np.c_[rng.normal(size=1000), rng.integers(0, 2, 1000)]
    X = B + SHIFT
    w = rng.uniform(0.5, 2, 1000)
    st = None
    for idx in np.array_split(np.arange(1000), 7):
        s1 = w[idx] @ X[idx]
        st = merge_centered(st, float(w[idx].sum()), s1, shard_centered_ss(w[idx], X[idx], s1))
    exact = w @ (B - (w @ B) / w.sum()) ** 2
    np.testing.assert_allclose(centered_ss(st, 2), exact, rtol=1e-6)
    naive = reference_ss(w @ X, w @ (X * X), float(w.sum()))
    assert not np.allclose(naive, exact, rtol=1e-2)
