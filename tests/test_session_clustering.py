"""Sessions: the clustered-assignment diagnostic (Session.cluster_diagnostic) against the
same numbers computed in memory."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import dfeols
from dfeols.session import Session

U, T, R = 40, 6, 4


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    u = np.repeat(np.arange(U), T * R)
    t = np.tile(np.repeat(np.arange(T), R), U)
    adopt = np.where(rng.uniform(size=U) < 0.5, rng.integers(1, T, U), T + 1)
    d = (t >= adopt[u]).astype(float)  # a state's path: varies within unit, not unit-year
    e = (rng.uniform(size=len(u)) < 0.3).astype(float)  # row-level assignment
    x = rng.normal(size=len(u))
    y = d + e + x + rng.normal(size=len(u))
    return pl.DataFrame({"unit": u, "t": t, "region": u % 4, "d": d, "e": e, "x": x, "y": y})


def _between(df, w, by):
    g = df.group_by(by).agg(pl.col(w).mean().alias("m"), pl.len().alias("n"))
    W = df[w].to_numpy()
    return float((g["n"] * (g["m"] - W.mean()) ** 2).sum() / ((W - W.mean()) ** 2).sum()), g


def test_cluster_diagnostic(data, tmp_path):
    ds = dfeols.prep(
        data,
        shard_dir=tmp_path / "shards",
        partition="unit",  # regions cross the shards: their cells combine on the coordinator
        fixed_effects=["unit", "t"],
        clusters=["unit", "region"],
        target_rows=300,
    )
    with Session.start(
        "c",
        ds.root,
        "unit + t",
        ["y", "d", "e", "x"],
        cluster="unit",
        poll=0.05,
        progress=False,
        root=tmp_path / "s",
        demeaned=tmp_path / "dm",
    ) as s:
        s.add_variable("de", "d * e")
        r = s.cluster_diagnostic("d", time="t")
        q = s.cluster_diagnostic("e", ["region", "unit^t"])
        c = s.cluster_diagnostic("de", "unit")
        with pytest.raises(Exception, match="neither declared nor created"):
            s.cluster_diagnostic("zz")
    assert r.binary and r.rows == data.height and [g["by"] for g in r.groups] == ["unit", "unit x t"]
    sh, g = _between(data, "d", "unit")
    np.testing.assert_allclose(r.groups[0]["between_share"], sh, rtol=1e-10)
    vary = data.group_by("unit").agg((pl.col("d").max() > pl.col("d").min()).alias("v"))
    assert r.groups[0]["varying"] == int(vary["v"].sum()) > 0
    assert r.groups[1]["varying"] == 0 and r.groups[1]["between_share"] == pytest.approx(1.0)
    assert "constant within every cluster" in r.summary()
    np.testing.assert_allclose(q.groups[0]["between_share"], _between(data, "e", "region")[0], rtol=1e-10)
    np.testing.assert_allclose(
        q.groups[1]["between_share"], _between(data, "e", ["unit", "t"])[0], rtol=1e-10
    )
    assert q.groups[0]["clusters"] == 4 and q.groups[1]["clusters"] == U * T
    np.testing.assert_allclose(c.mean, (data["d"] * data["e"]).mean(), rtol=1e-12)
    assert Path(c.path).exists()
