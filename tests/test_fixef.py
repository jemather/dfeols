"""FE-only fits (y ~ 1 | fe), fit(fixef=True)'s crossing-FE values, and predict_keep=["__row"],
on the dense, sparse and conjugate-gradient crossing-FE paths."""

import warnings

import numpy as np
import polars as pl
import pytest

import dfeols
from dfeols.formula import parse, pyfixest_tol_kwargs
from dfeols.results import Result

pf = pytest.importorskip("pyfixest")
warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n_units, periods = 300, 12
    unit = np.repeat(np.arange(n_units), periods)
    t = np.tile(np.arange(periods), n_units)
    y = rng.normal(size=n_units)[unit] + 0.1 * t + rng.normal(size=len(t))
    return pl.DataFrame(
        {
            "unit": unit,
            "time": t,
            "st": unit % 7,
            "y": y,
            "x": rng.normal(size=len(t)),
            "w": rng.uniform(0.5, 2, len(t)),
            "rid": np.arange(len(t)),
        }
    )


@pytest.fixture(scope="module")
def ds(data, tmp_path_factory):
    return dfeols.prep(
        data, shard_dir=tmp_path_factory.mktemp("sh"), partition="unit", fixed_effects=["unit", "time", "st"],
        clusters=["unit"], target_rows=900,
    )  # fmt: skip


def test_parse_fe_only():
    assert parse("y ~ 1 | unit + time").terms == ()
    assert parse("y ~ 0 | unit").terms == ()
    with pytest.raises(ValueError, match="No regressors"):
        parse("y ~ 1")


PATHS = ["auto", "dense", "iterate"]
FMLS = [("y ~ 1 | unit + time", "unit"), ("y ~ x | unit + time", "unit"), ("y ~ 0 | time", None),
        ("y ~ x | time + st", None)]  # fmt: skip


@pytest.mark.parametrize("crossing_fe", PATHS)
@pytest.mark.parametrize("fml,local", FMLS)
def test_fixef_sums_to_d(ds, data, fml, local, crossing_fe, tmp_path):
    """The crossing values plus the local FE (constant within a unit) give predict's d; with
    no local FE (a hidden constant), the crossing values alone. Residuals equal pyfixest's."""
    out = tmp_path / "p"
    r = dfeols.fit(ds, fml, weights="w", crossing_fe=crossing_fe, predict=out, fixef=True, log_every=1e9,
                   record=False, predict_keep=["rid", "unit", "__fe__time", "__fe__st", "__row"])  # fmt: skip
    q = pl.read_parquet(out / "part-*.parquet")
    lam = sum(r.fixef[fe]["y"][q["__fe__" + fe].to_numpy()] for fe in r.fixef)
    rest = q["d"].to_numpy() - lam
    if local:
        spread = (
            pl.DataFrame({"u": q[local], "a": rest}).group_by("u").agg(pl.col("a").max() - pl.col("a").min())
        )
        assert spread["a"].max() < 1e-10
    else:
        assert np.abs(rest).max() < 1e-10
    m = pf.feols(
        fml.replace("~ 0 |", "~ 1 |"), data=data.to_pandas(), weights="w", **pyfixest_tol_kwargs(1e-13)
    )
    qs = q.sort("rid")
    np.testing.assert_allclose(qs["resid"].to_numpy(), np.asarray(m.resid()), atol=1e-8)
    if r.coefnames:
        np.testing.assert_allclose(r.coef(), m.coef().to_numpy(), rtol=1e-8)
    # save/load keeps the values (NaN levels as null)
    r.save(tmp_path / "r.json")
    back = Result.load(tmp_path / "r.json")
    for fe in r.fixef:
        np.testing.assert_array_equal(back.fixef[fe]["y"], r.fixef[fe]["y"])


def test_row_index_and_absent_levels(ds, data, tmp_path):
    """__row is the row's position in its shard's files; a level with no rows in the subset is NaN."""
    out = tmp_path / "p"
    r = dfeols.fit(ds, "y ~ 1 | unit + time", subset="time != 3", predict=out, fixef=True, log_every=1e9,
                   record=False, predict_keep=["rid", "__row"])  # fmt: skip
    assert np.isnan(r.fixef["time"]["y"]).sum() == 1
    for s in ds.shards:
        part = out / f"part-{s['id']:05d}.parquet"
        if not part.exists():
            continue
        p = pl.read_parquet(part)
        raw = pl.read_parquet(ds.shard_paths(s), columns=["rid"])["rid"].to_numpy()
        np.testing.assert_array_equal(raw[p["__row"].to_numpy()], p["rid"].to_numpy())


def test_fixef_refused(ds):
    with pytest.raises(NotImplementedError, match="fixef=True"):
        dfeols.fit(ds, "y ~ x | unit + time", fixef=True, cells=True, log_every=1e9, record=False)
