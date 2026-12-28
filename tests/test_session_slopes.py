"""Varying slopes (fe[x], fe[[x]]) in sessions (Decisions 2026-12-28): the session demeans its
declared variables on FEs with slopes once, and every model equals dfeols.fit's on the same FE
part (fit is checked against fixest 0.14.2 in test_slopes.py): coefficients, every vcov and its
df (K counts each slope, as fixest), N, IV's first stage, records. With only slope-only FEs
the constant is a hidden created variable, reported as Intercept in every model, as fit does."""

import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import estrec as estimation

import dfeols
from dfeols.session import Session, SessionError, Spec
from simdata import sim_panel

pytest.importorskip("jsonschema")
warnings.filterwarnings("ignore")
VARS = ["eng", "feat", "posts", "tenure", "tbin"]


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return dfeols.prep(
        sim_panel().drop_nulls().filter(pl.col("eng").is_finite()),
        shard_dir=tmp_path_factory.mktemp("shards"),
        partition="id_a",
        fixed_effects=["spell", "week", "id_a", "week^tbin"],
        clusters=["id_a", "week"],
        target_rows=3000,
    )


def _fit(ds, wd, formula, **kw):
    return dfeols.fit(ds, formula, workdir=wd, log_every=1e9, record=False, fe_tol=1e-13, **kw)


def _same(a, b, rtol=1e-8):
    assert a.N == b.N and a.coefnames == b.coefnames, (a.coefnames, b.coefnames)
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=rtol, atol=1e-11)
    oa, ob = a.outcomes[next(iter(a.outcomes))], b.outcomes[next(iter(b.outcomes))]
    assert set(oa["vcov"]) == set(ob["vcov"])
    for t in oa["vcov"]:
        np.testing.assert_allclose(a.vcov(type=t), b.vcov(type=t), rtol=rtol * 10, atol=1e-14)
        assert oa["vcov"][t][1] == ob["vcov"][t][1], t  # the df: K with every slope
    if b.iv:
        for ea, eb in zip(a.iv["first_stage"]["per_endogenous"], b.iv["first_stage"]["per_endogenous"]):
            for sa, sb in zip(ea["f_stat"], eb["f_stat"]):
                assert sa["name"] == sb["name"]
                np.testing.assert_allclose(sa["statistic"], sb["statistic"], rtol=rtol * 10)


# (session FEs, weights, [(model, fit kwargs)]); every model's FE part is the session's
CASES = {
    "local": ("spell[tenure]", None, [
        ("eng ~ feat + posts", dict(vcov=["iid", "hetero"])),
        ("eng ~ feat + posts", dict(cluster="id_a")),
        ("eng ~ feat", dict(cluster="id_a+week")),
    ]),
    "local_weights": ("spell[tenure]", "wt", [("eng ~ feat + posts", dict(cluster="week"))]),
    "two_local": ("id_a[week] + spell", None, [
        ("eng ~ feat + posts", dict(vcov=["iid", "hetero"])),
        ("eng ~ feat + posts", dict(cluster="week")),
    ]),
    "two_slopes": ("id_a[feat, week] + week", None, [("eng ~ posts", dict(cluster="id_a"))]),
    "crossing": ("spell + week[feat]", None, [
        ("eng ~ feat + posts", dict(cluster="id_a")),
        ("eng ~ posts + tenure", dict(vcov="iid")),
    ]),
    "crossing_slope_only": ("spell + week^tbin[[posts]]", None, [
        ("eng ~ feat + posts", dict(cluster="week")),
    ]),
    "slope_only_local": ("spell[[tenure]]", None, [
        ("eng ~ feat + posts", dict(vcov="iid")),
        ("eng ~ feat + posts", dict(cluster="week")),
    ]),
    "slope_only_hidden": ("id_a[[week]] + week", None, [("eng ~ feat + posts", dict(cluster="id_a"))]),
    "slope_only_mixed": ("id_a[[week]] + spell", None, [("eng ~ feat + posts", dict(cluster="week"))]),
    "slope_only_crossing": ("week[[posts]]", None, [
        ("eng ~ feat", dict(vcov="iid")),
        ("eng ~ feat", dict(cluster="week")),
    ]),
    "iv": ("spell[tenure] + week", None, [
        ("eng ~ posts | feat ~ tbin", dict(cluster="id_a")),
        ("eng ~ posts | feat ~ tbin", dict(vcov="hetero", estimator="liml")),
    ]),
}  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
def test_session_equals_fit(ds, tmp_path, case):
    fe, weights, models = CASES[case]
    with Session.start(
        case, ds.root, fe, VARS, cluster="id_a, week", weights=weights, poll=0.05, progress=False,
        fe_tol=1e-13, root=tmp_path / "s", demeaned=tmp_path / "d",
    ) as s:  # fmt: skip
        for i, (model, kw) in enumerate(models):
            a = s.fit(model, **kw)
            lhs, _, rhs = model.partition("~")
            parts = rhs.split("|")
            full = f"{lhs}~{parts[0]}| {fe}" + "".join(f" |{p}" for p in parts[1:])
            b = _fit(ds, tmp_path / f"f{i}", full, weights=weights, **kw)
            _same(a, b)
            assert a.fe == b.fe
        rec = s.record(a)
        with pytest.raises(SessionError, match="FEs are fixed"):
            s.fit(f"eng ~ feat | {fe.split('[')[0].split(' + ')[0]}")
    issues = [i for i in estimation.validate(rec) if i.level != "info"]
    assert not issues, "\n".join(map(str, issues))


def test_refusals(ds, tmp_path):
    with pytest.raises(NotImplementedError, match="varying slopes"):
        Session.start("it", ds.root, "spell + week[feat]", VARS, crossing_fe="iterate", poll=0.05,
                      progress=False, root=tmp_path / "s", demeaned=tmp_path / "d")  # fmt: skip
    assert Spec.make(tmp_path, "unit[ t ] + year", "y, x").fe == ["unit[t]", "year"]
