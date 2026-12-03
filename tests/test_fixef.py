"""FE-only fits (y ~ 1 | fe), fit(fixef=True)'s crossing-FE values, and predict_keep=["__row"],
on the dense, sparse and conjugate-gradient crossing-FE paths."""

import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import dfeols
from dfeols.formula import fe_column, parse, pyfixest_tol_kwargs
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


def test_fixef_needs_fes(ds):
    with pytest.raises(ValueError, match="fixef= needs fixed effects"):
        dfeols.fit(ds, "y ~ x", fixef=True, log_every=1e9, record=False)


# ---------------------------------------------------------------------------------------
# every FE's values (fit(fixef=...) writes <fe>.parquet), against an exact dense solution
# ---------------------------------------------------------------------------------------


def reference(
    df: pl.DataFrame, y: str, xs: list, fes: list, w: str | None = None, slopes: dict | None = None
):
    """Weighted least squares of y on [x, every FE's dummies (and slope columns)] in NumPy,
    then the FE part split under dfeols's normalisation: the first FE with an intercept
    absorbs; every other one is 0 at its lowest code (`__fe__<fe>`) in each connected
    component of the graph of the intercept FEs' levels. Returns (b, {fe: {code: value}},
    {fe[[x]]: {code: slope}}, number of components)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    slopes = slopes or {}
    W = np.ones(df.height) if w is None else df[w].to_numpy()
    sw = np.sqrt(W)
    cols, labels = [df[x].to_numpy().astype(float) for x in xs], [("x", x, None) for x in xs]
    codes = {}
    for name, ic in fes:
        inv = df[fe_column(name)].to_numpy().astype(np.int64)
        u = np.unique(inv)
        codes[name] = (u, np.searchsorted(u, inv))
        D = (codes[name][1][:, None] == np.arange(len(u))).astype(float)
        if ic:
            cols += list(D.T)
            labels += [("fe", name, c) for c in u]
        for v in slopes.get(name, []):
            cols += list((D * df[v].to_numpy()[:, None]).T)
            labels += [("sl", f"{name}[[{v}]]", c) for c in u]
    A = np.column_stack(cols)
    b = np.linalg.lstsq(A * sw[:, None], df[y].to_numpy() * sw, rcond=None)[0]
    k = len(xs)
    fe_fit = A[:, k:] @ b[k:]
    ints = [n for n, ic in fes if ic]
    offs = np.r_[0, np.cumsum([len(codes[n][0]) for n in ints])]
    a = codes[ints[0]][1]
    E = np.concatenate(
        [np.column_stack([a, codes[n][1] + o]) for n, o in zip(ints[1:], offs[1:-1])]
        or [np.zeros((0, 2), int)]
    )
    N = int(offs[-1])
    ncomp, lab = connected_components(
        sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(N, N)), directed=False
    )
    drop = set()
    for n, o in zip(ints[1:], offs[1:-1]):
        u = codes[n][0]
        lc = lab[o : o + len(u)]
        for c in np.unique(lc):
            drop.add(("fe", n, u[np.flatnonzero(lc == c).min()]))
    keep = [i for i, lb in enumerate(labels) if lb[0] != "x" and lb not in drop]
    g = np.linalg.lstsq(A[:, keep] * sw[:, None], fe_fit * sw, rcond=None)[0]
    vals: dict = {}
    for lb in labels[k:]:
        vals.setdefault(lb[1], {})[lb[2]] = 0.0
    for gi, i in zip(g, keep):
        vals[labels[i][1]][labels[i][2]] = gi
    return b[:k], vals, ncomp


@pytest.fixture(scope="module")
def data2():
    """Units in groups of 8 (the partition), two blocks of periods (units 0-39 in periods
    0-5, the rest in 6-11), so unit + time has two connected components; a slope variable
    z, a second outcome, and an endogenous x2 with its instrument."""
    rng = np.random.default_rng(7)
    nu, T = 80, 6
    unit = np.repeat(np.arange(nu), T)
    t = np.tile(np.arange(T), nu) + np.where(unit < 40, 0, 6)
    z = rng.normal(size=len(t))
    v = rng.normal(size=len(t))
    inst = rng.normal(size=len(t))
    x2 = inst + v + rng.normal(size=len(t))
    x = rng.normal(size=len(t))
    e = rng.normal(size=len(t))
    y = x + 0.5 * x2 + rng.normal(size=nu)[unit] + 0.2 * t + (1 + unit % 3) * z + v + e
    y2 = 2 * y + rng.normal(size=len(t))
    w = rng.uniform(0.5, 2, len(t))
    return pl.DataFrame({"unit": unit, "time": t, "grp": unit // 8, "x": x, "z": z, "x2": x2, "inst": inst,
                         "y": y, "y2": y2, "w": w})  # fmt: skip


@pytest.fixture(scope="module")
def ds2(data2, tmp_path_factory):
    return dfeols.prep(data2, shard_dir=tmp_path_factory.mktemp("sh2"), partition="grp",
                       fixed_effects=["unit", "time", "grp", "grp^time"], target_rows=150)  # fmt: skip


@pytest.fixture(scope="module")
def coded2(ds2):
    return ds2.scan().collect()


def _check(r, ref_vals, fes, slopes=None, tol=1e-9):
    for name, ic in fes:
        tab = r.fixef_table(name)
        code = tab[fe_column(name)].to_list()
        if ic:
            got = dict(zip(code, tab["value"].to_list()))
            assert set(got) == set(ref_vals[name])
            assert max(abs(got[c] - v) for c, v in ref_vals[name].items()) < tol, name
        for v in (slopes or {}).get(name, []):
            got = dict(zip(code, tab[f"slope_{v}"].to_list()))
            ref = ref_vals[f"{name}[[{v}]]"]
            assert max(abs(got[c] - x) for c, x in ref.items()) < tol, f"{name}[[{v}]]"


# (formula, FEs in order with their intercept, slopes, crossing_fe paths)
CASES2 = [
    ("y ~ x | unit + time", [("unit", True), ("time", True)], None, ["dense", "sparse", "iterate"]),
    ("y ~ x | time + unit", [("time", True), ("unit", True)], None, ["dense", "iterate"]),
    ("y ~ x | time + grp", [("time", True), ("grp", True)], None, ["dense", "iterate"]),
    ("y ~ x | unit + grp^time", [("unit", True), ("grp^time", True)], None, ["auto"]),
    ("y ~ x | unit[z] + time", [("unit", True), ("time", True)], {"unit": ["z"]}, ["dense"]),
    ("y ~ x | unit[[z]] + time", [("unit", False), ("time", True)], {"unit": ["z"]}, ["dense"]),
    ("y ~ x | unit + time[z]", [("unit", True), ("time", True)], {"time": ["z"]}, ["dense"]),
    ("y ~ x | unit + time[[z]]", [("unit", True), ("time", False)], {"time": ["z"]}, ["dense"]),
    ("y ~ x | unit[z] + grp^time", [("unit", True), ("grp^time", True)], {"unit": ["z"]}, ["auto"]),
]


@pytest.mark.parametrize("fml,fes,slopes,paths", CASES2)
def test_fixef_values(ds2, coded2, fml, fes, slopes, paths, tmp_path):
    """Every FE's values, crossing and nested, slopes too, equal the dense solution under
    the normalisation, on each crossing-FE path; Result.fixef holds the crossing ones."""
    b, ref, ncomp = reference(coded2, "y", ["x"], fes, w="w", slopes=slopes)
    for path in paths:
        r = dfeols.fit(
            ds2, fml, weights="w", crossing_fe=path, fixef=tmp_path / path, log_every=1e9, record=False
        )
        np.testing.assert_allclose(r.coef(), b, rtol=1e-9)
        _check(
            r, ref, fes, slopes, tol=1e-8 if "[z] + grp^time" in fml else 1e-9
        )  # two nested FEs and slopes iterate
        assert r.run["fixef"]["components"] == ncomp
        for name, ic in fes:
            if ic and not r.fixef_table(name)["component"].min() >= 0:
                raise AssertionError(name)
        crossing = [n for n, _ in fes if not ds2.fes[n]["nested_in_partition"]]
        for n in crossing:
            tab = r.fixef_table(n)
            key = n if dict(fes)[n] else f"{n}[[{slopes[n][0]}]]"
            col = "value" if dict(fes)[n] else f"slope_{slopes[n][0]}"
            np.testing.assert_allclose(r.fixef[key]["y"][tab[fe_column(n)].to_numpy()], tab[col].to_numpy())


def test_fixef_components(ds2, coded2, tmp_path):
    """unit + time has two components (two blocks of periods): each has its own reference
    level of time, and the files number them."""
    r = dfeols.fit(ds2, "y ~ x | unit + time", fixef=True, log_every=1e9, record=False)
    assert r.run["fixef"]["components"] == 2
    t = r.fixef_table("time").join(
        coded2.select("__fe__time", "time").unique(), on="__fe__time", suffix="_raw"
    )
    assert t["time"].to_list() == t["time_raw"].to_list()  # the raw column is the level's
    for _, part in t.group_by("component"):
        low = part.sort("__fe__time")["value"][0]
        assert low == 0.0
        assert part["time"].max() < 6 or part["time"].min() >= 6
    assert Path(r.fixef_dir) == Path(r.workdir) / "fixef"


def test_fixef_row_sums(ds2, tmp_path):
    """Three FEs with grp collinear with unit (not regular: the values are not identified
    beyond the components), and outcomes y and y2: the FE values still sum to predict's d
    on every row."""
    out = tmp_path / "p"
    fml = "y + y2 ~ x | unit + grp + time"
    r = dfeols.fit(ds2, fml, fixef=tmp_path / "fx", predict=out, log_every=1e9, record=False,
                   predict_keep=["__fe__unit", "__fe__grp", "__fe__time"])  # fmt: skip
    q = pl.read_parquet(out / "part-*.parquet")
    for y in ("y", "y2"):
        s = np.zeros(q.height)
        for fe in ("unit", "grp", "time"):
            t = r.fixef_table(fe)
            s += q.join(t, on="__fe__" + fe, how="left")[f"value_{y}"].to_numpy()
        np.testing.assert_allclose(s, q[f"d_{y}"].to_numpy(), atol=1e-8)


def test_fixef_iv(ds2, coded2):
    """IV: the FEs of y - x'b with the endogenous regressor's own values (fixest's fixef()),
    from the residual's fit on the FEs alone."""
    r = dfeols.fit(
        ds2, "y ~ x | unit + time | x2 ~ inst", weights="w", fixef=True, log_every=1e9, record=False
    )
    b = dict(zip(r.coefnames, r.coef()))
    c = coded2.with_columns((pl.col("y") - b["x"] * pl.col("x") - b["x2"] * pl.col("x2")).alias("r"))
    _, ref, _ = reference(c, "r", [], [("unit", True), ("time", True)], w="w")
    _check(r, ref, [("unit", True), ("time", True)], tol=1e-8)
    assert r.run["fixef"]["refit"]


@pytest.mark.parametrize("fml", ["y ~ x | unit + time", "y ~ x | time + grp"])
def test_fixef_cells(ds2, coded2, fml, tmp_path):
    fes = [(n.strip(), True) for n in fml.split("|")[1].split("+")]
    b, ref, _ = reference(coded2, "y", ["x"], fes, w="w")
    r = dfeols.fit(ds2, fml, weights="w", cells=True, fixef=True, log_every=1e9, record=False)
    np.testing.assert_allclose(r.coef(), b, rtol=1e-9)
    _check(r, ref, fes)


def test_fixef_subset_and_reload(ds2, coded2, tmp_path):
    """A subset's levels only; a folder given is replaced; save/load keeps the folder."""
    d = tmp_path / "fx"
    d.mkdir()
    (d / "stale.parquet").write_text("x")
    r = dfeols.fit(ds2, "y ~ x | unit + time", subset="time != 3", fixef=d, log_every=1e9, record=False)
    assert not (d / "stale.parquet").exists()
    c = coded2.filter(pl.col("time") != 3)
    _, ref, _ = reference(c, "y", ["x"], [("unit", True), ("time", True)])
    _check(r, ref, [("unit", True), ("time", True)])
    assert 3 not in r.fixef_table("time")["time"].to_list()
    r.save(tmp_path / "r.json")
    back = Result.load(tmp_path / "r.json")
    assert back.fixef_dir == str(d)
    assert back.fixef_table("unit").equals(r.fixef_table("unit"))
    with pytest.raises(KeyError, match="no FE"):
        back.fixef_table("nope")


def _has_fixest() -> bool:
    import shutil
    import subprocess

    if shutil.which("Rscript") is None:
        return False
    return (
        subprocess.run(
            ["Rscript", "-e", "library(fixest); library(jsonlite)"], capture_output=True
        ).returncode
        == 0
    )


@pytest.mark.skipif(not _has_fixest(), reason="needs Rscript with fixest and jsonlite")
@pytest.mark.parametrize("fml", ["y ~ x | unit + time", "y ~ x | unit[z] + time", "y ~ x | time + unit"])
def test_fixef_vs_fixest(ds2, coded2, data2, fml, tmp_path):
    """fixest 0.14.2's fixef(), moved to dfeols's reference levels (a constant per component
    between the two FEs), equals dfeols's values; slopes as they are."""
    import json
    import subprocess

    data2.write_csv(tmp_path / "d.csv")
    script = f"""
suppressMessages({{library(fixest); library(jsonlite)}})
d <- read.csv("{tmp_path / "d.csv"}")
m <- feols({fml}, d, weights = ~w, fixef.tol = 1e-11, notes = FALSE)
fe <- fixef(m, notes = FALSE)
write_json(lapply(fe, function(v) list(level = I(as.numeric(names(v))), value = I(unname(v)))),
           "{tmp_path / "fe.json"}", digits = NA)
"""
    (tmp_path / "fe.R").write_text(script)
    subprocess.run(["Rscript", str(tmp_path / "fe.R")], check=True, capture_output=True)
    fx = json.loads((tmp_path / "fe.json").read_text())
    r = dfeols.fit(ds2, fml, weights="w", fixef=True, log_every=1e9, record=False)
    first, second = [t.split("[")[0].strip() for t in fml.split("|")[1].split("+")]
    tabs = {n: r.fixef_table(n) for n in (first, second)}
    R = {k: dict(zip(v["level"], v["value"])) for k, v in fx.items()}
    # the shift per component: fixest's value of `second` at dfeols's reference level
    t2 = tabs[second].sort("__fe__" + second)
    ref = {c: R[second][float(p[second][0])] for (c,), p in t2.group_by("component", maintain_order=True)}
    for n, sign in ((first, 1.0), (second, -1.0)):
        t = tabs[n]
        want = np.array([R[n][float(lv)] + sign * ref[c] for lv, c in zip(t[n], t["component"])])
        # with slopes fixest's fixef() iterates (its demeaning at fixef.tol): ~3e-7 here, while
        # dfeols equals the dense solution to 1e-9 (test_fixef_values)
        np.testing.assert_allclose(t["value"].to_numpy(), want, atol=1e-6 if "[z]" in fml else 1e-8)
    if "[z]" in fml:
        t = tabs["unit"]
        np.testing.assert_allclose(
            t["slope_z"].to_numpy(), [R["unit[[z]]"][float(u)] for u in t["unit"]], atol=1e-6
        )
