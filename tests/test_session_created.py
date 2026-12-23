"""Sessions, build order step 4: created variables (add_variable) and refit. A model with a
created variable must equal dfeols.fit with that variable built before prep (or as fit's own
interaction), on dense and iterated crossing FEs; created variables are reused by a later
session on the same demeaned data; refit equals a fresh fit with the new vcov."""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import estrec as estimation

import dfeols
from dfeols import store
from dfeols.session import Session, SessionError
from simdata import sim_panel

pytest.importorskip("jsonschema")
warnings.filterwarnings("ignore")

VARS = ["eng", "posts", "feat"]


def _data():
    # grp: tbin as text (session i() on a non-numeric variable)
    d = sim_panel().drop_nulls().filter(pl.col("eng").is_finite())
    return d.with_columns(grp=pl.format("g {}", pl.col("tbin")))


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    return dfeols.prep(
        _data(),
        shard_dir=tmp_path_factory.mktemp("shards"),
        partition="id_a",
        fixed_effects=["spell", "week"],
        clusters=["id_a", "week"],
        target_rows=3000,
    )


@pytest.fixture(scope="module")
def ds_made(tmp_path_factory):
    """The same data with the created variables made before prep, for fit to compare with."""
    data = _data().with_columns(lwt=pl.col("wt").log(), pos=(pl.col("posts") > 0).cast(pl.Float64))
    return dfeols.prep(
        data,
        shard_dir=tmp_path_factory.mktemp("shards_made"),
        partition="id_a",
        fixed_effects=["spell", "week"],
        clusters=["id_a", "week"],
        target_rows=3000,
    )


def _roots(tmp_path):
    return {"root": tmp_path / "s", "demeaned": tmp_path / "d"}


def _start(name, ds, r, **kw):
    kw.setdefault("progress", False)
    return Session.start(name, ds.root, "spell + week", VARS, cluster="id_a, week", poll=0.05, **r, **kw)


def _fit(ds, tmp_path, formula, **kw):
    return dfeols.fit(ds, formula, workdir=tmp_path, log_every=1e9, record=False, **kw)


def _same(a, b, rtol=1e-9, vtol=1e-7):
    """Same estimates; term names may differ (fp against fit's feat:posts)."""
    assert a.N == b.N
    assert len(a.coefnames) == len(b.coefnames)
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=rtol, atol=1e-12)
    ya, yb = next(iter(a.outcomes)), next(iter(b.outcomes))
    for t in a.outcomes[ya]["vcov"]:
        np.testing.assert_allclose(a.vcov(type=t), b.vcov(type=t), rtol=vtol, atol=1e-14)
        assert a.outcomes[ya]["vcov"][t][1] == b.outcomes[yb]["vcov"][t][1]


@pytest.mark.parametrize(
    "spec",
    [{}, {"max_dummy_levels": 10, "iter_tol": 1e-12}, {"max_dummy_levels": 10, "level_space_gb": 0}],
    ids=["dense", "iterate", "iterate-no-level-space"],
)
def test_created_matches_fit(ds, ds_made, tmp_path, spec):
    r = _roots(tmp_path)
    tol = {} if not spec else {"rtol": 1e-6, "vtol": 1e-6}
    with _start("c", ds, r, **spec) as s:
        s.add_variable("fp", "feat * posts").add_variable("lwt", "log(wt)")
        s.add_variable("pos", "posts > 0")
        assert s.variables()["created"] == {"fp": "feat * posts", "lwt": "log(wt)", "pos": "posts > 0"}
        kw = {"cluster": "id_a", "vcov": ["CRV1", "hetero", "iid"]}
        a = s.fit("eng ~ posts + fp", **kw)
        b = _fit(ds, tmp_path / "f1", "eng ~ posts + feat:posts | spell + week", **kw)
        _same(a, b, **tol)
        assert a.coefnames == ["posts", "fp"]
        a = s.fit("eng ~ lwt + pos + feat", cluster="week")
        b = _fit(ds_made, tmp_path / "f2", "eng ~ lwt + pos + feat | spell + week", cluster="week")
        _same(a, b, **tol)
        a = s.fit("lwt ~ feat + fp", vcov="hetero")  # a created response
        b = _fit(ds_made, tmp_path / "f3", "lwt ~ feat + feat:posts | spell + week", vcov="hetero")
        _same(a, b, **tol)
        root = s._manager.data.root
        batches = [json.loads(p.read_text()) for p in (root / "created").glob("*/variable.json")]
        saved = (root / "crossing" / "A.npz").exists()
        # plan C keeps A when it fits in level space, and created variables use it
        assert saved == (spec.get("max_dummy_levels") == 10 and spec.get("level_space_gb") != 0)
        assert all(("A_from" in b_["crossing"]) == saved for b_ in batches)


def test_partial_out_can_run_a_shard_twice(ds, tmp_path):
    """fpp_eng3 (OSCER 36407756): a worker went mid partial_out and Dask ran shard 27 again,
    which found its stage file gone (FileNotFoundError). A task run twice gives the same."""
    from dfeols.executors import SerialExecutor

    class Twice(SerialExecutor):
        def run(self, fn, tasks, on_result, progress, stage, **kw):
            if stage == "partial_out":
                inner = fn

                def fn(*a):
                    inner(*a)
                    return inner(*a)

            return super().run(fn, tasks, on_result, progress, stage, **kw)

    r = _roots(tmp_path)
    with _start("t", ds, r, executor=Twice()) as s:
        s.add_variable("fp", "feat * posts")
        a = s.fit("eng ~ posts + fp", cluster="id_a")
    b = _fit(ds, tmp_path / "f", "eng ~ posts + feat:posts | spell + week", cluster="id_a")
    _same(a, b)


def test_created_by_name_in_expressions_and_i(ds, ds_made, tmp_path):
    """A created variable can be used by name: in another expression (its definition stands
    in) and as the x of x:i(c)."""
    r = _roots(tmp_path)
    with _start("byname", ds, r) as s:
        s.add_variable("lwt", "log(wt)").add_variable("fl", "feat * lwt")
        assert s.variables()["created"]["fl"] == "feat * (log(wt))"
        a = s.fit("eng ~ posts + fl", cluster="id_a")
        b = _fit(ds_made, tmp_path / "f1", "eng ~ posts + feat:lwt | spell + week", cluster="id_a")
        _same(a, b)
        a = s.fit("eng ~ lwt:i(tbin)", cluster="id_a")
        b = _fit(ds_made, tmp_path / "f2", "eng ~ lwt:i(tbin) | spell + week", cluster="id_a")
        _same(a, b)
        assert a.coefnames == b.coefnames


def test_created_must_cover_the_sample(ds, tmp_path):
    r = _roots(tmp_path)
    with _start("m", ds, r) as s:
        with pytest.raises(SessionError, match=r"missing or not finite on [\d,]+ of the session"):
            s.add_variable("lp", "log(posts)")  # posts is 0 on some rows
        with pytest.raises(SessionError, match="not columns of the prepared data"):
            s.add_variable("z", "log(nope)")
        with pytest.raises(SessionError, match="unknown function"):
            s.add_variable("z", "system(feat)")
        with pytest.raises(SessionError, match="must be a column name"):
            s.add_variable("1z", "feat")
        with pytest.raises(SessionError, match="is declared"):
            s.add_variable("eng", "feat * 2")
        s.add_variable("f2", "feat^2")
        s.add_variable("f2", "feat ^ 2")  # the same again: nothing to do
        with pytest.raises(SessionError, match="already created in this session, as 'feat \\*\\* 2'|already"):
            s.add_variable("f2", "feat^3")
        with pytest.raises(SessionError, match="already created in this session, as f2"):
            s.add_variable("g", "feat**2")
        with pytest.raises(SessionError, match="add_variable"):
            s.fit("eng ~ feat:posts")
        with pytest.raises(SessionError, match="not declared or created"):
            s.fit("eng ~ fp")
        s.fit("eng ~ f2")  # the session is still fine
    lp = s.dir / "events.jsonl"
    ev = [json.loads(l) for l in lp.read_text().splitlines()]
    assert [e["type"] for e in ev].count("variable_created") == 1  # f2 (again: nothing logged)
    assert sum(e["type"] == "error" for e in ev) == 9


def test_reused_by_a_later_session(ds, tmp_path, capsys):
    r = _roots(tmp_path)
    with _start("one", ds, r) as s:
        s.add_variable("fp", "feat * posts").add_variable("f2", "feat^2")
        a = s.fit("eng ~ fp + f2 + posts", cluster="id_a")
    with _start("two", ds, r, progress=True) as s:
        # p2 is new; fp is reused, with no cross-product with p2 on file: one pass for it
        s.add_variable("p2", "posts^2").add_variable("featxposts", "posts*feat")
        err = capsys.readouterr().err
        assert "created featxposts = posts*feat (reused from an earlier session)" in err
        b = s.fit("eng ~ featxposts + posts + p2", cluster="id_a")
        s.add_variable("ff", "feat ^ 2")  # reused, crossed with fp's on file and p2 by a pass
        c = s.fit("eng ~ featxposts + ff + posts", cluster="id_a")
        d = s.fit("eng ~ featxposts + ff + posts + p2", cluster="id_a")
    ev = [json.loads(l) for l in (r["root"] / "two" / "events.jsonl").read_text().splitlines()]
    made = {e["detail"]["name"]: e["detail"]["reused"] for e in ev if e["type"] == "variable_created"}
    assert made == {"p2": False, "featxposts": True, "ff": True}
    _same(a, c, rtol=1e-12, vtol=1e-12)
    data_fit = _fit(ds, tmp_path / "f", "eng ~ feat:posts + posts | spell + week", cluster="id_a")
    with _start("three", ds, r) as s:
        e = s.add_variable("p2", "posts^2").fit("eng ~ posts + p2", cluster="id_a")
    with _start("four", ds, r) as s:
        s.add_variable("x", "feat * posts")
        _same(s.fit("eng ~ x + posts", cluster="id_a"), data_fit)
    assert b.N == d.N == e.N
    (k,) = store.entries(r["demeaned"])
    assert sorted(k["created"]) == ["feat * posts", "feat ** 2", "posts ** 2"]


def test_refit(ds, tmp_path):
    r = _roots(tmp_path)
    with _start("r", ds, r) as s:
        s.add_variable("fp", "feat * posts")
        m = s.fit("eng ~ posts + fp", vcov="iid", label="base")
        h = s.refit(m, vcov="hetero")
        assert h.label == "base.hetero" and h.timing["passes"] == 1
        np.testing.assert_array_equal(h.coef(), m.coef())
        _same(h, _fit(ds, tmp_path / "h", "eng ~ posts + feat:posts | spell + week", vcov="hetero"))
        c = s.refit("base", vcov="CRV1", cluster="week")
        assert c.label == "base.crv1.week" and c.cluster == "week"
        c2 = s.refit(c, vcov=["CRV1", "iid"])  # keeps the cluster
        assert c2.cluster == "week" and c2.label == "base.crv1.week.crv1-iid"
        with pytest.raises(SessionError, match="already has"):
            s.refit(c2, vcov=["CRV1", "iid"])
        with pytest.raises(SessionError, match="no model 'nope'"):
            s.refit("nope", vcov="hetero")
        p = s.export()
    coll = estimation.read_collection(p)
    issues = [i for i in estimation.validate_collection(coll, base_dir=p.parent) if i.level != "info"]
    assert not issues, "\n".join(map(str, issues))
    ch = [e for e in coll["events"] if e["type"] == "setting_changed"]
    assert [e["detail"]["model"] for e in ch] == ["base", "base", "base.crv1.week"]
    assert ch[0]["detail"]["vcov"] == {"from": ["iid"], "to": ["hetero"]}
    assert ch[0]["member"] == coll["members"][0]["id"]
    idx = [json.loads(l) for l in (s.dir / "results" / "index.jsonl").read_text().splitlines()]
    assert [m.get("refit_of") for m in idx] == [None, "base", "base", "base.crv1.week"]


@pytest.mark.usefixtures("full_records")
def test_records_with_created_variables(ds, tmp_path):
    r = _roots(tmp_path)
    with _start("rec", ds, r) as s:
        s.add_variable("fp", "feat * posts").add_variable("f2", "feat^2")
        m = s.fit("eng ~ posts + fp", cluster="id_a")
        rec = s.record(m)
        p = s.export()
    issues = [i for i in estimation.validate(rec) if i.level != "info"]
    assert not issues, "\n".join(map(str, issues))
    call = rec["specification"]["call"]
    assert call == (
        "dfeols.Session.attach('rec').add_variable('fp', 'feat * posts').fit('eng ~ posts + fp', "
        "cluster='id_a', vcov=['CRV1'])"
    )
    assert rec["extensions"]["dfeols"]["created_variables"] == [{"name": "fp", "expression": "feat * posts"}]
    derived = [d for d in rec["provenance"]["data"] if d["role"] == "derived"]
    assert [d["columns"] for d in derived] == [VARS, ["fp"]]
    coll = estimation.read_collection(p)
    issues = [i for i in estimation.validate_collection(coll, base_dir=p.parent) if i.level != "info"]
    assert not issues, "\n".join(map(str, issues))
    made = [e["detail"]["name"] for e in coll["events"] if e["type"] == "variable_created"]
    assert made == ["fp", "f2"]


def test_persist_takes_created_variables(ds, tmp_path):
    r = _roots(tmp_path)
    s = _start("np", ds, r, persist=False)
    s.add_variable("fp", "feat * posts")
    a = s.fit("eng ~ fp + posts", vcov="hetero")
    where = s.persist()
    assert (where / "created").is_dir()
    b = s.fit("eng ~ fp + posts", vcov="hetero")
    _same(a, b, rtol=0, vtol=0)
    s.stop()
    with _start("np2", ds, r) as s2:
        s2.add_variable("fp", "feat * posts")
        _same(a, s2.fit("eng ~ fp + posts", vcov="hetero"), rtol=0, vtol=0)
    ev = [json.loads(l) for l in (r["root"] / "np2" / "events.jsonl").read_text().splitlines()]
    assert [e["detail"]["reused"] for e in ev if e["type"] == "variable_created"] == [True]


def test_persist_into_a_kept_key_keeps_created(ds, tmp_path):
    r = _roots(tmp_path)
    s = _start("q1", ds, r, persist=False)
    s.add_variable("fp", "feat * posts")
    a = s.fit("eng ~ fp", vcov="hetero")
    _start("q2", ds, r).stop()  # keeps the same key, without fp
    where = s.persist()
    assert (where / "created").is_dir()
    _same(a, s.fit("eng ~ fp", vcov="hetero"), rtol=0, vtol=0)
    s.stop()


def test_cli_add_variable_and_refit(ds, tmp_path, capsys):
    from dfeols.cli import main

    r = _roots(tmp_path)
    s = _start("cli", ds, r)
    try:
        w = ["--root", str(r["root"])]
        main(["session", "add-variable", "cli", "fp", "feat * posts", *w])
        assert "fp = feat * posts" in capsys.readouterr().out
        main(["session", "fit", "cli", "eng ~ fp", "--label", "a", *w])
        main(["session", "refit", "cli", "a", "--vcov", "CRV1", "--cluster", "id_a", *w])
        out = capsys.readouterr().out
        assert "fp" in out
        assert [m["label"] for m in s._manager.models] == ["a", "a.crv1.id_a"]
    finally:
        s.stop()


def test_export_table(ds, tmp_path, capsys):
    """Step 5: a table of models through the estrec table tool, with its spec and the session
    collection beside it; the spec validates and renders again from the files alone."""
    from estrec.table import read_table, render_table, validate_table

    r = _roots(tmp_path)
    with _start("ex", ds, r) as s:
        s.add_variable("fp", "feat * posts")
        a = s.fit("eng ~ posts", cluster="id_a")
        b = s.fit("eng ~ posts + fp", cluster="id_a")
        two = s.fit("eng + fp ~ posts", label="two")
        out = tmp_path / "out"
        md = s.export([a, b], out / "t2.md", title="Table 2")
        assert md == out / "t2.md"
        text = md.read_text()
        assert "Table 2" in text and "fp" in text and "26,253" in text.replace("26253", "26,253")
        for suffix in (".tex", ".html", ".csv", ".txt", ".doc"):
            p = s.export_table([a, "m2", two], out / f"t3{suffix}", stats=["nobs"])
            assert p.exists() and p.stat().st_size > 0
        assert "\\begin{tabular}" in (out / "t3.tex").read_text()
        with pytest.raises(SessionError, match=r"\.doc is a Word document"):
            s.export_table([a], out / "t.docx")
        with pytest.raises(SessionError, match="no model 'nope'"):
            s.export_table(["nope"], out / "t.md")
        from dfeols.cli import main

        main(
            [
                "session",
                "export",
                "ex",
                "--models",
                "m1,m2",
                "--path",
                str(out / "cli.md"),
                "--root",
                str(r["root"]),
            ]
        )
        assert capsys.readouterr().out.strip() == str(out / "cli.md")
    spec = out / "t2.estrec-table.json"
    assert (out / "t2.estrec-collection.json").exists()
    issues = [i for i in validate_table(read_table(spec), base_dir=out) if i.level == "error"]
    assert not issues, issues
    assert render_table(spec, "markdown") == text  # from the files alone, after the session
    cols = json.loads((out / "t3.estrec-table.json").read_text())["columns"]
    assert [c["header"] for c in cols] == ["m1", "m2", "two.eng", "two.fp"]


def test_factor_creation_progress_shown(ds, tmp_path, capsys):
    """A fit whose i() columns are new shows the creation's plan and estimate, then the fit's."""
    r = _roots(tmp_path)
    with _start("facp", ds, r, progress=True) as s:
        capsys.readouterr()
        s.fit("eng ~ posts + i(tbin)", cluster="id_a")
        err = capsys.readouterr().err
    # the creation's plan (with its estimate), then the fit's (Ted 2026-11-28: plans in the client)
    assert "session facp: creating tbin::" in err and "session model m1: plan" in err, err
    assert err.index("session facp: creating tbin::") < err.index("session model m1: plan")
    assert err.count("  - estimate: ") == 2, err


@pytest.mark.parametrize("spec", [{}, {"max_dummy_levels": 10, "iter_tol": 1e-12}], ids=["dense", "iterate"])
def test_factor_terms(ds, tmp_path, spec):
    """i(tbin) and i(tbin, ref=...) in a session: indicator columns created in one batch,
    named and dropped as fit does; equal to fit's i() on the same sample."""
    r = _roots(tmp_path)
    tol = {} if not spec else {"rtol": 1e-6, "vtol": 1e-6}
    with _start("fac", ds, r, **spec) as s:
        a = s.fit("eng ~ posts + i(tbin)", cluster="id_a")
        b = _fit(ds, tmp_path / "f1", "eng ~ posts + i(tbin) | spell + week", cluster="id_a")
        _same(a, b, **tol)
        assert a.coefnames == b.coefnames and a.coefnames[1].startswith("tbin::")
        made = [c["name"] for c in s._manager.data.created]
        assert len({c["dir"] for c in s._manager.data.created}) == 1  # one batch, one demeaning
        a = s.fit("eng ~ i(tbin, ref=2) + feat", vcov="hetero")
        b = _fit(ds, tmp_path / "f2", "eng ~ i(tbin, ref=2) + feat | spell + week", vcov="hetero")
        _same(a, b, **tol)
        assert a.coefnames == b.coefnames
        assert len(s._manager.data.created) == len(made) + 1  # only tbin::1 was new
        rec = s.record(a)
        with pytest.raises(SessionError, match="not a level"):
            s.fit("eng ~ i(tbin, ref=99)")
    issues = [i for i in estimation.validate(rec) if i.level != "info"]
    assert not issues, "\n".join(map(str, issues))
    assert "add_variable" not in rec["specification"]["call"]
    fac = [t for t in rec["parameters"] if t["term"].startswith("tbin::")]
    assert fac and fac[0]["canonical"]["factors"][0]["variable"] == "tbin"


@pytest.mark.parametrize("spec", [{}, {"max_dummy_levels": 10, "iter_tol": 1e-12}], ids=["dense", "iterate"])
def test_factor_terms_text_and_interacted(ds, tmp_path, spec):
    """i() on a text variable (levels compared as strings) and x:i(c) (each level's indicator
    times x, every level, or all but ref=), named as fit names them and equal to fit."""
    r = _roots(tmp_path)
    tol = {} if not spec else {"rtol": 1e-6, "vtol": 1e-6}
    cases = [
        ("eng ~ posts + i(grp)", {"cluster": "id_a"}),
        ("eng ~ posts + i(grp, ref='g 3')", {"vcov": "hetero"}),
        ("eng ~ posts + feat:i(tbin)", {"cluster": "id_a"}),
        ("eng ~ posts + i(grp, ref='g 0'):feat", {"cluster": "week"}),
        ("eng ~ i(tbin) + feat:i(tbin, ref=2)", {"vcov": "iid"}),
        ("eng ~ posts:feat:i(grp)", {"cluster": "id_a"}),
    ]
    with _start("fac2", ds, r, **spec) as s:
        for i, (f, kw) in enumerate(cases):
            a = s.fit(f, **kw)
            b = _fit(ds, tmp_path / f"f{i}", f + " | spell + week", **kw)
            _same(a, b, **tol)
            assert a.coefnames == b.coefnames, f
            rec = s.record(a)
            issues = [i for i in estimation.validate(rec) if i.level != "info"]
            assert not issues, "\n".join(map(str, issues))
        names = [c["name"] for c in s._manager.data.created]
        assert "grp::g 1" in names and "tbin::0:feat" in names and "grp::g 1:feat" in names
        with pytest.raises(SessionError, match="not a level"):
            s.fit("eng ~ i(grp, ref='g 9')")


def _screen(out: str) -> list[str]:
    """What a terminal shows after `out`: each LIVE_UP takes back the line above."""
    from dfeols import progress as P

    lines: list[str] = []
    for i, part in enumerate(out.split(P.LIVE_UP)):
        if i and lines:
            lines.pop()
        lines += part.splitlines()
    return lines


def test_client_live_line_on_a_terminal(tmp_path, monkeypatch):
    """On a terminal the client redraws the header and the latest row in place and prints a
    row for good only at a milestone after the first status; when the request is done the
    live block is erased, so a short pass leaves nothing (Ted 2026-11-24: fpp_eng3 m9-m12
    printed the first row, the calibrating-to-running row and a stale last row). Off a
    terminal, the milestone rows only."""
    import io

    from dfeols import progress as P

    class Tty(io.StringIO):
        def isatty(self):
            return True

    clock = [1e6]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    def run(stream, steps, dt):
        monkeypatch.setattr(sys, "stderr", stream)
        P._live = None
        s = Session("ui", root=tmp_path)
        prog = P.Progress(tmp_path / f"p{dt}", label="m1", every=1e9)
        prog.add_stage("meat", {i: 1000 for i in range(100)})
        prog.start("meat")
        status = tmp_path / f"p{dt}" / "status.json"
        for i in range(steps):
            clock[0] += dt
            if i:
                prog.task_done("meat", i - 1, 1.0, {"total": 1.0})
            prog.tick(force=True)
            snap = json.loads(status.read_text())
            status.write_text(json.dumps({**snap, "updated": i}))
            s._show_status(status)
        s._settle()
        return stream.getvalue()

    out = run(Tty(), 30, 1.0)  # 29% in 30 s: no milestone
    assert out.count(P.LIVE_UP) >= 25 and out.startswith("stage ")  # header + row, redrawn
    assert _screen(out) == [] and P._live is None  # erased at the end, nothing left over
    assert "[session" not in out
    assert run(io.StringIO(), 30, 1.0) == ""
    out = run(Tty(), 30, 30.0)  # 1% every 30 s: a row each 5% (2.5 min)
    shown = _screen(out)
    assert shown[0].startswith("stage ") and len(shown) == 6, shown  # header + rows at 5,10,...
    assert all(l.startswith("meat ") for l in shown[1:]) and not any(" 0/100 " in l for l in shown)
    plain = run(io.StringIO(), 30, 30.0)
    assert P.LIVE_UP not in plain  # the same rows (the clock ran on: "done at" differs)
    assert [l[:40] for l in plain.splitlines()[1:]] == [l[:40] for l in shown[1:]]


def test_reused_columns_cross_products_one_pass_and_kept(ds, ds_made, tmp_path, monkeypatch):
    """Reused created columns lacking cross-products with a column this session made first
    get them in one pass (not one per column), and a later session reads them from file."""
    from dfeols import session as S

    r = _roots(tmp_path)
    with _start("a", ds, r) as s:
        s.fit("eng ~ feat:i(tbin)", cluster="id_a")  # makes and keeps tbin::*:feat
    calls = []
    real = S.cross_pass
    monkeypatch.setattr(S, "cross_pass", lambda *a, **k: calls.append(1) or real(*a, **k))
    for name in ("b", "c"):
        with _start(name, ds, r) as s:
            s.add_variable("lwt", "log(wt)")  # new here: the reused columns lack it
            a = s.fit("eng ~ lwt + feat:i(tbin)", cluster="id_a")
            f = "eng ~ lwt + feat:i(tbin) | spell + week"
            b = _fit(ds_made, tmp_path / f"f{name}", f, cluster="id_a")
            _same(a, b)
        if name == "b":
            assert len(calls) == 1  # one pass for all the tbin::*:feat columns
    assert len(calls) == 1  # session c read them from cross_more.json


def test_client_lists_the_folder_before_reading_a_new_status(tmp_path, monkeypatch):
    """A new model's status.json is looked for by listing its folders (_appeared), not
    opened by name: on OSCER's /scratch the name can read as missing for ~30 s (fpp_eng3 m7:
    a 25 s pass showed nothing)."""
    import io

    from dfeols import progress as P
    from dfeols import session as S

    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stderr", Tty())
    P._live = None
    s = Session("ui", root=tmp_path)
    prog = P.Progress(tmp_path / "p", label="m1", every=1e9)
    prog.add_stage("meat", {i: 1000 for i in range(10)})
    prog.start("meat")
    prog.tick(force=True)
    status = tmp_path / "p" / "status.json"
    looked = []
    monkeypatch.setattr(S, "_appeared", lambda p: looked.append(p) or p == status.parent)
    s._show_status(status)
    assert status in looked and "meat " not in sys.stderr.getvalue()  # not listed yet: wait
    monkeypatch.setattr(S, "_appeared", lambda p: True)
    s._show_status(status)
    assert "meat " in sys.stderr.getvalue()
