"""ETA and status reporting edge cases."""

import json
import logging
import math

from dfeols.progress import Progress


def _rows(records, label):
    """A run's progress rows (no headers): logged with the run's label as dfeols_run."""
    return [r.getMessage() for r in records
            if getattr(r, "dfeols_run", None) == label and not r.getMessage().startswith("stage ")]


def _heads(records):
    return [r.getMessage() for r in records
            if getattr(r, "dfeols_run", None) is not None and r.getMessage().startswith("stage ")]


def test_no_workers_connected_does_not_crash(tmp_path):
    """With a measured rate but zero worker slots the stage ETA is infinite;
    the total ETA and finish time must be reported as unknown, not overflow
    (regression: OverflowError: timestamp out of range for platform time_t)."""
    prog = Progress(tmp_path, label="t", every=0)
    prog.add_stage("scan", {0: 100, 1: 100})
    prog.add_stage("encode", {0: 100, 1: 100})
    prog.start("scan")
    prog.task_done("scan", 0, 1.0)
    prog.task_done("scan", 1, 1.0)
    prog.finish("scan")
    prog.start("encode")
    prog.task_done("encode", 0, 1.0)
    prog.set_slots(0, 40)
    snap = prog.snapshot()
    assert math.isinf(snap["stages"][1]["eta_seconds"])
    assert snap["eta_total_seconds"] is None and snap["finish_time"] is None
    prog.tick(force=True)  # logs and writes status.json
    assert json.loads((tmp_path / "status.json").read_text())["finish_time"] is None
    assert "total ETA" not in prog.line(snap)


def test_prep_stages_are_not_projected_from_the_scan(tmp_path):
    """A prep stage without finished tasks has no ETA yet (regression: the
    split stage was projected from the fast scan rate, "8866M rows/s, ETA 0:00:01",
    while 200M-row split tasks ran for ~20 min)."""
    prog = Progress(tmp_path, label="prep", every=1e9)
    prog.add_stage("scan", {i: 2_000_000 for i in range(4)})
    prog.add_stage("split", {0: 200_000_000, 1: 200_000_000})
    prog.start("scan")
    for i in range(4):
        prog.task_done("scan", i, 0.1, {"total": 0.1})
    prog.finish("scan")
    prog.start("split")
    prog.set_slots(40, 40)
    snap = prog.snapshot()
    split = snap["stages"][1]
    assert split["eta_seconds"] is None and split["rows_per_sec_per_worker"] is None
    assert "calibrating" in prog.line(snap)


def test_fit_round2_still_projected_from_round1(tmp_path):
    prog = Progress(tmp_path, label="fit", every=1e9)
    prog.add_stage("round1", {i: 1000 for i in range(4)})
    prog.add_stage("round2", {i: 1000 for i in range(4)})
    prog.start("round1")
    for i in range(4):
        prog.task_done("round1", i, 1.0, {"total": 1.0, "write": 0.2, "crossprod": 0.2})
    prog.finish("round1")
    prog.start("round2")
    prog.set_slots(2, 2)
    r2 = prog.snapshot()["stages"][1]
    assert r2["rate_projected"] and r2["eta_seconds"] is not None


def test_cg_steps_show_in_the_line(tmp_path):
    """CG step stages go before round 2, so the log line names the step and its note
    (regression: OSCER showed 'round2 0/342 shards ... ETA 0:00:06' for 90 minutes of CG)."""
    from dfeols.estimate import _cg_steps_left

    prog = Progress(tmp_path, label="fit", every=1e9)
    prog.add_stage("round1", {0: 1000})
    prog.add_stage("round2", {0: 1000})
    prog.start("round1")
    prog.task_done("round1", 0, 1.0, {"total": 1.0})
    prog.finish("round1")
    prog.add_stage("cg1", {0: 1000}, before="round2")
    assert prog.order == ["round1", "cg1", "round2"]
    prog.start("cg1")
    prog.task_done("cg1", 0, 0.5)
    prog.note, prog.extra_eta = "CG step 1, residual 3.1e-01 (tol 1e-10)", 600.0
    line = prog.line(prog.snapshot())
    assert line.split()[:1] == ["cg1"] and line.endswith("CG step 1, residual 3.1e-01 (tol 1e-10)")
    assert prog.snapshot()["eta_total_seconds"] >= 600
    prog.finish("cg1")  # between steps (cg2 not added yet): still cg1, not round 2 at 0%
    line = prog.line(prog.snapshot())
    assert line.split()[:1] == ["cg1"] and "CG step 1" in line, line
    assert _cg_steps_left([1.0, 0.5, 0.2], 1e-10) is None  # too few steps
    assert _cg_steps_left([1e-1, 1e-2, 1e-3, 1e-4], 1e-10) == 6  # a decade a step
    assert _cg_steps_left([1e-4, 2e-4, 1e-4, 1e-4], 1e-10) is None  # stalled


def test_status_lines_line_up_and_stay_short(tmp_path):
    """Successive lines of a run keep their columns under one header (padded fields) and fit
    a log line: run, stage, shards, % rows, workers, rows/s, time left, finish clock. The
    header repeats every HEADER_EVERY lines and when the columns change."""
    from dfeols.progress import HEADER_EVERY, HeaderEvery, status_header

    prog = Progress(tmp_path, label="eve2:all:r4", every=1e9)
    prog.add_stage("singletons1", {i: 1000 for i in range(4355)})
    prog.add_stage("round1", {i: 1000 for i in range(4355)})
    prog.start("singletons1")
    prog.set_slots(40, 40)
    lines, headers = [], set()
    for k in (9, 219, 3290):
        st = prog.stages["singletons1"]
        for _ in range(k - len(st.done)):
            prog.task_done("singletons1", len(st.done), 1.0)
        snap = prog.snapshot()
        lines.append(prog.line(snap))
        headers.add(status_header(snap))
    assert len(headers) == 1
    hdr = headers.pop()
    for col in ("shards", "rows/s", "left"):  # each value ends where its header ends
        end = hdr.index(col) + len(col)
        assert all(ln[end - 1] != " " and (len(ln) == end or ln[end] == " ") for ln in lines), (hdr, lines)
    assert all(len(ln) <= 125 for ln in lines + [hdr]), lines
    assert lines[0].split()[:2] == ["singletons1", "9/4355"]  # no run column: the banner names the fit
    assert hdr.split()[-2:] == ["done", "at"]
    prog.set_slots(0, 40)
    assert "waiting for workers" in prog.line(prog.snapshot())
    every = HeaderEvery()
    shown = [every(hdr) for _ in range(2 * HEADER_EVERY + 1)]
    assert shown.count(True) == 3 and shown[0] and shown[HEADER_EVERY]
    assert every(hdr + " ")  # columns changed: header again


def test_rows_per_sec_is_what_the_stage_achieves():
    # D6 r4 35953385 round 1: tasks of ~1 s each said 5.2M rows/s while results queued on the
    # coordinator and 0.25M rows/s came in; the line and the ETA now follow the arrivals
    import time

    from dfeols.progress import Progress, status_line

    p = Progress(None, label="t", every=1e9)
    p.add_stage("round1", {i: 1000 for i in range(100)})
    p.start("round1")
    now = time.time()
    st = p.stages["round1"]
    st.started = now - 100
    for i in range(20):
        p.task_done("round1", i, 0.01)
        st.done_at[i] = now - 100 + 5 * i
    p.set_slots(4)
    snap = p.snapshot()
    s = snap["stages"][0]
    assert 150 < s["rows_per_sec"] < 250
    assert s["eta_seconds"] >= 80_000 / 250
    assert "0.00M" in status_line(snap)  # ~200 rows/s, not 4 x 100k


def _replay(tmp_path, level, caplog, monkeypatch, ticks=480, every=30.0):
    """A 4-hour stage of 27011 shards ticked every 30 s, as in cellxgene H:L2 (36372921)."""
    import logging

    from dfeols import progress as pm

    pm.set_verbosity(level)
    try:
        clock = [1e6]
        monkeypatch.setattr(pm.time, "time", lambda: clock[0])
        prog = Progress(tmp_path, label="cx:H:L2", every=every)
        n = 27011
        prog.add_stage("cg13", {i: 5_000_000 for i in range(n)})
        prog.set_slots(40, 40)
        prog.start("cg13")
        prog.note = "CG step 12, residual 5.7e-08 (tol 1e-10)"
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="dfeols"):
            for k in range(ticks):
                clock[0] += every
                target = n * (k + 1) // ticks
                st = prog.stages["cg13"]
                while len(st.done) < target:
                    st.done[len(st.done)] = 1.0
                    st.done_at[len(st.done) - 1] = clock[0]
                prog.tick()
        return _rows(caplog.records, "cx:H:L2")
    finally:
        pm._VERBOSITY = None


def test_verbosity_1_logs_milestones_and_a_heartbeat(tmp_path, caplog, monkeypatch):
    msgs = _replay(tmp_path, 1, caplog, monkeypatch)
    lines = msgs
    # 5% of this stage is 12 minutes, so the 10-minute heartbeat sets the pace: ~24 lines
    # in 4 hours, not 480
    assert 22 <= len(lines) <= 26, len(lines)
    assert all("CG step 12" in m for m in lines)  # on every line: `tail` shows the residual (H:L3)
    assert len((tmp_path / "history.jsonl").read_text().splitlines()) == 480  # status every tick


def test_verbosity_2_logs_every_tick_and_0_none(tmp_path, caplog, monkeypatch):
    lines = _replay(tmp_path / "a", 2, caplog, monkeypatch)
    assert len(lines) == 480 and all("CG step 12" in m for m in lines)
    assert _replay(tmp_path / "b", 0, caplog, monkeypatch) == []


def test_a_short_stage_does_not_scroll():
    """A 1-minute stage moves 5% every few seconds: LOG_PCT alone would print a line each
    time; MIN_GAP_S holds those back, so it gets its first line and the live line."""
    from dfeols.progress import LOG_PCT, MIN_GAP_S, milestone_due

    last = {"stage": "meat", "state": "running", "pct": 20.0, "note": "", "t": 0.0}
    m = {**last, "pct": 20.0 + 3 * LOG_PCT}
    assert not milestone_due({**m, "t": 5.0}, last, 5.0)
    assert milestone_due({**m, "t": MIN_GAP_S}, last, MIN_GAP_S)
    assert milestone_due({**m, "stage": "bread", "t": 5.0}, last, 5.0)  # a new stage still shows


def test_a_cg_step_of_a_minute_gets_its_own_row():
    """A new CG step prints a row once MIN_GAP_S has passed since the last, not only when the
    residual reaches a new power of ten (65 s steps showed a row every 2 to 6 minutes)."""
    from dfeols.progress import MIN_GAP_S, milestone_due

    last = {"stage": "cg", "step": "cg4", "state": "running", "pct": 50.0, "note": "-2", "t": 0.0}
    nxt = {**last, "step": "cg5", "pct": 0.0}
    assert not milestone_due({**nxt, "t": 10.0}, last, 10.0)  # short steps: not each one
    assert milestone_due({**nxt, "t": MIN_GAP_S}, last, MIN_GAP_S)
    assert not milestone_due({**last, "pct": 90.0, "t": MIN_GAP_S}, last, MIN_GAP_S)  # same step


def test_settle_frac_holds_the_first_times_back(tmp_path):
    """With settle_frac the first tenth of a stage shows "calibrating" (the quick shards
    come back first: fpp_eng3 m6 showed 316M rows/s at 0.4%, 7M from 15%)."""
    from dfeols.progress import Progress, status_line

    prog = Progress(tmp_path, label="m6", every=1e9)
    prog.settle_frac = 0.10
    prog.add_stage("meat", {i: 1000 for i in range(100)})
    prog.start("meat")
    prog.set_slots(4, 8)
    for i in range(5):
        prog.task_done("meat", i, 0.01)
    line = status_line(prog.snapshot())
    assert "calibrating" in line and "at 8 workers" not in line
    for i in range(5, 12):
        prog.task_done("meat", i, 0.01)
    assert "calibrating" not in status_line(prog.snapshot())
    off = Progress(tmp_path / "b", label="x", every=1e9)  # the default: off
    off.add_stage("meat", {i: 1000 for i in range(100)})
    off.start("meat")
    off.task_done("meat", 0, 0.01)
    assert "calibrating" not in status_line(off.snapshot())


def test_a_cg_step_keeps_its_eta_under_settle_frac(tmp_path):
    from dfeols.progress import Progress, status_line

    prog = Progress(tmp_path, label="f", every=1e9)
    prog.settle_frac = 0.10
    prog.add_stage("cg1", {i: 1000 for i in range(100)}, settle=False)
    prog.start("cg1")
    prog.task_done("cg1", 0, 0.01)
    assert "calibrating" not in status_line(prog.snapshot())


def test_singleton_passes_show_no_total(tmp_path):
    """cellxgene H:L3: singletons7 read "7/7" and its 'all left' and 'done at' were that
    pass's alone, as the passes and the rounds after them are added as they start (Ted
    2026-11-25: "pass 7", no total). The cluster then counts the work left as unknown."""
    from dfeols import progress as pm
    from dfeols.progress import Progress, status_line

    prog = Progress(tmp_path, label="H:L3", every=1e9)
    prog.set_slots(15, 40)
    prog.more = True
    for p in (1, 2):
        prog.add_stage(f"singletons{p}", {i: 1000 for i in range(50)}, title=f"singletons pass {p}")
        prog.start(f"singletons{p}")
        for i in range(30 if p == 2 else 50):
            prog.task_done(f"singletons{p}", i, 0.5)
        if p == 1:
            prog.finish("singletons1", log=False)
    snap = prog.snapshot()
    line = status_line(snap)
    assert "singletons pass 2" in line and "2/2" not in line, line
    assert snap["eta_total_seconds"] is None and snap["finish_time"] is None
    vals = line.split()  # ..., rows/s, left, [done at]: blank while the total is unknown
    assert vals[-1].count(":") == 2, line  # 'left' is last: no finish clock
    prog.tick(force=True)
    assert pm.WORK_LEFT[1] is None
    prog.more = False  # the rounds are added: a count and a total again
    prog.finish("singletons2", log=False)
    prog.add_stage("round1", {i: 1000 for i in range(50)})
    prog.add_stage("round2", {i: 1000 for i in range(50)})
    prog.start("round1")
    for i in range(10):
        prog.task_done("round1", i, 0.5)
    line = status_line(prog.snapshot())
    assert line.startswith("round1 "), line


def test_round2_prior_follows_round1_not_the_first_stage(tmp_path):
    from dfeols.progress import Progress

    prog = Progress(tmp_path, label="f", every=1e9)
    prog.add_stage("singletons1", {i: 1000 for i in range(10)})
    prog.add_stage("round1", {i: 1000 for i in range(10)})
    prog.add_stage("round2", {i: 1000 for i in range(10)})
    prog.start("singletons1")
    for i in range(10):
        prog.task_done("singletons1", i, 0.01)  # quick
    prog.finish("singletons1", log=False)
    prog.start("round1")
    for i in range(10):
        prog.task_done("round1", i, 1.0, {"total": 1.0, "write": 0.5, "crossprod": 0.2})
    prog.finish("round1", log=False)
    r2 = prog.snapshot()["stages"][2]
    assert r2["rate_projected"] and abs(r2["rows_per_sec_per_worker"] - 1000 / 0.8) < 1, r2


def test_heartbeat_when_nothing_moves(tmp_path, caplog, monkeypatch):
    import logging

    from dfeols import progress as pm

    clock = [1e6]
    monkeypatch.setattr(pm.time, "time", lambda: clock[0])
    prog = Progress(tmp_path, label="t", every=30.0)
    prog.verbosity = 1
    prog.add_stage("round1", {0: 10})
    prog.set_slots(0, 40)
    with caplog.at_level(logging.INFO, logger="dfeols"):
        for _ in range(41):  # 20 minutes waiting for workers
            clock[0] += 30
            prog.tick()
    lines = _rows(caplog.records, "t")
    assert len(lines) == 3  # the first, then one each HEARTBEAT_S


def _live_handler(monkeypatch, stream):
    import logging

    from dfeols import progress as pm

    h = pm.LiveAwareHandler(stream)
    h.setFormatter(logging.Formatter("%(message)s"))
    monkeypatch.setattr(pm.log, "handlers", [h])
    monkeypatch.setattr(pm, "_live", None)
    return pm


def test_live_line_on_a_terminal_is_redrawn_in_place(monkeypatch):
    import io

    class Tty(io.StringIO):
        def isatty(self):
            return True

    s = Tty()
    pm = _live_handler(monkeypatch, s)
    assert pm._live_target() is s
    pm._draw_live(s, "live 1")
    pm._draw_live(s, "live 2")
    pm.log.warning("a record")
    out = s.getvalue()
    # each ends in a newline (a prompt after it gets its own line); the next one or the next
    # record moves up onto it and erases it
    assert out.count(pm.LIVE_UP) == 2 and out.endswith("live 2\n" + pm.LIVE_UP + "a record\n")
    assert out.split(pm.LIVE_UP)[0].endswith("live 1\n")
    assert pm._live is None


def test_live_line_in_a_file_is_overwritten_in_place(monkeypatch, tmp_path):
    """Slurm's .out: the live line is the file's last line, overwritten (no control codes,
    nothing piling up), and the next log record takes its place; `tail` shows the milestone
    lines and one current live line."""
    path = tmp_path / "job.out"
    with open(path, "w") as f:
        pm = _live_handler(monkeypatch, f)
        pm.log.warning("milestone 1")
        pm._draw_live(f, "live a much longer line than the others")
        pm._draw_live(f, "live 2")
        pm._draw_live(f, "live 3")
        lines = path.read_text().splitlines()
        assert len(lines) == 2 and lines[1].rstrip().endswith("live 3") and "longer" not in lines[1]
        pm.log.warning("milestone 2")
        pm._draw_live(f, "live 4")
        f.write("printed by the user\n")  # something else wrote: the live line stays
        f.flush()
        pm._draw_live(f, "live 5")
        f.write("partial")  # a print without a newline yet: appended after it
        f.flush()
        f.write(" done\n")
        pm.log.warning("milestone 3")
    text = path.read_text()
    assert "\033" not in text and "\r" not in text
    lines = [ln.rstrip() for ln in text.splitlines()]
    assert lines[0] == "milestone 1" and lines[1] == "milestone 2"
    assert lines[2].endswith("live 4") and lines[3] == "printed by the user"
    assert lines[4].endswith("live 5") and lines[5] == "partial done" and lines[6] == "milestone 3"
    assert len(lines) == 7


def test_no_live_line_in_a_file_opened_to_append(monkeypatch, tmp_path):
    path = tmp_path / "job.out"
    with open(path, "a") as f:
        pm = _live_handler(monkeypatch, f)
        pm._draw_live(f, "live 1")
        pm._draw_live(f, "live 2")
        pm.log.warning("milestone")
    assert path.read_text() == "milestone\n"


def test_no_live_line_in_a_pipe(monkeypatch):
    import io

    s = io.StringIO()  # no isatty, no file: a pipe or a capture
    pm = _live_handler(monkeypatch, s)
    pm._draw_live(s, "live")
    assert s.getvalue() == "" and pm._live is None
    import logging

    monkeypatch.setattr(pm.log, "handlers", [logging.StreamHandler(s)])
    assert pm._live_target() is None  # a handler the user set up: left alone


def test_a_warning_wipes_the_live_line(monkeypatch):
    import io
    import warnings

    class Tty(io.StringIO):
        def isatty(self):
            return True

    s = Tty()
    pm = _live_handler(monkeypatch, s)
    pm._draw_live(s, "live status")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(pm, "_showwarning", lambda *a, **k: s.write("WARN\n"))
        warnings.showwarning = pm._showwarning_clear
        warnings.warn("slow")
    assert s.getvalue().endswith("live status\n" + pm.LIVE_UP + "WARN\n")


def test_round2_projected_from_a_checkpointed_round1(tmp_path):
    # round 1 read from its checkpoint has no tasks of its own: its saved rate projects round 2
    prog = Progress(tmp_path, label="fit", every=1e9)
    prog.add_stage("round1", {0: 1000})
    prog.add_stage("round2", {0: 1000})
    prog.start("round1")
    prog.finish("round1", log=False)
    assert prog.snapshot()["eta_total_seconds"] is None
    prog.round1_rate_prior, prog.stage2_prior_frac = 0.01, 0.5
    snap = prog.snapshot()
    assert snap["stages"][1]["rate_projected"] and snap["eta_total_seconds"] is not None


def test_a_fit_lists_its_plan_and_titles_its_stages(tmp_path, caplog):
    """The log lists the stages before the first starts, and the progress lines use the
    same words (Ted 2026-11-27: 'round 1' and 'cg' said nothing); status.json keeps the
    short names. A second fit of the same FEs quotes the first's singleton passes, CG steps
    and time (timings record)."""
    import sys
    from pathlib import Path

    import polars as pl

    sys.path.insert(0, str(Path(__file__).parent))
    import dfeols
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw"], target_rows=3000
    )
    kw = dict(crossing_fe="iterate", level_space_gb=0, iter_tol=1e-10, log_every=1e9)
    import os

    os.environ["DFEOLS_TIMINGS"] = str(tmp_path / "t")
    try:
        with caplog.at_level(logging.INFO, logger="dfeols"):
            dfeols.fit(ds, "eng ~ feat + posts | spell + cw", workdir=tmp_path / "a", **kw)
        plan = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("plan\n"))
        items = plan.split("\n")[1:]
        assert [i.split(":")[0] for i in items] == [
            "  - drop singletons", "  - demean + X'X", "  - FE solve", "  - residuals + SEs"
        ], plan
        assert all(len(i) <= 100 for i in items), plan  # one short line a step
        msgs = [r.getMessage() for r in caplog.records]
        assert any(m.startswith("── a: eng ~ feat + posts | spell + cw") for m in msgs), msgs  # banner
        assert any(m.startswith("data: ") and " by id_a; " in m for m in msgs), msgs  # the data set
        fes = next(m for m in msgs if m.startswith("FEs: "))
        assert "spell nested in the shards" in fes and "cw (" in fes and "by CG" in fes, fes
        assert "1e-10" in items[2]
        st = json.loads((tmp_path / "a" / "status.json").read_text())
        titles = {s["stage"]: s.get("title") for s in st["stages"]}
        assert titles["round1"] == "demean + X'X" and titles["round2"] == "residuals + SEs"
        assert any(k.startswith("cg") and v.startswith("FE solve step ") for k, v in titles.items()), titles
        rows = _rows(caplog.records, st["label"])
        assert any(r.split()[0:2] == ["demean", "+"] for r in rows), rows  # no stage count
        last = rows[-1].split()  # round 2: all its shards done
        assert last[0:3] == ["residuals", "+", "SEs"] and last[3].endswith(f"/{last[3].split('/')[0]}"), rows
        assert any(m.startswith("done a: feat ") and "; N " in m for m in msgs), msgs  # the done line
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="dfeols"):
            dfeols.fit(ds, "eng ~ feat | spell + cw", workdir=tmp_path / "b", **kw)
        plan = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("plan\n"))
        assert "last fit of these FEs: " in plan and "steps)" in plan and "passes)" in plan, plan
    finally:
        del os.environ["DFEOLS_TIMINGS"]


def test_plan_text_nests_items():
    from dfeols.progress import plan_text

    want = "fit x: plan\n  - a\n  - b:\n    - c\n    - d"
    assert plan_text("fit x", ["a", ("b:", ["c", "d"]), None]) == want


def test_quiet_prints_no_rows_at_stage_changes(tmp_path, caplog):
    """A quiet Progress (fit_glm's passes and iterations) prints no row at a stage's start,
    every 5% or its end, only on the live line; the heartbeat still prints one."""
    prog = Progress(tmp_path, label="q", every=0.0)
    prog.quiet = True
    prog.add_stage("a", {i: 100 for i in range(10)})
    prog.add_stage("b", {i: 100 for i in range(10)})
    with caplog.at_level(logging.INFO, logger="dfeols"):
        for name in ("a", "b"):
            prog.start(name)
            for i in range(10):
                prog.task_done(name, i, 0.01)
                prog.tick(force=True)
            prog.finish(name)
    assert not _rows(caplog.records, "q"), caplog.text
    prog._printed = {**prog._printed, "t": prog._printed["t"] - 3600}  # an hour since the last row
    with caplog.at_level(logging.INFO, logger="dfeols"):
        prog.tick(force=True)
    assert _rows(caplog.records, "q"), caplog.text


def test_logged_warning_prints_once(caplog, capsys):
    import warnings

    from dfeols import progress as pr

    class W(UserWarning):
        pass

    log = logging.getLogger("dfeols")
    with caplog.at_level(logging.WARNING, logger="dfeols"):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            pr.warn_logged(log, "slow, once", W)
        # still raised for code that catches it
        assert [str(w.message) for w in got] == ["slow, once"] and got[0].category is W
        # not caught: logged, and not printed a second time by the warnings module
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = pr._showwarning_clear
            pr.warn_logged(log, "slow, once", W)
    assert [r.getMessage() for r in caplog.records].count("slow, once") == 2
    assert "slow, once" not in capsys.readouterr().err


def test_estimate_line_only_when_narrow():
    from dfeols.planner import useful_estimate

    assert useful_estimate({"low": 3600, "high": 3 * 3600})
    assert not useful_estimate({"low": 409, "high": 87604})  # '0:06:49 to 1d 0:20:04' (36563673)
    assert not useful_estimate(None) and not useful_estimate({"low": 0, "high": 5})


def test_finished_stage_shows_its_average_and_one_calibrating_row(tmp_path, monkeypatch):
    """36563673: a stage's last row showed the recent window's rate (6.91M after 26M a
    second), and a stage printed two 'calibrating' rows (0% and 4.8%)."""
    import time as _t

    from dfeols.progress import milestone

    clock = [1000.0]
    monkeypatch.setattr(_t, "time", lambda: clock[0])
    prog = Progress(tmp_path, label="f", every=1e9)
    prog.settle_frac = 0.10
    prog.set_slots(4, 4)
    prog.add_stage("round2", {i: 1_000_000 for i in range(100)})
    prog.start("round2")
    for i in range(5):  # settling: shown as calibrating, and its milestone state says so
        clock[0] += 1.0
        prog.task_done("round2", i, 1.0)
    snap = prog.snapshot()
    assert snap["stages"][0]["settling"] and milestone(snap, clock[0])["state"] == "calibrating"
    for i in range(5, 100):
        clock[0] += 1.0
        prog.task_done("round2", i, 1.0)
    prog.finish("round2", log=False)
    st = prog.snapshot()["stages"][0]
    assert abs(st["rows_per_sec"] - 100e6 / 100.0) < 1, st  # all rows over the stage's time


def test_header_at_each_new_stage(tmp_path, caplog):
    """Ted 2026-12-01: the header again at each stage switch, as one-off lines come between
    stages; CG steps (and singleton passes) count as one stage."""
    prog = Progress(tmp_path, label="f", every=1e9)
    prog.set_slots(2, 2)
    with caplog.at_level(logging.INFO, logger="dfeols"):
        for name in ("singletons1", "singletons2", "round1", "cg1", "cg2", "round2"):
            prog.add_stage(name, {0: 10, 1: 10})
            prog.start(name)
            prog.task_done(name, 0, 1.0)
            prog.tick(force=True)
            prog.task_done(name, 1, 1.0)
            prog.finish(name, log=False)
    heads = _heads(caplog.records)
    assert len(heads) == 4, heads  # singletons, round1, cg, round2


def test_a_finished_stage_keeps_its_own_elapsed(monkeypatch):
    # cms_partd_did2s (OSCER 36593636): a finished pass's elapsed_seconds kept counting to the
    # end of the fit, so the first of three passes showed 150 s of a 200 s run (it took 75 s)
    from dfeols import progress as pm

    clock = [1000.0]
    monkeypatch.setattr(pm.time, "time", lambda: clock[0])
    p = Progress(None, label="t", every=1e9)
    for name in ("a", "b"):
        p.add_stage(name, {0: 10})
    p.start("a")
    clock[0] += 75
    p.finish("a", log=False)
    p.start("b")
    clock[0] += 50
    st = {s["stage"]: s for s in p.snapshot()["stages"]}
    assert st["a"]["elapsed_seconds"] == 75 and st["b"]["elapsed_seconds"] == 50


def test_tail_note_names_slow_last_tasks(monkeypatch):
    """A pass's last tasks that run far past its median are named, with their start clock
    (BYZ 37164698: 154-157/158 for an hour, nothing saying why)."""
    import dfeols.progress as pm

    clock = [1000.0]
    monkeypatch.setattr(pm.time, "time", lambda: clock[0])
    p = Progress(None, label="t")
    p.add_stage("round1", {i: 100 for i in range(10)})
    p.start("round1")
    p.running["round1"] = set(range(10))
    p.snapshot()  # tasks first seen running at 1000
    for i in range(8):
        p.task_done("round1", i, 60.0)
    p.running["round1"] = {8, 9}
    assert p.snapshot()["note"] == ""  # 2 left, but not slow yet
    clock[0] += 3600
    note = p.snapshot()["note"]
    assert note.startswith("slow: shard 8 running since ") and "shard 9" in note and "median task" in note
    clock[0] += 60
    assert p.snapshot()["note"] == note  # stable while the same tasks are slow: no new row a tick
    p.task_done("round1", 8, 3600.0)
    p.running["round1"] = {9}
    assert "shard 8" not in p.snapshot()["note"]


def test_quiet_heartbeat_counts_from_stage_start(monkeypatch):
    """Quiet: a short pass after a long silence prints no row (fit_glm's step control 40 s
    after a 10-min iteration printed a header and a 'calibrating' row, BYZ 37164698)."""
    import dfeols.progress as pm

    clock = [1000.0]
    monkeypatch.setattr(pm.time, "time", lambda: clock[0])
    p = Progress(None, label="t")
    p.quiet = True
    lines = []
    monkeypatch.setattr(p, "_log_line", lambda snap: lines.append(snap))
    p.add_stage("a", {0: 10})
    p.start("a")
    p.tick(force=True)
    p.task_done("a", 0, 1.0)
    p.finish("a")
    clock[0] += 900  # the caller's own iteration runs, printing its own line
    p.add_stage("b", {0: 10})
    p.start("b")
    clock[0] += 40
    p.tick(force=True)
    assert lines == []
    clock[0] += pm.HEARTBEAT_S
    p.tick(force=True)
    assert len(lines) == 1  # a long stage still gets its heartbeat


def test_cg_step_line_counts_the_columns_done(tmp_path, caplog):
    """With a pass per step the step line says how many columns have converged: frozen columns
    still ride every pass, so the count shows what a narrower block would save."""
    import re
    import sys
    from pathlib import Path

    import polars as pl

    sys.path.insert(0, str(Path(__file__).parent))
    import dfeols
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(
        d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw"], target_rows=3000
    )
    with caplog.at_level(logging.DEBUG, logger="dfeols"):
        dfeols.fit(ds, "eng ~ feat + posts | spell + cw", workdir=tmp_path / "a", crossing_fe="iterate",
                   level_space_gb=0, iter_tol=1e-10, log_every=1e9)
    steps = [m for m in (r.getMessage() for r in caplog.records) if "crossing-FE CG step" in m]
    assert steps, "no CG step line"
    done = [re.search(r"(\d+) of (\d+) columns done", m) for m in steps]
    assert all(done), steps
    assert all(m.group(2) == "3" and 0 <= int(m.group(1)) <= 3 for m in done), steps  # eng, feat, posts


def _kilts_cg_snap(parked=0):
    return {"stages": [{"stage": "cg12", "title": "FE solve step 12", "tasks": 27139, "tasks_done": 9082,
                        "pct_rows": 47.0, "rows_per_sec_per_worker": 8e4, "rows_per_sec": 5.23e6,
                        "eta_seconds": 2750, "finished": False}],
            "workers": 40, "max_workers": 150, "parked": parked, "label": "kilts", "finish_time": None,
            "note": "", "note_cols": [["residual", "to 1e-08", "3.0e-01"], ["columns", "done", "170/171"],
                                      ["steps", "to go", "~48"]]}


def _ends_under(hdr_line: str, label: str, line: str) -> bool:
    end = hdr_line.index(label) + len(label)
    return line[end - 1] != " " and (len(line) == end or line[end] == " ")


def test_cg_row_columns_sit_under_a_two_line_header():
    """The CG solve's residual, columns done and steps to go are columns of their own, under a
    two-line header whose top line names the group and carries the tolerance's label (Ted
    2027-01-02). A Kilts-sized row keeps under the ~115 characters of d04526a."""
    from dfeols.progress import status_header, status_line

    snap = _kilts_cg_snap()
    top, sub = status_header(snap).split("\n")
    line = status_line(snap)
    assert "1e-08" in sub and "1e-08" not in line
    for group, label in (("residual", "to 1e-08"), ("columns", "done"), ("steps", "to go")):
        assert _ends_under(top, group, line) and _ends_under(sub, label, line), (top, sub, line)
    assert line.endswith("3.0e-01  170/171    ~48")
    assert max(len(line), len(top), len(sub)) <= 115, (top, sub, line)
    snap["note"] = "slow: shard 73 running since 20:58"  # free text still goes at the end
    assert status_line(snap).endswith("~48  slow: shard 73 running since 20:58")
    snap["note_cols"] = []  # no group: a one-line header, as before
    assert "\n" not in status_header(snap)


def test_a_two_line_header_is_one_record_its_second_line_under_the_timestamp():
    """Only the header's top line has a timestamp; the second is indented to line up."""
    import logging

    from dfeols.progress import IndentFormatter

    fmt = IndentFormatter("%(asctime)s %(message)s", "%H:%M:%S")
    rec = logging.LogRecord("dfeols", logging.INFO, __file__, 1, "  top\nstage", None, None)
    rec.dfeols_indent = True
    first, second = fmt.format(rec).split("\n")
    assert first.endswith(" top") and second == " " * (len(first) - len("  top")) + "stage"
    plain = logging.LogRecord("dfeols", logging.INFO, __file__, 1, "a\n  - b", None, None)
    assert fmt.format(plain).split("\n")[1] == "  - b"  # other messages as they were


def test_workers_column_reads_active_requested_parked_while_any_are_parked():
    """Parking (fa02810): a CG pass over the IO ceiling runs on some workers and leaves the
    rest idle: 'workers' on the top line over act/req/prk while any are (Ted 2027-01-02)."""
    from dfeols.progress import status_header, status_line

    snap = _kilts_cg_snap(parked=110)
    top, sub = status_header(snap).split("\n")
    line = status_line(snap)
    assert " 40/150/110 " in line and _ends_under(sub, "act/req/prk", line) and _ends_under(top, "workers", line)
    assert max(len(line), len(top), len(sub)) <= 115, (top, sub, line)
    snap["parked"] = 0
    top, sub = status_header(snap).split("\n")
    line = status_line(snap)
    assert "prk" not in sub and "workers" not in top and "  workers  " in sub and " 40/150 " in line
