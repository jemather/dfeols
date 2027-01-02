# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Progress and ETA for elastic runs.

The ETA model:
  * Each completed task gives worker-seconds per row. The stage rate is the
    ratio of sums (total task seconds / total rows), so big shards weigh more.
  * Remaining work = rows not yet done x rate, minus half the expected work of
    tasks currently running (their start times are not observed exactly).
  * Wall-clock ETA = remaining work / worker slots *currently* connected, and
    never less than the time of the largest task still waiting (a long shard
    can't be split across workers). Because slots are re-read on every tick,
    the ETA falls as Slurm starts more workers.
  * A band comes from bootstrapping completed tasks' rates.
  * Before round 2 starts, its cost is projected from round 1's timing
    breakdown (read/write + cross-product share), then replaced by measured
    round-2 rates once tasks finish.

Status is written atomically to <workdir>/status.json every `every` seconds, which
`dfeols status <workdir>` prints from any login node. How much of it reaches the log is set
by the verbosity (set_verbosity, or DFEOLS_VERBOSITY in the environment):

  0  no progress lines (warnings and the fit's own notes still show)
  1  (default) a line when the stage, CG step or worker state changes, and otherwise once
     the stage has moved LOG_PCT% (and MIN_GAP_S seconds have passed) or HEARTBEAT_S
     seconds have passed since the last line;
     between those, a live line redrawn every `every` seconds and wiped by the next line
  2  a line every `every` seconds
"""

from __future__ import annotations

import fcntl
import io
import itertools
import json
import logging
import os
import re
import stat
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("dfeols")

LOG_PCT = 5.0  # verbosity 1: a line once a stage has moved this % of its rows since the last
HEARTBEAT_S = 600.0  # ... or this many seconds have passed, whichever comes first
SETTLE_MAX_S = 300.0  # Progress.settle_frac holds a stage's times back at most this long
TAIL_TASKS = 3  # a pass's last this many tasks are named when slow (Progress._tail_note) ...
TAIL_FACTOR, TAIL_MIN_S = 3.0, 600.0  # ... running over this many times the median task, and this long
MIN_GAP_S = 60.0  # a LOG_PCT line waits until this long after the last: a short stage
# (5% every few seconds) gets its first and last lines and the live line, not a scroll
_VERBOSITY: int | None = None


def set_verbosity(level: int) -> None:
    """Progress lines in the log: 0 none, 1 milestones and a heartbeat (default), 2 every
    tick. Applies to runs started after the call; DFEOLS_VERBOSITY sets it for a process."""
    global _VERBOSITY
    if int(level) not in (0, 1, 2):
        raise ValueError(f"verbosity must be 0, 1 or 2, not {level!r}")
    _VERBOSITY = int(level)


def verbosity() -> int:
    if _VERBOSITY is not None:
        return _VERBOSITY
    try:
        v = int(os.environ.get("DFEOLS_VERBOSITY", "1"))
    except ValueError:
        return 1
    return min(max(v, 0), 2)


# The live line: verbosity 1 shows the latest status between log lines, in place.
#   * terminal: it ends in a newline (a prompt after it gets its own line); the next redraw
#     or record moves the cursor up onto it and erases it (LIVE_UP).
#   * regular file (Slurm's .out): it is the file's last line, overwritten in place with
#     os.pwrite, padded with spaces so a shorter line covers a longer one, and a log record
#     is written over it the same way. So `tail`, `cat`, `less` and `grep` see the milestone
#     lines and one current live line, with no control codes. `tail -f` prints only what is
#     appended, so it shows a live line once after each log line; `watch -n 30 tail <file>`
#     or `dfeols status --watch` show it move. If anything else wrote to the file since
#     (print, a warning), the old live line stays as it was and the next one is appended.
#   * pipe, a file opened to append (>>), or anything else: no live line.
# LiveAwareHandler, the package's default handler, does the replacing before each record.
LIVE_UP = "\033[A\r\033[K"
_live = None  # {"stream", "kind": "tty" | "file", and for a file "fd", "off", "len", "end"}


def _stream_kind(stream) -> str | None:
    try:
        if stream.isatty():
            return "tty"
        fd = stream.fileno()
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        # opened to append (>>, Slurm's --open-mode=append): Linux's pwrite ignores the
        # offset there and appends, so the live line would pile up; the log lines only
        return None if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND else "file"
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return None


def _file_slot_free(lv: dict) -> bool:
    """The live line is still the file's end: nothing has been written after it."""
    try:
        lv["stream"].flush()
        return os.fstat(lv["fd"]).st_size == lv["end"]
    except (OSError, ValueError):
        return False


def _pwrite_slot(lv: dict, text: str) -> bool:
    """Write `text` (newline-terminated) over the live line, padded to cover it; the file's
    offset goes to its new end, where the next ordinary write lands."""
    fd = lv["fd"]
    body = text.rstrip("\n")
    data = (body + " " * max(lv["len"] - 1 - len(body.encode()), 0) + "\n").encode()
    try:
        os.pwrite(fd, data, lv["off"])
        end = max(lv["end"], lv["off"] + len(data))
        os.lseek(fd, 0, os.SEEK_END)
    except OSError:
        return False
    lv["len"], lv["end"] = max(lv["len"], len(data)), end
    return True


def _clear_live():
    """Before a write that bypasses the handler (a warning): a terminal's live line is
    erased; a file's stays as it is and the next one is appended after the warning."""
    global _live
    lv, _live = _live, None
    if lv is not None and lv["kind"] == "tty":
        try:
            lv["stream"].write(LIVE_UP * lv.get("n", 1))
            lv["stream"].flush()
        except (OSError, ValueError):
            pass


class IndentFormatter(logging.Formatter):
    """A record marked dfeols_indent (a two-line progress header) has its later lines indented
    by the width of what the format put before the message (the timestamp), so they line up
    under the first line with no timestamp of their own (Ted 2027-01-02)."""

    def format(self, record):
        s = super().format(record)
        msg = record.getMessage()
        if getattr(record, "dfeols_indent", False) and "\n" in msg and s.endswith(msg):
            lead = len(s) - len(msg)
            s = s[:lead] + msg.replace("\n", "\n" + " " * lead)
        return s


class LiveAwareHandler(logging.StreamHandler):
    def emit(self, record):
        global _live
        lv = _live
        if lv is not None and lv["kind"] == "file" and lv["stream"] is self.stream:
            _live = None
            if _file_slot_free(lv):
                try:
                    msg = self.format(record)
                except Exception:  # noqa: BLE001 (logging's own handleError reports it)
                    self.handleError(record)
                    return
                if _pwrite_slot(lv, msg + "\n"):
                    return
        else:
            _clear_live()
        super().emit(record)


def _live_target():
    """The stream the default handler writes to, or None when the user configured their
    own handlers."""
    for h in log.handlers:
        if isinstance(h, LiveAwareHandler):
            return getattr(h, "stream", None)
    return None


def _draw_live(stream, text: str, stamp: bool = True):
    """`stamp`: lead with the time, as the default handler's records do; off where the
    printed lines around it carry none (the session client), so the two look the same.
    On a terminal `text` may be several lines (the client's header and status row), all
    redrawn and erased together."""
    global _live
    line = (time.strftime("%H:%M:%S ") if stamp else "") + text + "\n"
    lv = _live if _live is not None and _live["stream"] is stream else None
    kind = lv["kind"] if lv else _stream_kind(stream)
    try:
        if kind == "tty":
            stream.write((LIVE_UP * lv.get("n", 1) if lv else "") + line)
            stream.flush()
            _live = {"stream": stream, "kind": "tty", "n": line.count("\n")}
        elif kind == "file":
            if lv is not None and _file_slot_free(lv) and _pwrite_slot(lv, line):
                return
            stream.flush()
            fd = stream.fileno()
            off = os.fstat(fd).st_size
            stream.write(line)
            stream.flush()
            end = os.fstat(fd).st_size
            _live = {"stream": stream, "kind": "file", "fd": fd, "off": off, "len": end - off, "end": end}
    except (OSError, ValueError):
        _live = None


# warnings (SlowConvergenceWarning, ...) go straight to stderr, not through the handler:
# a terminal's live line is erased first so a warning does not land on it
_showwarning = warnings.showwarning
# texts already logged by warn_logged: raised for code that catches them, not printed again
_logged: set[str] = set()


def warn_logged(log: logging.Logger, msg: str, category: type[Warning], stacklevel: int = 2) -> None:
    """Log `msg` as a warning and raise it as `category`, printing it once (the log line)."""
    log.warning(msg)
    _logged.add(msg)
    warnings.warn(msg, category, stacklevel=stacklevel + 1)


def _showwarning_clear(message, *args, **kwargs):
    if str(message) in _logged:
        return
    _clear_live()
    _showwarning(message, *args, **kwargs)


warnings.showwarning = _showwarning_clear


def fmt_td(s: float | None) -> str:
    if s is None or not np.isfinite(s):
        return "?"
    s = int(round(s))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return (f"{d}d " if d else "") + f"{h:d}:{m:02d}:{s:02d}"


def _clock(ts: float) -> str | None:
    """Wall-clock time for a finish estimate, or None if it is not representable."""
    try:
        t = time.localtime(ts)
        # today: the clock alone; later: with the weekday
        return time.strftime("%H:%M" if t[:3] == time.localtime()[:3] else "%a %H:%M", t)
    except (OverflowError, OSError, ValueError):
        return None


THROUGHPUT_WINDOW_S = 600.0
THROUGHPUT_MIN_TASKS = 10
THROUGHPUT_MIN_S = 60.0


@dataclass
class StageProgress:
    name: str
    rows: dict[int, int]  # task id -> rows
    done: dict[int, float] = field(default_factory=dict)  # task id -> seconds
    started: float | None = None
    finished: float | None = None
    done_at: dict[int, float] = field(default_factory=dict)  # task id -> when its result came in
    title: str | None = None  # shown in the stage column instead of the name
    settle: bool = True  # Progress.settle_frac applies (not to a CG step: each would lose its ETA)

    def throughput(self, now: float, window: float = THROUGHPUT_WINDOW_S) -> float | None:
        """Rows a second whose results reached the coordinator over the last `window` seconds
        (the whole stage before that): what the stage actually achieves, which the tasks' own
        seconds overstate when results wait on the coordinator or the workers run fewer tasks
        than they could (D6 r4 35953385 round 1: 5.2M rows/s shown, 0.25M achieved)."""
        if self.started is None or len(self.done_at) < THROUGHPUT_MIN_TASKS:
            return None
        span = now - self.started
        if span < THROUGHPUT_MIN_S:
            return None
        lo = now - min(window, span)
        rows = sum(self.rows[k] for k, t in self.done_at.items() if t >= lo)
        return rows / (now - lo)

    @property
    def total_rows(self) -> int:
        return sum(self.rows.values())

    @property
    def done_rows(self) -> int:
        return sum(self.rows[k] for k in self.done)

    def rate(self) -> float | None:
        r = sum(self.rows[k] for k in self.done)
        return (sum(self.done.values()) / r) if r else None

    def rate_band(self, B: int = 200, rng: np.random.Generator | None = None):
        """10th-90th percentile of the seconds-per-row rate, by bootstrap over finished tasks."""
        if len(self.done) < 3:
            return None
        rng = rng if rng is not None else np.random.default_rng(0)
        rows = np.array([self.rows[k] for k in self.done], float)
        secs = np.array(list(self.done.values()))
        idx = rng.integers(0, len(rows), size=(B, len(rows)))
        rates = secs[idx].sum(1) / np.maximum(rows[idx].sum(1), 1)
        return np.percentile(rates, [10, 90])


class Progress:
    def __init__(
        self,
        workdir: str | os.PathLike | None,
        label: str = "",
        every: float = 30.0,
        round2_recomputes: bool = False,
    ):
        self.round2_recomputes = round2_recomputes
        self.workdir = Path(workdir) if workdir else None
        self.label = label
        self.every = every
        self.stages: dict[str, StageProgress] = {}
        self.order: list[str] = []
        self.t0 = time.time()
        self._last = 0.0
        self._header = HeaderEvery()
        self.verbosity = verbosity()
        self._printed: dict | None = None  # what the last log line showed (verbosity 1)
        self.stage2_prior_frac: float | None = None  # round2 secs / round1 secs per row
        self.round1_rate_prior: float | None = None  # round 1's rate from its checkpoint
        self.slots = 1
        self.max_slots: int | None = None
        # connected workers a parked pass leaves idle (DaskExecutor parking): not in slots
        self.parked = 0
        self.running: dict[str, set[int]] = {}
        self.history: list[dict] = []  # (time, progress, ETA) per tick
        self.note = ""  # appended to the log line, e.g. the CG step and residual
        # columns of the stage's own after the fixed ones, (group, label, value) each, e.g. the
        # CG solve's residual (to its tolerance), columns done and steps to go
        self.note_cols: list[tuple[str, str, str]] = []
        # what decides a new printed row in place of the note, when the note changes too often
        # (CG: the power of ten the residual has reached, not each step's residual)
        self.mark: str | None = None
        # late tasks copied to another worker over the fit, and how often the copy won
        # (DaskExecutor; logged once in the fit's last line, not after every pass)
        self.late_copies = [0, 0]
        self._run_seen: dict[tuple[str, int], float] = {}  # (stage, task) -> first seen running
        # GB each task asks of its worker (DaskExecutor runs as many at once as fit its memory);
        # None: a whole worker, one task at a time (prep, and stages without an estimate)
        self.task_gb: float | None = None
        # GB a task of `rows` rows asks (DaskExecutor's MEMORY), when tasks differ: else task_gb
        self.task_gb_of = None
        self.extra_eta: float | None = None  # seconds of work no stage holds yet (CG steps to come)
        # show a stage's times as "calibrating" until this share of its tasks is done (or
        # SETTLE_MAX_S has passed): the first tasks back are the quick ones, so the early
        # rate runs high (fpp_eng3 m6: 316M rows/s at 0.4%, 7M from 15%). Off (0) by
        # default; a fit's CG steps are stages too, added with settle=False so they keep it.
        self.settle_frac = 0.0
        # stages not added yet follow, whose times are unknown (the singleton passes until one
        # drops nothing, then the rounds): no total is shown, nor a stage count (cellxgene H:L3
        # singletons7 said "7/7" and 'all left' 2:28 for that pass alone)
        self.more = False
        # quiet: no printed row at a new stage, a stage's end or every LOG_PCT%, only the live
        # line, plus a row on the heartbeat or when workers are waited for (or no longer): a
        # fit inside another (fit_glm's iterations: 22 of them printed 3,000 lines, OSCER
        # 36487273), whose caller logs a line a step
        self.quiet = False
        self.run_id = next(_RUN_IDS)  # tells one fit from the next in PASSES

    # --- bookkeeping -----------------------------------------------------
    def add_stage(
        self, name: str, rows: dict[int, int], before: str | None = None, title: str | None = None,
        settle: bool = True,
    ):
        self.stages[name] = StageProgress(name, dict(rows), title=title, settle=settle)
        self.order.insert(self.order.index(before) if before in self.order else len(self.order), name)
        self.running[name] = set()

    def start(self, name: str):
        self.stages[name].started = time.time()
        if self.quiet and self._printed is not None:
            # quiet: the heartbeat counts from the stage's start, so a short pass after a long
            # silence (fit_glm's step control, 40 s after a 10-min iteration, BYZ 37164698)
            # prints no header and 'calibrating' row; the caller's own lines filled the gap
            self._printed = dict(self._printed, t=self.stages[name].started)

    def finish(self, name: str, log: bool = True):
        self.stages[name].finished = time.time()
        self.tick(force=log)

    def task_done(self, stage: str, tid: int, seconds: float, timing: dict | None = None):
        self.stages[stage].done[tid] = seconds
        self.stages[stage].done_at[tid] = time.time()
        self.running[stage].discard(tid)
        # the prior only describes a fit's round 2 relative to its round 1; prep
        # stages (scan, encode, split, merge) have unrelated costs and wait for
        # their own measured rate
        if stage == "round1" and timing and self.stage2_prior_frac is None:
            tot = timing.get("total", 0) or 1e-9
            # round 2 reads the cache (~ cost of writing it) and forms the
            # meat (~ one to two cross-products per vcov type).
            if self.round2_recomputes:
                # round 2 redoes round 1 (minus any cache write) and then forms
                # residuals and scores. Measured 0.3x-1.8x round 1 (faster at
                # scale on OSCER, where round 1 pays cold reads), so assume 1x
                # and let the measured rate take over after the first tasks.
                frac = (tot - timing.get("write", 0)) / tot
            else:
                frac = (timing.get("write", 0) + 1.5 * timing.get("crossprod", 0)) / tot
            self.stage2_prior_frac = float(min(max(frac, 0.05), 3.0))
        self.tick()

    def set_slots(self, slots: int, max_slots: int | None = None, parked: int = 0):
        """Workers the pass runs on, the most the fit expects, and connected workers it leaves
        parked (over the IO ceiling: they wait for the stages that gain from them)."""
        self.slots = max(int(slots), 0)
        self.max_slots = max_slots
        self.parked = max(int(parked), 0)

    # --- estimates -------------------------------------------------------
    def _stage_eta(self, st: StageProgress, rate: float | None, slots: int):
        if rate is None:
            return None, None
        pending = [r for k, r in st.rows.items() if k not in st.done]
        if not pending:
            return 0.0, 0.0
        running = [st.rows[k] for k in self.running.get(st.name, ()) if k not in st.done]
        work = sum(pending) * rate - 0.5 * sum(running) * rate
        if slots <= 0:
            return float("inf"), max(pending) * rate
        return max(work / slots, max(pending) * rate * (0.5 if running else 1.0)), max(pending) * rate

    def snapshot(self) -> dict:
        now = time.time()
        stages = []
        total_eta = 0.0
        total_known = True
        # round 2's prior is a share of round 1's rate (not the first stage's: singletons1)
        r1 = self.stages["round1"].rate() if "round1" in self.stages else None
        if r1 is None:  # round 1 came from a checkpoint: its rate as saved there
            r1 = self.round1_rate_prior
        kind_rate: dict[str, float] = {}  # the latest measured rate of each repeated pass type
        for name in self.order:
            st = self.stages[name]
            rate = st.rate()
            projected = False
            kind = stage_kind(name)
            if rate is None and name == "round2" and r1 is not None and self.stage2_prior_frac:
                rate, projected = r1 * self.stage2_prior_frac, True
            elif rate is None and kind in kind_rate:
                # a CG step or singleton pass starts at the last one's rate: they cost the same
                # per row (36513846 showed every CG step's first row as 'calibrating')
                rate, projected = kind_rate[kind], True
            elif rate is not None and kind != name:
                kind_rate[kind] = rate
            # a finished stage shows its average: the recent window then holds only the last,
            # slow tasks (36563673: residuals + SEs ended at '6.91M' after running at 26M)
            if st.finished:
                span = st.finished - (st.started or st.finished)
                thr = st.total_rows / span if span > 0 else None
            else:
                thr = st.throughput(now)
            if st.finished:
                eta = 0.0
            else:
                eta, _ = self._stage_eta(st, rate, self.slots)
                if thr and eta is not None and np.isfinite(eta):  # the slower of the two
                    eta = max(eta, (st.total_rows - st.done_rows) / thr)
            band = None
            b = st.rate_band()
            if b is not None and not st.finished and eta is not None and rate:
                band = [eta * b[0] / rate, eta * b[1] / rate]
            eta_max = None
            if self.max_slots and self.max_slots > self.slots and rate and not st.finished:
                eta_max, _ = self._stage_eta(st, rate, self.max_slots)
            if eta is None or not np.isfinite(eta):  # no rate yet, or no workers connected
                total_known = False
            else:
                total_eta += eta
            stages.append(
                {
                    "stage": name,
                    "tasks_done": len(st.done),
                    "tasks": len(st.rows),
                    "rows_done": st.done_rows,
                    "rows": st.total_rows,
                    "pct_rows": round(100 * st.done_rows / max(st.total_rows, 1), 1),
                    "rows_per_sec_per_worker": (1 / rate) if rate else None,
                    "rows_per_sec": thr,  # achieved (StageProgress.throughput), None early on
                    "rate_projected": projected,
                    "eta_seconds": eta,
                    "eta_band_seconds": band,
                    "eta_seconds_at_max_workers": eta_max,
                    # a finished stage's own time, not the time since it started
                    "elapsed_seconds": ((st.finished or now) - st.started) if st.started else 0,
                    "finished": bool(st.finished),
                    "started": st.started is not None,
                    "title": st.title,
                    "settling": bool(
                        not st.finished
                        and st.settle
                        and not projected
                        and len(st.done) < self.settle_frac * len(st.rows)
                        and (now - (st.started or now)) < SETTLE_MAX_S
                    ),
                }
            )
        if self.extra_eta is not None:
            total_eta += self.extra_eta
        if self.more:
            total_known = False
        return {
            "label": self.label,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": now - self.t0,
            "workers": self.slots,
            "max_workers": self.max_slots,
            "parked": self.parked,
            "stages": stages,
            "eta_total_seconds": total_eta if total_known else None,
            "finish_time": _clock(now + total_eta) if total_known else None,
            "more_stages": bool(self.more),
            "note": "  ".join(x for x in (self.note, self._tail_note(now)) if x),
            "note_cols": [list(c) for c in self.note_cols],
            "mark": self.mark,
        }

    def _tail_note(self, now: float) -> str:
        """The last tasks of a pass, when they run far longer than its others: 'slow: shard 73
        running since 20:42 (median task 0:07:05)'. BYZ 37164698's IRLS iteration 1 sat at
        154-157/158 for an hour with 0.00M rows/s and nothing saying why (shard 73: 5,792 s,
        median 425 s). The start clock, not the time running, so the note (which prints a row
        when it changes) changes only when the set of slow tasks does."""
        name = next((n for n in self.order if self.stages[n].started and not self.stages[n].finished), None)
        if name is None:
            return ""
        st = self.stages[name]
        run = [k for k in self.running.get(name, ()) if k not in st.done]
        for k in run:
            self._run_seen.setdefault((name, k), now)
        left = len(st.rows) - len(st.done)
        if not run or left > TAIL_TASKS or len(st.done) < 3:
            return ""
        med = float(np.median(list(st.done.values())))
        slow = sorted((self._run_seen[(name, k)], k) for k in run
                      if now - self._run_seen[(name, k)] > max(TAIL_FACTOR * med, TAIL_MIN_S))  # fmt: skip
        if not slow:
            return ""
        what = ", ".join(f"shard {k} running since {time.strftime('%H:%M', time.localtime(t))}" for t, k in slow)
        return f"slow: {what} (median task {fmt_td(med)})"

    def line(self, snap: dict) -> str:
        return status_line(snap)

    def tick(self, force: bool = False):
        now = time.time()
        if not force and now - self._last < self.every:
            return
        self._last = now
        snap = self.snapshot()
        global WORK_LEFT
        # stages still to be added: None, which the cluster counts as work to come (the last
        # known total, one singleton pass's, let workers go). A stage with no rate yet (a few
        # seconds at its start) keeps the last total, so replacements do not flicker
        tot = snap["eta_total_seconds"]
        if tot is not None:
            WORK_LEFT = (now, float(tot))
        elif snap["more_stages"]:
            WORK_LEFT = (now, None)
        self._publish_passes(snap, now)
        self._report(snap, now, force)
        rows_all = sum(st.total_rows for st in self.stages.values())
        done_all = sum(st.done_rows for st in self.stages.values())
        self.history.append(
            {
                "t": now - self.t0,
                "workers": self.slots,
                "parked": self.parked,
                "frac_done": done_all / max(rows_all, 1),
                "eta_total": snap["eta_total_seconds"],
            }
        )
        if self.workdir:
            self.workdir.mkdir(parents=True, exist_ok=True)
            with open(self.workdir / "history.jsonl", "a") as fh:
                fh.write(json.dumps(self.history[-1]) + "\n")
            self.workdir.mkdir(parents=True, exist_ok=True)
            p = self.workdir / "status.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=1, default=float))
            os.replace(tmp, p)

    def _publish_passes(self, snap: dict, now: float):
        """Rows and tasks done so far by pass type, the current pass type and its tasks not yet
        running, for the cluster's IO ceiling (cluster.PoolCeiling)."""
        global PASSES
        kinds: dict[str, tuple[int, int]] = {}
        for st in self.stages.values():
            r, t = kinds.get(stage_kind(st.name), (0, 0))
            kinds[stage_kind(st.name)] = (r + st.done_rows, t + len(st.done))
        cur = None
        queued = 0
        if snap["stages"]:
            name = snap["stages"][_current(snap["stages"])]["stage"]
            st = self.stages[name]
            cur = stage_kind(name)
            if st.started is not None and not st.finished:
                queued = len(st.rows) - len(st.done) - len(self.running.get(name, set()) - set(st.done))
        PASSES = {"t": now, "run": self.run_id, "kinds": kinds, "stage": cur, "queued": max(queued, 0)}

    def _milestone(self, snap: dict, now: float) -> dict:
        return milestone(snap, now)

    def _report(self, snap: dict, now: float, force: bool):
        if self.verbosity <= 0:
            return
        if self.verbosity >= 2:
            self._log_line(snap)
            return
        m, last = self._milestone(snap, now), self._printed
        if self.quiet:
            if last is None:
                self._printed = last = m  # the start: shown on the live line only
            waiting = (m["state"] == "waiting") != (last["state"] == "waiting")
            due = waiting or now - last["t"] >= HEARTBEAT_S
        else:
            due = force or milestone_due(m, last, now)
        if due:
            # the note (CG step, residual, tolerance) on every line, not once a stage: a CG step
            # runs for hours, and `tail` shows only the last lines (cellxgene H:L3, Ted)
            self._log_line(snap)
            self._printed = m
            return
        out = _live_target()
        if out is not None:
            _draw_live(out, self.line(snap))

    def _log_line(self, snap: dict):
        global _LINES
        _LINES += 1
        hdr = status_header(snap)
        # the header again at each new stage (CG steps are one), as one-off lines such as the
        # solver's choice come between stages (Ted 2026-12-01)
        key = stage_kind(milestone(snap, 0.0)["stage"])  # singleton passes share one too
        new_stage = key != getattr(self, "_header_stage", None)
        self._header_stage = key
        if self._header(hdr) or new_stage:
            if new_stage:
                self._header.restart(hdr)
            # one record: a two-line header's second line goes under the first, no timestamp
            log.info(hdr, extra={"dfeols_run": self.label, "dfeols_indent": True})
        log.info(self.line(snap), extra={"dfeols_run": self.label})


_LINES = 0  # progress rows logged in this process: fit_glm repeats its table header after any


def lines_logged() -> int:
    return _LINES


def _current(stages: list[dict]) -> int:
    """The stage a line describes: the first unfinished one, unless it has not started and
    one before it has finished, which is then still the latest news. Between two CG steps the
    next step is not added yet and round 2 is next (H:L3 showed "14/14 round2 0/27011 ...
    0:30:12" for the minute the coordinator took between steps)."""
    i = next((k for k, s in enumerate(stages) if not s["finished"]), len(stages) - 1)
    if i > 0 and not stages[i]["finished"] and not stages[i].get("started", True):
        return i - 1
    return i


def plan_text(head: str, items: list) -> str:
    """A model fit's plan for the log, before its first stage: '<head>: plan' and a bullet
    per item; an item is a string or (string, [sub-items]) (Ted 2026-11-28: the same plan for
    every model fit, so each progress row's stage names something already said)."""
    out = [f"{head}: plan" if head else "plan"]  # no head: under a fit's banner

    def add(its, depth):
        for it in its:
            text, sub = (it, None) if isinstance(it, str) else it
            out.append("  " * (depth + 1) + "- " + text)
            if sub:
                add(sub, depth + 1)

    add([i for i in items if i], 0)
    return "\n".join(out)


def banner(label: str, text: str) -> str:
    """A fit's first line: '── <label>: <formula>' (Ted 2026-12-22: one design for every
    fit; the label names the fit, so the lines under it need no prefix)."""
    return f"── {label}: {text}"


def done_text(label: str, res, seconds: float, extra: str = "") -> str:
    """A fit's last line: 'done <label>: rta 0.0421803 (0.0283215); N 188,233,456; 1:17:38'.
    Up to three coefficients of the first outcome with their default SEs, else a count."""
    bits = []
    try:
        y = next(iter(res.outcomes))
        b = np.asarray(res.outcomes[y]["coef"], float)
        V = np.asarray(res.outcomes[y]["vcov"][res.vcov_default][0], float)
        names = list(res.coefnames)
        if 0 < len(names) <= 3:
            se = np.sqrt(np.clip(np.diag(V), 0, None))
            bits.append(", ".join(f"{n} {bi:.7g} ({si:.7g})" for n, bi, si in zip(names, b, se)))
        elif names:
            bits.append(plural(len(names), "coefficient"))
    except Exception:  # a summary; never fails the fit
        pass
    if getattr(res, "N", None) is not None:
        bits.append(f"N {int(res.N):,}")
    bits.append(fmt_td(seconds) + extra)
    return f"done {label}: " + "; ".join(bits)


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def milestone(snap: dict, now: float) -> dict:
    """What decides whether verbosity 1 logs a line: the current stage, its state (waiting
    for workers, calibrating, running), the share of its rows done and the note. Also used by
    the session client to choose between a printed line and the live line."""
    stages = snap["stages"]
    cur = stages[_current(stages)]
    eta = cur["eta_seconds"]
    if snap["workers"] == 0 and not cur["finished"]:
        state = "waiting"
    elif eta is None or not np.isfinite(eta) or cur.get("settling"):
        # settling shows 'calibrating' too: one row for it, not a second when a rate appears
        state = "calibrating"
    else:
        state = "running"
    mark = snap.get("mark")
    return {
        # a CG step is a short pass and there may be hundreds: the steps are one stage for
        # printed rows, which come when the residual reaches a new power of ten (Progress.mark)
        "stage": "cg" if stage_kind(cur["stage"]) == "cg" else cur["stage"],
        "step": cur["stage"],  # the CG step itself: a row per step once MIN_GAP_S has passed
        "state": state,
        "pct": float(cur["pct_rows"]),
        "note": mark if mark is not None else (snap.get("note") or ""),
        "known": snap.get("eta_total_seconds") is not None,
        "t": now,
    }


def milestone_due(m: dict, last: dict | None, now: float) -> bool:
    """A printed line is due: the first, a new stage, state or note, LOG_PCT% more of the
    stage's rows since the last line (once MIN_GAP_S has passed), a new CG step (once
    MIN_GAP_S has passed), or HEARTBEAT_S seconds since it."""
    since = now - last["t"] if last is not None else 0.0
    return (
        last is None
        or any(m[k] != last.get(k) for k in ("stage", "state", "note"))
        # the CG steps left are first estimated (step 3): the first total time left
        or (m["stage"] == "cg" and m.get("known") and not last.get("known"))
        or (m["stage"] != "cg" and m["pct"] - last["pct"] >= LOG_PCT and since >= MIN_GAP_S)
        # steps of a minute or more get a row each, short ones about a row a minute (Ted
        # 2026-12-01: a 30-step solve of 65 s steps showed a row every 2 to 6 minutes)
        or (m["stage"] == "cg" and m.get("step") != last.get("step") and since >= MIN_GAP_S)
        or since >= HEARTBEAT_S  # all count from the last line printed: whichever comes first
    )


# (time.time(), seconds of known work left) from the latest status line of any run in this
# process: the coordinator's cluster reads it to decide whether a retiring worker needs a
# replacement (cluster._replace_ahead)
WORK_LEFT: tuple[float, float | None] | None = None

# from the latest status tick of any run in this process (Progress._publish_passes): "t"
# (time.time()), "run" (Progress.run_id), "kinds" ({pass type: (rows done, tasks done)}),
# "stage" (the current pass type) and "queued" (its tasks not yet running). The cluster's IO
# ceiling turns it into rows/s by pass type (cluster.PoolCeiling)
PASSES: dict | None = None
_RUN_IDS = itertools.count(1)


def stage_kind(name: str) -> str:
    """A stage's pass type: CG steps (cg1, cg2, ...) and singleton passes share one each, as
    their rows cost the same; every other stage is its own."""
    m = re.fullmatch(r"(cg|singletons)\d+", name)
    return m.group(1) if m else name


HEADER_EVERY = 20  # the column header repeats every this many status lines
STAGE_WIDTH = 16  # the stage column's least width, so a run's rows line up as stages are added


def _columns(snap: dict) -> list[tuple[str, str, str]]:
    """(header, value, align) per column of a status line. Widths depend only on what is fixed
    for a run (label, stage names, shard counts, max workers), so successive lines line up."""
    stages = snap["stages"]
    i = _current(stages)
    cur = stages[i]
    # no 'k/n' stage count: CG steps are added as they run, so n kept changing (and the
    # column's width with it; 36513846 showed '8/9 FE solve step 4' with 57 steps to go)
    wname = max([STAGE_WIDTH] + [len(s.get("title") or s["stage"]) for s in stages])
    wn = len(str(max(s["tasks"] for s in stages)))
    mx = snap.get("max_workers")
    ww = len(str(mx or snap["workers"]))
    rps = cur["rows_per_sec_per_worker"]
    eta = cur["eta_seconds"]
    if snap["workers"] == 0 and not cur["finished"]:
        stage_left = "waiting for workers"
    elif eta is None or not np.isfinite(eta) or cur.get("settling"):
        stage_left = "calibrating"
    else:
        stage_left = fmt_td(eta)
    # one layout for every fit (Ted 2026-12-22: "one design for both. less prose"): the fit's
    # banner names it, so no run column; an IRLS step's passes say their iteration ("it3 ...")
    it = re.search(r":(it(?:ir)?\d+)$", snap.get("label") or "")
    title = cur.get("title") or cur["stage"]
    if it:
        title = f"{it.group(1)} {title}"
        wname += len(it.group(1)) + 1
    finish = None if cur.get("settling") else snap.get("finish_time")
    cols = [
        ("stage", f"{title:<{wname}}", "<"),
        ("shards", f"{cur['tasks_done']:>{wn}}/{cur['tasks']:<{wn}}", ">"),
        ("rows", f"{float(cur['pct_rows']):.1f}%", ">"),
    ]
    # a parked pass (DaskExecutor parking) runs on some workers and leaves the other connected
    # ones idle: then the column reads active/requested/parked (Ted 2027-01-02), else as before
    # (the header prints again when it changes)
    pk = snap.get("parked") or 0
    if pk:  # 'workers' on the header's top line, over 'act/req/prk'
        cols.append(("act/req/prk", f"{snap['workers']:>{ww}}/{mx or '-'}/{pk}", ">", "workers"))
    else:
        cols.append(("workers", f"{snap['workers']:>{ww}}/{mx}" if mx else f"{snap['workers']}", ">"))
    cols += [
        ("rows/s", "-" if cur.get("settling") else _rows_per_sec(cur, snap["workers"]), ">"),
        ("left", stage_left, ">"),
        # the whole fit's finish clock, once every stage's time is known (blank before)
        ("done at", finish or "", ">"),
    ]
    return cols


def _rows_per_sec(cur: dict, workers: int) -> str:
    """Achieved rows a second once known, else the tasks' own rate times the workers."""
    thr, rps = cur.get("rows_per_sec"), cur["rows_per_sec_per_worker"]
    if thr is not None:
        return f"{thr / 1e6:.2f}M"
    return f"{rps * max(workers, 1) / 1e6:.2f}M" if rps else "-"


_WIDTH = {"rows": 6, "rows/s": 7, "left": 11, "done at": 7}


def _render(snap: dict, header: bool) -> str:
    """A status row, or its header: one line, or two when a column has a group name for the
    top line (workers over act/req/prk, residual over its tolerance). Columns are (label,
    value, align[, group])."""
    cols = _columns(snap)
    extra = [(lab, val, ">", grp) for grp, lab, val in snap.get("note_cols") or []]
    if (extra or (not header and snap.get("note"))) and not cols[-1][1]:
        cols = cols[:-1]  # a blank 'done at' would only widen the gap before what follows
    top, out = [], []
    for c in cols + extra:
        h, v, al = c[:3]
        g = c[3] if len(c) > 3 else ""
        w = max(len(h), len(g), _WIDTH.get(h, 0), 0 if h == "left" and not g else len(v))
        if not header and h == "left" and len(v) > w:  # "waiting for workers": no times
            out.append(v)
            break
        out.append(f"{(h if header else v):{al}{w}}")
        top.append(f"{g:>{w}}")
    line = "  ".join(out)
    if not header and snap.get("note"):  # free text (a pass's slow last tasks, fit_glm's)
        line += f"  {snap['note']}"
    line = line.rstrip()
    if header and any(t.strip() for t in top):
        line = "  ".join(top).rstrip() + "\n" + line
    return line


def status_line(snap: dict) -> str:
    """One log line from a status snapshot (Progress.snapshot, or a status.json read back):
    run, stage k of n, shards done, % rows, workers, throughput, time left in the stage and
    overall, finish clock. Columns are padded so lines of a run line up under status_header.
    The ETA band and elapsed time stay in status.json (the log's timestamps give elapsed)."""
    return _render(snap, header=False)


def status_header(snap: dict) -> str:
    """The column names, aligned with status_line for the same run."""
    return _render(snap, header=True)


class HeaderEvery:
    """Says when to repeat the column header: at the first line, every HEADER_EVERY lines,
    and when the columns change width (a new stage with a longer name)."""

    def __init__(self, every: int = HEADER_EVERY):
        self.every, self.n, self.last = every, 0, None

    def restart(self, header: str) -> None:
        """The header was just printed for another reason: count from it."""
        self.n, self.last = 1, header

    def __call__(self, header: str) -> bool:
        due = self.n % self.every == 0 or header != self.last
        self.n = 1 if header != self.last else self.n + 1
        self.last = header
        return due
