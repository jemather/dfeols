# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Event-study regressions under staggered adoption, as one fit plus aggregation.

    r = dfeols.sunab(ds, "y ~ x | unit + year", cohort="first_treated", period="year", cluster="unit")
    r = dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="first_treated", period="year",
                          cluster="unit", window=(-5, 5))

`sunab` is Sun and Abraham's (2021) interaction-weighted estimator, as fixest's `sunab()`: the
regression has one dummy per cohort and relative period (period - cohort), and each relative
period's effect is the average of its cohorts' coefficients, weighted by their rows in the
estimation sample (their summed weights, with `weights=`). `eventstudy` is the two-way FE
event study that Stata's `eventdd` runs: one dummy per relative period, shared by the cohorts.

Both are an ordinary `fit` with a cell column made when a shard is read (`Plan.factor`), so
every FE path, cluster and weight option of `fit` applies. One pass before the fit lists the
(cohort, period) pairs in the data, from which the never-treated and always-treated cohorts and
the cells follow, as fixest finds them:

- a cohort whose value is not one of the periods is never treated;
- a cohort seen only before its treatment is never treated in the data: a control;
- a cohort seen only from its treatment on is always treated: `sunab` drops its rows (they
  identify no cohort effect), `eventstudy` keeps them;
- the reference periods (`ref_p`, default -1) and reference cohorts (`ref_c`) get no dummy.

The aggregation weights are the cells' weighted row counts on the estimation sample, which
round 1 already sums (each raw column's sum). They are taken as fixed, as in fixest: the
aggregate's variance is s'Vs for shares s.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time as _time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from .estimate import fit
from .executors import SerialExecutor
from .formula import intercept_written, parse
from .prep import Dataset
from .progress import Progress
from .results import Result

log = logging.getLogger("dfeols")

CELL = "__event"  # the cell column's name (Plan.factor)
CELLS_FILE = "cells.json"  # the fit before aggregation, with the cells' names


def _pairs_task(paths: list[str], cohort: str, period: str, subset: str | None) -> dict:
    t = _time.perf_counter()
    lf = pl.scan_parquet(paths)
    if subset:
        from .expr import condition

        lf = lf.filter(condition(subset))
    df = lf.select(cohort, period).drop_nulls().group_by(cohort, period).len("__n").collect(engine="streaming")
    for c in (cohort, period):
        if not df.schema[c].is_integer():
            if not df.schema[c].is_float() or not (df[c] == df[c].round()).all():
                raise TypeError(f"{c!r} must hold whole numbers (it is {df.schema[c]})")
    df = df.cast(pl.Int64)
    return {
        "pairs": list(zip(df[cohort].to_list(), df[period].to_list(), df["__n"].to_list())),
        "timing": {"total": _time.perf_counter() - t},
    }


def cohort_periods(ds: Dataset, cohort: str, period: str, executor=None, subset: str | None = None) -> dict:
    """The (cohort, period) pairs in the dataset and their rows (both not null, in `subset`):
    one pass over the shards, as tasks over batches of them."""
    executor = executor or SerialExecutor()
    n_tasks = max(1, min(len(ds.shards), 4 * int(getattr(executor, "max_workers", None) or 1)))
    groups: list[list[dict]] = [[] for _ in range(n_tasks)]
    for i, s in enumerate(ds.shards):
        groups[i % n_tasks].append(s)
    tasks = [
        (i, max(sum(s["rows"] for s in g), 1), ([p for s in g for p in ds.shard_paths(s)], cohort, period, subset))
        for i, g in enumerate(groups)
        if g
    ]
    found: dict = {}
    seen: set = set()

    def on_result(tid, r):
        if tid not in seen:
            seen.add(tid)
            for c, p, n in r["pairs"]:
                found[(c, p)] = found.get((c, p), 0) + n

    prog = Progress(None, label="cohorts", every=60)
    prog.add_stage("cohorts", {tid: rows for tid, rows, _ in tasks})
    prog.start("cohorts")
    executor.run(_pairs_task, tasks, on_result, prog, "cohorts")
    prog.finish("cohorts")
    return dict(sorted(found.items()))


def design(pairs: list, ref_p=-1, ref_c=None, *, pooled: bool = False, window=None) -> dict:
    """The cells of an event-study design from the data's (cohort, period) pairs.

    Returns `rel` (the relative periods with a dummy), `cells` ((cohort, relative period,
    dummy) triples, dummies numbered from 1), `labels` (per dummy: (relative period, cohort),
    cohort None when `pooled`), and the `never`, `always` and `reference` cohorts.
    """
    periods = {p for _, p in pairs}
    cohorts = sorted({c for c, _ in pairs})
    outside = set(cohorts) - periods  # never treated by its value (e.g. 0 or 9999)
    if len(outside) == len(cohorts):
        raise ValueError(
            "the cohort is expected to be each unit's first treated period, but no cohort value is among the periods"
        )
    rels: dict = {c: sorted({p - c for c_, p in pairs if c_ == c}) for c in cohorts if c not in outside}
    # seen only before its treatment: a control in sunab (as fixest); in the pooled event study
    # its rows are leads like any other cohort's
    never = sorted(outside | (set() if pooled else {c for c, r in rels.items() if r[-1] < 0}))
    always = sorted(c for c, r in rels.items() if r[0] >= 0)
    # fixest's .F and .L: the first and last relative period, never-treated rows counting as -1
    all_rel = [r for c, rr in rels.items() for r in rr] + ([-1] if outside else [])
    first, last = min(all_rel), max(all_rel)
    refs_p = [ref_p] if isinstance(ref_p, (int, str)) else list(ref_p)
    refs_p = [first if r == ".F" else last if r == ".L" else int(r) for r in refs_p]
    refs_c = [] if ref_c is None else [ref_c] if isinstance(ref_c, int) else [int(c) for c in ref_c]
    unknown = sorted(set(refs_c) - set(cohorts))
    if unknown:
        raise ValueError(f"ref_c: no such cohort in the data: {unknown}")
    lo, hi = window if window is not None else (None, None)
    if window is not None and not (lo < 0 <= hi):
        raise ValueError(f"window=({lo}, {hi}): the first must be negative and the second 0 or more")

    def binned(r):
        return r if window is None else min(max(r, lo), hi)

    skip = set(never) | set(refs_c) | (set() if pooled else set(always))
    raw = sorted(
        (binned(r), c, r) for c, rr in rels.items() if c not in skip for r in rr if binned(r) not in refs_p
    )
    labels: list = []
    index: dict = {}
    cells = []
    for b, c, r in raw:
        key = (b, None) if pooled else (b, c)
        if key not in index:
            labels.append(key)
            index[key] = len(labels)
        cells.append((c, r, index[key]))
    if not labels:
        raise ValueError("no event-time dummy is left: every cohort or relative period is a reference")
    return {
        "cells": cells,
        "labels": labels,
        "rel": sorted({b for b, _ in labels}),
        "never": never,
        "always": always,
        "reference": {"periods": refs_p, "cohorts": refs_c},
        "first": first,
        "last": last,
    }


def _inner_formula(formula: str) -> str:
    """`formula` with the cell dummies as its last regressor."""
    lhs, rhs = formula.split("~", 1)
    parts = rhs.split("|")
    term = f"i({CELL}, ref=0)"
    head = parts[0].strip()
    if intercept_written(head):
        parts[0] = f" {term} " if head == "1" else f" {term} + 0 "
    else:
        parts[0] = f" {head} + {term} "
    return f"{lhs.strip()} ~" + "|".join(parts)


def _name(period: str, rel, cohort=None) -> str:
    return f"{period}::{rel}" + (f":cohort::{cohort}" if cohort is not None else "")


def _term_row(period: str, cohort_var: str, rel, cohort, refs_p) -> dict:
    fac = {"variable": period, "level": str(rel)}
    if refs_p:
        fac["reference"] = str(refs_p[0])
    factors = [fac] + ([{"variable": cohort_var, "level": str(cohort)}] if cohort is not None else [])
    name = _name(period, rel, cohort)
    return {"term": name, "canonical": {"name": name, "factors": factors}}


def _event_fit(kind, ds, formula, cohort, period, *, ref_p, ref_c, window, executor, workdir, label,
               record, record_kw, fit_kw) -> Result:  # fmt: skip
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    t_start = _time.time()
    f = parse(formula)
    if f.iv:
        raise NotImplementedError(f"{kind}: no IV part")
    for c in (cohort, period):
        if c not in ds.columns:
            raise KeyError(f"{kind}: {c!r} is not in the dataset")
    subset = fit_kw.get("subset")
    pooled = kind == "eventstudy"
    counts = cohort_periods(ds, cohort, period, executor, subset)
    if not counts:
        raise ValueError(f"{kind}: no row has both {cohort!r} and {period!r}")
    d = design(sorted(counts), ref_p, ref_c, pooled=pooled, window=window)
    by_cohort: dict = {}
    for (c, _), n in counts.items():
        by_cohort[c] = by_cohort.get(c, 0) + n
    drop = [] if pooled else d["always"]
    fac = {"name": CELL, "cohort": cohort, "period": period, "cells": d["cells"], "n": len(d["labels"]), "drop": drop}
    inner = _inner_formula(formula)
    key = hashlib.sha1(repr((kind, inner, cohort, period, sorted(fac.items()), sorted(
        (k, repr(v)) for k, v in fit_kw.items() if k in ("cluster", "weights", "subset", "drop_singletons", "vcov")
    ))).encode()).hexdigest()[:12]  # fmt: skip
    label = label or f"{kind}-{key}"
    wd = Path(workdir) if workdir else ds.root / "runs" / f"{kind}-{key}"
    wd.mkdir(parents=True, exist_ok=True)
    log.info("%s %s: %s cohorts with event-time dummies (%s never treated%s), relative periods %s to %s, %s dummies",
             kind, label, len({c for c, _, _ in d["cells"]}), len(d["never"]),
             f", {len(drop)} always treated and dropped" if drop else "", d["rel"][0], d["rel"][-1],
             f"{len(d['labels']):,}")  # fmt: skip

    internals: dict = {}
    r = fit(ds, inner, executor=executor, workdir=str(wd / "fit"), label=label, record=False,
            _factor=fac, _internals=internals, **fit_kw)  # fmt: skip

    # the cells' names, and each one's weighted rows in the estimation sample
    plan = internals["plan"]
    s1 = np.asarray(internals["raw_s1"])[: len(plan.colnames)]
    weight = dict(zip(plan.colnames, s1.tolist()))
    w2 = np.asarray(internals["factor_w2"], np.float64)  # each dummy's sum of w^2
    refs_p = d["reference"]["periods"]
    rename, rows = {}, {}
    for i, (rel, c) in enumerate(d["labels"], start=1):
        old = f"{CELL}::{i}"
        rename[old] = _name(period, rel, c)
        rows[rename[old]] = _term_row(period, cohort, rel, c, refs_p)
    terms = [rows[rename[t["term"]]] if t["term"] in rename else t for t in r.terms]
    info = {
        "kind": kind,
        "cohort": cohort,
        "period": period,
        "ref_p": refs_p,
        "ref_c": d["reference"]["cohorts"],
        "window": list(window) if window is not None else None,
        "never_treated": d["never"],
        "always_treated": d["always"],
        "n_always_treated_dropped": int(internals.get("load", {}).get("always_treated", 0)),
        "relative_periods": [d["first"], d["last"]],
        # the data's rows with a cohort and a period (in subset=), before the sample's other drops
        "cohorts": [{"cohort": c, "n_rows": n, **({"never_treated": True} if c in d["never"] else {})}
                    for c, n in sorted(by_cohort.items())],
        "periods": sorted({p for _, p in counts}),
        # per dummy: its name, relative period, cohort and weighted rows in the sample
        "cells": [
            {"term": rename[f"{CELL}::{i}"], "event_time": rel, **({"cohort": c} if c is not None else {}),
             "weight": weight[f"{CELL}::{i}"], "weight2": float(w2[i])}
            for i, (rel, c) in enumerate(d["labels"], start=1)
        ],  # fmt: skip
        "fit_workdir": r.workdir,
    }
    n_always = info["n_always_treated_dropped"]
    sample = dict(r.run.get("sample") or {})
    if n_always:
        sample["dropped"] = {**(sample.get("dropped") or {}), "always_treated": n_always}
    args = [repr(formula.strip()), f"cohort={cohort!r}", f"period={period!r}"]
    args += [f"ref_p={ref_p!r}"] if ref_p != -1 else []
    args += [f"ref_c={ref_c!r}"] if ref_c is not None else []
    args += [f"window={tuple(window)!r}"] if window is not None else []
    args += [f"{k}={v!r}" for k, v in fit_kw.items() if k in ("cluster", "vcov", "weights", "subset", "drop_singletons")]
    cells = replace(
        r,
        formula=formula.strip(),
        coefnames=[rename.get(n, n) for n in r.coefnames],
        collinear=[rename.get(n, n) for n in r.collinear],
        terms=terms,
        workdir=str(wd),
        options={**r.options, "estimator": kind, "cohort": cohort, "period": period, "ref_p": refs_p,
                 "ref_c": d["reference"]["cohorts"], **({"window": list(window)} if window is not None else {})},
        run={**{k: v for k, v in r.run.items() if k != "factor_terms"}, "sample": sample,
             "n_regressors": len(r.coefnames), "call_args": args, "call": f"dfeols.{kind}(ds, {', '.join(args)})",
             "sunab" if not pooled else "eventstudy": info},
        seconds=_time.time() - t_start,
    )  # fmt: skip
    cells.save(wd / CELLS_FILE)
    return cells


def _share_cov(group: list) -> np.ndarray:
    """The covariance of a group's cell shares s_c = W_c / W, estimated as the coefficients of a
    regression of cohort dummies on the group's rows (eventstudyinteract's share regression,
    heteroskedasticity-robust): (Q_c [c = c'] - s_c Q_c' - s_c' Q_c + s_c s_c' Q) / W^2, with W_c
    and Q_c a cell's sums of w and w^2 and W, Q the group's. Unweighted: (diag(s) - s s') / n."""
    W = np.array([c["weight"] for c in group], float)
    Q = np.array([c["weight2"] for c in group], float)
    s = W / W.sum()
    C = np.diag(Q) - np.outer(s, Q) - np.outer(Q, s) + np.outer(s, s) * Q.sum()
    return C / W.sum() ** 2


def _aggregate(cells: Result, agg, share_variance: bool = False) -> Result:
    """The cohort x period result aggregated: 'period' (each relative period), 'att' (every
    period from 0 on) or 'cohort' (each cohort, over its periods from 0 on)."""
    info = cells.run["sunab"]
    if agg in (None, False, "none"):
        args = cells.run["call_args"] + ["agg=None"]
        return replace(cells, run={**cells.run, "call": f"dfeols.sunab(ds, {', '.join(args)})",
                                   "sunab": {**info, "agg": None}})  # fmt: skip
    if agg not in ("period", "att", "cohort"):
        raise ValueError(f"agg={agg!r}: one of 'period', 'att', 'cohort' or None")
    period = info["period"]
    pos = {n: i for i, n in enumerate(cells.coefnames)}
    kept = [c for c in info["cells"] if c["term"] in pos]
    cell_names = {c["term"] for c in info["cells"]}
    groups: dict = {}
    for c in kept:
        if agg == "period":
            g = (_name(period, c["event_time"]), c["event_time"])
        elif c["event_time"] < 0:
            continue
        elif agg == "att":
            g = ("ATT", None)
        else:
            g = (f"cohort::{c['cohort']}", None)
        groups.setdefault(g, []).append(c)
    if not groups:
        raise ValueError(f"agg={agg!r}: no cohort x period coefficient to aggregate")
    order = sorted(groups, key=lambda g: g[1]) if agg == "period" else sorted(
        groups, key=lambda g: int(g[0].split("::")[1]) if agg == "cohort" else 0)  # fmt: skip
    # rows of A: the model's other coefficients as they are, the aggregates where the cells began
    others = [n for n in cells.coefnames if n not in cell_names]
    first_cell = min(pos[c["term"]] for c in kept)
    before = [n for n in others if pos[n] < first_cell]
    after = [n for n in others if pos[n] > first_cell]
    names = before + [g[0] for g in order] + after
    A = np.zeros((len(names), len(cells.coefnames)))
    for i, n in enumerate(before + [None] * len(order) + after):
        if n is not None:
            A[i, pos[n]] = 1.0
    shares = {}
    for j, g in enumerate(order):
        w = np.array([c["weight"] for c in groups[g]], float)
        s = w / w.sum()
        shares[g[0]] = {c["term"]: float(x) for c, x in zip(groups[g], s)}
        A[len(before) + j, [pos[c["term"]] for c in groups[g]]] = s
    out = {}
    for y, o in cells.outcomes.items():
        b = np.asarray(o["coef"])
        extra = np.zeros((len(names), len(names)))
        if share_variance:  # the shares' own sampling variance; groups share no rows, so no covariance
            for j, g in enumerate(order):
                d = b[[pos[c["term"]] for c in groups[g]]]
                extra[len(before) + j, len(before) + j] = d @ _share_cov(groups[g]) @ d
        out[y] = {**o, "coef": A @ b,
                  "vcov": {t: (A @ np.asarray(V) @ A.T + extra, df) for t, (V, df) in o["vcov"].items()}}  # fmt: skip
    keep_terms = {t["term"]: t for t in cells.terms}
    refs_p = info["ref_p"]
    terms = []
    for n in names:
        if n in keep_terms:
            terms.append(keep_terms[n])
        elif agg == "period":
            rel = next(g[1] for g in order if g[0] == n)
            terms.append(_term_row(period, info["cohort"], rel, None, refs_p))
        elif agg == "att":
            terms.append({"term": n, "canonical": {"name": n, "factors": [{"variable": info["cohort"]}]}})
        else:
            fac = {"variable": info["cohort"], "level": n.split("::")[1]}
            terms.append({"term": n, "canonical": {"name": n, "factors": [fac]}})
    return replace(
        cells,
        coefnames=names,
        outcomes=out,
        terms=terms,
        options={**cells.options, "agg": agg, "share_variance": share_variance},
        run={**cells.run, "call": f"dfeols.sunab(ds, {', '.join(cells.run['call_args'] + [f'agg={agg!r}'] + (['share_variance=True'] if share_variance else []))})",
             "sunab": {**info, "agg": agg, "share_variance": share_variance, "shares": shares,
                       "cells_result": str(Path(cells.workdir) / CELLS_FILE)}},
    )  # fmt: skip


def sunab_aggregate(result: Result, agg="period", share_variance: bool | None = None) -> Result:
    """Another aggregation of a `dfeols.sunab` result, without refitting: 'period', 'att',
    'cohort', or None for the cohort x period coefficients. Reads the fit kept in the
    result's workdir (`cells.json`). `share_variance`: as `sunab`; default the result's own."""
    info = (result.run or {}).get("sunab")
    if not info:
        raise ValueError("not a dfeols.sunab result")
    if share_variance is None:
        share_variance = bool(info.get("share_variance"))
    return _aggregate(Result.load(Path(result.workdir) / CELLS_FILE), agg, share_variance)


def event_tests(result: Result, y: str | None = None, type: str | None = None) -> dict:
    """Joint tests that the leads (relative periods before 0) and the lags (0 and after) are
    zero, on a `dfeols.eventstudy` result or a `dfeols.sunab` result by period (eventdd's
    lead and lag tests; fixest's `wald(m, "year::-")`). Each is `Result.wald`'s dict, or None
    with no such coefficient."""
    info = (result.run or {}).get("sunab") or (result.run or {}).get("eventstudy")
    if not info or info.get("agg", "period") != "period":
        raise ValueError("event_tests: a dfeols.eventstudy result, or dfeols.sunab with agg='period'")
    rel = {_name(info["period"], e): e for e in {c["event_time"] for c in info["cells"]}}
    have = [n for n in result.coefnames if n in rel]
    leads = [n for n in have if rel[n] < 0]
    lags = [n for n in have if rel[n] >= 0]
    return {"leads": result.wald(leads, y=y, type=type) if leads else None,
            "lags": result.wald(lags, y=y, type=type) if lags else None}  # fmt: skip


def _finish(res: Result, kind: str, record, record_kw: dict, executor) -> Result:
    wd = Path(res.workdir)
    res.save(wd / "result.json")
    if record:
        from . import record as _record

        rpath = wd / "result.estrec.json" if record is True else Path(record)
        try:
            level = _record.record_level(record_kw.pop("record_level", None), executor)
            res.write_estimation(rpath, level=level, **record_kw)
            log.info("%s %s: record %s", kind, res.label, rpath)
        except Exception:  # the fit is done and saved; a record can be rewritten from result.json
            log.exception("%s %s: writing the estimation record failed", kind, res.label)
    return res


def sunab(
    ds: Dataset | str,
    formula: str,
    cohort: str,
    period: str,
    *,
    ref_p=-1,
    ref_c=None,
    agg: str | None = "period",
    share_variance: bool = False,
    executor=None,
    workdir: str | None = None,
    label: str | None = None,
    record: bool | str | os.PathLike = True,
    publication: dict | None = None,
    redact: bool = False,
    record_level: int | None = None,
    purpose: str | list[str] | None = None,
    **fit_kw,
) -> Result:
    """Sun and Abraham's (2021) event study, as fixest's `sunab(cohort, period)`.

    Parameters
    ----------
    ds : Dataset or str
        The prepared dataset (or its shard directory).
    formula : str
        The rest of the model, `"y ~ x | unit + year"` or `"y ~ 1 | unit + year"`: the cohort x
        relative-period dummies are added to its regressors. No IV part.
    cohort : str
        Each unit's first treated period, a whole number in the units of `period`. A never-
        treated unit holds a value that is not a period (0, 9999); a null drops the row.
    period : str
        The calendar period, a whole number.
    ref_p : int or list, default -1
        Relative periods left out as the reference. `".F"` and `".L"` are the first and last
        (with no never-treated cohort, fixest's advice is `ref_p=[".F", -1]`).
    ref_c : int or list, optional
        Cohorts used as controls besides the never treated (with none of those, usually the
        last-treated cohort).
    agg : {"period", "att", "cohort", None}
        What is reported: each relative period's effect (the default); one ATT, the average
        over the periods from 0 on; each cohort's ATT; or None for every cohort x period
        coefficient. `dfeols.sunab_aggregate` gives another one without refitting.
    share_variance : bool, default False
        Add the cohort shares' sampling variance to each aggregate's variance, as Stata's
        `eventstudyinteract` (Sun's own) does: d' Cov(s) d with d the group's cell coefficients
        and Cov(s) the shares' heteroskedasticity-robust covariance. Default False: the shares
        are taken as fixed, as fixest. The rows behind the shares are the estimation sample's
        (Stata's are before reghdfe drops singletons).
    executor, workdir, label
        As `fit`. The workdir holds the regression (`fit/`), its result under the cells'
        names (`cells.json`), `result.json` and the record.
    record, publication, redact, record_level, purpose
        As `fit`.
    **fit_kw
        `fit`'s other arguments: `cluster`, `vcov`, `weights`, `subset`, `drop_singletons`,
        `crossing_fe`, ...

    Returns
    -------
    Result
        The aggregated coefficients (and the formula's other regressors), with every vcov type
        of the fit; `run["sunab"]` has the cells, their weights and shares, and the never- and
        always-treated cohorts.
    """
    if "cells" in fit_kw or "predict" in fit_kw:
        raise NotImplementedError("sunab: not with cells= or predict=")
    record_kw = dict(publication=publication, redact=redact, record_level=record_level, purpose=purpose)
    cells = _event_fit("sunab", ds, formula, cohort, period, ref_p=ref_p, ref_c=ref_c, window=None,
                       executor=executor, workdir=workdir, label=label, record=record, record_kw=record_kw,
                       fit_kw=fit_kw)  # fmt: skip
    return _finish(_aggregate(cells, agg, share_variance), "sunab", record, record_kw, executor or SerialExecutor())


def eventstudy(
    ds: Dataset | str,
    formula: str,
    cohort: str,
    period: str,
    *,
    ref_p=-1,
    window: tuple[int, int] | None = None,
    executor=None,
    workdir: str | None = None,
    label: str | None = None,
    record: bool | str | os.PathLike = True,
    publication: dict | None = None,
    redact: bool = False,
    record_level: int | None = None,
    purpose: str | list[str] | None = None,
    **fit_kw,
) -> Result:
    """The two-way FE event study (Stata's `eventdd`): one dummy per relative period.

    The dummies are 1 on a treated unit's rows at that relative period (period - cohort) and 0
    elsewhere, so never-treated units are 0 on all of them. Under staggered adoption with
    effects that differ by cohort these coefficients mix cohorts with weights that can be
    negative; `dfeols.sunab` and `dfeols.did2s` do not.

    Parameters
    ----------
    ds, formula, cohort, period, ref_p
        As `dfeols.sunab`.
    window : (int, int), optional
        `(-5, 5)` bins the ends: relative periods before -5 share the -5 dummy and those after
        5 the 5 dummy (eventdd's `accum`). Default: a dummy for every relative period.
    executor, workdir, label, record, publication, redact, record_level, purpose, **fit_kw
        As `dfeols.sunab`.

    Returns
    -------
    Result
        One coefficient per relative period, named `<period>::<k>`, and the formula's other
        regressors; `run["eventstudy"]` has the dummies and their rows.
    """
    if "cells" in fit_kw or "predict" in fit_kw:
        raise NotImplementedError("eventstudy: not with cells= or predict=")
    record_kw = dict(publication=publication, redact=redact, record_level=record_level, purpose=purpose)
    res = _event_fit("eventstudy", ds, formula, cohort, period, ref_p=ref_p, ref_c=None, window=window,
                     executor=executor, workdir=workdir, label=label, record=record, record_kw=record_kw,
                     fit_kw=fit_kw)  # fmt: skip
    return _finish(res, "eventstudy", record, record_kw, executor or SerialExecutor())
