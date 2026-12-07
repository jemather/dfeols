# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Wooldridge's (2021) extended two-way fixed effects, as R's `etwfe` and `emfx` (linear models).

    r = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="first_treated", period="year", cluster="unit")
    dfeols.etwfe_aggregate(r, "event")

The regression has one dummy per cohort and calendar period on the treated rows, so every
cohort has its own effect in every period. With covariates, each dummy is also interacted with
the covariate less its cohort's mean, and the covariate enters by itself, by cohort and by
period, as in the R package (its `fe = "feo"`). It is one `fit` with the dummies and the
demeaned covariates made when a shard is read (`Plan.factor`).

What is reported is `emfx`'s average of the effect over the treated rows: all of them
(`"simple"`), by cohort (`"group"`), by period (`"calendar"`) or by periods since treatment
(`"event"`). A treated row's effect is its cell's coefficient plus the cell's covariate
slopes times the row's demeaned covariates, so an average is a linear combination of the
coefficients: a cell's rows over the group's rows on its dummy, and the cell's sum of the
demeaned covariate over the group's rows on its slope. Those come from one pass over the data
before the fit (rows and covariate sums by cohort and period), which also gives the cohorts'
means. The weights are fixed, so the covariance is A V A'. Rows count equally in the average
whether or not the fit is weighted, as in `emfx`.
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

CELL = "__event"
CELLS_FILE = "cells.json"
AGGS = ("simple", "group", "calendar", "event")


def _sums_task(paths: list[str], cohort: str, period: str, xs: list[str], subset: str | None) -> dict:
    t = _time.perf_counter()
    lf = pl.scan_parquet(paths)
    if subset:
        from .expr import condition

        lf = lf.filter(condition(subset))
    df = (
        lf.select(cohort, period, *xs)
        .drop_nulls()
        .group_by(cohort, period)
        .agg(pl.len().alias("__n"), *[pl.col(x).cast(pl.Float64).sum() for x in xs])
        .collect(engine="streaming")
    )
    for c in (cohort, period):
        if not df.schema[c].is_integer():
            if not df.schema[c].is_float() or not (df[c] == df[c].round()).all():
                raise TypeError(f"{c!r} must hold whole numbers (it is {df.schema[c]})")
    df = df.with_columns(pl.col(cohort).cast(pl.Int64), pl.col(period).cast(pl.Int64))
    return {"rows": df.rows(), "timing": {"total": _time.perf_counter() - t}}


def cell_sums(ds: Dataset, cohort: str, period: str, xs: list[str], executor=None, subset=None) -> dict:
    """{(cohort, period): [rows, sum of each x]} over the rows where none of them is null."""
    executor = executor or SerialExecutor()
    n_tasks = max(1, min(len(ds.shards), 4 * int(getattr(executor, "max_workers", None) or 1)))
    groups: list[list[dict]] = [[] for _ in range(n_tasks)]
    for i, s in enumerate(ds.shards):
        groups[i % n_tasks].append(s)
    tasks = [
        (i, max(sum(s["rows"] for s in g), 1), ([p for s in g for p in ds.shard_paths(s)], cohort, period, xs, subset))
        for i, g in enumerate(groups)
        if g
    ]
    found: dict = {}
    seen: set = set()

    def on_result(tid, r):
        if tid in seen:
            return
        seen.add(tid)
        for c, p, *v in r["rows"]:
            a = found.setdefault((c, p), [0.0] * len(v))
            for i, x in enumerate(v):
                a[i] += x

    prog = Progress(None, label="cohorts", every=60)
    prog.add_stage("cohorts", {tid: rows for tid, rows, _ in tasks})
    prog.start("cohorts")
    executor.run(_sums_task, tasks, on_result, prog, "cohorts")
    prog.finish("cohorts")
    return dict(sorted(found.items()))


def _ame_task(paths: list[str], spec: dict) -> dict:
    """Poisson: per (cohort, period) over the rows in spec["keys"], the rows, the sum of each
    row's effect exp(eta) - exp(eta0) and the sum of its gradient exp(eta) X - exp(eta0) X0
    (eta0, X0: the row with every cell column at 0, emfx's .Dtreat = FALSE)."""
    from .expr import condition
    from .worker import _factor_column, _reported_columns

    t0 = _time.perf_counter()
    plan, fac = spec["plan"], spec["plan"].factor
    cols = sorted({fac["cohort"], fac["period"], *spec["xs"]})
    lf = pl.scan_parquet(paths).select(*cols, *spec["sub_cols"])
    if spec["subset"]:
        lf = lf.filter(condition(spec["subset"]))
    df = lf.select(cols).drop_nulls().collect(engine="streaming")
    df = df.with_columns(pl.col(fac["cohort"]).cast(pl.Int64), pl.col(fac["period"]).cast(pl.Int64))
    keys = spec["keys"]
    c_, p_ = df[fac["cohort"]].to_numpy(), df[fac["period"]].to_numpy()
    on = np.array([(a, b) in keys for a, b in zip(c_.tolist(), p_.tolist())], bool)
    df, c_, p_ = df.filter(pl.Series(on)), c_[on], p_[on]
    out: dict = {}
    if df.height:
        df = _factor_column(df, fac)
        X = _reported_columns(plan, df, df.height)
        X0 = X.copy()
        X0[:, spec["cell_cols"]] = 0.0
        e1, e0 = np.exp(X @ spec["beta"]), np.exp(X0 @ spec["beta"])
        G = e1[:, None] * X - e0[:, None] * X0
        k = pl.DataFrame({"c": c_, "p": p_}).with_row_index("i").group_by("c", "p").agg(pl.col("i"))
        for c, p, idx in k.iter_rows():
            idx = np.asarray(idx)
            out[(c, p)] = (len(idx), float((e1[idx] - e0[idx]).sum()), G[idx].sum(0))
    return {"cells": out, "timing": {"total": _time.perf_counter() - t0}}


def _ame_sums(ds, executor, spec) -> dict:
    n_tasks = max(1, min(len(ds.shards), 4 * int(getattr(executor, "max_workers", None) or 1)))
    groups: list[list[dict]] = [[] for _ in range(n_tasks)]
    for i, s in enumerate(ds.shards):
        groups[i % n_tasks].append(s)
    tasks = [(i, max(sum(s["rows"] for s in g), 1), ([p for s in g for p in ds.shard_paths(s)], spec))
             for i, g in enumerate(groups) if g]  # fmt: skip
    found: dict = {}
    seen: set = set()

    def on_result(tid, r):
        if tid in seen:
            return
        seen.add(tid)
        for key, (n, s, g) in r["cells"].items():
            a = found.get(key)
            found[key] = (n, s, g) if a is None else (a[0] + n, a[1] + s, a[2] + g)

    prog = Progress(None, label="etwfe", every=60)
    prog.add_stage("effects", {tid: rows for tid, rows, _ in tasks})
    prog.start("effects")
    executor.run(_ame_task, tasks, on_result, prog, "effects")
    prog.finish("effects")
    return found


def design(pairs: list, cgroup: str = "notyet", gref=None, tref=None) -> dict:
    """R etwfe's design from the data's (cohort, period) pairs: the reference cohort and
    period, which rows are treated, which are left out, and the cells with a dummy."""
    if cgroup not in ("notyet", "never"):
        raise ValueError(f"cgroup={cgroup!r}: 'notyet' or 'never'")
    ug, ut = sorted({c for c, _ in pairs}), sorted({p for _, p in pairs})
    if gref is None:
        above, below = [c for c in ug if c > ut[-1]], [c for c in ug if c < ut[0]]
        if above:
            gref = min(above)
        elif below:
            gref = min(below)
        elif cgroup == "notyet":
            gref = ug[-1]
        else:
            raise ValueError("etwfe: no never-treated cohort (a value after the last period or before the "
                             "first) for cgroup='never'; pass gref=")  # fmt: skip
    elif gref not in ug:
        raise ValueError(f"etwfe: gref={gref} is not a cohort in the data")
    if tref is None:
        tref = ut[0]
    elif tref not in ut:
        raise ValueError(f"etwfe: tref={tref} is not a period in the data")
    gref_min = gref < ut[0]

    def kept(c, p):  # notyet: rows from the reference cohort's period on are left out
        return cgroup == "never" or gref_min or p < gref

    def treated(c, p):
        if cgroup == "never":
            return p != c - 1
        return p >= c and c != gref and kept(c, p)

    def has_cell(c, p):
        return c != gref and treated(c, p) and (cgroup == "never" or p != tref)

    return {
        "gref": gref,
        "tref": tref,
        "cgroup": cgroup,
        "cells": sorted((c, p) for c, p in pairs if has_cell(c, p)),
        "treated": sorted((c, p) for c, p in pairs if treated(c, p) and c != gref),
        "others": sorted((c, p) for c, p in pairs if c != gref and kept(c, p)),
        "cut": gref if (cgroup == "notyet" and not gref_min and gref <= ut[-1]) else None,
    }


def _cell_name(cohort: str, period: str, c, p, x: str | None = None) -> str:
    return f".Dtreat:{cohort}::{c}:{period}::{p}" + (f":{x}_dm" if x else "")


def _agg_key(agg: str, c, p):
    return {"simple": "ATT", "group": c, "calendar": p, "event": p - c}[agg]


def _aggregate(cells: Result, agg) -> Result:
    info = cells.run["etwfe"]
    if agg in (None, False, "none"):
        return replace(cells, run={**cells.run, "call": _call(cells, None), "etwfe": {**info, "agg": None}})
    if agg not in AGGS:
        raise ValueError(f"agg={agg!r}: one of {AGGS} or None")
    cohort, period, xs = info["cohort"], info["period"], info["covariates"]
    pos = {n: i for i, n in enumerate(cells.coefnames)}
    table = {(c["cohort"], c["period"]): c for c in info["table"]}
    # the rows averaged over: treated rows; with never-treated controls the event study also
    # takes each cohort's rows before treatment (emfx)
    if info["cgroup"] == "never" and agg != "event":
        rows = [k for k in info["treated"] if k[1] >= k[0]]
    elif info["cgroup"] == "never":
        rows = list(info["others"])
    else:
        rows = list(info["treated"])
    rows = [tuple(k) for k in rows]
    groups: dict = {}
    for c, p in rows:
        groups.setdefault(_agg_key(agg, c, p), []).append((c, p))
    ame = {(e["cohort"], e["period"]): e for e in info.get("effects") or []}
    names, A, did, est = [], [], [], []
    for key in sorted(groups, key=lambda k: (0, 0) if k == "ATT" else (1, k)):
        if ame:  # Poisson: the average of exp(eta) - exp(eta0) and its gradient (delta method)
            n_grp = sum(ame[k]["n"] for k in groups[key] if k in ame)
            a = sum((np.asarray(ame[k]["gradient"]) for k in groups[key] if k in ame), np.zeros(len(cells.coefnames)))
            a = a / max(n_grp, 1)
            est.append(sum(ame[k]["effect"] for k in groups[key] if k in ame) / max(n_grp, 1))
            groups[key] = []
        else:
            n_grp = sum(table[k]["n"] for k in groups[key])
            a = np.zeros(len(cells.coefnames))
        for k in groups[key]:
            t = table[k]
            i = pos.get(_cell_name(cohort, period, *k))
            if i is not None:
                a[i] = t["n"] / n_grp
            for x, s in zip(xs, t["x_dm"]):
                i = pos.get(_cell_name(cohort, period, *k, x))
                if i is not None:
                    a[i] = s / n_grp
        if not a.any():  # no coefficient behind it (the period before treatment: zero by construction)
            if ame:
                est.pop()
            continue
        A.append(a)
        if agg == "simple":
            names.append("ATT")
            did.append({"type": "simple"})
        elif agg == "group":
            names.append(f"{cohort}::{key}")
            did.append({"type": "group", "cohort": key})
        elif agg == "calendar":
            names.append(f"{period}::{key}")
            did.append({"type": "calendar", "period": key})
        else:
            names.append(f"event::{key}")
            did.append({"type": "event", "event_time": key})
    if not A:
        raise ValueError(f"agg={agg!r}: no cohort x period coefficient to aggregate")
    A = np.vstack(A)
    out = {}
    for y, o in cells.outcomes.items():
        out[y] = {**o, "coef": np.array(est) if ame else A @ np.asarray(o["coef"]),
                  "vcov": {t: (A @ np.asarray(V) @ A.T, df) for t, (V, df) in o["vcov"].items()}}  # fmt: skip
    var = {"simple": cohort, "group": cohort, "calendar": period, "event": period}[agg]
    return replace(
        cells,
        coefnames=names,
        outcomes=out,
        collinear=[],
        terms=[{"term": n, "canonical": {"name": n, "factors": [{"variable": var}]}} for n in names],
        options={**cells.options, "agg": agg},
        run={**cells.run, "call": _call(cells, agg),
             "etwfe": {**info, "agg": agg, "did_rows": dict(zip(names, did)),
                       "cells_result": str(Path(cells.workdir) / CELLS_FILE)}},
    )  # fmt: skip


def _call(cells: Result, agg) -> str:
    return f"dfeols.etwfe(ds, {', '.join(cells.run['call_args'] + [f'agg={agg!r}'])})"


def etwfe_aggregate(result: Result, agg="simple") -> Result:
    """Another aggregation of a `dfeols.etwfe` result, without refitting: 'simple', 'group',
    'calendar', 'event', or None for the regression's coefficients. Reads the fit kept in the
    result's workdir (`cells.json`)."""
    if not (result.run or {}).get("etwfe"):
        raise ValueError("not a dfeols.etwfe result")
    return _aggregate(Result.load(Path(result.workdir) / CELLS_FILE), agg)


def etwfe(
    ds: Dataset | str,
    formula: str,
    cohort: str,
    period: str,
    *,
    cgroup: str = "notyet",
    gref: int | None = None,
    tref: int | None = None,
    agg: str | None = "simple",
    family: str = "gaussian",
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
    """Wooldridge's extended two-way FE, as R's `etwfe()` then `emfx()`, for linear models.

    Parameters
    ----------
    ds : Dataset or str
        The prepared dataset (or its shard directory).
    formula : str
        `"y ~ 1 | unit + year"`, or with covariates `"y ~ x1 + x2 | unit + year"` (plain
        variables). The FEs are yours to choose: the R package absorbs cohort and period, or
        the unit and period with `ivar`.
    cohort : str
        Each unit's first treated period, a whole number. The never-treated cohort is a value
        after the last period, or else before the first (the R package's rule); see `gref`.
    period : str
        The calendar period, a whole number.
    cgroup : {"notyet", "never"}
        The comparison rows: not-yet-treated ones (the default: a dummy per cohort and period
        from treatment on), or the never treated only (a dummy for every period of a treated
        cohort but the one before treatment, so `agg="event"` has leads).
    gref, tref : int, optional
        The reference cohort and period. Defaults: the never-treated cohort (with none and
        `cgroup="notyet"`, the last cohort, whose periods from treatment on then leave the
        sample), and the first period.
    agg : {"simple", "group", "calendar", "event", None}
        The average reported: over all treated rows, by cohort, by period, by periods since
        treatment, or None for the regression's coefficients. `dfeols.etwfe_aggregate` gives
        another without refitting.
    family : {"gaussian", "poisson"}
        "poisson" fits the model by `fit_glm` with the cohort and period as dummy regressors
        and no absorbed FEs, as R's etwfe does for that family (its `fe = "none"`), so the
        formula takes no FE part. The averages are emfx's on the response scale, of
        exp(eta) - exp(eta0) with eta0 the row's linear predictor without its cell's terms,
        and their variance is the delta method's. No weights.
    executor, workdir, label, record, publication, redact, record_level, purpose
        As `fit`.
    **fit_kw
        `fit`'s other arguments: `cluster`, `vcov`, `weights`, `subset`, `drop_singletons`, ...

    Returns
    -------
    Result
        The averages with every vcov type of the fit; `run["etwfe"]` has the design, each
        cell's rows and the reference levels.
    """
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    t_start = _time.time()
    if "cells" in fit_kw or "predict" in fit_kw:
        raise NotImplementedError("etwfe: not with cells= or predict=")
    lhs_, _, rhs_ = formula.partition("~")
    if "|" not in rhs_ and intercept_written(rhs_):  # `y ~ 1` with no FEs (family="poisson"): no covariates
        f = replace(parse(f"{lhs_} ~ __none__"), terms=(), intercept=rhs_.strip() == "1")
    else:
        f = parse(formula)
    if f.iv:
        raise NotImplementedError("etwfe: no IV part")
    if family not in ("gaussian", "poisson"):
        raise ValueError(f"etwfe: family={family!r}: 'gaussian' or 'poisson'")
    poisson = family == "poisson"
    if poisson and f.fes:
        raise ValueError("etwfe(family='poisson'): no FE part; cohort and period enter as dummies (R's fe = 'none')")
    if poisson and fit_kw.get("weights"):
        raise NotImplementedError("etwfe(family='poisson'): no weights (fit_glm takes none)")
    if any(t.cat is not None or len(t.conts) != 1 for t in f.terms):
        raise NotImplementedError("etwfe: covariates are plain variables (no i() terms or products)")
    xs = [t.conts[0] for t in f.terms]
    for c in (cohort, period, *xs):
        if c not in ds.columns:
            raise KeyError(f"etwfe: {c!r} is not in the dataset")
    subset = fit_kw.pop("subset", None)
    sums = cell_sums(ds, cohort, period, xs, executor, subset)
    if not sums:
        raise ValueError(f"etwfe: no row has {cohort!r}, {period!r} and the covariates")
    d = design(sorted(sums), cgroup, gref, tref)
    gref, tref = d["gref"], d["tref"]
    if not d["cells"]:
        raise ValueError("etwfe: no treated cohort x period cell")
    # each cohort's covariate means over all its rows (the R package demeans before any row leaves)
    tot: dict = {}
    for (c, _), v in sums.items():
        a = tot.setdefault(c, [0.0] * len(v))
        for i, x in enumerate(v):
            a[i] += x
    means = {c: [s / v[0] for s in v[1:]] for c, v in tot.items()}
    index = {k: i for i, k in enumerate(d["cells"], start=1)}
    fac = {
        "name": CELL, "cohort": cohort, "period": period,
        "cells": [(c, p - c, i) for (c, p), i in index.items()], "n": len(index), "drop": [],
        "demean": [(f"{x}_dm", x, tuple((c, m[j]) for c, m in sorted(means.items()))) for j, x in enumerate(xs)],
    }  # fmt: skip
    if not xs:
        fac.pop("demean")
    terms = []
    for x in xs:
        terms += [x, f"{x}:i({cohort}, ref={gref})", f"{x}:i({period}, ref={tref})"]
    terms += [f"i({CELL}, ref=0)"] + [f"{x}_dm:i({CELL}, ref=0)" for x in xs]
    if poisson:
        terms += [f"i({cohort}, ref={gref})", f"i({period}, ref={tref})"]
    fes = f" | {' + '.join(f.fes)}" if f.fes else ""
    inner = f"{' + '.join(f.depvars)} ~ {' + '.join(terms)}{'' if f.intercept or f.fes else ' + 0'}{fes}"
    if d["cut"] is not None:  # the reference cohort's own periods from its treatment on
        cut = f"{period} < {d['cut']}"
        full_subset = f"({subset}) & ({cut})" if subset else cut
    else:
        full_subset = subset
    key = hashlib.sha1(repr((inner, cohort, period, cgroup, gref, tref, full_subset, sorted(
        (k, repr(v)) for k, v in fit_kw.items() if k in ("cluster", "weights", "drop_singletons", "vcov")
    ))).encode()).hexdigest()[:12]  # fmt: skip
    label = label or f"etwfe-{key}"
    wd = Path(workdir) if workdir else ds.root / "runs" / f"etwfe-{key}"
    wd.mkdir(parents=True, exist_ok=True)
    log.info("etwfe %s: %s cells of %s cohorts (reference cohort %s, period %s; %s comparison)", label,
             f"{len(index):,}", len({c for c, _ in index}), gref, tref,
             "not-yet-treated" if cgroup == "notyet" else "never-treated")  # fmt: skip
    if poisson:
        from .glm import fit_glm

        r = fit_glm(ds, inner, "poisson", executor=executor, workdir=str(wd / "fit"), label=label,
                    record=False, subset=full_subset, _factor=fac, **fit_kw)  # fmt: skip
    else:
        r = fit(ds, inner, executor=executor, workdir=str(wd / "fit"), label=label, record=False,
                subset=full_subset, _factor=fac, **fit_kw)  # fmt: skip
    effects = None
    if poisson:  # one pass: each row's effect and its gradient, summed by cohort and period
        from .estimate import build_plan
        from .expr import columns as _expr_columns

        plan = build_plan(ds, inner, factor=fac, executor=executor)
        beta = np.zeros(len(plan.colnames))
        b_r = dict(zip(r.coefnames, np.asarray(r.coef(), float)))
        for i, n in enumerate(plan.colnames):
            beta[i] = b_r.get(n, 0.0)  # collinear: dropped, 0
        keys = {tuple(k) for k in d["others"] if d["cut"] is None or k[1] < d["cut"]}
        spec = {"plan": plan, "xs": xs, "beta": beta, "keys": keys, "subset": subset,
                "sub_cols": sorted(set(_expr_columns(subset)) - {cohort, period, *xs}) if subset else [],
                "cell_cols": [i for i, n in enumerate(plan.colnames) if n.startswith(f"{CELL}::")]}  # fmt: skip
        sums_e = _ame_sums(ds, executor, spec)
        at = [plan.colnames.index(n) for n in r.coefnames]
        effects = [{"cohort": c, "period": p, "n": n, "effect": s, "gradient": g[at].tolist()}
                   for (c, p), (n, s, g) in sorted(sums_e.items())]  # fmt: skip

    rename = {}
    for (c, p), i in index.items():
        rename[f"{CELL}::{i}"] = _cell_name(cohort, period, c, p)
        for x in xs:
            rename[f"{CELL}::{i}:{x}_dm"] = _cell_name(cohort, period, c, p, x)
    row_terms = []
    for t in r.terms:
        n = rename.get(t["term"])
        row_terms.append({"term": n, "canonical": {"name": n, "factors": [{"variable": cohort}, {"variable": period}]}}
                         if n else t)  # fmt: skip
    in_sample = [k for k in sums if d["cut"] is None or k[1] < d["cut"]]
    by_cohort: dict = {}
    for c, p in in_sample:
        by_cohort[c] = by_cohort.get(c, 0) + int(sums[(c, p)][0])
    info = {
        "cohort": cohort,
        "period": period,
        "cgroup": cgroup,
        "gref": gref,
        "tref": tref,
        "covariates": xs,
        "cut": d["cut"],
        # per cohort x period with a row: its rows and its sums of the demeaned covariates (the
        # data's rows where cohort, period and covariates are not null; before the fit's drops)
        "table": [
            {"cohort": c, "period": p, "n": int(sums[(c, p)][0]),
             "x_dm": [sums[(c, p)][1 + j] - sums[(c, p)][0] * means[c][j] for j in range(len(xs))]}
            for c, p in in_sample
        ],  # fmt: skip
        "treated": [list(k) for k in d["treated"] if k in sums and (d["cut"] is None or k[1] < d["cut"])],
        "others": [list(k) for k in d["others"]],
        "cells": [{"term": _cell_name(cohort, period, c, p), "cohort": c, "period": p, "event_time": p - c}
                  for c, p in d["cells"]],
        "cohorts": [{"cohort": c, "n_rows": n, **({"never_treated": True} if c == gref else {})}
                    for c, n in sorted(by_cohort.items())],
        "periods": sorted({p for _, p in in_sample}),
        "fit_workdir": r.workdir,
        "family": family,
        "effects": effects,
    }  # fmt: skip
    args = [repr(formula.strip()), f"cohort={cohort!r}", f"period={period!r}"]
    args += [f"cgroup={cgroup!r}"] if cgroup != "notyet" else []
    args += [f"family={family!r}"] if poisson else []
    args += [f"{k}={v!r}" for k, v in (("gref", gref), ("tref", tref))]
    args += [f"subset={subset!r}"] if subset else []
    args += [f"{k}={v!r}" for k, v in fit_kw.items() if k in ("cluster", "vcov", "weights", "drop_singletons")]
    cells = replace(
        r,
        formula=formula.strip(),
        coefnames=[rename.get(n, n) for n in r.coefnames],
        collinear=[rename.get(n, n) for n in r.collinear],
        terms=row_terms,
        workdir=str(wd),
        options={**r.options, "estimator": "etwfe", "cohort": cohort, "period": period, "cgroup": cgroup,
                 "gref": gref, "tref": tref},
        run={**{k: v for k, v in r.run.items() if k != "factor_terms"}, "n_regressors": len(r.coefnames),
             "call_args": args, "etwfe": info},
        seconds=_time.time() - t_start,
    )  # fmt: skip
    cells = replace(cells, run={**cells.run, "call": _call(cells, None)})
    cells.save(wd / CELLS_FILE)
    res = _aggregate(cells, agg)
    res.save(wd / "result.json")
    if record and poisson:
        log.info("etwfe %s: no estimation record for family='poisson' (fit_glm writes none yet)", label)
    elif record:
        from . import record as _record

        rpath = wd / "result.estrec.json" if record is True else Path(record)
        try:
            level = _record.record_level(record_level, executor)
            res.write_estimation(rpath, publication=publication, redact=redact, level=level, purpose=purpose)
            log.info("etwfe %s: record %s", label, rpath)
        except Exception:  # the fit is done and saved; a record can be rewritten from result.json
            log.exception("etwfe %s: writing the estimation record failed", label)
    return res
