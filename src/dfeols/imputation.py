# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Borusyak, Jaravel and Spiess's (2024) imputation estimator, as `did_imputation` (Stata) and
`didimputation` (R).

    r = dfeols.did_imputation(ds, "y", cohort="first_treated", period="year",
                              first_stage="~ 0 | unit + year", cluster="state", horizon=True,
                              pretrends=5)

The estimator is `dfeols.did2s`'s passes with another residual. Stage 1 fits the outcome on the
untreated rows with the first stage's FEs (and covariates); each treated row's effect is its
outcome less the imputed one, tau = y - x b1 - alpha_i - lambda_t; an estimate is the weighted
average of tau over the treated rows (all of them, or each horizon's). That average is
did2s's stage 2 on the treated rows' dummies, so the point estimates are did2s's.

The variance is BJS's Theorem 3: sum over clusters of (sum of v e)^2, with v the estimate's
weights on the outcomes (the treated rows' own weights; on untreated rows, what stage 1 passes
through, which is did2s's Gamma) and e the stage-1 residual on untreated rows. On a treated
row e is tau less an average effect, here the row's cohort x horizon average with weights w^2
(the default of both packages), where did2s takes tau less the estimate. No small-sample
factor.

Pre-trends are a separate regression on the untreated rows, the first stage plus a dummy per
lead, with a joint test that the leads are zero.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time as _time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .did2s import did2s
from .estimate import fit
from .event import CELL, _inner_formula, _name, cohort_periods
from .executors import SerialExecutor
from .prep import Dataset
from .results import Result

log = logging.getLogger("dfeols")


def did_imputation(
    ds: Dataset | str,
    yname: str,
    cohort: str,
    period: str,
    first_stage: str,
    cluster: str,
    *,
    horizon=None,
    pretrends=None,
    weights: str | None = None,
    executor=None,
    workdir: str | None = None,
    label: str | None = None,
    record: bool | str | os.PathLike = True,
    publication: dict | None = None,
    redact: bool = False,
    record_level: int | None = None,
    purpose: str | list[str] | None = None,
    **did2s_kw,
) -> Result:
    """Borusyak, Jaravel and Spiess's imputation estimator.

    Parameters
    ----------
    ds : Dataset or str
        The prepared dataset (or its shard directory).
    yname : str
        The outcome.
    cohort : str
        Each unit's first treated period, a whole number. 0 (or less), or a period after the
        data end, is never treated. A null drops the row.
    period : str
        The calendar period, a whole number. A row is treated from its cohort's period on.
    first_stage : str
        `"~ 0 | unit + year"`, optionally with covariates, as `dfeols.did2s`.
    cluster : str
        Cluster variable; `"a + b"` clusters two ways, as `did2s`.
    horizon : None, True or list of int
        None: one estimate, the average effect on the treated rows (`ATT`). True: one per
        horizon (periods since treatment, from 0). A list: those horizons.
    pretrends : int or list of int, optional
        Leads to test: 5 is periods -5 to -1, or a list such as `[-3, -2, -1]`. They are
        estimated in a regression on the untreated rows (`run["did_imputation"]["pretrends"]`,
        the fit in `<workdir>/pretrends/`).
    weights : str, optional
        Analytic weights.
    executor, workdir, label, record, publication, redact, record_level, purpose
        As `fit`.
    **did2s_kw
        `dfeols.did2s`'s other arguments: `crossing_fe`, `drop_singletons` (False by default,
        as both packages), `iter_tol`, ...

    Returns
    -------
    Result
        The estimates with BJS's variance under vcov type `"gmm"`; `run` has
        `n_not_identified` and, under `did_imputation`, the horizons, each one's treated rows
        and the pre-trend regression.
    """
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    t_start = _time.time()
    for c in (cohort, period):
        if c not in ds.columns:
            raise KeyError(f"did_imputation: {c!r} is not in the dataset")
    counts = cohort_periods(ds, cohort, period, executor)
    rels = sorted({p - c for c, p in counts if c > 0})
    present = [h for h in rels if h >= 0]
    if not present:
        raise ValueError(f"did_imputation: no treated row ({period} at or after {cohort}, {cohort} above 0)")
    if horizon is None or horizon is False:
        horizons, names = None, ["ATT"]
    else:
        horizons = present if horizon is True else sorted({int(h) for h in horizon if int(h) >= 0})
        missing = sorted(set(horizons) - set(present))
        if missing or not horizons:
            raise ValueError(f"did_imputation: horizon {missing or list(horizon)} not in the data ({present})")
        names = [_name(period, h) for h in horizons]
    leads = None
    if pretrends is not None and pretrends is not False:
        leads = list(range(-int(pretrends), 0)) if isinstance(pretrends, int) else sorted({int(k) for k in pretrends})
        bad = [k for k in leads if k >= 0 or k not in rels]
        if bad or not leads:
            raise ValueError(f"did_imputation: pretrends {bad or pretrends}: leads are negative periods in the data")

    imp = {"cohort": cohort, "period": period, "horizons": tuple(horizons) if horizons else None,
           "names": tuple(names)}  # fmt: skip
    key = hashlib.sha1(repr((yname, first_stage, cluster, weights, sorted(imp.items()), leads,
                             sorted((k, repr(v)) for k, v in did2s_kw.items()))).encode()).hexdigest()[:12]  # fmt: skip
    label = label or f"did_imputation-{key}"
    wd = Path(workdir) if workdir else ds.root / "runs" / f"did_imputation-{key}"
    r = did2s(ds, yname, first_stage, f"~ {period}", f"{period} >= {cohort}", cluster, weights=weights,
              executor=executor, workdir=str(wd), label=label, record=False, _imputation=imp, **did2s_kw)  # fmt: skip

    args = [repr(yname), f"cohort={cohort!r}", f"period={period!r}", f"first_stage={first_stage.strip()!r}",
            f"cluster={cluster!r}"]  # fmt: skip
    args += [f"horizon={horizon!r}"] if horizons else []
    args += [f"pretrends={pretrends!r}"] if leads else []
    args += [f"weights={weights!r}"] if weights else []
    info = {
        "cohort": cohort,
        "period": period,
        "horizons": list(horizons) if horizons else None,
        "terms": dict(zip(names, horizons or [None])),
        "leads": leads,
        "call": f"dfeols.did_imputation(ds, {', '.join(args)})",
    }
    if leads:
        info["pretrends"] = _pretrends(ds, yname, first_stage, cohort, period, cluster, weights, leads, counts,
                                       executor, wd, label, did2s_kw)  # fmt: skip
    res = replace(
        r,
        formula=f"{yname} {first_stage.strip()}",
        options={**r.options, "estimator": "did_imputation", "cohort": cohort, "period": period,
                 "horizon": info["horizons"], "pretrends": leads},
        run={**r.run, "did_imputation": info},
        seconds=_time.time() - t_start,
    )  # fmt: skip
    res.save(wd / "result.json")
    if record:
        from . import record as _record

        rpath = wd / "result.estrec.json" if record is True else Path(record)
        try:
            level = _record.record_level(record_level, executor)
            res.write_estimation(rpath, publication=publication, redact=redact, level=level, purpose=purpose)
            log.info("did_imputation %s: record %s", label, rpath)
        except Exception:  # the fit is done and saved; a record can be rewritten from result.json
            log.exception("did_imputation %s: writing the estimation record failed", label)
    return res


def _pretrends(ds, yname, first_stage, cohort, period, cluster, weights, leads, counts, executor, wd, label,
               kw) -> dict:  # fmt: skip
    """The first stage plus a dummy per lead, on the untreated rows; the leads' estimates and
    the joint test that they are zero."""
    index = {k: i for i, k in enumerate(leads, start=1)}
    cells = sorted((c, p - c, index[p - c]) for c, p in counts if c > 0 and (p - c) in index)
    fac = {"name": CELL, "cohort": cohort, "period": period, "cells": cells, "n": len(leads), "drop": []}
    fit_kw = {k: v for k, v in kw.items() if k in ("crossing_fe", "max_dummy_levels", "collin_tol", "iter_tol",
                                                    "iter_maxiter", "level_space_gb", "crossing_precond", "log_every")}  # fmt: skip
    p = fit(ds, _inner_formula(f"{yname} {first_stage.strip()}"), subset=f"({period} < {cohort}) | ({cohort} <= 0)",
            cluster=cluster, weights=weights, drop_singletons=kw.get("drop_singletons", False), executor=executor,
            workdir=str(wd / "pretrends"), label=f"{label}:pretrends", record=False, _factor=fac, **fit_kw)  # fmt: skip
    rename = {f"{CELL}::{i}": _name(period, k) for k, i in index.items()}
    p = replace(p, coefnames=[rename.get(n, n) for n in p.coefnames],
                collinear=[rename.get(n, n) for n in p.collinear])  # fmt: skip
    p.save(Path(p.workdir) / "result.json")
    kept = [n for n in rename.values() if n in p.coefnames]
    i = [p.coefnames.index(n) for n in kept]
    w = p.wald(kept) if kept else None
    out = {
        "terms": kept,
        "estimate": p.coef()[i].tolist(),
        "std_error": np.sqrt(np.diag(p.vcov()))[i].tolist(),
        "N": p.N,
        "wald": w,
        "workdir": p.workdir,
        "tests": [],
    }
    if w:
        out["tests"] = [{
            "id": "pretrend", "category": "pretrend", "name": "wald", "origin": "estimation",
            "hypothesis": {"text": f"the leads {', '.join(kept)} are zero, in a regression on the untreated rows"},
            "statistic": w["F"], "df1": w["q"], "df2": w["df"], "p_value": w["p"],
        }]  # fmt: skip
    return out
