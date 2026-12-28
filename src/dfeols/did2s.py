# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Gardner's (2021) two-stage difference-in-differences on a prepared, sharded dataset.

    r = dfeols.did2s(ds, "y", first_stage="~ 0 | unit + year", second_stage="~ i(rel_year, ref=-1)",
                     treatment="treat", cluster="state")

Stage 1 fits the outcome on the untreated rows (`treatment == 0`) with the first stage's FEs
(and covariates, if any): an ordinary `fit(subset=...)`, whose round 2 writes each stage-1
row's FE sum and residual (`predict`), and which keeps the crossing FEs' values as the
solver leaves them (`_fixef_crossing=True`). Every row's outcome is then residualised, y~ = y - x b1 - alpha_i - lambda_t:
the crossing FEs' values come from the coordinator, and a local FE (the unit, nested in the
partition) from its own stage-1 rows in the same shard. Stage 2 regresses y~ on the second
stage's terms, with no FEs and no intercept.

The variance is the GMM one of Gardner (2021) and Butts's did2s (R, Stata), as pyfixest
computes it: V = B (sum_g psi_g psi_g') B with B = (X2'W X2)^-1 and the cluster score

    psi_g = X2_g'W e2_g - Gamma' X10_g'W e1_g,     Gamma = (X10'W X10)^-1 X1'W X2

(X1 the first stage's columns, FE dummies included, on every row; X10 the same with rows
outside the stage-1 sample zeroed; e1, e2 the two stages' residuals). No small-sample factor;
t tests on N - K degrees of freedom, as pyfixest (STATE Decisions 2026-12-01).

Gamma is solved as the stage-1 fit is. The local FE is solved in closed form within the shard:

    Gamma_i = b_i / n_i - (sum over unit i's stage-1 rows of w Z Gamma_Z) / n_i

with b_i the sum of w X2 over unit i's stage-2 rows and n_i the sum of w over its stage-1
rows. The rest, Gamma_Z (covariates and crossing-FE dummies, net of the local FE), solves
A Gamma_Z = c with stage 1's own matrix A and

    c = sum_rows Z_r q_r',   q_r = w_r (X2_r [r in stage 2] - [r in stage 1] b_i / n_i).

- Dense and sparse crossing-FE paths: A is on the coordinator. c comes with stage 2's sums,
  and the solve is direct. Passes: stage 1's, then two (sums, scores).
- Conjugate gradient (plan C): A is CG's operator. c's dummy block is computed in a pass
  between stage 1's round 1 and its CG (`fit(_cg_rhs=)`), and solved as extra columns of the
  same CG run. CG freezes each column on its own, so stage 1's solution is unchanged. The
  covariate block then follows by Frisch-Waugh-Lovell from that run's columns, as plan C does
  for regressors. Passes: one more (c), then two.

Rows whose FEs can't be imputed (their unit or a crossing level has no stage-1 row, e.g.
always-treated units) leave stage 2 and are counted (`run["n_not_identified"]`, Stata's
e(N_noid)). With three or more first-stage FEs a row can have every level in stage 1, and
all in one component, and still have an FE sum the untreated rows don't determine (its levels
are linked only by paths that cancel): its imputed outcome then depends on which of stage 1's
equally good solutions the solver returns, and on the conjugate-gradient path Gamma's system has
no solution (CG stalls). The FE-sum check finds these rows exactly: a random vector n in the null
space of stage 1's design (two columns; on the dense paths n = v - A^+ A v from stage 1's own
matrix, on plan C from one more CG solve of the same system, before Gamma's right-hand side),
and a row is identified only when z_r'n = 0, z_r its covariates and FE dummies. Those rows also
leave stage 2 and are counted (`run["n_fe_sum_not_identified"]`, included in n_not_identified).
With one or two FEs the component check is already exact, and the check doesn't run.
This is Borusyak, Jaravel and Spiess's (2024, REStud 91(6), Section 4 and Supplementary
Proposition A1) condition for their general Y(0) model (unit terms A_it'lambda_i plus any common
covariates and FEs X_it'delta): a treated row can be imputed only if its covariate vector is
spanned by the untreated rows'. Gardner's and Butts and Gardner's papers state the two-way model only.
Records claim inference/0.1, did/0.1 and did2s/0.1 (record.to_estimation).
"""

from __future__ import annotations

import hashlib
import logging
import os
import time as _time
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from .demean import densify
from .estimate import build_plan, fit
from .executors import SerialExecutor
from .formula import parse
from .linalg import collinear_keep, solve_spd
from .prep import Dataset
from .progress import Progress
from .results import Result
from .worker import ROW, _global_layout, _load, _prepare, _reported_columns, _term_columns

log = logging.getLogger("dfeols")

VCOV = "gmm"  # Result.vcov key: Gardner's two-stage GMM variance (estrec two_stage_gmm)


def did2s(
    ds: Dataset | str,
    yname: str,
    first_stage: str,
    second_stage: str,
    treatment: str,
    cluster: str,
    *,
    weights: str | None = None,
    unit: str | None = None,
    time: str | None = None,
    executor=None,
    workdir: str | None = None,
    label: str | None = None,
    crossing_fe: str = "auto",
    max_dummy_levels: int = 2000,
    drop_singletons: bool = False,
    collin_tol: float = 1e-9,
    iter_tol: float = 1e-8,
    iter_maxiter: int = 5_000,
    level_space_gb: float | None = None,
    crossing_precond: str = "auto",
    log_every: float = 30.0,
    record: bool | str | os.PathLike = True,
    publication: dict | None = None,
    redact: bool = False,
    record_level: int | None = None,
    purpose: str | list[str] | None = None,
    _imputation: dict | None = None,
) -> Result:
    """Gardner's (2021) two-stage DiD, as pyfixest's and R's `did2s`.

    Parameters
    ----------
    ds : Dataset or str
        The prepared dataset (or its shard directory). The first stage's FEs, the cluster and
        the variables of both stages must be in it.
    yname : str
        The outcome.
    first_stage : str
        `"~ 0 | unit + time"` (or `"~ 1 | ..."`), optionally with covariates: `"~ x | unit + time"`.
        At most one FE nested in the partition (the unit); any number crossing it, on any
        crossing-FE path (dense, sparse or conjugate gradient).
    second_stage : str
        The treatment terms, no FEs: `"~ treat"` or `"~ i(rel_year, ref=-1)"`. No intercept,
        as the other implementations.
    treatment : str
        0/1 (or boolean) column; the first stage uses the rows where it is 0.
    cluster : str
        Cluster variable (encoded in prep), required as in pyfixest, R and Stata; `"a + b"`
        clusters two ways, B (M_a + M_b - M_ab) B (Cameron, Gelbach and Miller 2011).
    weights : str, optional
        Analytic weights, used in both stages.
    unit, time : str, optional
        The first-stage FEs that are the panel's unit and period, for the record's design and
        unit and period counts. Default: with two FEs, the one nested in the partition is the
        unit and the other the period. Of several FEs nested in the partition, stage 1 solves the
        unit (else the first) per unit and absorbs the others as crossing FEs.
    executor, workdir, label, crossing_fe, max_dummy_levels, drop_singletons, collin_tol, \
iter_tol, iter_maxiter, level_space_gb, crossing_precond, log_every
        As `fit`, for stage 1. The workdir holds stage 1's fit (`stage1/`) and predictions
        (`stage1_pred/`). `drop_singletons` defaults to False here, as in R's did2s (fixest
        keeps singletons): a unit with one untreated row has its FE pinned by that row, so its
        treated rows can be imputed; dropping it would drop them too (pyfixest's did2s does).
    record, publication, redact, record_level, purpose
        As `fit`: the estimation record (`<workdir>/result.estrec.json` by default), claiming
        inference/0.1, did/0.1 and did2s/0.1.

    Returns
    -------
    Result
        Stage 2's coefficients with the GMM variance under vcov type `"gmm"` (the default);
        `run` adds `n_not_identified` (of which `n_cross_component` and, with three or more
        first-stage FEs, `n_fe_sum_not_identified`), `n_units`, `n_periods` and stage 1's facts
        (`did2s`, with `fe_sum_check`).
    """
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    t_start, cpu_start = _time.time(), _time.process_time()
    imp = _imputation  # dfeols.did_imputation: the treatment and stage 2 from cohort and period
    f1_text = f"{yname} {first_stage.strip()}"
    f2_text = f"{yname} {second_stage.strip()}"
    f1, f2 = parse(f1_text), parse(f2_text)
    if not f1.fe_terms:
        raise ValueError("did2s: the first stage needs fixed effects (~ 0 | unit + time)")
    if f2.fe_terms or f2.iv:
        raise ValueError("did2s: the second stage takes no fixed effects or IV part (~ treat)")
    if f1.iv or len(f1.depvars) > 1:
        raise ValueError("did2s: one outcome, no IV part")
    if any(t.slopes or not t.intercept for t in f1.fe_terms):
        raise NotImplementedError("did2s: varying slopes (fe[x]) in the first stage")
    if not imp and treatment not in ds.columns:
        raise KeyError(f"did2s: treatment {treatment!r} not in the dataset")
    fes = " + ".join(t.label for t in f1.fe_terms)
    # untreated: before the cohort's period, or a cohort of 0 or less (never treated)
    subset = f"({imp['period']} < {imp['cohort']}) | ({imp['cohort']} <= 0)" if imp else f"{treatment} == 0"
    fit_kw = dict(cluster=cluster, weights=weights, max_dummy_levels=max_dummy_levels,
                  drop_singletons=drop_singletons, crossing_fe=crossing_fe)  # fmt: skip

    p1 = build_plan(ds, f1_text, vcov="iid", executor=executor, subset=subset, **fit_kw)
    # one FE nested in the partition is solved in closed form per unit (module notes): the unit
    # if given and nested, else the first; any other nested FE is absorbed as a crossing one
    nested_fes = [n for n, _ in p1.local_fes]
    keep_local = unit if unit in nested_fes else (nested_fes[0] if nested_fes else None)
    as_crossing = tuple(n for n in nested_fes if n != keep_local)
    if as_crossing:
        p1 = build_plan(ds, f1_text, vcov="iid", executor=executor, subset=subset, as_crossing=as_crossing,
                        **fit_kw)  # fmt: skip
        log.info("did2s: first-stage FE%s %s nested in the partition but absorbed as crossing (one, %s, "
                 "is solved per unit)", "s" if len(as_crossing) > 1 else "", ", ".join(as_crossing),
                 keep_local)  # fmt: skip
    unit, time_ = _unit_time(p1, unit, time)
    # three or more FEs: rows whose FE sum isn't identified, by a null-space test (module notes)
    check_sums = len(p1.local_fes) + len(p1.global_fes) >= 3
    # stage 2's columns: its terms with no intercept, i() levels over every row
    p2 = build_plan(ds, f"{f2_text} | {fes}", cluster=cluster, weights=weights, executor=executor)
    x2_names = list(imp["names"]) if imp else list(p2.colnames)
    if not x2_names:
        raise ValueError("did2s: the second stage has no regressors")
    k2 = len(x2_names)

    spec_key = hashlib.sha1(
        repr((f1_text, f2_text, treatment, cluster, weights, drop_singletons, imp)).encode()
    ).hexdigest()[:12]
    label = label or f"did2s-{spec_key}"
    wd = Path(workdir) if workdir else ds.root / "runs" / f"did2s-{spec_key}"
    wd.mkdir(parents=True, exist_ok=True)
    pred_dir = wd / "stage1_pred"
    rows = {s["id"]: max(s["rows"], 1) for s in ds.shards}
    prog = Progress(wd, label=label, every=log_every)
    base = {
        "imputation": imp,
        "x2_terms": f2.terms,
        "x2_vars": [imp["cohort"], imp["period"]] if imp else sorted(f2.variables - {yname}),
        "x2_cat_levels": p2.cat_levels,
        "k2": k2,
        "treatment": treatment,
        "pred_dir": str(pred_dir),
        "count": [c for c in (unit, time_) if c],
        # the record's cohorts (structures.did): each unit's first treated period, when the
        # unit is nested in the partition and the period is a data column (not an interaction)
        "cohort_time": time_ if (unit and time_ and p1.local_fes and p1.local_fes[0][0] == unit
                                 and time_ in ds.columns) else None,
    }

    # ---------------- plan C: Gamma's right-hand side, inside stage 1, before its CG ----------------
    held: dict = {}

    def cg_rhs(plan, acc):
        spec = dict(
            base,
            plan=replace(plan, subset=None, predict_keep=(ROW,), cache_dir=None),
            plan_s1=replace(plan, predict_keep=(ROW,), cache_dir=None),
            present=np.concatenate([np.asarray(p, bool) for p in acc["gpresent"]]),
        )
        spec["comp"] = held["comp"] = _components(executor, prog, ds, rows, spec)
        if check_sums:
            spec["null"] = held["null"] = _null_iterate(
                plan, acc, spec["present"], ds, executor, prog, rows, wd, label, iter_tol, iter_maxiter,
                crossing_precond)  # fmt: skip
        out = _run_pass(
            executor, prog, ds, rows, spec, "rhs", None, "did2s_rhs", "did2s Gamma right-hand side"
        )
        held.update(c_x=out["c_x"])
        log.info("did2s %s: Gamma's %d columns join stage 1's conjugate gradient", label, k2)
        return out["c_lev"], out["qq"]

    # ---------------- stage 1 ----------------
    internals: dict = {}
    r1 = fit(ds, f1_text, subset=subset, vcov="iid", executor=executor, workdir=str(wd / "stage1"),
             label=f"{label}:stage1", collin_tol=collin_tol, iter_tol=iter_tol, iter_maxiter=iter_maxiter,
             level_space_gb=level_space_gb, crossing_precond=crossing_precond, log_every=log_every,
             record=False, predict=pred_dir, predict_keep=(ROW,), _fixef_crossing=True, _internals=internals,
             _cg_rhs=cg_rhs if p1.crossing_iterate else None, _as_crossing=as_crossing, **fit_kw)  # fmt: skip
    plan1, lin = internals["plan"], internals["lin"]
    iterate = plan1.crossing_iterate
    if iterate != p1.crossing_iterate:
        raise RuntimeError("did2s: stage 1 took another crossing-FE path than planned")
    offs, zpos, P = _global_layout(plan1)
    lam = np.zeros(P)
    for (name, _, L), o in zip(plan1.global_fes, offs):
        lam[o : o + L] = r1.fixef[name][yname]
    k_rep = len(plan1.colnames)
    beta1 = np.zeros(k_rep)
    for nm, b in zip(internals["coefnames"], internals["coef"][:, 0]):
        beta1[plan1.colnames.index(nm)] = b

    spec = dict(base, plan=replace(plan1, subset=None, predict_keep=(ROW,), cache_dir=None), lam=lam,
                beta1=beta1, want_c=not iterate)  # fmt: skip
    # the stage-1 FE graph's connected components: a row whose FE levels sit in different
    # components has alpha + lambda fixed only by each component's normalisation, so it
    # can't be imputed (plan C computed them inside stage 1, before its CG)
    spec["comp"] = held["comp"] if iterate else _components(executor, prog, ds, rows, spec)
    if check_sums:
        spec["null"] = held["null"] if iterate else _null_dense(internals["ZtZ"], lin["kept_z"], zpos, P, k_rep,
                                                                plan1.const_hidden)  # fmt: skip

    # ---------------- pass B: stage 2's cross-products (and, off plan C, c) ----------------
    acc = _run_pass(executor, prog, ds, rows, spec, "sums", None, "did2s_sums", "did2s stage 2 sums")
    N2 = int(acc["n2"])
    if N2 == 0:
        raise ValueError("did2s: no rows in stage 2 (none could be imputed)")
    keep2 = collinear_keep(acc["XtX"], collin_tol)
    k2i = np.flatnonzero(keep2)
    b2, bread = solve_spd(acc["XtX"][np.ix_(k2i, k2i)], acc["Xty"][k2i])
    beta2 = np.zeros(k2)
    beta2[k2i] = b2

    # ---------------- Gamma ----------------
    g_x, g_lev, g_const = np.zeros((k_rep, k2)), np.zeros((P, k2)), np.zeros(k2)
    if iterate:  # A = [[X~'X~, R_X'], [R_X, D~'D~]]: the CG run gave (D~'D~)^-1 [R_X, c_D]
        gd, gam_x, r_x = internals["Gamma_extra"], internals["Gamma"][:, :k_rep], internals["DR"][:, :k_rep]
        kept = np.asarray(lin["cols"], np.int64)
        g_lev = gd.copy()
        if len(kept):
            xx = internals["ZtZ"] - r_x.T @ gam_x
            xx = ((xx + xx.T) / 2)[np.ix_(kept, kept)]
            g_x[kept] = np.linalg.solve(xx, held["c_x"][kept] - r_x[:, kept].T @ gd)
            g_lev = gd - gam_x[:, kept] @ g_x[kept]
    else:
        ZtZ = internals["ZtZ"]
        k_tot = ZtZ.shape[0]
        c = np.zeros((k_tot, k2))
        c[:k_rep] = acc["c_x"]
        has = zpos >= 0
        c[zpos[has]] += acc["c_lev"][has]
        if plan1.const_hidden:
            c[k_tot - 1] += acc["q_sum"]
        kept_z = np.asarray(lin["kept_z"], np.int64)
        gamma = np.zeros((k_tot, k2))
        if len(kept_z):
            A = ZtZ[np.ix_(kept_z, kept_z)]
            gamma[kept_z] = np.linalg.solve((A + A.T) / 2, c[kept_z])
        g_x = gamma[:k_rep]
        g_lev[has] = gamma[zpos[has]]
        if plan1.const_hidden:
            g_const = gamma[k_tot - 1]

    # ---------------- pass C: scores ----------------
    locals_ = (bool(plan1.cluster_local),) + (
        (bool(plan1.cluster2_local), bool(plan1.cluster_local or plan1.cluster2_local)) if plan1.cluster2 else ()
    )
    out = _run_pass(executor, prog, ds, rows, spec, "scores", (beta2, g_x, g_lev, g_const, acc.get("tau")),
                    "did2s_scores", "did2s scores", cluster_local=locals_)  # fmt: skip
    meat, G = out["meat"], out["G"]
    n_clusters = {plan1.cluster[0]: G}
    if plan1.cluster2:  # two-way (Cameron, Gelbach and Miller 2011): M_a + M_b - M_ab, G the smaller
        meat = meat + out["meat2"] - out["meat12"]
        n_clusters[plan1.cluster2[0]] = out["G2"]
        G = min(G, out["G2"])
    V = bread @ meat[np.ix_(k2i, k2i)] @ bread
    tss = acc["sum_y2"] - acc["sum_y"] ** 2 / acc["sumw2"] if acc["sumw2"] else float("nan")
    names = [x2_names[i] for i in k2i]
    dropped = [x2_names[i] for i in range(k2) if not keep2[i]]
    if dropped:
        log.info("did2s %s: dropped collinear regressors: %s", label, dropped)
    log.info("did2s %s: stage 2 on %s rows (%s not identified), %s clusters", label, f"{N2:,}",
             f"{int(acc['n_noid']):,}", f"{G:,}")  # fmt: skip
    fe_sum_check = None
    if check_sums:
        fe_sum_check = {
            "rows": int(acc.get("n_noest", 0)),
            "threshold": NULL_TOL,
            "stage1_max": float(acc.get("null_s1max", 0.0)),  # |z_r'n| on stage-1 rows: 0 but rounding
            "flagged_min": float(acc["null_outmin"]) if np.isfinite(acc.get("null_outmin", np.inf)) else None,
            "cg": held.get("null", {}).get("cg") if iterate else None,
        }
        if fe_sum_check["rows"]:
            log.info("did2s %s: %s rows have all FE levels in stage 1 but an FE sum it doesn't identify "
                     "(not identified)", label, f"{fe_sum_check['rows']:,}")  # fmt: skip

    from . import record as _record

    finished = _time.time()
    run = _record.run_info(ds, executor, started=t_start, finished=finished,
                           cpu_seconds=_time.process_time() - cpu_start)  # fmt: skip
    run.update(
        fit_id=str(uuid.uuid4()),
        n_not_identified=int(acc["n_noid"]),
        n_cross_component=int(acc["n_cross"]),
        n_fe_sum_not_identified=fe_sum_check["rows"] if fe_sum_check else 0,
        rows_read=int(acc["rows"]),
        n_clusters=n_clusters,
        did2s={
            "unit": unit,
            "time": time_,
            "covariates": list(plan1.colnames),
            "first_stage_fe": list(r1.fe),
            "fe_components": int(spec["comp"].max(initial=-1)) + 1 if spec["comp"] is not None else 1,
            "fe_sum_check": fe_sum_check,
            # units and rows (with the treatment not null) by first treated period; None: never
            "cohorts": [{"cohort": c, "n_units": int(nu_), "n_rows": int(nr_)} for c, (nu_, nr_) in
                        sorted(acc.get("cohorts", {}).items(), key=lambda kv: (kv[0] is not None, kv[0]))]
            if "cohorts" in acc else None,
            "stage1": {
                "N": r1.N,
                "N_dropped": r1.N_dropped,
                "fe_levels": dict(zip(r1.fe, r1.fe_levels)),
                "workdir": r1.workdir,
                "crossing_path": "iterate" if iterate else ("sparse" if plan1.sparse_global else "dense"),
                "cg": internals.get("cg"),
                "absorption": r1.run.get("absorption"),
            },
        },
    )
    for c_, v in acc["counts"].items():
        run["n_units" if c_ == unit else "n_periods"] = int(v if np.isscalar(v) else len(v))
    if weights:
        run["sum_weights"] = float(acc["sumw2"])
    res = Result(
        formula=f2_text,
        label=label,
        coefnames=names,
        outcomes={
            yname: {
                "coef": b2,
                "vcov": {VCOV: (V, float(N2 - len(k2i)))},
                "rss": float(out["rss"]),
                "tss": float(tss),
            }
        },  # fmt: skip
        N=N2,
        N_dropped=int(acc["rows"]) - N2,
        G=G,
        cluster=cluster,
        fe=[],
        fe_levels=[],
        collinear=dropped,
        vcov_default=VCOV,
        seconds=finished - t_start,
        workdir=str(wd),
        options={
            "estimator": "did2s",
            "first_stage": first_stage.strip(),
            "second_stage": second_stage.strip(),
            "treatment": treatment,
            "cluster": cluster,
            "weights": weights,
            "crossing_fe": crossing_fe,
            "drop_singletons": drop_singletons,
            "collin_tol": collin_tol,
            "max_dummy_levels": max_dummy_levels,
            **({"iter_tol": iter_tol, "iter_maxiter": iter_maxiter} if iterate else {}),
            "vcov": [VCOV],
        },  # fmt: skip
        terms=[{"term": n_, "canonical": {"name": n_, "factors": [{"variable": imp["period"]}]}} for n_ in x2_names]
        if imp
        else [t for t in _record.term_rows(f2, p2.cat_levels, has_fe=True) if t["term"] in x2_names],
        run=run,
    )
    res.save(wd / "result.json")
    if record:
        rpath = wd / "result.estrec.json" if record is True else Path(record)
        try:
            level = _record.record_level(record_level, executor)
            res.write_estimation(rpath, publication=publication, redact=redact, level=level, purpose=purpose)
            log.info("did2s %s: record %s", label, rpath)
        except Exception:  # the fit is done and saved; a record can be rewritten from result.json
            log.exception("did2s %s: writing the estimation record failed", label)
    return res


def _unit_time(plan, unit, time_):
    """The unit and period FEs: as given (checked), else with two FEs the local one and the other."""
    names = [n for n, _ in plan.local_fes] + [n for n, *_ in plan.global_fes]
    for v in (unit, time_):
        if v is not None and v not in names:
            raise ValueError(f"did2s: {v!r} is not a first-stage FE ({names})")
    if len(names) == 2:
        if unit is None and time_ is None and len(plan.local_fes) == 1:
            unit, time_ = plan.local_fes[0][0], plan.global_fes[0][0]
        elif unit is not None and time_ is None:
            time_ = next(n for n in names if n != unit)
        elif time_ is not None and unit is None:
            unit = next(n for n in names if n != time_)
    return unit, time_


def _components(executor, prog, ds, rows, spec) -> np.ndarray | None:
    """Each crossing level's connected component in the stage-1 FE graph (levels joined by a
    stage-1 row, directly or through its unit), -1 for a level with no stage-1 row; None with
    no crossing FE (one local FE: every unit is its own component). Each shard sends a spanning
    forest of its levels' components (at most its levels' count of edges); the coordinator
    joins them."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    plan = spec["plan"]
    if not plan.global_fes:
        return None
    P = _global_layout(plan)[2]
    acc = _run_pass(executor, prog, ds, rows, spec, "comp", None, "did2s_comp", "did2s FE components")
    e = acc.get("edges", np.zeros((0, 2), np.int64))
    used = np.zeros(P, bool)
    used[acc.get("levels", np.zeros(0, np.int64))] = True
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(P, P))
    _, lab = connected_components(g, directed=False)
    lab = np.where(used, lab, -1)
    # dense labels over the levels in use
    uniq, inv = np.unique(lab[used], return_inverse=True)
    out = np.full(P, -1, np.int64)
    out[used] = inv
    if len(uniq) > 1:
        log.info("did2s: the stage-1 FE graph has %s connected components", f"{len(uniq):,}")
    return out


# |z_r'n| above which a row's FE sum is not identified (v standard normal: a row stage 1 doesn't
# identify has |z_r'n| of order 1, one it does rounding, about 3e-8 at iter_tol 1e-8 on a 162k-row
# three-FE panel); the check stops if stage-1 rows (identified by construction) pass NULL_TOL / 10
NULL_TOL = 1e-4
NULL_SEED = 20261220


def _null_dense(ZtZ, kept_z, zpos, P, k_rep, const_hidden) -> dict:
    """Two random vectors in the null space of stage 1's design (covariates, FE dummies with
    each FE's first level dropped, the hidden constant): n = v - x, A x = A v solved on A's
    independent columns. The dropped first levels are a reparametrisation (the constant less
    the FE's other dummies, on every row), so z_r'n = 0 tests the same identification."""
    k_tot = ZtZ.shape[0]
    d = np.diag(ZtZ)
    on = d > 1e-12 * max(float(d.max(initial=0.0)), 1.0)
    v = np.random.default_rng(NULL_SEED).standard_normal((k_tot, 2)) * on[:, None]
    x = np.zeros_like(v)
    kept = np.asarray(kept_z, np.int64)
    if len(kept):
        A = ZtZ[np.ix_(kept, kept)]
        x[kept] = np.linalg.solve((A + A.T) / 2, (ZtZ @ v)[kept])
    nv = v - x
    lev = np.zeros((P, 2))
    has = zpos >= 0
    lev[has] = nv[zpos[has]]
    return {"x": nv[:k_rep], "lev": lev, "const": nv[k_tot - 1] if const_hidden else np.zeros(2)}  # fmt: skip


def _null_iterate(plan, acc, present, ds, executor, prog, rows, wd, label, tol, maxiter, precond) -> dict:
    """Plan C: two random vectors in the null space of stage 1's crossing-FE system
    A = D~'W D~ (the local FE partialled out): n = v - x, with A x = A v solved by the same
    conjugate gradient as stage 1's (one pass for A v, then CG). A v is in A's range, so CG
    converges; x is v's part in it. Covariates are left out (they enter plan C's solve by
    Frisch-Waugh-Lovell)."""
    import inspect
    from dataclasses import replace as _replace

    from .estimate import _crossing_cg
    from .worker import shard_matvec

    P = len(present)
    v = np.random.default_rng(NULL_SEED).standard_normal((P, 2)) * present[:, None]
    Av = np.zeros((P, 2))

    def on(tid, r):
        Av[r["idx"]] += r["S"]

    params = inspect.signature(executor.run).parameters
    aff = {"affinity": plan.iter_token} if "affinity" in params else {}
    tasks = [(s["id"], rows[s["id"]], (plan, s["id"], ds.shard_paths(s), v)) for s in ds.shards]
    prog.add_stage("did2s_null_av", rows, title="did2s FE-sum check: A v")
    prog.start("did2s_null_av")
    executor.run(shard_matvec, tasks, on, prog, "did2s_null_av", **aff)
    prog.finish("did2s_null_av")
    sub = {k: x for k, x in acc.items() if k not in ("ZtZ", "YtY", "extra_ss", "cg", "cg_checkpoint")}
    sub["DR"] = Av
    log.info("did2s %s: FE-sum check (3+ FEs): one more conjugate-gradient solve of stage 1's system", label)
    x = _crossing_cg(_replace(plan, cg_checkpoint=str(Path(wd) / "null_checkpoint.npz")), ds, executor, prog,
                     rows, sub, f"{label}:fe-sum-check", tol, maxiter, precond)  # fmt: skip
    nv = v - x
    return {"x": np.zeros((len(plan.colnames), 2)), "lev": nv, "const": np.zeros(2), "cg": sub.get("cg")}  # fmt: skip


def _run_pass(executor, prog, ds, rows, spec, mode, state, stage, title, cluster_local=(False,)) -> dict:
    """One did2s pass over the shards (shard_did2s), its results summed."""
    P = _global_layout(spec["plan"])[2]
    k2 = spec["k2"]
    acc: dict = {"counts": {}}
    if mode == "rhs" or (mode == "sums" and spec.get("want_c")):
        acc["c_lev"] = np.zeros((P, k2))
    scores: list = []

    sfxs = ("", "2", "12")[: 1 if len(cluster_local) == 1 else 3]
    scores: dict = {sfx: [] for sfx in sfxs}

    def on(tid, r):
        for sfx in sfxs:
            if f"codes{sfx}" in r:
                scores[sfx].append((r.pop(f"codes{sfx}"), r.pop(f"scores{sfx}")))
        if "c_idx" in r:
            acc["c_lev"][r.pop("c_idx")] += r.pop("c_vals")
        for k in ("edges", "levels"):
            if k in r:
                v = r.pop(k)
                acc[k] = np.concatenate([acc[k], v]) if k in acc else v
        for c, (nu_, nr_) in r.pop("cohorts", {}).items():
            cs = acc.setdefault("cohorts", {})
            cs[c] = tuple(a + b for a, b in zip(cs.get(c, (0, 0)), (nu_, nr_)))
        for c, (a_, b_, n_) in r.pop("tau", {}).items():
            ts = acc.setdefault("tau", {})
            ts[c] = tuple(x + y for x, y in zip(ts.get(c, (0.0, 0.0, 0)), (a_, b_, n_)))
        for c, x in r.pop("counts", {}).items():
            cs = acc["counts"]
            if isinstance(x, (int, np.integer)):
                cs[c] = cs.get(c, 0) + int(x)
            else:
                cs[c] = np.union1d(cs[c], x) if c in cs else np.asarray(x)
        if "null_s1max" in r:
            acc["null_s1max"] = max(acc.get("null_s1max", 0.0), r.pop("null_s1max"))
            acc["null_outmin"] = min(acc.get("null_outmin", np.inf), r.pop("null_outmin"))
        for k, v in r.items():
            acc[k] = acc[k] + v if k in acc else v

    tasks = [(s["id"], rows[s["id"]], (spec, s["id"], ds.shard_paths(s), mode, state)) for s in ds.shards]
    prog.add_stage(stage, rows, title=title)
    prog.start(stage)
    executor.run(shard_did2s, tasks, on, prog, stage)
    prog.finish(stage)
    s1max = acc.get("null_s1max", 0.0)
    if s1max > NULL_TOL / 10:
        raise RuntimeError(
            f"did2s: the FE-sum check is not accurate enough: on stage-1 rows (identified by "
            f"construction) |z'n| reaches {s1max:.1e}, against the threshold {NULL_TOL:g}; "
            "a tighter iter_tol makes the null vector exact enough"
        )
    if mode == "scores":
        for sfx, local in zip(sfxs, cluster_local):
            if local:
                acc.setdefault(f"meat{sfx}", np.zeros((k2, k2)))
                acc[f"G{sfx}"] = int(acc.get(f"G{sfx}", 0))
            else:
                sc = scores[sfx]
                allc = np.concatenate([c for c, _ in sc]) if sc else np.zeros(0, np.int64)
                uniq, inv = np.unique(allc, return_inverse=True)
                S = np.zeros((len(uniq), k2))
                if len(allc):
                    np.add.at(S, inv, np.concatenate([s for _, s in sc]))
                acc[f"meat{sfx}"], acc[f"G{sfx}"] = S.T @ S, len(uniq)
    return acc


def _treated(imp: dict, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """did_imputation: (treated, cohort, relative period) of each row: treated from the
    cohort's period on, for a cohort above 0."""
    g = df[imp["cohort"]].cast(pl.Float64).to_numpy()
    t = df[imp["period"]].cast(pl.Float64).to_numpy()
    return (t >= g) & (g > 0), g, t - g


def _x2_columns(spec: dict, df: pl.DataFrame) -> np.ndarray:
    imp = spec.get("imputation")
    if imp:  # the treated rows, or one column per horizon of them
        d, _, rel = _treated(imp, df)
        if imp["horizons"] is None:
            return d.astype(np.float64)[:, None]
        return np.column_stack([d & (rel == h) for h in imp["horizons"]]).astype(np.float64)
    cols: list = []
    for term in spec["x2_terms"]:
        cols.extend(_term_columns(term, df, spec["x2_cat_levels"]))
    n = df.height
    X = np.column_stack([c if c.ndim == 2 else c[:, None] for c in cols]) if cols else np.zeros((n, 0))
    if X.shape[1] != spec["k2"]:
        raise RuntimeError(f"did2s: built {X.shape[1]} stage-2 columns, expected {spec['k2']}")
    return X


def _positions(rows: np.ndarray, at_rows: np.ndarray, shard_id: int) -> np.ndarray:
    """Where each of `at_rows` (raw row positions) sits among `rows`."""
    if not len(at_rows):
        return np.zeros(0, np.int64)
    pos = np.full(int(max(rows.max(initial=-1), at_rows.max())) + 1, -1, np.int64)
    pos[rows] = np.arange(len(rows))
    at = pos[at_rows]
    if (at < 0).any():
        raise RuntimeError(f"did2s: shard {shard_id}: stage-1 rows missing from the full sample")
    return at


def shard_did2s(spec: dict, shard_id: int, files: list[str], mode: str, state) -> dict:
    """One shard of a did2s pass:

    rhs     (plan C, inside stage 1, before its CG) c, Gamma's right-hand side: the covariates'
            block and the crossing levels' sums (only the levels this shard has)
    sums    stage 2's cross-products, counts and, off plan C, c
    scores  state = (b2, Gamma_x, Gamma_levels, Gamma_const): residuals and cluster scores"""
    plan = spec["plan"]
    offs = _global_layout(plan)[0]
    k2 = spec["k2"]
    D_col = spec["treatment"]
    imp = spec.get("imputation")
    tc = spec.get("cohort_time")
    need = (*spec["x2_vars"], ROW, *([tc] if tc else [])) + (() if imp else (D_col,))
    df = _load(plan, files, extra=need, shard_id=shard_id)
    if imp:
        df = df.filter(pl.col(imp["cohort"]).is_not_null() & pl.col(imp["period"]).is_not_null())
        Dv = _treated(imp, df)[0].astype(np.float64)
    else:
        df = df.filter(pl.col(D_col).is_not_null())
        Dv = df[D_col].cast(pl.Float64).to_numpy()
    n = df.height
    bad = ~((Dv == 0) | (Dv == 1))
    if bad.any():
        raise ValueError(f"did2s: treatment {D_col!r} takes values other than 0 and 1 (e.g. {Dv[bad][0]!r})")
    y = df[plan.formula.depvars[0]].to_numpy().astype(np.float64)
    w = df[plan.weights].to_numpy().astype(np.float64) if plan.weights else np.ones(n)
    rows = df[ROW].to_numpy().astype(np.int64)
    gcodes = [df[c].to_numpy().astype(np.int64) + o for (_, c, _), o in zip(plan.global_fes, offs)]
    X1 = _reported_columns(plan, df, n)
    k_rep = X1.shape[1]
    u, nu = densify(df[plan.local_fes[0][1]].to_numpy()) if plan.local_fes else (None, 0)

    # stage 1's rows (the fit's sample, less singletons if dropped)
    s1, e1 = np.zeros(n, bool), np.zeros(n)
    if "plan_s1" in spec:  # plan C: stage 1 is still running; its sample from its own row filter
        s1df = _prepare(spec["plan_s1"], shard_id, files)[0]
        s1[_positions(rows, s1df[ROW].to_numpy().astype(np.int64), shard_id)] = True
        imputable = np.ones(n, bool)
        for g in gcodes:
            imputable &= spec["present"][g]
        if u is not None:
            imputable &= (np.bincount(u[s1], minlength=nu) > 0)[u]
    else:  # its residuals e1 and FE sums d, from stage 1's predictions
        dsum = np.full(n, np.nan)
        pf = Path(spec["pred_dir"]) / f"part-{shard_id:05d}.parquet"
        if pf.exists() and n:
            pr = pl.read_parquet(pf, columns=[ROW, "d", "resid"])
            at = _positions(rows, pr[ROW].to_numpy().astype(np.int64), shard_id)
            s1[at] = True
            e1[at] = pr["resid"].to_numpy()
            dsum[at] = pr["d"].to_numpy()
        # every row's crossing FEs (NaN: a level with no stage-1 rows) and its local FE from
        # its unit's stage-1 rows (all equal d - lambda there; the mean takes rounding out)
        lam_r = sum((spec["lam"][g] for g in gcodes), np.zeros(n))
        xb1 = X1 @ spec["beta1"] if k_rep else np.zeros(n)
        if u is not None:
            cnt = np.bincount(u[s1], minlength=nu)
            tot = np.bincount(u[s1], weights=(dsum - lam_r)[s1], minlength=nu)
            with np.errstate(invalid="ignore", divide="ignore"):
                alpha = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)[u]
        else:
            alpha = np.zeros(n)
        ytil = y - xb1 - alpha - lam_r
        imputable = np.isfinite(ytil)

    if mode == "comp":
        return _shard_forest(s1, u, nu, gcodes, _global_layout(plan)[2])
    cross = np.zeros(n, bool)
    comp = spec.get("comp")
    if comp is not None and gcodes:  # every FE level in one component of the stage-1 graph
        ref = comp[gcodes[0]]
        if u is not None:  # the unit's component: its stage-1 rows' (all one component)
            uc = np.full(nu, -1, np.int64)
            uc[u[s1]] = ref[s1]
            ref = uc[u]
        same = ref >= 0
        for g in gcodes:
            same &= comp[g] == ref
        cross = imputable & ~same
        imputable = imputable & same

    noest = np.zeros(n, bool)
    nl = spec.get("null")
    null_out = {}
    if nl is not None and n:  # three or more FEs: z_r'n = 0 for a null vector n of stage 1's design
        t = (X1 @ nl["x"] if k_rep else np.zeros((n, 2))) + nl["const"]
        for g in gcodes:
            t = t + nl["lev"][g]
        if u is not None:  # the unit's value in n: minus its stage-1 rows' weighted mean
            sw = np.bincount(u[s1], weights=w[s1], minlength=nu)
            m = np.column_stack([np.bincount(u[s1], weights=w[s1] * t[s1, j], minlength=nu) for j in range(2)])
            t = t - np.divide(m, sw[:, None], out=np.zeros_like(m), where=sw[:, None] > 0)[u]
        t = np.abs(t)
        tmax = np.nan_to_num(t, nan=np.inf).max(1)
        big = tmax > NULL_TOL
        noest = imputable & big
        imputable = imputable & ~big
        null_out = {"null_s1max": float(tmax[s1].max(initial=0.0)),
                    "null_outmin": float(tmax[noest].min(initial=np.inf))}  # fmt: skip

    # stage 2's rows: complete in its variables and imputable
    x2ok = np.ones(n, bool)
    for v in spec["x2_vars"]:
        col = df[v]
        ok = col.is_not_null().to_numpy()
        if col.dtype.is_float():
            ok &= col.is_finite().fill_null(False).to_numpy()
        x2ok &= ok
    st2 = x2ok & imputable
    X2 = np.zeros((n, k2))
    if st2.any():
        X2[st2] = _x2_columns(spec, df.filter(pl.Series(st2)))
    w2 = np.where(st2, w, 0.0)

    # Gamma's per-unit pieces: b_i (stage-2 sums of w X2) over n_i (stage-1 weight)
    if u is not None:
        b = np.zeros((nu, k2))
        np.add.at(b, u, w2[:, None] * X2)
        n_i = np.bincount(u[s1], weights=w[s1], minlength=nu)
        bbar = np.divide(b, n_i[:, None], out=np.zeros_like(b), where=n_i[:, None] > 0)

    def c_parts() -> dict:
        q = w2[:, None] * X2
        if u is not None:
            q = q - np.where(s1, w, 0.0)[:, None] * bbar[u]
        idx = np.unique(np.concatenate(gcodes)) if gcodes else np.zeros(0, np.int64)
        lev = np.zeros((len(idx), k2))
        for g in gcodes:
            np.add.at(lev, np.searchsorted(idx, g), q)
        return {"c_x": X1.T @ q if k_rep else np.zeros((0, k2)), "c_idx": idx, "c_vals": lev,
                "q_sum": q.sum(0), "qq": (q * q).sum(0)}  # fmt: skip

    if mode == "rhs":
        return {**c_parts(), **null_out}

    yt2 = np.where(st2, ytil, 0.0)
    if mode == "sums":
        counts = {}
        for name in spec["count"]:
            col = next((c for n_, c in plan.local_fes if n_ == name), None)
            if col is not None:  # nested in the partition: each level in one shard
                counts[name] = int(len(np.unique(df[col].to_numpy()[st2])))
            else:
                col = next(c for n_, c, _ in plan.global_fes if n_ == name)
                counts[name] = np.unique(df[col].to_numpy()[st2])
        out = {
            "XtX": X2.T @ (w2[:, None] * X2),
            "Xty": X2.T @ (w2 * yt2),
            "n2": int(st2.sum()),
            "n_noid": int((x2ok & ~imputable).sum()),
            "n_cross": int((x2ok & cross).sum()),
            "n_noest": int((x2ok & noest).sum()),
            **null_out,
            "rows": n,
            "sumw2": float(w2.sum()),
            "sum_y": float((w2 * yt2).sum()),
            "sum_y2": float((w2 * yt2 * yt2).sum()),
            "counts": counts,
        }
        if tc and u is not None:  # units are local: each one's cohort is decided in this shard
            first = pl.DataFrame({"u": u, "t": df[tc], "d": Dv}).group_by("u").agg(
                cohort=pl.col("t").filter(pl.col("d") == 1).min(), n=pl.len()
            )
            by = first.group_by("cohort").agg(n_units=pl.len(), n_rows=pl.col("n").sum())
            out["cohorts"] = {c["cohort"]: (c["n_units"], c["n_rows"]) for c in by.to_dicts()}
        if imp:  # each cohort x horizon's sums of w^2 tau and w^2 over its treated rows
            out["tau"] = _tau_sums(imp, df, st2, w, yt2)
        if spec.get("want_c"):
            out.update(c_parts())
        return out

    beta2, g_x, g_lev, g_const, tau = state  # scores
    e2 = np.where(st2, yt2 - X2 @ beta2, 0.0)
    if imp:
        # Borusyak, Jaravel and Spiess: a treated row's residual is its effect less its cohort x
        # horizon's average effect (weights w^2), not less the estimate; untreated rows have none
        d, g, rel = _treated(imp, df)
        on = st2 & d
        avg = np.array([tau[k][0] / tau[k][1] for k in zip(g[on].tolist(), rel[on].tolist())])
        e2 = np.zeros(n)
        e2[on] = yt2[on] - avg
    zg = (X1 @ g_x if k_rep else np.zeros((n, k2))) + g_const
    for g in gcodes:
        zg = zg + g_lev[g]
    g_r = zg.copy()
    if u is not None:
        sz = np.zeros((nu, k2))
        np.add.at(sz, u[s1], w[s1, None] * zg[s1])
        g_r = g_r + (bbar - np.divide(sz, n_i[:, None], out=np.zeros_like(sz), where=n_i[:, None] > 0))[u]
    s = w2[:, None] * X2 * e2[:, None] - np.where(s1, w * e1, 0.0)[:, None] * g_r
    use = s1 | st2
    out = {"rss": float((w2 * e2 * e2).sum())}
    for sfx, cl, local in _score_clusters(plan, df):
        uq, inv = np.unique(cl[use], return_inverse=True)
        S = np.zeros((len(uq), k2))
        np.add.at(S, inv, s[use])
        if local:
            out.update({f"meat{sfx}": S.T @ S, f"G{sfx}": len(uq)})
        else:
            out.update({f"codes{sfx}": uq, f"scores{sfx}": S})
    return out


def _score_clusters(plan, df: pl.DataFrame) -> list:
    """The clusterings the GMM meat sums over: (suffix, codes, nested in the shard). One-way:
    the cluster; two-way: a, b and their intersection, coded a * levels_b + b (as sessions
    code it), nested in the shard when either is."""
    a = df[plan.cluster[1]].to_numpy().astype(np.int64)
    out = [("", a, bool(plan.cluster_local))]
    if plan.cluster2:
        b = df[plan.cluster2[1]].to_numpy().astype(np.int64)
        out += [("2", b, bool(plan.cluster2_local)),
                ("12", a * int(plan.cluster2[2]) + b, bool(plan.cluster_local or plan.cluster2_local))]  # fmt: skip
    return out


def _tau_sums(imp: dict, df: pl.DataFrame, st2: np.ndarray, w: np.ndarray, tau: np.ndarray) -> dict:
    """{(cohort, horizon): (sum of w^2 tau, sum of w^2, rows)} over the shard's treated stage-2 rows."""
    d, g, rel = _treated(imp, df)
    on = st2 & d
    if not on.any():
        return {}
    by = (
        pl.DataFrame({"g": g[on], "r": rel[on], "a": w[on] ** 2 * tau[on], "b": w[on] ** 2})
        .group_by("g", "r")
        .agg(pl.col("a").sum(), pl.col("b").sum(), n=pl.len())
    )
    return {(r_["g"], r_["r"]): (r_["a"], r_["b"], r_["n"]) for r_ in by.to_dicts()}


def _shard_forest(s1, u, nu, gcodes, P) -> dict:
    """The shard's part of the stage-1 FE graph: its crossing levels with a stage-1 row, and a
    spanning forest joining those its rows connect (through a shared unit, or one row's levels
    of several crossing FEs)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    g1 = [g[s1] for g in gcodes]
    levels = np.unique(np.concatenate(g1)) if g1 else np.zeros(0, np.int64)
    if not len(levels):
        return {"edges": np.zeros((0, 2), np.int64), "levels": levels}
    L = len(levels)
    idx = [np.searchsorted(levels, g) for g in g1]
    if u is not None:  # bipartite: units (after the L levels) to their rows' levels
        uu = u[s1] + L
        rows_, cols_ = np.concatenate([idx_ for idx_ in idx]), np.tile(uu, len(idx))
        size = L + nu
    else:  # one row's levels of several FEs
        rows_ = np.concatenate(idx[1:]) if len(idx) > 1 else np.zeros(0, np.int64)
        cols_ = np.tile(idx[0], len(idx) - 1) if len(idx) > 1 else np.zeros(0, np.int64)
        size = L
    g = sp.coo_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(size, size))
    _, lab = connected_components(g, directed=False)
    lab = lab[:L]
    # each level to its component's first level: at most L edges
    first = np.full(lab.max() + 1, -1, np.int64)
    order = np.arange(L)[::-1]
    first[lab[order]] = order
    edges = np.column_stack([levels, levels[first[lab]]])
    return {"edges": edges[edges[:, 0] != edges[:, 1]], "levels": levels}
