# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Gardner's (2021) two-stage difference-in-differences on a prepared, sharded dataset.

    r = dfeols.did2s(ds, "y", first_stage="~ 0 | unit + year", second_stage="~ i(rel_year, ref=-1)",
                     treatment="treat", cluster="state")

Stage 1 fits the outcome on the untreated rows (`treatment == 0`) with the first stage's FEs
(and covariates, if any): an ordinary `fit(subset=...)`, whose round 2 writes each stage-1
row's FE sum and residual (`predict`), and which keeps the crossing FEs' values
(`fixef=True`). Every row's outcome is then residualised, y~ = y - x b1 - alpha_i - lambda_t:
the crossing FEs' values come from the coordinator, and a local FE (the unit, nested in the
partition) from its own stage-1 rows in the same shard. Stage 2 regresses y~ on the second
stage's terms, with no FEs and no intercept.

The variance is the GMM one of Gardner (2021) and Butts's did2s (R, Stata), as pyfixest
computes it: V = B (sum_g psi_g psi_g') B with B = (X2'W X2)^-1 and the cluster score

    psi_g = X2_g'W e2_g - Gamma' X10_g'W e1_g,     Gamma = (X10'W X10)^-1 X1'W X2

(X1 the first stage's columns, FE dummies included, on every row; X10 the same with rows
outside the stage-1 sample zeroed; e1, e2 the two stages' residuals). No small-sample factor;
t tests on N - K degrees of freedom, as pyfixest (STATE Decisions 2026-12-01).

Gamma is solved as the stage-1 fit is: the local FE by its closed form within the shard,
the rest (covariates, crossing-FE dummies, net of the local FE) with stage 1's own Gram
matrix, which the coordinator already holds on the dense and sparse crossing-FE paths:

    Gamma_Z = A^-1 c,   c = sum_rows Z_r q_r',   q_r = w_r (X2_r [r in stage 2] - [r in stage 1] b_i / n_i)
    Gamma_i = b_i / n_i - (sum over unit i's stage-1 rows of w Z Gamma_Z) / n_i

with b_i the sum of w X2 over unit i's stage-2 rows and n_i the sum of w over its stage-1
rows. So the whole estimator is stage 1 (its singleton passes and two rounds), then two
passes over the shards: sums for b2 and c, then the scores.

Rows whose FEs can't be imputed (their unit or a crossing level has no stage-1 row, e.g.
always-treated units) leave stage 2 and are counted (`run["n_not_identified"]`, Stata's
e(N_noid)). Design: docs/did2s_design.md in the data-build project.
"""

from __future__ import annotations

import hashlib
import logging
import time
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
from .worker import ROW, _global_layout, _load, _reported_columns, _term_columns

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
    executor=None,
    workdir: str | None = None,
    label: str | None = None,
    crossing_fe: str = "auto",
    max_dummy_levels: int = 2000,
    drop_singletons: bool = True,
    collin_tol: float = 1e-9,
    log_every: float = 30.0,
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
        At most one FE nested in the partition (the unit); any number crossing it, on the
        dense or sparse path (not `crossing_fe="iterate"` yet).
    second_stage : str
        The treatment terms, no FEs: `"~ treat"` or `"~ i(rel_year, ref=-1)"`. No intercept,
        as the other implementations.
    treatment : str
        0/1 (or boolean) column; the first stage uses the rows where it is 0.
    cluster : str
        Cluster variable (encoded in prep), required as in pyfixest, R and Stata.
    weights : str, optional
        Analytic weights, used in both stages.
    executor, workdir, label, crossing_fe, max_dummy_levels, drop_singletons, collin_tol, log_every
        As `fit`. The workdir holds stage 1's fit (`stage1/`) and predictions (`stage1_pred/`).

    Returns
    -------
    Result
        Stage 2's coefficients with the GMM variance under vcov type `"gmm"` (the default);
        `run` adds `n_not_identified`, `stage1_N` and the stage-1 workdir.
    """
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    t_start = time.time()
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
    if treatment not in ds.columns:
        raise KeyError(f"did2s: treatment {treatment!r} not in the dataset")
    fes = " + ".join(t.label for t in f1.fe_terms)
    subset = f"{treatment} == 0"

    p1 = build_plan(ds, f1_text, cluster=cluster, vcov="iid", weights=weights,
                    max_dummy_levels=max_dummy_levels, drop_singletons=drop_singletons,
                    crossing_fe=crossing_fe, executor=executor, subset=subset)  # fmt: skip
    if p1.crossing_iterate:
        raise NotImplementedError(
            "did2s: the first stage's crossing FEs would be solved by conjugate gradient "
            f"({sum(L for *_, L in p1.global_fes):,} levels); not yet supported. crossing_fe='sparse' "
            "solves them on the coordinator if its memory allows"
        )
    if len(p1.local_fes) > 1:
        raise NotImplementedError(
            f"did2s: at most one first-stage FE nested in the partition, not {[n for n, _ in p1.local_fes]}"
        )
    if p1.cluster2:
        raise NotImplementedError("did2s: one-way clustering only")
    # stage 2's columns: its terms with no intercept, i() levels over every row
    p2 = build_plan(ds, f"{f2_text} | {fes}", cluster=cluster, weights=weights, executor=executor)
    x2_names = list(p2.colnames)
    if not x2_names:
        raise ValueError("did2s: the second stage has no regressors")

    spec_key = hashlib.sha1(
        repr((f1_text, f2_text, treatment, cluster, weights, drop_singletons)).encode()
    ).hexdigest()[:12]
    label = label or f"did2s-{spec_key}"
    wd = Path(workdir) if workdir else ds.root / "runs" / f"did2s-{spec_key}"
    wd.mkdir(parents=True, exist_ok=True)
    pred_dir = wd / "stage1_pred"

    # ---------------- stage 1 ----------------
    internals: dict = {}
    r1 = fit(ds, f1_text, subset=subset, cluster=cluster, vcov="iid", weights=weights, executor=executor,
             workdir=str(wd / "stage1"), label=f"{label}:stage1", crossing_fe=crossing_fe,
             max_dummy_levels=max_dummy_levels, drop_singletons=drop_singletons, collin_tol=collin_tol,
             log_every=log_every, record=False, predict=pred_dir, predict_keep=(ROW,), fixef=True,
             _internals=internals)  # fmt: skip
    plan1, lin = internals["plan"], internals["lin"]
    if plan1.crossing_iterate:  # build_plan said otherwise above; never silently wrong
        raise RuntimeError("did2s: stage 1 took the conjugate-gradient path")
    offs, zpos, P = _global_layout(plan1)
    lam = np.zeros(P)
    for (name, _, L), o in zip(plan1.global_fes, offs):
        lam[o : o + L] = r1.fixef[name][yname]
    k_rep = len(plan1.colnames)
    beta1 = np.zeros(k_rep)
    for nm, b in zip(internals["coefnames"], internals["coef"][:, 0]):
        beta1[plan1.colnames.index(nm)] = b
    ZtZ = internals["ZtZ"]
    k_tot = ZtZ.shape[0]
    kept_z = np.asarray(lin["kept_z"], np.int64)

    spec = {
        "plan": replace(plan1, subset=None, predict_keep=(ROW,), cache_dir=None),
        "x2_terms": f2.terms,
        "x2_vars": sorted(f2.variables - {yname}),
        "x2_cat_levels": p2.cat_levels,
        "k2": len(x2_names),
        "treatment": treatment,
        "pred_dir": str(pred_dir),
        "lam": lam,
        "beta1": beta1,
        "layout": (offs, zpos, P, k_rep, k_tot, plan1.const_hidden),
    }
    rows = {s["id"]: max(s["rows"], 1) for s in ds.shards}
    prog = Progress(wd, label=label, every=log_every)
    prog.add_stage("did2s_sums", rows, title="did2s stage 2 sums")
    prog.add_stage("did2s_scores", rows, title="did2s scores")

    # ---------------- pass B: stage 2's cross-products and Gamma's right-hand side ----------------
    k2 = len(x2_names)
    acc = {"XtX": np.zeros((k2, k2)), "Xty": np.zeros(k2), "c": np.zeros((k_tot, k2)), "n2": 0, "n_noid": 0,
           "rows": 0, "sumw2": 0.0, "sum_y": 0.0, "sum_y2": 0.0}  # fmt: skip

    def on_b(tid, r):
        for k in acc:
            acc[k] = acc[k] + r[k]

    tasks = [(s["id"], rows[s["id"]], (spec, s["id"], ds.shard_paths(s), None)) for s in ds.shards]
    prog.start("did2s_sums")
    executor.run(shard_did2s, tasks, on_b, prog, "did2s_sums")
    prog.finish("did2s_sums")
    N2 = int(acc["n2"])
    if N2 == 0:
        raise ValueError("did2s: no rows in stage 2 (none could be imputed)")
    keep2 = collinear_keep(acc["XtX"], collin_tol)
    k2i = np.flatnonzero(keep2)
    b2, bread = solve_spd(acc["XtX"][np.ix_(k2i, k2i)], acc["Xty"][k2i])
    beta2 = np.zeros(k2)
    beta2[k2i] = b2
    gamma = np.zeros((k_tot, k2))
    if len(kept_z):
        A = ZtZ[np.ix_(kept_z, kept_z)]
        gamma[kept_z] = np.linalg.solve((A + A.T) / 2, acc["c"][kept_z])

    # ---------------- pass C: scores ----------------
    meat = np.zeros((k2, k2))
    scores: list = []
    stats = {"rss": 0.0, "G_local": 0}

    def on_c(tid, r):
        nonlocal meat
        stats["rss"] += r["rss"]
        if "meat" in r:
            meat = meat + r["meat"]
            stats["G_local"] += r["G"]
        else:
            scores.append((r["codes"], r["scores"]))

    tasks = [(s["id"], rows[s["id"]], (spec, s["id"], ds.shard_paths(s), (beta2, gamma))) for s in ds.shards]
    prog.start("did2s_scores")
    executor.run(shard_did2s, tasks, on_c, prog, "did2s_scores")
    prog.finish("did2s_scores")
    if plan1.cluster_local:
        G = stats["G_local"]
    else:
        allc = np.concatenate([c for c, _ in scores]) if scores else np.zeros(0, np.int64)
        uniq, inv = np.unique(allc, return_inverse=True)
        S = np.zeros((len(uniq), k2))
        if len(allc):
            np.add.at(S, inv, np.concatenate([s for _, s in scores]))
        meat, G = S.T @ S, len(uniq)
    V = bread @ meat[np.ix_(k2i, k2i)] @ bread
    rss = stats["rss"]
    tss = acc["sum_y2"] - acc["sum_y"] ** 2 / acc["sumw2"] if acc["sumw2"] else float("nan")
    names = [x2_names[i] for i in k2i]
    dropped = [x2_names[i] for i in range(k2) if not keep2[i]]
    if dropped:
        log.info("did2s %s: dropped collinear regressors: %s", label, dropped)
    log.info("did2s %s: stage 2 on %s rows (%s not identified), %s clusters", label, f"{N2:,}",
             f"{int(acc['n_noid']):,}", f"{G:,}")  # fmt: skip
    res = Result(
        formula=f"{f2_text} (stage 1: {f1_text}, untreated {subset})",
        label=label,
        coefnames=names,
        outcomes={
            yname: {
                "coef": b2,
                "vcov": {VCOV: (V, float(N2 - len(k2i)))},
                "rss": float(rss),
                "tss": float(tss),
            }
        },  # fmt: skip
        N=N2,
        N_dropped=int(acc["rows"]) - N2,
        G=G,
        cluster=cluster,
        fe=r1.fe,
        fe_levels=r1.fe_levels,
        collinear=dropped,
        vcov_default=VCOV,
        seconds=time.time() - t_start,
        workdir=str(wd),
        options={
            "estimator": "did2s",
            "first_stage": first_stage,
            "second_stage": second_stage,
            "treatment": treatment,
            "cluster": cluster,
            "weights": weights,
            "crossing_fe": crossing_fe,
            "drop_singletons": drop_singletons,
            "collin_tol": collin_tol,
        },  # fmt: skip
        run={
            "n_not_identified": int(acc["n_noid"]),
            "stage1_N": r1.N,
            "stage1_workdir": r1.workdir,
            "rows_read": int(acc["rows"]),
            "vcov": "two-stage GMM (Gardner 2021), no small-sample factor",
        },  # fmt: skip
    )
    res.save(wd / "result.json")
    return res


def _x2_columns(spec: dict, df: pl.DataFrame) -> np.ndarray:
    cols: list = []
    for term in spec["x2_terms"]:
        cols.extend(_term_columns(term, df, spec["x2_cat_levels"]))
    n = df.height
    X = np.column_stack([c if c.ndim == 2 else c[:, None] for c in cols]) if cols else np.zeros((n, 0))
    if X.shape[1] != spec["k2"]:
        raise RuntimeError(f"did2s: built {X.shape[1]} stage-2 columns, expected {spec['k2']}")
    return X


def shard_did2s(spec: dict, shard_id: int, files: list[str], state) -> dict:
    """One shard of did2s's pass B (state None: stage 2's cross-products and Gamma's
    right-hand side c) or pass C (state = (b2, Gamma): residuals and cluster scores)."""
    plan = spec["plan"]
    offs, zpos, P, k_rep, k_tot, const_hidden = spec["layout"]
    D_col = spec["treatment"]
    df = _load(plan, files, extra=(*spec["x2_vars"], D_col, ROW), shard_id=shard_id)
    df = df.filter(pl.col(D_col).is_not_null())
    n_rows = df.height
    Dv = df[D_col].cast(pl.Float64).to_numpy()
    bad = ~((Dv == 0) | (Dv == 1))
    if bad.any():
        raise ValueError(f"did2s: treatment {D_col!r} takes values other than 0 and 1 (e.g. {Dv[bad][0]!r})")
    n = n_rows
    y = df[plan.formula.depvars[0]].to_numpy().astype(np.float64)
    w = df[plan.weights].to_numpy().astype(np.float64) if plan.weights else np.ones(n)

    # stage 1: its rows (the fit's sample, singletons gone), residuals e1 and FE sums d
    rows = df[ROW].to_numpy().astype(np.int64)
    s1, e1, dsum = np.zeros(n, bool), np.zeros(n), np.full(n, np.nan)
    pf = Path(spec["pred_dir"]) / f"part-{shard_id:05d}.parquet"
    if pf.exists() and n:
        pr = pl.read_parquet(pf, columns=[ROW, "d", "resid"])
        pos = np.full(int(max(rows.max(), pr[ROW].max() or 0)) + 1, -1, np.int64)
        pos[rows] = np.arange(n)
        at = pos[pr[ROW].to_numpy().astype(np.int64)]
        if (at < 0).any():
            raise RuntimeError(f"did2s: shard {shard_id}: stage-1 rows missing from the full sample")
        s1[at] = True
        e1[at] = pr["resid"].to_numpy()
        dsum[at] = pr["d"].to_numpy()

    # every row's crossing FEs (NaN: a level with no stage-1 rows) and its local FE from its
    # unit's stage-1 rows (all equal d - lambda there; the mean takes rounding out)
    gcodes = [df[c].to_numpy().astype(np.int64) + o for (_, c, _), o in zip(plan.global_fes, offs)]
    lam_r = sum((spec["lam"][g] for g in gcodes), np.zeros(n))
    X1 = _reported_columns(plan, df, n)
    xb1 = X1 @ spec["beta1"] if k_rep else np.zeros(n)
    if plan.local_fes:
        u, nu = densify(df[plan.local_fes[0][1]].to_numpy())
        cnt = np.bincount(u[s1], minlength=nu)
        tot = np.bincount(u[s1], weights=(dsum - lam_r)[s1], minlength=nu)
        with np.errstate(invalid="ignore", divide="ignore"):
            alpha_u = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        alpha = alpha_u[u]
    else:
        u, nu, alpha = None, 0, np.zeros(n)
    ytil = y - xb1 - alpha - lam_r
    imputable = np.isfinite(ytil)

    # stage 2's rows: complete in its variables and imputable
    x2ok = np.ones(n, bool)
    for v in spec["x2_vars"]:
        col = df[v]
        ok = col.is_not_null().to_numpy()
        if col.dtype.is_float():
            ok &= col.is_finite().fill_null(False).to_numpy()
        x2ok &= ok
    st2 = x2ok & imputable
    X2 = np.zeros((n, spec["k2"]))
    if st2.any():
        X2[st2] = _x2_columns(spec, df.filter(pl.Series(st2)))
    w2 = np.where(st2, w, 0.0)
    yt2 = np.where(st2, ytil, 0.0)

    # Gamma's per-unit pieces: b_i (stage-2 sums of w X2) over n_i (stage-1 weight)
    if u is not None:
        b = np.zeros((nu, spec["k2"]))
        np.add.at(b, u, w2[:, None] * X2)
        n_i = np.bincount(u[s1], weights=w[s1], minlength=nu)
        bbar = np.divide(b, n_i[:, None], out=np.zeros_like(b), where=n_i[:, None] > 0)

    def z_times(V: np.ndarray, out_rows: np.ndarray) -> np.ndarray:
        """Each row's Z_r V (Z: covariates, crossing dummies, hidden constant; V k_tot x k2)."""
        R = X1 @ V[:k_rep] if k_rep else np.zeros((n, V.shape[1]))
        lev = np.zeros((P, V.shape[1]))
        has = zpos >= 0
        lev[has] = V[zpos[has]]
        for g in gcodes:
            R = R + lev[g]
        if const_hidden:
            R = R + V[k_tot - 1]
        return R[out_rows] if out_rows is not None else R

    if state is None:  # pass B
        q = w2[:, None] * X2
        if u is not None:
            q = q - np.where(s1, w, 0.0)[:, None] * bbar[u]
        c = np.zeros((k_tot, spec["k2"]))
        if k_rep:
            c[:k_rep] = X1.T @ q
        lev = np.zeros((P, spec["k2"]))
        for g in gcodes:
            np.add.at(lev, g, q)
        has = zpos >= 0
        c[zpos[has]] += lev[has]
        if const_hidden:
            c[k_tot - 1] += q.sum(0)
        return {
            "XtX": X2.T @ (w2[:, None] * X2),
            "Xty": X2.T @ (w2 * yt2),
            "c": c,
            "n2": int(st2.sum()),
            "n_noid": int((x2ok & ~imputable).sum()),
            "rows": n_rows,
            "sumw2": float(w2.sum()),
            "sum_y": float((w2 * yt2).sum()),
            "sum_y2": float((w2 * yt2 * yt2).sum()),
        }

    beta2, gamma = state  # pass C
    e2 = np.where(st2, yt2 - X2 @ beta2, 0.0)
    zg = z_times(gamma, None)
    g_r = zg.copy()
    if u is not None:
        sz = np.zeros((nu, spec["k2"]))
        np.add.at(sz, u[s1], (w[s1, None] * zg[s1]))
        g_unit = bbar - np.divide(sz, n_i[:, None], out=np.zeros_like(sz), where=n_i[:, None] > 0)
        g_r = g_r + g_unit[u]
    s = w2[:, None] * X2 * e2[:, None] - np.where(s1, w * e1, 0.0)[:, None] * g_r
    cl = df[plan.cluster[1]].to_numpy()
    use = s1 | st2
    uq, inv = np.unique(cl[use], return_inverse=True)
    S = np.zeros((len(uq), spec["k2"]))
    np.add.at(S, inv, s[use])
    out = {"rss": float((w2 * e2 * e2).sum())}
    if plan.cluster_local:
        out.update(meat=S.T @ S, G=len(uq))
    else:
        out.update(codes=uq, scores=S)
    return out
