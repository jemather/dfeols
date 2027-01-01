# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Shard-level work. These functions run on workers and must stay picklable.

Singletons (`shard_singletons`): with FEs that cross the partition, singletons
are found over all FEs at once in passes over the shards (see
estimate._drop_singletons); each shard's keep mask goes to plan.keep_dir.

Round 1 (`shard_round1`): build the design for one shard, drop singletons,
demean by FEs nested in the partition key, and return cross-products.
The demeaned arrays are cached to disk for round 2.

Round 2 (`shard_round2`): residuals, RSS and the meat of the sandwich, from linear
maps of the round-1 columns that the coordinator passes (OLS and IV alike).

Plan C (`shard_matvec`, crossing_fe="iterate"): one conjugate-gradient step for the
crossing-FE coefficients, M p = D'W Q D p with Q the within-local-FEs residual maker,
for a block p the coordinator broadcasts. A shard keeps its codes and weights in
process memory between steps (_ITER_CACHE), so a step reads nothing from disk.

IV (docs/design/iv.md): the endogenous regressors are built into the outcome block,
after the outcomes, so they are demeaned (and partialled against crossing-FE dummies)
like an outcome; the excluded instruments go into the regressor block after the
reported regressors, before the dummies.
"""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
import uuid
from collections import OrderedDict

try:
    import resource
except ImportError:  # pragma: no cover (Windows)
    resource = None
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit

from .crossing import FAN_IN, NNZ_BYTES, BlockFile, sorted_unique
from .demean import col_blocks, demean, densify, drop_singletons, weighted_ss
from .formula import Formula, Term
from .linalg import shard_centered_ss, weighted_cross
from .rowhash import rowset

# Sparse path: above this many crossing-FE levels a shard returns its Gram matrix sparse
SPARSE_GRAM_LEVELS = 2000

# Plan C: shard state kept between conjugate-gradient steps, up to a budget (no eviction).
# Its budget is the plan's (crossing.iter_cache_budget: a share of a worker's memory), or
# DFEOLS_ITER_CACHE_GB if set, else ITER_CACHE_DEFAULT_GB. A fit's first entry on a worker
# drops every earlier fit's: the module outlives fits, and D5 (job 35888031) ran pair x year
# after fare on workers still holding fare's 8 GB of state, 15-17 GB idle of 22 GiB, until
# round-1 tasks pushed them past the nanny's 95% limit.
# A worker runs several tasks at once in threads that share the module, so every access to
# _ITER_CACHE holds _ITER_LOCK: job 35991256 (D11 R1 L2) lost 43 round-1 tasks to KeyError when
# threads cleared the previous fit's entries together (`del` of a key another thread had deleted).
_ITER_CACHE: OrderedDict = OrderedDict()
_ITER_LOCK = threading.Lock()
ITER_CACHE_DEFAULT_GB = 8.0


def iter_cache_drop(token: str, sid: int | None = None) -> None:
    """Forget this process's cached shard state for fit `token` (one shard, or all of them)."""
    with _ITER_LOCK:
        if sid is not None:
            _ITER_CACHE.pop((token, sid), None)
        else:
            for k in [k for k in _ITER_CACHE if k[0] == token]:
                del _ITER_CACHE[k]


def iter_cache_keep(token: str, owners: dict, dask_worker=None) -> int:
    """Drop this worker's cached state for fit `token` on shards whose affinity owner
    (owners: shard id -> worker address, DaskExecutor's map) is another worker: a task that
    ran away from its owner cached its shard there too, and the stale copy took budget that
    the shards still to be cached needed (D11 L3 job 36097608: hits fell from 554 of 1,443 to
    44-65 within 30 steps). Run by Client.run, which passes dask_worker. Returns the number
    dropped."""
    if dask_worker is None:
        try:
            from distributed import get_worker

            dask_worker = get_worker()
        except Exception:
            return 0
    me = dask_worker.address
    with _ITER_LOCK:
        gone = [k for k in _ITER_CACHE if k[0] == token and owners.get(k[1], me) != me]
        for k in gone:
            del _ITER_CACHE[k]
    return len(gone)


def iter_cache_in_use() -> int:
    """Bytes of shard state in this process's _ITER_CACHE (crossing.combine_parts's room)."""
    with _ITER_LOCK:
        return int(sum(v[-1] for v in _ITER_CACHE.values()))


def _iter_cache_bytes(plan) -> float:
    env = os.environ.get("DFEOLS_ITER_CACHE_GB")
    if env:
        return float(env) * 1e9
    return float(plan.iter_cache_bytes or ITER_CACHE_DEFAULT_GB * 1e9)


@dataclass
class Plan:
    """Everything a worker needs, resolved once on the coordinator."""

    formula: Formula
    spec_id: str
    local_fes: list[tuple[str, str]]  # (name, column) nested in partition
    global_fes: list[tuple[str, str, int]]  # (name, column, n_levels) -> dummies
    cluster: tuple[str, str, int] | None  # (name, column, n_levels)
    cluster_local: bool  # cluster nested in partition key
    weights: str | None
    cat_levels: dict[str, list]  # categorical var -> global sorted levels
    colnames: list[str]  # reported regressors (incl. intercept)
    n_dummy: int  # global-FE dummy columns appended after
    vcov_types: tuple[str, ...]
    cache_dir: str | None
    drop_singletons: bool = True
    fe_tol: float = 1e-10
    fe_maxiter: int = 100_000
    fe_method: str = "auto"  # auto | exact | iterate
    sparse_global: bool = False  # crossing FEs via per-level sums, no dense dummies
    crossing_iterate: bool = False  # plan C: crossing-FE coefficients by distributed CG
    iter_token: str | None = None  # plan C: names this fit's shard state in _ITER_CACHE
    iter_cache_bytes: int = 0  # plan C: a worker's budget for that state (0: the default)
    cg_checkpoint: str | None = None  # plan C with a pass per step: where its CG state is kept
    level_nnz: int = 0  # plan C: most nonzeros of A a shard returns (0: no level space)
    part_nnz: int = 0  # and at most this many, for the workers' memory (0: level_nnz alone)
    xtab: bool = False  # plan C, two crossing FEs: round 1 also returns their cross-tab (crossing.XtabSolve)
    keep_dir: str | None = None  # per-shard singleton keep masks (when FEs cross the partition)
    row_key_cols: tuple[str, ...] = ()  # raw columns hashed into the record's row_key
    endog_names: list[str] = field(default_factory=list)  # IV: endogenous columns (outcome block)
    inst_names: list[str] = field(default_factory=list)  # IV: excluded instruments (regressor block)
    # sessions' created variables: the sample is the declared variables' (listwise deletion on
    # `filter_vars`, not on the outcomes), and each (name, expression) in `created` is computed
    # from raw columns after it; rows where one is missing are counted, not dropped
    filter_vars: tuple[str, ...] | None = None
    created: tuple[tuple[str, str], ...] = ()
    # sessions' permutation draws (dfeols.permute.placebo_columns): placebo treatments made
    # on each shard's sample from a unit -> donor table, after its rows are settled
    placebo: dict | None = None
    # two-way clustering: the second cluster (name, column, n_levels) and whether it is nested
    # in the partition key; round 2 adds its meat and the intersection's (prefixes c1_, c2_)
    cluster2: tuple[str, str, int] | None = None
    cluster2_local: bool = False
    # varying slopes (fe[x], fe[[x]]): FE key -> (slope variables, whether the FE keeps its
    # intercept); FEs not in it are plain
    slopes: dict[str, tuple[tuple[str, ...], bool]] = field(default_factory=dict)
    # fit(predict=...): round 2 writes each row's xb, d (the FEs' sum) and residual here,
    # with these raw columns carried along (read only for that; they don't touch the sample)
    predict_dir: str | None = None
    predict_keep: tuple[str, ...] = ()
    # GLM by IRLS (dfeols.glm): per-shard Parquet files of extra columns aligned to the
    # shard's raw rows (the working response and weights), joined before any row is
    # dropped; and, in round 2, the family and where to write the next iteration's columns
    sidecar_dir: str | None = None
    sidecar_cols: tuple[str, ...] = ()
    glm: dict | None = None
    # IRLS warm start (dfeols.glm, as fixest and ppmlhdfe): (read dir, write dir). Round 1
    # starts each shard's local demeaning from the previous iteration's solution and saves
    # its own for the next (_warm_start / _warm_save)
    glm_warm: tuple[str, str] | None = None
    # fit_glm(cells=True): the cell data's columns {"n": rows in the cell, "w": its prior
    # weight, "y": its mean outcome, "s2", "s1", "p2": sums of pw^2 y^2, pw^2 y and pw^2}, read with
    # the rows. N counts rows (round 1's n_count), and round 2's hetero meat is the rows'
    # (_cells_hetero), as if each cell were its rows
    cells_glm: dict | None = None
    # fit(subset=...): a row condition on raw columns (expr.condition), applied before
    # listwise deletion; its columns are read only for it
    subset: str | None = None
    # fit(scores=True): round 2 returns the per-cluster score sums even when the cluster is
    # nested in the partition, for the coefficients' influence (dfeols.influence)
    keep_scores: bool = False
    # event-time dummies (dfeols.sunab, dfeols.eventstudy): {"name", "cohort", "period",
    # "cells", "n", "drop"}. Each row gets the integer column `name`: the dummy (1..n) that
    # `cells`, a list of (cohort, period - cohort, dummy), gives its cohort and relative
    # period, 0 when it has none, so `i(name, ref=0)` is one column per dummy. Rows whose
    # cohort is in `drop` (always treated) leave the sample. "demean", if there, lists (name,
    # variable, ((cohort, mean), ...)): the column `name` is the variable less its cohort's mean
    # (dfeols.etwfe's covariates).
    factor: dict | None = None

    @property
    def k_x(self) -> int:
        """Regressor-block columns before the crossing-FE dummies."""
        return len(self.colnames) + len(self.inst_names)

    def fe_slopes(self, key: str) -> tuple[str, ...]:
        return self.slopes.get(key, ((), True))[0]

    def fe_intercept(self, key: str) -> bool:
        return self.slopes.get(key, ((), True))[1]

    @property
    def fe_keys(self) -> list[str]:
        """Every FE, local then crossing (the order of fe_levels and nesting flags)."""
        return [n for n, _ in self.local_fes] + [n for n, *_ in self.global_fes]

    @property
    def fe_labels(self) -> list[str]:
        """Each FE as the formula names it, with its slopes: unit, unit[t], unit[[t]]."""
        from .formula import FETerm

        return [FETerm(k, self.fe_slopes(k), self.fe_intercept(k)).label for k in self.fe_keys]

    @property
    def local_intercept(self) -> list[bool]:
        return [self.fe_intercept(n) for n, _ in self.local_fes]

    @property
    def const_hidden(self) -> bool:
        """A constant column after the dummies, not reported: it stands in for the crossing
        dummies' dropped first levels when no local FE has an intercept. (With only slope-only
        FEs, fe[[x]], the constant is a reported regressor instead, as in fixest.)"""
        return any(self.fe_intercept(n) for n, *_ in self.global_fes) and not any(self.local_intercept)

    def local_slope_columns(self, df) -> list:
        """Per local FE, its slope variables as an (n, s) array, or None for a plain FE."""
        out = []
        for name, _ in self.local_fes:
            v = self.fe_slopes(name)
            out.append(np.column_stack([df[c].to_numpy().astype(np.float64) for c in v]) if v else None)
        return out


def plan_columns(f: Formula, cat_levels: dict[str, list], has_fe: bool):
    """Reported regressors. With any FE the constant is absorbed (with only
    dummy FEs it is kept as a hidden column after the dummies, standing in
    for their dropped first level, and is not reported)."""
    return (["Intercept"] if f.intercept and not has_fe else []) + term_names(f.terms, cat_levels)


def term_names(terms, cat_levels: dict[str, list]) -> list[str]:
    """Column names of `terms`, one per column `_term_columns` builds."""
    names: list[str] = []
    for t in terms:
        if t.cat is None:
            names.append(":".join(t.conts))
            continue
        levels = list(cat_levels[t.cat])
        if t.ref is not None:
            levels = [l for l in levels if l != t.ref]
        elif t.drop_first:
            levels = levels[1:]
        for l in levels:
            lab = f"{t.cat}::{l}"
            names.append(lab + (":" + ":".join(t.conts) if t.conts else ""))
    return names


def _term_columns(t: Term, df: pl.DataFrame, cat_levels: dict[str, list]) -> list[np.ndarray]:
    base = None
    for v in t.conts:
        a = df[v].to_numpy().astype(np.float64)
        base = a if base is None else base * a
    if t.cat is None:
        return [base]
    levels = list(cat_levels[t.cat])
    if t.ref is not None:
        levels = [l for l in levels if l != t.ref]
    elif t.drop_first:
        levels = levels[1:]
    c = df[t.cat].to_numpy()
    out = []
    for l in levels:
        d = (c == l).astype(np.float64)
        out.append(d if base is None else d * base)
    return out


def sidecar_path(folder, shard_id: int) -> Path:
    return Path(folder) / f"part-{shard_id:05d}.parquet"


# the raw row position within a shard's files, before any row is dropped: fit(predict_keep=[ROW])
ROW = "__row"


def _load(
    plan: Plan,
    files: list[str],
    dropped: dict | None = None,
    extra: tuple[str, ...] = (),
    shard_id: int | None = None,
):
    """The shard's rows for this spec. `dropped`, if given, gets the rows removed by
    reason (subset, missing, non_finite, zero_weights), for the record's sample counts.
    `extra` columns are read too but play no part in which rows are kept. With
    plan.subset, rows where it does not hold go first (counted as "subset"), so the other
    counts are of rows in the subset."""
    f = plan.formula
    created = dict(plan.created)
    placebo = set(plan.placebo["names"]) if plan.placebo else set()
    sample = set(plan.filter_vars) if plan.filter_vars is not None else set(f.variables)
    cols = sample | (set(f.variables) - set(created) - placebo)
    fac = plan.factor
    if fac:  # the cell column is made below; its cohort and period are read (and must not be null)
        made = factor_made(fac)
        sample = (sample - made) | {fac["cohort"], fac["period"]}
        cols = (cols - made) | {fac["cohort"], fac["period"]}
    cols.update(c for _, c in plan.local_fes)
    cols.update(c for _, c, _ in plan.global_fes)
    if plan.cluster:
        cols.add(plan.cluster[1])
    if plan.cluster2:
        cols.add(plan.cluster2[1])
    if plan.weights:
        cols.add(plan.weights)
    cols.update(plan.row_key_cols)
    if plan.cells_glm:
        cols.update(plan.cells_glm.values())
    raw = set()
    if created:
        from .expr import columns as _expr_columns

        for e in created.values():
            raw.update(_expr_columns(e))
    if plan.placebo:
        raw.update(c for c in (plan.placebo["by"], plan.placebo.get("time")) if c)
        if plan.placebo.get("rows") and plan.placebo.get("within"):  # row permutation's strata
            raw.add(plan.placebo["within"])
        for _, e in plan.placebo.get("extra") or ():  # interactions of the treatment, per draw
            from .expr import columns as _expr_columns

            raw.update(set(_expr_columns(e)) - {plan.placebo["treat"]})
        if plan.placebo.get("expression"):  # an attribute's permutation recomputes the treatment
            from .expr import columns as _expr_columns

            raw.update(_expr_columns(plan.placebo["expression"]))
    sub = set()
    if plan.subset:
        from .expr import columns as _expr_columns

        sub = set(_expr_columns(plan.subset))
    side = set(plan.sidecar_cols)
    extra = tuple(c for c in extra if c != ROW)  # ROW is made here, not read
    df = pl.read_parquet(files, columns=sorted((cols | raw | sub | set(extra)) - side))
    if plan.sidecar_dir:
        if shard_id is None:
            raise RuntimeError("a fit with sidecar columns needs the shard id to read them")
        sc = pl.read_parquet(sidecar_path(plan.sidecar_dir, shard_id), columns=list(plan.sidecar_cols))
        if sc.height != df.height:
            raise RuntimeError(f"shard {shard_id}: sidecar has {sc.height} rows, the shard {df.height}")
        df = df.hstack(sc)
    if plan.glm or plan.glm_warm or ROW in plan.predict_keep:
        # the raw row position: round 2 writes the next GLM sidecar aligned to it, round 1 the
        # warm start; predict_keep=["__row"] carries it (did2s joins its stage 1 by it)
        df = df.with_row_index(ROW)
    # listwise deletion on the variables of this spec (a session's: its declared variables)
    num = [c for c in sorted(sample) if df.schema[c].is_float()]
    n_read = df.height
    if plan.subset:  # after __row, so a GLM sidecar stays aligned to the raw rows
        from .expr import condition as _condition

        df = df.filter(_condition(plan.subset))
    n = [df.height]
    df = df.drop_nulls(subset=sorted(cols)) if (raw | sub | set(extra)) - cols else df.drop_nulls()
    n.append(df.height)
    if num:
        df = df.filter(pl.all_horizontal([pl.col(c).is_finite() for c in num]))
    n.append(df.height)
    if plan.weights:
        df = df.filter(pl.col(plan.weights) > 0)
    n.append(df.height)
    if dropped is not None:
        dropped.update(
            {"rows": n_read, "missing": n[0] - n[1], "non_finite": n[1] - n[2], "zero_weights": n[2] - n[3]}
        )
        if plan.subset:
            dropped["subset"] = n_read - n[0]
    if fac:
        df = _factor_column(df, fac, dropped)
    if created:
        from .expr import compile as _expr

        # missing: null, or not finite (log of 0); counted (the session refuses the variable)
        # and set to 0 so the shard's work goes on
        df = df.with_columns([_expr(e).alias(name) for name, e in created.items()]).with_columns(
            [pl.when(pl.col(n).is_finite()).then(pl.col(n)).otherwise(None).alias(n) for n in created]
        )
        if dropped is not None:
            dropped["created_missing"] = {name: int(df[name].is_null().sum()) for name in created}
        df = df.with_columns([pl.col(name).fill_null(0.0) for name in created])
    return df


def factor_made(fac: dict | None) -> set:
    """The columns Plan.factor makes at load time (not in the dataset)."""
    return {fac["name"], *(d[0] for d in fac.get("demean", ()))} if fac else set()


def _factor_column(df: pl.DataFrame, fac: dict, dropped: dict | None = None) -> pl.DataFrame:
    """Plan.factor's cell column on a shard's rows, in their order; always-treated cohorts'
    rows are removed first (counted in dropped["always_treated"])."""
    co, pe = pl.col(fac["cohort"]).cast(pl.Int64), pl.col(fac["period"]).cast(pl.Int64)
    if fac["drop"]:
        n = df.height
        df = df.filter(~co.is_in(list(fac["drop"])))
        if dropped is not None:
            dropped["always_treated"] = n - df.height
    cells = fac["cells"]
    table = pl.DataFrame(
        {"__fc": [c for c, _, _ in cells], "__fr": [r for _, r, _ in cells], fac["name"]: [i for _, _, i in cells]},
        schema={"__fc": pl.Int64, "__fr": pl.Int64, fac["name"]: pl.Int64},
    )
    df = (
        df.with_columns(co.alias("__fc"), (pe - co).alias("__fr"))
        .join(table, on=["__fc", "__fr"], how="left", maintain_order="left")
        .with_columns(pl.col(fac["name"]).fill_null(0))
    )
    for name, var, means in fac.get("demean", ()):
        m = pl.DataFrame({"__fc": [c for c, _ in means], "__fm": [v for _, v in means]},
                         schema={"__fc": pl.Int64, "__fm": pl.Float64})  # fmt: skip
        df = (
            df.join(m, on="__fc", how="left", maintain_order="left")
            .with_columns((pl.col(var).cast(pl.Float64) - pl.col("__fm").fill_null(0.0)).alias(name))
            .drop("__fm")
        )
    return df.drop("__fc", "__fr")


def _outcome_block(plan: Plan, df, n: int) -> np.ndarray:
    """Outcomes, then (IV) the endogenous regressors' columns."""
    f = plan.formula
    cols = [df[y].to_numpy().astype(np.float64) for y in f.depvars] if n else []
    for t in f.endog:
        cols.extend(_term_columns(t, df, plan.cat_levels) if n else [])
    width = len(f.depvars) + len(plan.endog_names)
    return np.column_stack(cols) if n else np.zeros((0, width))


def _maxrss_gb() -> float:
    """Peak resident memory of this worker process so far (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6 if resource else float("nan")


def _cache_path(plan: Plan, shard_id: int) -> Path:
    return Path(plan.cache_dir) / plan.spec_id / f"shard_{shard_id:06d}.npz"


def _keep_path(plan: Plan, shard_id: int) -> Path:
    return Path(plan.keep_dir) / f"shard_{shard_id:06d}.npy"


def _read_keep(plan: Plan, shard_id: int, n: int) -> np.ndarray:
    """A shard's keep mask: the passes' .npy, or a session's packed copy (.bits.npy, one bit
    a row, kept with the demeaned data so created variables get the same rows)."""
    p = _keep_path(plan, shard_id)
    if p.exists():
        return np.load(p)
    return np.unpackbits(np.load(p.with_suffix(".bits.npy")), count=n).astype(bool)


def _sparse_count(lv: np.ndarray, inv: np.ndarray, keep: np.ndarray):
    """Kept rows per level as (levels, counts), levels with none left out."""
    cnt = np.bincount(inv[keep], minlength=len(lv))
    nz = cnt > 0
    return lv[nz], cnt[nz]


def shard_singletons(plan: Plan, shard_id: int, files: list[str], gcount, first: bool) -> dict:
    """One pass of singleton removal over every FE, as fixest and reghdfe do.

    gcount: per crossing FE, the count of kept rows in each level over all shards
    after the previous pass (None on the first pass, which drops local-FE
    singletons only). Other shards only drop rows, so gcount minus this shard's
    own rows plus its current rows is an upper bound on a level's true count: a
    row is dropped only if it is truly alone, and anything missed is caught on a
    later pass. Writes the keep mask and returns this shard's level counts.

    Works in the shard's own levels (np.unique) and returns them sparse, (levels, counts):
    a dense count per crossing level made every task allocate and ship L int64s (D6 r4,
    15.5M location x day levels: 124 MB per shard, 540 GB to the coordinator over 4,355
    shards; singletons1 ran at a third of r1's speed)."""
    t0 = time.perf_counter()
    df = _load(plan, files, shard_id=shard_id)  # the same rows round 1 sees (listwise deletion included)
    n0 = df.height
    keep = np.ones(n0, bool) if first else np.load(_keep_path(plan, shard_id))
    # only FEs with an intercept have singletons (fixest: a slope-only FE drops none)
    local = [densify(df[c].to_numpy())[0] for n, c in plan.local_fes if plan.fe_intercept(n)]
    glob = []  # (this shard's levels, each row's index into them)
    for n, c, _L in plan.global_fes:
        if plan.fe_intercept(n):
            lv, inv = np.unique(df[c].to_numpy().astype(np.int64), return_inverse=True)
            glob.append((lv, inv.ravel()))
    before = int(keep.sum())
    others = None
    if gcount is not None:
        others = [
            np.asarray(gc)[lv] - np.bincount(inv[keep], minlength=len(lv)) for gc, (lv, inv) in zip(gcount, glob)
        ]
    changed = n0 > 0
    while changed:
        changed = False
        for c in local:
            cnt = np.bincount(c[keep], minlength=int(c.max()) + 1)
            bad = keep & (cnt[c] <= 1)
            if bad.any():
                keep &= ~bad
                changed = True
        for i, (lv, inv) in enumerate(glob if others is not None else ()):
            cnt = others[i] + np.bincount(inv[keep], minlength=len(lv))
            bad = keep & (cnt[inv] <= 1)
            if bad.any():
                keep &= ~bad
                changed = True
    p = _keep_path(plan, shard_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    # a name of its own: a late task's copy (DaskExecutor) may write the same file at once
    tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex[:8]}.tmp.npy")
    np.save(tmp, keep)
    os.replace(tmp, p)
    return {
        "shard": shard_id,
        "dropped": before - int(keep.sum()),
        # the coordinator counts a pass's drops from these (_drop_singletons): a rerun of a task
        # whose first attempt already wrote the mask reports dropped 0 (H L2 36294727)
        "kept": int(keep.sum()),
        "gcount": [_sparse_count(lv, inv, keep) for lv, inv in glob],
        "timing": {"total": time.perf_counter() - t0, "maxrss_gb": _maxrss_gb()},
    }


def shard_round1(plan: Plan, shard_id: int, files: list[str]) -> dict:
    out, _ = _round1(plan, shard_id, files, write_cache=True)
    return out


def _global_layout(plan: Plan):
    """Combined level index over all global FEs, and each level's column in Z
    (-1 for the dropped first level of each FE)."""
    offs, zpos, o, zo = [], [], 0, plan.k_x
    for _, _, L in plan.global_fes:
        offs.append(o)
        zpos.append(np.r_[-1, zo + np.arange(L - 1)])
        o += L
        zo += L - 1
    return np.array(offs, np.int64), np.concatenate(zpos) if zpos else np.zeros(0, np.int64), o


def _global_matrix(df, plan: Plan, n: int):
    """Sparse n x P indicator matrix of all global FE levels."""
    import scipy.sparse as sp

    offs, _, P = _global_layout(plan)
    cols = (
        np.concatenate(
            [df[c].to_numpy().astype(np.int64) + off for (_, c, _), off in zip(plan.global_fes, offs)]
        )
        if n
        else np.zeros(0, np.int64)
    )
    rows = np.tile(np.arange(n), len(plan.global_fes))
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, P)), cols.reshape(
        len(plan.global_fes), n
    )


def shard_xtab(gcodes: np.ndarray, w: np.ndarray, P1: int, P: int) -> tuple[np.ndarray, np.ndarray]:
    """The cross-tab of two crossing FEs over this shard's rows: sorted distinct keys
    level1 * P2 + level2 (each FE's own codes; FE 2's start at P1 of P levels) and the sum of
    w over each pair's rows."""
    P2 = P - P1
    key = gcodes[0].astype(np.int64) * P2 + (gcodes[1].astype(np.int64) - P1)
    u, inv = np.unique(key, return_inverse=True)
    return u, np.bincount(inv.ravel(), weights=w, minlength=len(u))


def _fe_matrix(codes: np.ndarray, P: int):
    """n x P indicator of one crossing FE's levels (codes carry its offset)."""
    import scipy.sparse as sp

    n = len(codes)
    return sp.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, P))


def _local_groups(local_codes) -> np.ndarray:
    """Each row's group for the pattern of D'W P_L D: the local FE's own groups with one, else
    the connected components of the local FEs (each Schur block of _projected_dummy_gram is
    dense over the crossing levels its component touches)."""
    if len(local_codes) == 1:
        return local_codes[0].astype(np.int64)
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    offs = np.cumsum([0] + [int(c.max()) + 1 for c in local_codes])
    a = local_codes[0].astype(np.int64)
    r = np.concatenate([a] * (len(local_codes) - 1))
    c = np.concatenate([b.astype(np.int64) + o for b, o in zip(local_codes[1:], offs[1:-1])])
    G = sp.csr_matrix((np.ones(len(r), np.int8), (r, c)), shape=(offs[-1], offs[-1]))
    _, lab = connected_components(G, directed=False)
    return lab[a].astype(np.int64)


CHUNK_FLOPS = 50_000_000  # products per chunk when a shard counts its part of A


def _pattern_nnz(g: np.ndarray, lev: np.ndarray, P: int, lim: int, exact: bool = False) -> int:
    """Nonzeros of the pattern of B'B, B the (group, level) incidence of the pairs (g, lev),
    counted up to `lim` (a number above it once past): first the bounds, sum over groups of
    (levels touched)^2 above and, per level, its largest group below, then by chunks of rows
    (as the planner's _a_size). Within `lim` the result may be the upper bound, unless `exact`."""
    import scipy.sparse as sp

    if not len(g):
        return 0
    B = sp.csr_matrix((np.ones(len(g), np.float32), (g, lev)), shape=(int(g.max()) + 1, P))
    B.sum_duplicates()
    B.data[:] = 1
    deg = np.diff(B.indptr).astype(np.int64)
    Bt = B.T.tocsr()
    present = np.flatnonzero(np.diff(Bt.indptr))
    upper = min(int((deg * deg).sum()), len(present) ** 2)
    if upper <= lim and not exact:
        return upper
    lower = int(np.maximum.reduceat(deg[Bt.indices], Bt.indptr[present]).sum())
    if lower > lim:
        return lower
    work = np.asarray(Bt @ deg.astype(np.float64)).ravel()
    cw = np.cumsum(work)
    cuts = np.unique(
        np.r_[0, np.searchsorted(cw, np.arange(1, int(cw[-1] // CHUNK_FLOPS) + 1) * CHUNK_FLOPS), P]
    )
    nnz = 0
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        nnz += int((Bt[c0:c1] @ B).nnz)
        if nnz > lim:
            return nnz
    return nnz


def _part_size(local_codes, gcodes: np.ndarray, P: int, lim: int) -> dict:
    """Whether a shard's part of A = D~'W D~ fits in `lim` nonzeros, and else its diagonal
    blocks, before building either (its pattern: crossing levels sharing a local group, or
    component, plus D'WD's, which lies inside it)."""
    g = _local_groups(local_codes)
    k = len(gcodes)
    nnz = _pattern_nnz(np.tile(g, k), gcodes.ravel(), P, lim)
    if nnz <= lim:
        return {"full": True, "blocks": True, "nnz": nnz}
    if k == 1:  # one crossing FE: its block is all of A
        return {"full": False, "blocks": False, "nnz": nnz, "block_nnz": nnz}
    bn = sum(_pattern_nnz(g, gcodes[i], P, lim) for i in range(k))
    if bn > lim:  # the blocks' bounds add up past the cap: count them
        bn = 0
        for i in range(k):
            bn += _pattern_nnz(g, gcodes[i], P, lim - bn, exact=True)
            if bn > lim:
                break
    return {"full": False, "blocks": bn <= lim, "nnz": nnz, "block_nnz": bn}


def _projected_dummy_gram(local_codes, w, Dm, max_block: int = 20_000):
    """D'W P_L D for the n x P dummy block D (sparse Dm) and P_L the W-orthogonal
    projection on the local FEs' dummies, as a sparse P x P matrix.

    One local FE A:  C_A' diag(1/W_A) C_A, with C_A = A'W D the weight in each
    (local group, level) cell. Several: A is the one with most levels and B the others'
    dummies stacked; P_L = P_A + projection on Q_A B, so add F' S^+ F with
        S = B'W B - E' diag(1/W_A) E,   F = B'W D - E' diag(1/W_A) C_A,   E = A'W B.
    S is block-diagonal over the connected components of the local FEs' graph and
    singular where the FEs overlap (a FE nested in another, one level per component),
    so each block is solved densely with a pseudo-inverse: F's range lies in S's.
    Raises ValueError if a component has more than max_block levels of B."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n = len(w)
    codes = sorted((c.astype(np.int64) for c in local_codes), key=lambda c: -(int(c.max()) + 1))
    W = sp.diags(w)

    def ind(c):
        return sp.csr_matrix((np.ones(n), (np.arange(n), c)), shape=(n, int(c.max()) + 1))

    A = ind(codes[0])
    WA = np.bincount(codes[0], weights=w)
    CA = (A.T @ W @ Dm).tocsr()
    out = CA.T @ sp.diags(1.0 / WA) @ CA
    if len(codes) == 1:
        return out
    B = sp.hstack([ind(c) for c in codes[1:]], format="csr")
    E = (A.T @ W @ B).tocsr()
    EA = sp.diags(1.0 / WA) @ E
    S = (B.T @ W @ B - E.T @ EA).tocsr()
    F = (B.T @ W @ Dm - EA.T @ CA).tocsr()
    ncomp, lab = connected_components(S, directed=False)
    sizes = np.bincount(lab, minlength=ncomp)
    if sizes.max() > max_block:
        raise ValueError(
            f"a connected component of the local FEs has {int(sizes.max()):,} levels in its "
            f"Schur block (> {max_block:,}); partition by a finer key"
        )
    order = np.argsort(lab, kind="stable")
    starts = np.searchsorted(lab[order], np.arange(ncomp + 1))
    rows, cols, vals = [], [], []
    for c in range(ncomp):
        bl = order[starts[c] : starts[c + 1]]
        Fc = F[bl]
        lv = sorted_unique(Fc.indices)
        if not len(lv):
            continue
        Fd = Fc[:, lv].toarray()
        Sc = S[bl][:, bl].toarray()
        G = Fd.T @ np.linalg.pinv(Sc, rcond=1e-10, hermitian=True) @ Fd
        r, q = np.meshgrid(lv, lv, indexing="ij")
        rows.append(r.ravel())
        cols.append(q.ravel())
        vals.append(G.ravel())
    if rows:
        P = Dm.shape[1]
        out = out + sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(P, P)
        )
    return out


# Bytes a nonzero of a shard's part of A takes at its peak while _projected_part builds it
# (the running sum, a chunk's sum and their total, ~12 bytes a nonzero each) and while round 1
# hands it on (rows, columns, values). Built as one product of sparse matrices it took ~140
# (a synthetic 159M-nonzero part: 22.3 GB), and Kilts 37306740's 48 GB workers were killed
# by shards of few rows whose stores span many bm^wk levels (the part grows as their square).
# Built so, ~28 (the same part: 4.4 GB), within what the estimate counts a nonzero
PART_BUILD_BYTES = NNZ_BYTES
PART_NOTE_GB = 1.0  # a part this large is said in the worker's log first (_part_note)
_PART_CHUNK = 1 << 24  # entries of dense blocks gathered before they are folded into the sum


def _part_note(shard_id, rows: int, local_codes, levels: int, size: dict, blocks_only: bool) -> None:
    """A line in the worker's own log (its stderr: the SLURM .err file) before a large part of A
    is built, so a worker killed while building it leaves what drove it: Kilts 37306740's
    kills came from shards of ordinary rows, past the job's limit too fast for the nanny."""
    nnz = size.get("block_nnz", size["nnz"]) if blocks_only else size["nnz"]
    gb = PART_BUILD_BYTES * nnz / 1e9
    if gb < PART_NOTE_GB:
        return
    import sys

    loc = ", ".join(f"{int(c.max()) + 1:,}" for c in local_codes)
    print(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} dfeols: shard {shard_id}: building its part of A: "
        f"{rows:,} rows, local FE levels {loc}, {levels:,} crossing levels, "
        f"{nnz:,} nonzeros{' (diagonal blocks)' if blocks_only else ''}, ~{gb:.1f} GB",
        file=sys.stderr, flush=True,
    )


def _projected_part(local_codes, w, Dm, max_block: int = 20_000, chunk: int = _PART_CHUNK,
                    small: int = _PART_CHUNK):
    """D'W D - D'W P_L D, for two or more local FEs, as a summed csr matrix (P x P): what
    _dummy_gram gives through _projected_dummy_gram, built a component at a time. Each
    connected component of the local FEs (a row's A level and B levels) adds a dense block over
    the crossing levels its rows touch: D_c'W D_c - C_c' diag(1/W_A) C_c - F_c' S_c^+ F_c, with
    the terms of _projected_dummy_gram restricted to its rows. The blocks are folded into the
    sum every `chunk` entries (components share crossing levels), so the peak is ~
    PART_BUILD_BYTES a nonzero of the sum, plus the largest block. Parts of at most `small`
    entries go the old way, faster for many small components. Raises ValueError as
    _projected_dummy_gram does."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    P = Dm.shape[1]
    it = np.int32 if P < 2**31 else np.int64
    keep = np.flatnonzero(w != 0)  # rows of no weight add nothing
    codes = sorted((c.astype(np.int64)[keep] for c in local_codes), key=lambda c: -(int(c.max()) + 1))
    wk = w[keep]
    a, bs = codes[0], codes[1:]
    nA = int(a.max()) + 1
    boff = np.cumsum([nA] + [int(b.max()) + 1 for b in bs])
    # components: A levels and B levels linked by the rows that hold them
    ei = np.tile(a, len(bs))
    ej = np.concatenate([b + o for b, o in zip(bs, boff[:-1])])
    G = sp.coo_matrix((np.ones(len(ei), np.int8), (ei, ej)), shape=(int(boff[-1]),) * 2)
    _ncomp, lab = connected_components(G, directed=False)
    del G, ei, ej
    rlab = lab[a]
    Dk = Dm[keep]
    # entries of the blocks before they are summed: small, the one product of sparse matrices
    # is faster (a component at a time costs ~6 ms each) and its peak (~140 bytes a nonzero)
    # is under the part's budget in the estimate
    pairs = np.unique(np.repeat(rlab, np.diff(Dk.indptr)) * P + Dk.indices)
    per = np.bincount(pairs // P)
    del pairs
    if int((per.astype(np.int64) ** 2).sum()) <= small:
        DWD = Dm.T @ sp.diags(w) @ Dm
        out = (DWD - _projected_dummy_gram(local_codes, w, Dm, max_block)).tocsr()
        out.sum_duplicates()
        return out
    order = np.argsort(rlab, kind="stable")
    cuts = np.flatnonzero(np.diff(rlab[order])) + 1
    acc = sp.csr_matrix((P, P))
    pend, n_pend = [], 0

    def fold():
        nonlocal acc, pend, n_pend
        if not pend:
            return
        r = np.concatenate([x[0] for x in pend])
        c = np.concatenate([x[1] for x in pend])
        v = np.concatenate([x[2] for x in pend])
        pend, n_pend = [], 0
        part = sp.csr_matrix((v, (r, c)), shape=(P, P))  # sums the entries components share
        del r, c, v
        acc = part if acc.nnz == 0 else acc + part

    def ind(x, k):
        return sp.csr_matrix((np.ones(len(x)), (np.arange(len(x)), x)), shape=(len(x), k))

    for rows in np.split(order, cuts):
        wc = wk[rows]
        Dc = Dk[rows]
        lv, gl = np.unique(Dc.indices, return_inverse=True)
        Dl = sp.csr_matrix((Dc.data, gl.reshape(-1), Dc.indptr), shape=(len(rows), len(lv)))
        au, ai = np.unique(a[rows], return_inverse=True)
        bl = [np.unique(b[rows], return_inverse=True) for b in bs]
        nb = sum(len(u) for u, _ in bl)
        if nb > max_block:
            raise ValueError(
                f"a connected component of the local FEs has {nb:,} levels in its "
                f"Schur block (> {max_block:,}); partition by a finer key"
            )
        Wd = sp.diags(wc)
        WA = np.bincount(ai, weights=wc, minlength=len(au))
        Ai = ind(ai, len(au))
        Bi = sp.hstack([ind(i, len(u)) for u, i in bl], format="csr")
        CA = (Ai.T @ Wd @ Dl).tocsr()
        EA = sp.diags(1.0 / WA) @ (Ai.T @ Wd @ Bi)
        S = (Bi.T @ Wd @ Bi - EA.T @ (Ai.T @ Wd @ Bi)).toarray()
        F = (Bi.T @ Wd @ Dl - EA.T @ CA).toarray()
        blk = (Dl.T @ Wd @ Dl - CA.T @ sp.diags(1.0 / WA) @ CA).toarray()
        blk -= F.T @ (np.linalg.pinv(S, rcond=1e-10, hermitian=True) @ F)
        L = len(lv)
        lvi = lv.astype(it)
        pend.append((np.repeat(lvi, L), np.tile(lvi, L), blk.ravel()))
        n_pend += L * L
        del blk, F, S
        if n_pend >= chunk:
            fold()
    fold()
    acc.sum_duplicates()
    return acc


def _dummy_gram(plan: Plan, local_codes, w, Dm, gcodes, P: int, sparse_out: bool):
    """D~'W D~ = D'W D - D'W P_L D over all P crossing levels, sparse (csr) or dense; with no
    local FE, D'W D. Raises ValueError where _projected_dummy_gram does."""
    import scipy.sparse as sp

    n = len(w)
    if n and len(local_codes) > 1 and sparse_out:  # a component at a time (_projected_part)
        return _projected_part(local_codes, w, Dm)
    DWD = Dm.T @ sp.diags(w) @ Dm
    if not sparse_out:
        DWD = DWD.toarray()
    if n and len(local_codes) > 1:
        PL = _projected_dummy_gram(local_codes, w, Dm)
        return (DWD - PL).tocsr() if sparse_out else DWD - PL.toarray()
    if not n or not local_codes:
        return DWD.tocsr() if sparse_out else DWD
    a = local_codes[0].astype(np.int64)
    nA = int(a.max()) + 1
    C = sp.csr_matrix(
        (
            np.tile(w, len(gcodes)),
            (np.tile(a, len(gcodes)), gcodes.ravel()),  # gcodes carry the offsets
        ),
        shape=(nA, P),
    )
    C.sum_duplicates()
    WA = np.bincount(a, weights=w, minlength=nA)
    if sparse_out:  # many levels: a group spans few of them, so C'C stays sparse
        return (DWD - C.T @ sp.diags(1.0 / WA) @ C).tocsr()
    if nA * P <= 50_000_000:
        # dense BLAS product: cost nA*P^2 but vectorised; the sparse product
        # costs sum over groups of (levels per group)^2 and is slow when
        # each group spans many levels (e.g. units observed in 1000 periods)
        Cd = C.toarray()
        return DWD - (Cd / WA[:, None]).T @ Cd
    return DWD - (C.T @ sp.diags(1.0 / WA) @ C).toarray()


_WARM_BLOCK = 16  # columns at a time in the warm start and save


def _warm_path(folder: str, shard_id: int) -> Path:
    return Path(folder) / f"warm-{shard_id:05d}.npz"


def _warm_start(plan: Plan, shard_id: int | None, df, M: np.ndarray) -> tuple[np.ndarray, bool]:
    """IRLS warm start for the local demeaning: M minus the previous iteration's FE part of
    each column (o = M_prev - M~_prev, saved by _warm_save), matched on raw row position.

    o lies in the span of the local FEs (whatever the weights that produced it), and the
    W-weighted residual maker annihilates that span for any W, so demeaning M - o gives M~
    exactly (to fe_tol): only the alternating projections' starting point moves, close to
    the answer once IRLS settles. fixest's fepois and ppmlhdfe do the same; without it a
    Poisson fit with three high-dimensional FEs restarted every iteration from scratch and
    hit fe_maxiter as the weights spread (D13 BYZ R0, 2026-11-23).

    Returns (the start, whether it is a new array): a new one is the caller's to overwrite
    (demean's overwrite_x), M itself is not."""
    if not plan.glm_warm or shard_id is None or "__row" not in df.columns or not len(M):
        return M, False
    path = _warm_path(plan.glm_warm[0], shard_id)
    if not path.exists():
        return M, False
    with np.load(path) as d:
        rows, off = d["rows"], d["off"]
    if off.ndim != 2 or off.shape[1] != M.shape[1] or not len(rows):
        return M, False
    cur = df["__row"].to_numpy().astype(np.int64)
    i = np.minimum(np.searchsorted(rows, cur), len(rows) - 1)
    ok = rows[i] == cur
    out = np.array(M, dtype=np.float64, copy=True)
    ii, rr = np.flatnonzero(ok), i[ok]
    for j0 in range(0, out.shape[1], _WARM_BLOCK):  # by column blocks: off[i] is never whole
        j1 = min(j0 + _WARM_BLOCK, out.shape[1])
        out[ii, j0:j1] -= off[rr, j0:j1]
    return out, True


def _warm_save(plan: Plan, shard_id: int | None, df, M: np.ndarray, Mt: np.ndarray) -> None:
    """Round 1 of an IRLS step: save this shard's FE part M - M~ for the next iteration."""
    if not plan.glm_warm or shard_id is None or "__row" not in df.columns:
        return
    rows = df["__row"].to_numpy().astype(np.int64)
    order = np.argsort(rows, kind="stable")
    path = _warm_path(plan.glm_warm[1], shard_id)
    tmp = path.with_name(path.name + ".tmp")
    M = np.asarray(M, np.float64)
    off = np.empty(M.shape)  # (M - M~)[order], by column blocks: one copy, not two
    for j0 in range(0, M.shape[1], _WARM_BLOCK):
        j1 = min(j0 + _WARM_BLOCK, M.shape[1])
        np.subtract(M[order, j0:j1], Mt[order, j0:j1], out=off[:, j0:j1])
    with open(tmp, "wb") as fh:
        np.savez(fh, rows=rows[order], off=off)
    os.replace(tmp, path)


def _round1_sparse(
    plan: Plan, shard_id: int, df, n0: int, local_codes, w, T, t0, raw: dict | None = None,
    warm_save: bool = True,
):  # fmt: skip
    """Local FEs plus crossing FEs, without dense dummies.

    With Q the within-local-FEs residual maker (W-orthogonal), for the dummy
    block D:  D~'W X~ = D'W X~ (per-level sums),  D~'W D~ = D'W D - D'W P_L D
    (_projected_dummy_gram; with one local FE, C'diag(1/W_a) C where C holds the
    weight in each (local group, level) cell).

    `raw`, if given, receives each column's weighted sum and sum of squares before the FEs
    ("s1", "s2", in the order of the returned Gram's columns: the regressors, then on the
    sparse path the dummies), the scale of the collinearity test (linalg.reference_ss).
    """
    import scipy.sparse as sp

    f = plan.formula
    t = time.perf_counter()
    n = df.height
    Y = _outcome_block(plan, df, n)
    m = Y.shape[1]
    # [Y X] written once, in place, and demeaned with overwrite_x, as _round1_dense: the list
    # of columns, their stack, its copy next to Y, the scaled copy and X * w made this path
    # hold 6 copies of [Y X] where the dense path holds 3 (2026-12-25)
    terms = (*f.terms, *f.instruments)
    kx = len(term_names(terms, plan.cat_levels))
    YX0 = np.empty((n, m + kx))
    YX0[:, :m] = Y
    j = m
    for term in terms:
        for c in _term_columns(term, df, plan.cat_levels):
            YX0[:, j] = c
            j += 1
    if j != m + kx:
        raise RuntimeError(f"round 1 built {j - m} regressor columns, expected {kx}")
    Dm, gcodes = _global_matrix(df, plan, n)
    T["build"] = time.perf_counter() - t
    if raw is not None:
        X = YX0[:, m:]
        raw["s1"], raw["s2"] = w @ X, weighted_ss(X, w)
        raw["m2"] = shard_centered_ss(w, X, raw["s1"])  # merge_centered: the stable scale
        del X

    t = time.perf_counter()
    converged = True
    YX = YX0
    if n:
        keep0 = bool(warm_save and plan.glm_warm)  # _warm_save needs the columns as built
        start, fresh = _warm_start(plan, shard_id, df, YX0)  # fresh: a copy demean may use up
        YX, converged = demean(
            start, local_codes, w, plan.fe_tol, plan.fe_maxiter, plan.fe_method,
            info=T.setdefault("_check", {}), x_ref=YX0, overwrite_x=fresh or not keep0,
        )
        del start
        if warm_save:
            _warm_save(plan, shard_id, df, YX0, YX)
    del YX0
    Yt, Xt = YX[:, :m], YX[:, m:]
    T["demean"] = time.perf_counter() - t

    t = time.perf_counter()
    k = Xt.shape[1]
    offs, zpos, P = _global_layout(plan)
    k_tot = k + plan.n_dummy
    DmT = Dm.T.tocsr()
    if plan.crossing_iterate:
        # no dummy block: the coordinator solves D~'W D~ G = D'W [X~ Y~] by CG. With
        # plan.level_nnz the shard also returns its part of A = D~'W D~ (crossing.LevelGram):
        # all of it up to level_nnz nonzeros, else the crossing FEs' own blocks, else none
        sw = Dm.T @ w
        idx = np.flatnonzero(sw > 0)
        # D'W [X~ Y~] on the shard's own levels only (the rest are zero): built over all P and
        # stacked, it held 2 x P x (k + m) doubles and a third copy for idx. Kilts 37299226
        # (3.2M crossing levels, 170 regressors): ~13 GB a task, and 32 GB workers killed
        DmTi = DmT[idx]
        DR = np.empty((len(idx), k + m))
        for J in col_blocks(n, k):  # by column blocks: X~ * w is never whole
            DR[:, J] = DmTi @ (Xt[:, J] * w[:, None])
        DR[:, k:] = DmTi @ (Yt * w[:, None])
        del DmTi
        XtX, XtY = weighted_cross(Xt, w, Yt)
        aux = {"idx": idx, "DR": DR}
        part, d = None, None
        if plan.level_nnz:
            lim = min(plan.level_nnz, plan.part_nnz) if plan.part_nnz else plan.level_nnz
            # count the part before building it: building it whole and checking after took
            # 110 GB on two days of D5 (A nearly dense over 60,720 zone pairs)
            from .crossing import over_flag

            over_full = over_flag(plan.iter_token, "full")  # round 1's sum so far (crossing)
            if over_flag(plan.iter_token, "blocks"):  # A and its blocks past the budget: no part
                size = None
                part = {"full": False, "blocks": False, "nnz": 0, "block_nnz": 0}
                part["reason"] = "the shards' diagonal blocks summed have more nonzeros than the budget"
            else:
                size = _part_size(local_codes, gcodes, P, lim) if n and local_codes else None
            if part is not None:
                pass
            elif size is not None and not size["blocks"]:
                part = {"full": False, "blocks": False, "nnz": size["nnz"], "block_nnz": size["block_nnz"]}
                part["reason"] = (
                    f"shard {shard_id}'s part of A has more than {lim:,} nonzeros, its diagonal "
                    f"blocks too"
                    + (f" (a worker sums {FAN_IN} parts within its memory)" if lim < plan.level_nnz else "")
                )
            else:
                blocks_only = over_full or (size is not None and not size["full"])
                if size is not None:
                    _part_note(shard_id, n, local_codes, len(idx), size, blocks_only)
                try:
                    if blocks_only:  # one crossing FE at a time: never all of the part at once
                        DD = sum(
                            _dummy_gram(
                                plan, local_codes, w, _fe_matrix(gcodes[i], P), gcodes[i : i + 1], P, True
                            )
                            for i in range(len(plan.global_fes))
                        )
                    else:
                        DD = _dummy_gram(plan, local_codes, w, Dm, gcodes, P, sparse_out=True)
                except ValueError:  # a local FE component too large for the Schur solve
                    DD = None
                if DD is not None:
                    # csr, summed, to (rows, columns, values) with no coo copy of it
                    DD = sp.csr_matrix(DD)
                    DD.sum_duplicates()
                    d = DD.diagonal()
                    it = np.int32 if P < 2**31 else np.int64
                    r = np.repeat(np.arange(P, dtype=it), np.diff(DD.indptr))
                    c, v = DD.indices.astype(it, copy=False), DD.data
                    del DD
                    full = not blocks_only and len(v) <= lim
                    part = {"full": full, "blocks": True, "nnz": size["nnz"] if blocks_only and size else int(len(v))}
                    if not full:
                        fe_of = np.repeat(np.arange(len(plan.global_fes)), [L for *_, L in plan.global_fes])
                        keep = fe_of[r] == fe_of[c]
                        r, c, v = r[keep], c[keep], v[keep]
                        part["blocks"] = len(v) <= lim
                        part["block_nnz"] = int(len(v))
                    if lim < plan.level_nnz and not full:
                        part["reason"] = (
                            f"shard {shard_id}'s part has more than {lim:,} nonzeros "
                            f"(a worker sums {FAN_IN} parts within its memory)"
                        )
                    if part["blocks"]:
                        part.update(r=r, c=c, v=v)
                    del r, c, v
            aux["part"] = part
        if d is None:
            # diag(D'W Q_A D), A the largest local FE (exact with one): Jacobi
            d = sw.copy()
            if n and local_codes:
                a = max(local_codes, key=lambda c: int(c.max())).astype(np.int64)
                WA = np.bincount(a, weights=w)
                CA = sp.csr_matrix((w, (a, np.arange(n))), shape=(len(WA), n)) @ Dm
                d -= np.asarray(CA.multiply(CA).T @ (1.0 / WA)).ravel()
        aux["ddiag"] = d[idx]
        if plan.xtab and n:
            from .crossing import over_flag, xtab_dropped

            # a combine found the cross-tabs' sum past a worker's memory: the rest skip theirs
            if over_flag(plan.iter_token, "xtab"):
                aux["xtab"] = xtab_dropped("round 1's cross-tab was dropped by an earlier combine", skipped=True)
            else:
                aux["xtab"] = shard_xtab(gcodes, w, int(offs[1]), P)
        T["crossprod"] = time.perf_counter() - t
        return Y, Yt, Xt, XtX, XtY, (local_codes, Dm), converged, aux
    DX = np.empty((P, k))  # D'W X~, by column blocks: X~ * w is never whole
    for J in col_blocks(n, k):
        DX[:, J] = DmT @ (Xt[:, J] * w[:, None])
    DY = DmT @ (Yt * w[:, None])  # P x m
    XtX, XtY = weighted_cross(Xt, w, Yt)
    sparse_out = P > SPARSE_GRAM_LEVELS
    DD = _dummy_gram(plan, local_codes, w, Dm, gcodes, P, sparse_out)
    sel = np.flatnonzero(zpos >= 0)
    zp = zpos[sel]
    if raw is not None:  # a 0/1 dummy's sum and sum of squares are both its weight
        sw = np.asarray(Dm.T @ w).ravel()
        tw = float(w.sum())
        dm2 = sw - sw * sw / tw if tw > 0 else np.zeros_like(sw)  # about the dummy's mean
        for key, dv in (("s1", sw), ("s2", sw), ("m2", dm2)):
            v = np.zeros(k_tot)
            v[:k] = raw[key]
            v[zp] = dv[sel]
            raw[key] = v
    if sparse_out:
        # a dense k_tot^2 Gram per shard is too much to ship (450 MB at 7,500 levels);
        # the dummy block is sparse. Dummies follow the k regressors in Z (zp = k, k+1, ...)
        DXs = sp.csr_matrix(DX[sel])
        ZtZ = sp.bmat(
            [[sp.csr_matrix(XtX), DXs.T], [DXs, sp.csr_matrix(DD)[sel][:, sel]]], format="coo"
        )
        ZtZ.sum_duplicates()  # unique (row, col) pairs: the coordinator adds them in place
        ZtY = np.zeros((k_tot, m))
        ZtY[:k] = XtY
        ZtY[zp] = DY[sel]
        T["crossprod"] = time.perf_counter() - t
        return Y, Yt, Xt, ZtZ, ZtY, (local_codes, Dm), converged, None
    ZtZ = np.zeros((k_tot, k_tot))
    ZtY = np.zeros((k_tot, m))
    ZtZ[:k, :k] = XtX
    ZtZ[np.ix_(zp, zp)] = DD[np.ix_(sel, sel)]
    ZtZ[np.ix_(zp, np.arange(k))] = DX[sel]
    ZtZ[np.ix_(np.arange(k), zp)] = DX[sel].T
    ZtY[:k] = XtY
    ZtY[zp] = DY[sel]
    T["crossprod"] = time.perf_counter() - t
    return Y, Yt, Xt, ZtZ, ZtY, (local_codes, Dm), converged, None


def _prepare(
    plan: Plan, shard_id: int, files: list[str], loaded: dict | None = None, extra: tuple[str, ...] = ()
):
    """The shard's estimation sample: rows, local FE codes (dense) and weights."""
    df = _load(plan, files, loaded, extra, shard_id)
    n0 = df.height
    if plan.keep_dir:  # singletons over all FEs, found in the passes before round 1
        keep = _read_keep(plan, shard_id, n0)
        if not keep.all():
            df = df.filter(pl.Series(keep))
    local_codes = [densify(df[c].to_numpy())[0] for _, c in plan.local_fes]
    with_int = [c for c, ok in zip(local_codes, plan.local_intercept) if ok]
    if plan.drop_singletons and with_int and not plan.keep_dir:
        keep = drop_singletons(with_int)
        if not keep.all():
            df = df.filter(pl.Series(keep))
            local_codes = [densify(c[keep])[0] for c in local_codes]
    if plan.placebo:  # on the settled rows: the assignment table was built from these
        from .permute import placebo_columns

        df = placebo_columns(plan.placebo, df, loaded, shard_id)
    w = df[plan.weights].to_numpy().astype(np.float64) if plan.weights else np.ones(df.height)
    return df, n0, local_codes, w


def _round1(plan: Plan, shard_id: int, files: list[str], write_cache: bool):
    t0 = time.perf_counter()
    T = {}
    loaded: dict = {}
    df, n0, local_codes, w = _prepare(plan, shard_id, files, loaded)
    T["read"] = time.perf_counter() - t0
    n = df.height
    gpresent = [sorted_unique(df[c].to_numpy().astype(np.int64)) for _, c, _ in plan.global_fes]

    raw: dict = {}
    if plan.sparse_global:
        Y, Yt, Zt, ZtZ, ZtY, extra, converged, aux = _round1_sparse(
            plan, shard_id, df, n0, local_codes, w, T, t0, raw, warm_save=write_cache
        )
        t = time.perf_counter() - T.pop("crossprod")  # keep timing the cluster bookkeeping
    else:
        Y, Yt, Zt, ZtZ, ZtY, converged, t = _round1_dense(
            plan, df, n, local_codes, w, T, raw, shard_id=shard_id, warm_save=write_cache
        )
        extra = aux = None
    out = {
        "shard": shard_id,
        "rows_in": n0,
        "load": loaded,
        "row_key": rowset(df, list(plan.row_key_cols)) if plan.row_key_cols else None,
        "n": n,
        "sumw": float(w.sum()),
        "ZtZ": ZtZ,
        "ZtY": ZtY,
        "YtY": (Yt * w[:, None]).T @ Yt,  # full: IV needs the endogenous columns' cross-products
        # raw sums for R2 when there are no fixed effects
        "sum_wy": (Y * w[:, None]).sum(0),
        "sum_wy2": (Y * Y * w[:, None]).sum(0),
        "m2_wy": shard_centered_ss(w, Y, w @ Y),  # merge_centered: stable TSS and scale
        # each Z column's sums before the FEs: the collinearity test's scale
        "raw_s1": raw["s1"],
        "raw_s2": raw["s2"],
        "raw_m2": raw["m2"],
        "fe_levels": [int(c.max()) + 1 if len(c) else 0 for c in local_codes],
        "global_present": gpresent,
        "converged": converged,
    }
    if plan.cells_glm:  # the rows the cells stand for
        out["n_count"] = int(df[plan.cells_glm["n"]].sum()) if n else 0
    chk = T.pop("_check", None)
    nfe = len(local_codes)
    # fereg's accuracy check of this shard's demeaning (demean.accuracy_check): the worst
    # statistic per local FE over the columns, and how many columns were demeaned again
    out["fe_check"] = (
        np.asarray(chk["check"], np.float64).max(1, initial=0.0) if chk and "check" in chk else np.zeros(nfe)
    )
    out["fe_retried"] = int(chk.get("retried", 0)) if chk else 0
    if plan.factor:  # each dummy's sum of w^2 on the sample (dfeols.sunab's share variance)
        out["factor_w2"] = np.bincount(df[plan.factor["name"]].to_numpy().astype(np.int64), weights=w * w,
                                       minlength=int(plan.factor["n"]) + 1)  # fmt: skip
    if aux is not None:
        out["crossing"] = aux
        # whether this worker kept the state: DaskExecutor.run's affinity map follows it
        out["cached"] = _iter_store(plan, shard_id, extra[0], extra[1], w)[1]
    return _round1_finish(plan, shard_id, df, local_codes, w, Yt, Zt, out, T, t, t0, write_cache, extra)


def _round1_dense(
    plan: Plan, df, n, local_codes, w, T, raw: dict | None = None, shard_id: int | None = None,
    warm_save: bool = True,
):  # fmt: skip
    f = plan.formula
    t = time.perf_counter()
    Y = _outcome_block(plan, df, n)
    m = Y.shape[1]
    # [Y Z] is written once, in place: a list of columns, their stack and its copy next to Y
    # were 3 of round 1's 9 copies of a 360-column design (x:i(c), 30 levels; 2026-12-24)
    terms = (*f.terms, *f.instruments)
    k = int("Intercept" in plan.colnames) + len(term_names(terms, plan.cat_levels))
    for name, _, L in plan.global_fes:
        k += (L - 1 if plan.fe_intercept(name) else 0) + L * len(plan.fe_slopes(name))
    k += int(plan.const_hidden)
    YZ0 = np.empty((n, m + k))
    YZ0[:, :m] = Y
    j = m
    if "Intercept" in plan.colnames:
        YZ0[:, j] = 1.0
        j += 1
    for term in terms:
        for c in _term_columns(term, df, plan.cat_levels):
            YZ0[:, j] = c
            j += 1
    # Global (low-cardinality) FEs enter as dummies, first level dropped; then each slope
    # variable times every level's dummy (fe[x]; all levels, as the intercept is not theirs)
    for name, c, L in plan.global_fes:
        codes = df[c].to_numpy().astype(np.int64)
        if plan.fe_intercept(name):
            D = YZ0[:, j : j + L - 1]
            D[:] = 0.0
            pos = codes > 0
            D[np.nonzero(pos)[0], codes[pos] - 1] = 1.0
            j += L - 1
        for v in plan.fe_slopes(name):
            D = YZ0[:, j : j + L]
            D[:] = 0.0
            D[np.arange(n), codes] = df[v].to_numpy().astype(np.float64)
            j += L
    if plan.const_hidden:
        YZ0[:, j] = 1.0  # hidden constant: the dummies' dropped level, or slopes' intercept
        j += 1
    if j != m + k:
        raise RuntimeError(f"round 1 built {j - m} regressor columns, expected {k}")
    Z = YZ0[:, m:]
    T["build"] = time.perf_counter() - t
    if raw is not None:  # before the FEs: the collinearity test's scale (_round1_sparse)
        raw["s1"], raw["s2"] = w @ Z, weighted_ss(Z, w)
        raw["m2"] = shard_centered_ss(w, Z, raw["s1"])
    del Z

    t = time.perf_counter()
    YZ = YZ0
    converged = True
    if local_codes and n:
        keep0 = bool(warm_save and plan.glm_warm)  # _warm_save needs the columns as built
        start, fresh = _warm_start(plan, shard_id, df, YZ0)  # fresh: a copy demean may use up
        YZ, converged = demean(
            start,
            local_codes,
            w,
            plan.fe_tol,
            plan.fe_maxiter,
            plan.fe_method,
            slopes=plan.local_slope_columns(df) if plan.slopes else None,
            intercept=plan.local_intercept,
            info=T.setdefault("_check", {}),
            x_ref=YZ0,
            overwrite_x=fresh or not keep0,
        )
        del start
        if warm_save:
            _warm_save(plan, shard_id, df, YZ0, YZ)
    del YZ0
    Yt, Zt = YZ[:, :m], YZ[:, m:]
    T["demean"] = time.perf_counter() - t

    t = time.perf_counter()
    ZtZ, ZtY = weighted_cross(Zt, w, Yt)
    return Y, Yt, Zt, ZtZ, ZtY, converged, t


def _round1_finish(plan, shard_id, df, local_codes, w, Yt, Zt, out, T, t, t0, write_cache, extra):
    if plan.cluster:
        cl = df[plan.cluster[1]].to_numpy().astype(np.int64)
        present, nested, gmm = _cluster_stats(plan, df, local_codes, cl)
        out["cluster_present"] = present
        out["local_fe_nested_in_cluster"] = nested
        out["global_cluster_minmax"] = gmm
        if plan.cluster2:  # two-way: the same for the second, and both codes kept for round 2
            cl2 = df[plan.cluster2[1]].to_numpy().astype(np.int64)
            present, nested, gmm = _cluster_stats(plan, df, local_codes, cl2)
            out["cluster2"] = {"present": present, "local_nested": nested, "global_minmax": gmm}
            cl = np.column_stack([cl, cl2])
    else:
        cl = None
    T["crossprod"] = time.perf_counter() - t

    t = time.perf_counter()
    if plan.cache_dir and write_cache and not plan.sparse_global:
        p = _cache_path(plan, shard_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp.npz")  # a copy may write it at once
        np.savez(tmp, Y=Yt, Z=Zt, w=w, cl=cl if cl is not None else np.zeros(0, np.int64))
        os.replace(tmp, p)
    T["write"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t0
    T["maxrss_gb"] = _maxrss_gb()
    out["timing"] = T
    arrays = (Yt, Zt, w, cl if cl is not None else np.zeros(0, np.int64), extra)
    return out, arrays


def _cluster_stats(plan: Plan, df, local_codes, cl: np.ndarray):
    """A shard's cluster codes present; whether each local FE is nested in the cluster (exact:
    FE groups are local); and per global-FE level the min/max cluster, reduced on the
    coordinator (nested iff equal at every level present)."""
    nested = []
    for codes in local_codes:
        if not len(codes):
            nested.append(True)
            continue
        lo = np.full(codes.max() + 1, np.iinfo(np.int64).max)
        hi = np.full(codes.max() + 1, np.iinfo(np.int64).min)
        np.minimum.at(lo, codes.astype(np.int64), cl)
        np.maximum.at(hi, codes.astype(np.int64), cl)
        nested.append(bool((lo == hi).all()))
    gmm = [level_minmax(df[c].to_numpy().astype(np.int64), cl) for _, c, _ in plan.global_fes]
    return sorted_unique(cl), nested, gmm


# Global-FE levels present in a shard, and each one's smallest and largest cluster, travel
# sparse: only the shard's own levels. Dense over all L levels they were ~265 MB a shard at
# 15.5M location-days (D6 r4, job 35953385: 1.15 TB through the coordinator, round 1 ~4 h).


def level_minmax(codes: np.ndarray, cl: np.ndarray) -> tuple:
    """(levels present, sorted; each one's smallest cluster code; its largest)."""
    lev, inv = np.unique(codes, return_inverse=True)
    lo = np.full(len(lev), np.iinfo(np.int64).max)
    hi = np.full(len(lev), np.iinfo(np.int64).min)
    np.minimum.at(lo, inv, cl)
    np.maximum.at(hi, inv, cl)
    return lev, lo, hi


def merge_present(acc: np.ndarray, p: np.ndarray) -> None:
    """Mark a shard's present levels in the coordinator's dense mask (in place). `p` is the
    sorted level codes; a dense boolean mask (older shard results) is OR-ed in."""
    if p.dtype == bool:
        acc |= p
    else:
        acc[p] = True


def merge_minmax(lo_acc: np.ndarray, hi_acc: np.ndarray, item) -> None:
    """Fold a shard's per-level cluster min/max into the coordinator's (in place). `item` is
    level_minmax's (levels, lo, hi), or a dense (lo, hi) pair over all levels."""
    if len(item) == 3:
        lev, lo, hi = item
        lo_acc[lev] = np.minimum(lo_acc[lev], lo)
        hi_acc[lev] = np.maximum(hi_acc[lev], hi)
    else:
        lo, hi = item
        np.minimum(lo_acc, lo, out=lo_acc)
        np.maximum(hi_acc, hi, out=hi_acc)


def _local_codes(Dm, idx: np.ndarray) -> np.ndarray:
    """The crossing FEs of Dm (n x P, one 1 per row per FE) as codes on the levels the shard
    has: k x n, row f = each row's level of one FE as a position in idx, in the narrowest
    unsigned type that holds len(idx). Codes, not a CSR matrix: 2-4 bytes a row per FE
    instead of 12 (float64 ones, int32 columns) plus a row pointer."""
    n = Dm.shape[0]
    k = Dm.nnz // n if n else 0
    if n and (k == 0 or not np.array_equal(np.diff(Dm.indptr), np.full(n, k))):
        raise ValueError("crossing-FE dummies need the same number of levels (one per FE) on every row")
    L = len(idx)
    dt = np.uint16 if L <= 2**16 else np.uint32 if L <= 2**32 else np.uint64
    return np.ascontiguousarray(np.searchsorted(idx, Dm.indices).astype(dt).reshape(n, k).T)


# CG step kernels on the cached codes: one pass over the rows for all of p's columns (a
# bincount per FE and column took ~2x the CSR products). nogil, as demean_fx's kernels: a step
# must not starve the Dask worker's heartbeat thread.
@njit(cache=True, nogil=True)
def _codes_matvec(G, pl):
    """D p on the shard's own levels: each row's sum of pl over its crossing-FE levels (n x c)."""
    k, n = G.shape
    c = pl.shape[1]
    U = np.zeros((n, c))
    for i in range(n):
        for f in range(k):
            g = G[f, i]
            for j in range(c):
                U[i, j] += pl[g, j]
    return U


@njit(cache=True, nogil=True)
def _codes_rmatvec(G, V, L):
    """D'V on the shard's own levels (L x c): V's rows summed into each FE's levels."""
    k, n = G.shape
    c = V.shape[1]
    S = np.zeros((L, c))
    for i in range(n):
        for f in range(k):
            g = G[f, i]
            for j in range(c):
                S[g, j] += V[i, j]
    return S


def _iter_store(plan: Plan, shard_id: int, local_codes, Dm, w) -> tuple:
    """Keep a shard's plan C state for its CG steps: the crossing FEs as codes on the shard's
    own levels (G, k x n, see _local_codes), so a step's products are over those levels and
    not all P (D6 r4, 12.1M location-days: each step built a dense P x 7 block, 0.68 GB, per
    task). Returns (entry, kept): kept is False when the cache was full (or there is no token)."""
    idx = sorted_unique(Dm.indices)  # levels present in the shard
    G = _local_codes(Dm, idx)
    nbytes = sum(c.nbytes for c in local_codes) + G.nbytes + w.nbytes + idx.nbytes
    entry = (local_codes, G, w, idx, nbytes)
    if plan.iter_token:
        budget = _iter_cache_bytes(plan)
        with _ITER_LOCK:
            for k in [k for k in _ITER_CACHE if k[0] != plan.iter_token]:  # earlier fits' state
                del _ITER_CACHE[k]
            key = (plan.iter_token, shard_id)
            _ITER_CACHE.pop(key, None)
            used = sum(v[-1] for v in _ITER_CACHE.values())
            # full: keep what is there rather than evict (LRU). Every CG step visits a worker's
            # shards in the same order, so with more shards than fit LRU evicts the one needed
            # next and nothing hits (D11 L3 job 36016180: 2 hits in 1,443); kept, a share
            # budget/need of them hits on every step
            if used + nbytes <= budget:
                _ITER_CACHE[key] = entry
                return entry, True
    return entry, False


def shard_matvec(plan: Plan, shard_id: int, files: list[str], p: np.ndarray | BlockFile) -> dict:
    """One CG step on this shard: D'W Q D p (P x c) for the step's block p, returned on the
    levels the shard has (idx). p is the array, or the file holding it (crossing.BlockFile),
    of which only the shard's rows are read."""
    t0 = time.perf_counter()
    key = (plan.iter_token, shard_id)
    with _ITER_LOCK:  # check and read at once: another thread may evict it in between
        entry = _ITER_CACHE.get(key)
    hit = kept = entry is not None
    if not hit:  # a worker that has not seen this shard (new, or the cache was full)
        df, _, local_codes, w = _prepare(plan, shard_id, files)
        entry, kept = _iter_store(plan, shard_id, local_codes, _global_matrix(df, plan, df.height)[0], w)
    local_codes, G, w, idx, _ = entry
    t_read = time.perf_counter() - t0
    pr = p.rows(idx) if isinstance(p, BlockFile) else np.ascontiguousarray(p[idx], dtype=np.float64)
    U = _codes_matvec(G, pr)
    del pr
    if local_codes and len(w):
        U = demean(U, local_codes, w, plan.fe_tol, plan.fe_maxiter, plan.fe_method, overwrite_x=True)[0]
    if U.flags.writeable and U.flags.c_contiguous:  # the step's own array: weighted in place
        U *= w[:, None]
    else:
        U = np.ascontiguousarray(U * w[:, None])
    S = _codes_rmatvec(G, U, len(idx))
    return {
        "shard": shard_id,
        "idx": idx,
        "S": S,
        "cached": kept,  # this worker holds the shard's state for the next step
        "timing": {
            "read": t_read,
            "total": time.perf_counter() - t0,
            "cache_hit": hit,
            "maxrss_gb": _maxrss_gb(),
        },
    }


def _cell_rows(plan: Plan, files: list[str], loaded: dict | None = None):
    """The cell path's rows of a shard: the frame, its rows, [Y Z] (the row path's columns),
    the weights and each row's cell keys (local FE codes dense within the shard)."""
    df = _load(plan, files, loaded)
    n = df.height
    f = plan.formula
    Y = _outcome_block(plan, df, n)
    cols = []
    for term in (*f.terms, *f.instruments):  # the row path's Z block (IV: instruments after)
        cols.extend(_term_columns(term, df, plan.cat_levels) if n else [])
    X = np.column_stack(cols) if cols else np.zeros((n, 0))
    Z = np.hstack([Y, X]) if n else np.zeros((0, Y.shape[1] + plan.k_x))
    w = df[plan.weights].to_numpy().astype(np.float64) if plan.weights else np.ones(n)
    keys = {f"l{i}": densify(df[c].to_numpy())[0].astype(np.int64) for i, (_, c) in enumerate(plan.local_fes)}
    keys.update({f"g{i}": df[c].to_numpy().astype(np.int64) for i, (_, c, _) in enumerate(plan.global_fes)})
    if plan.cluster:
        keys["cl"] = df[plan.cluster[1]].to_numpy().astype(np.int64)
    if plan.cluster2:  # two-way: the second cluster is constant within a cell too
        keys["cl2"] = df[plan.cluster2[1]].to_numpy().astype(np.int64)
    if plan.factor:  # each cell in one dummy, so its sum of w^2 is the dummy's (sunab's shares)
        keys["fac"] = df[plan.factor["name"]].to_numpy().astype(np.int64)
    return df, n, Z, w, keys


def shard_cells_hc1(plan: Plan, shard_id: int, files: list[str], table, groups: list) -> dict:
    """fit(cells=True, vcov="hetero") with regressors that vary within the cells: one pass over
    the rows. `table` holds each of the shard's cells' keys and its FE part F (the cell mean
    less the cell mean net of every FE, cells.absorb's Mz - Zh: constant within a cell), so a
    row net of every FE is T_i - F_c, exactly. For each equation group (A, H, idx) of the
    solve: residuals E = T~[:, idx] A, score regressors X = T~[:, idx] H, and the HC1 meat
    sum_i (w_i e_ij)^2 X_i X_i' per equation. Rows of cells the fit dropped (singletons) are
    not in `table` and do not count."""
    t0 = time.perf_counter()
    df, n, Z, w, keys = _cell_rows(plan, files)
    out = {"shard": shard_id, "meats": []}
    kn = [k for k in table.columns if not k.startswith("f")]
    p = Z.shape[1]
    if n and table.height:
        j = pl.DataFrame({**{k: keys[k] for k in kn}, "_i": np.arange(n)}).join(table, on=kn, how="inner")
        rows = j["_i"].to_numpy()
        T = Z[rows] - j.select([f"f{c}" for c in range(p)]).to_numpy()
        wr = w[rows]
    else:
        T, wr = np.zeros((0, p)), np.zeros(0)
    for A, Hm, idx in groups:
        Tg = T[:, idx]
        E, X = Tg @ A, Tg @ Hm
        M = np.empty((A.shape[1], Hm.shape[1], Hm.shape[1]))
        for q in range(A.shape[1]):
            s_ = X * (wr * E[:, q])[:, None]
            M[q] = s_.T @ s_
        out["meats"].append(M)
    out["n"] = len(wr)
    out["timing"] = {"total": time.perf_counter() - t0, "maxrss_gb": _maxrss_gb()}
    return out


def shard_cells(plan: Plan, shard_id: int, files: list[str]) -> dict:
    """The cell path (estimate.fit(cells=True)): the shard's rows grouped by every FE key and
    the cluster, so each FE and the cluster are constant within a cell. Per cell: rows `n`,
    weight `W`, weighted means `m` of the outcomes and regressors, and their weighted
    cross-products about the cell means `c` (upper triangle, row-major), computed in two
    passes so nothing cancels. Keys: local FE codes (dense within the shard), global FE codes,
    the cluster code. No singleton drop here; the coordinator drops them on the cells."""
    t0 = time.perf_counter()
    loaded: dict = {}
    df, n, Z, w, keys = _cell_rows(plan, files, loaded)
    p = Z.shape[1]
    kn = list(keys)
    frame = pl.DataFrame({**keys, "w": w, **{f"z{j}": Z[:, j] for j in range(p)}})
    W = pl.col("w").sum().over(kn)
    dev = [
        (pl.col(f"z{j}") - (pl.col(f"z{j}") * pl.col("w")).sum().over(kn) / W).alias(f"d{j}")
        for j in range(p)
    ]
    pairs = [(i, j) for i in range(p) for j in range(i, p)]
    # HC1 (cells.meats): the same deviations' sums with weight w^2, sum w^2 d and sum w^2 d d'
    hc = "hetero" in plan.vcov_types
    w2 = pl.col("w") * pl.col("w")
    hc_aggs = [*[(w2 * pl.col(f"d{j}")).sum().alias(f"q{j}") for j in range(p)],
               *[(w2 * pl.col(f"d{i}") * pl.col(f"d{j}")).sum().alias(f"e{i}_{j}") for i, j in pairs]] if hc else []  # fmt: skip
    cells = (
        frame.lazy()
        .with_columns(dev)
        .group_by(kn)
        .agg(
            pl.len().alias("n"),
            pl.col("w").sum().alias("W"),
            (pl.col("w") * pl.col("w")).sum().alias("W2"),
            *[((pl.col(f"z{j}") * pl.col("w")).sum() / pl.col("w").sum()).alias(f"m{j}") for j in range(p)],
            *[(pl.col("w") * pl.col(f"d{i}") * pl.col(f"d{j}")).sum().alias(f"c{i}_{j}") for i, j in pairs],
            *hc_aggs,
        )
        .collect()
    )
    return {
        "shard": shard_id,
        "rows_in": n,
        "load": loaded,
        "row_key": rowset(df, list(plan.row_key_cols)) if plan.row_key_cols else None,
        "keys": cells.select(kn).to_numpy().astype(np.int64),
        "key_names": kn,
        "n": cells["n"].to_numpy().astype(np.int64),
        "W": cells["W"].to_numpy(),
        "W2": cells["W2"].to_numpy(),
        "m": cells.select([f"m{j}" for j in range(p)]).to_numpy(),
        "c": cells.select([f"c{i}_{j}" for i, j in pairs]).to_numpy(),
        **({"q1": cells.select([f"q{j}" for j in range(p)]).to_numpy(),
            "q2": cells.select([f"e{i}_{j}" for i, j in pairs]).to_numpy()} if hc else {}),  # fmt: skip
        "timing": {"read": 0.0, "total": time.perf_counter() - t0, "maxrss_gb": _maxrss_gb()},
    }


def _apply(T: np.ndarray, H) -> np.ndarray:
    """T @ H, with H given as a matrix or as column indices of T (a run of columns: a view)."""
    H = np.asarray(H)
    if H.ndim != 1:
        return T @ H
    if len(H) and np.array_equal(H, np.arange(H[0], H[0] + len(H))):
        return T[:, int(H[0]) : int(H[0]) + len(H)]
    return T[:, H]


def _meat(
    plan: Plan, X: np.ndarray, E: np.ndarray, w: np.ndarray, cl, out: dict, prefix: str = "", hw=None
) -> None:
    """RSS and the meats of the equations in E's columns, with score regressors X (n x k).
    `hw` (fit_glm cells): each cell's hetero score size, in place of |w e| (one equation)."""
    m = E.shape[1]
    out[prefix + "rss"] = np.einsum("ij,ij,i->j", E, E, w)
    k = X.shape[1]
    hetero = "hetero" in plan.vcov_types
    crv = "CRV1" in plan.vcov_types and plan.cluster
    if not (hetero or crv):
        return
    # One equation's scores at a time: with many equations (IV first stages, one per
    # endogenous regressor) all of them at once is m x n x k (tens of GB with ~100 dummies).
    if hetero:
        meat_h = np.empty((m, k, k))
    if crv:
        order = np.argsort(cl, kind="stable")
        cls = cl[order]
        # a shard the subset or singletons emptied has no clusters (not one at cls[0])
        starts = np.flatnonzero(np.r_[True, cls[1:] != cls[:-1]]) if len(cls) else np.zeros(0, np.intp)
        codes = cls[starts]
        # fit(scores=True): a local cluster's score sums come back too (the coordinator sums
        # them densely, every equation group alike, and keeps the main equations')
        local = plan.cluster_local and not getattr(plan, "keep_scores", False)
        if local:
            meat_c = np.empty((m, k, k))
        else:
            Sg = np.empty((m, len(codes), k))
    # by row blocks (whole clusters, in cluster order): the scores X * (w e) and their sorted
    # copy were two more copies of the columns per equation
    from .demean import BLOCK_BYTES  # read here: tests shrink it

    n = len(w)
    if hetero:
        meat_h[:] = 0.0
    if crv and local:
        meat_c[:] = 0.0
    step = max(1, int(BLOCK_BYTES // (8 * max(k, 1))))
    i0 = c0 = 0
    while i0 < n:
        if crv:  # end the block at the first cluster start at or past i0 + step
            c1 = int(np.searchsorted(starts, i0 + step))
            i1 = int(starts[c1]) if c1 < len(starts) else n
            idx = order[i0:i1]
        else:
            i1 = min(i0 + step, n)
            idx = slice(i0, i1)
        Xb, wb = X[idx], w[idx]
        for j in range(m):
            s = Xb * (wb * E[idx, j])[:, None]
            if hetero:
                if hw is not None:
                    sh = Xb * hw[idx][:, None]
                    meat_h[j] += sh.T @ sh
                else:
                    meat_h[j] += s.T @ s
            if crv:
                sg = np.add.reduceat(s, starts[c0:c1] - i0, axis=0)
                if local:
                    meat_c[j] += sg.T @ sg
                else:
                    Sg[j, c0:c1] = sg
            del s
        i0 = i1
        if crv:
            c0 = c1
    if hetero:
        out[prefix + "meat_hetero"] = meat_h
    if crv:
        if local:
            out[prefix + "meat_crv"] = meat_c
        else:
            out[prefix + "cluster_codes"] = codes
            out[prefix + "cluster_scores"] = Sg


def _reported_columns(plan: Plan, df, n: int) -> np.ndarray:
    """The reported regressors (plan.colnames) on raw rows, before any FE: round 1's first
    columns of Z."""
    cols: list[np.ndarray] = []
    if "Intercept" in plan.colnames:
        cols.append(np.ones(n))
    for term in plan.formula.terms:
        cols.extend(_term_columns(term, df, plan.cat_levels))
    X = np.column_stack([c if c.ndim == 2 else c[:, None] for c in cols]) if cols else np.zeros((n, 0))
    if X.shape[1] != len(plan.colnames):
        raise RuntimeError(f"predict: rebuilt {X.shape[1]} regressor columns, expected {len(plan.colnames)}")
    return X


def _reported_xb(plan: Plan, df, n: int, idx, beta) -> np.ndarray:
    """_reported_columns(plan, df, n)[:, idx] @ beta without the matrix: the columns are built
    a term at a time and multiplied in blocks of demean.BLOCK_BYTES. Stacking them and then
    selecting idx held two copies of the regressors next to round 2's own (a fit_glm step
    with crossing FEs as sums: 4.0 copies of [Y Z] where the rest of round 2 holds 3.0)."""
    from .demean import BLOCK_BYTES  # read here: tests shrink it

    beta = np.asarray(beta, dtype=np.float64)
    beta = beta.reshape(len(idx), -1)
    row = {int(j): r for r, j in enumerate(idx)}
    xb = np.zeros((n, beta.shape[1]))
    step = max(1, int(BLOCK_BYTES // (8 * max(n, 1))))
    buf: list[np.ndarray] = []
    rows: list[int] = []

    def flush():
        if buf:
            xb[...] += np.column_stack(buf) @ beta[rows]
            buf.clear()
            rows.clear()

    j = 0
    terms = ([[np.ones(n)]] if "Intercept" in plan.colnames else [])
    for cols in itertools.chain(terms, (_term_columns(t, df, plan.cat_levels) for t in plan.formula.terms)):
        for c in cols:
            for q in range(1 if c.ndim == 1 else c.shape[1]):
                if j in row:
                    buf.append(c if c.ndim == 1 else c[:, q])
                    rows.append(row[j])
                    if len(buf) >= step:
                        flush()
                j += 1
    flush()
    if j != len(plan.colnames):
        raise RuntimeError(f"predict: rebuilt {j} regressor columns, expected {len(plan.colnames)}")
    return xb


def _write_prediction(plan: Plan, shard_id: int, files: list[str], lin: dict, E: np.ndarray) -> int:
    """In-sample prediction for the shard's estimation rows: xb (reported regressors times
    their coefficients), resid (round 2's residual, net of every FE, local and crossing) and
    d = y - xb - resid, the sum of the row's FE terms (fixest's predict() is xb + d)."""
    df, n0, _, _ = _prepare(plan, shard_id, files, extra=plan.predict_keep)
    n = df.height
    if n != E.shape[0]:
        raise RuntimeError(f"predict: shard {shard_id} has {n} rows, round 2 had {E.shape[0]}")
    ys = list(plan.formula.depvars)
    Y = _outcome_block(plan, df, n)[:, : len(ys)]
    if len(lin["xb_idx"]):
        xb = _reported_xb(plan, df, n, lin["xb_idx"], lin["xb_beta"])
    else:
        xb = np.zeros((n, len(ys)))
    resid = E[:, : len(ys)]
    d = Y - xb - resid
    if plan.glm:
        return _write_glm_step(plan, shard_id, df, n0, (xb + d)[:, 0], xb[:, 0])
    cols = {c: df[c] for c in plan.predict_keep}
    for j, y in enumerate(ys):
        sfx = "" if len(ys) == 1 else f"_{y}"
        cols.update({f"xb{sfx}": xb[:, j], f"d{sfx}": d[:, j], f"resid{sfx}": resid[:, j]})
    path = Path(plan.predict_dir) / f"part-{shard_id:05d}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    pl.DataFrame(cols).write_parquet(tmp)
    os.replace(tmp, path)
    return n


def _cells_hetero(plan: Plan, shard_id: int, files: list[str], w: np.ndarray, e: np.ndarray) -> np.ndarray:
    """fit_glm(cells=True), HC1: each cell's score size sqrt(sum_i (w_i e_i)^2) over its rows.
    A row's IRLS score is w_i e_i = pw_i (a y_i + b), with a = mu'/V at the step's eta and b
    the same for every row of the cell, so the sum is a^2 S2 + 2 a b S1 + b^2 P2 (S2, S1, P2:
    the cell's sums of pw^2 y^2, pw^2 y, pw^2), and b comes from the cell's own w e = P (a ybar
    + b) (P its prior weight, ybar its weighted mean outcome)."""
    from . import glm as _glm

    g, c = plan.glm, plan.cells_glm
    df = _prepare(plan, shard_id, files)[0]
    if df.height != len(w):
        raise RuntimeError(f"cells hetero: shard {shard_id} has {df.height} rows, round 2 had {len(w)}")
    if not len(w):
        return np.zeros(0)
    eta = pl.read_parquet(sidecar_path(plan.sidecar_dir, shard_id), columns=[_glm.ETA])[_glm.ETA]
    eta = eta.to_numpy().astype(np.float64)[df["__row"].to_numpy()]
    fam = _glm.FAMILIES[g["family"]]
    eta = np.clip(eta, *fam.eta_bounds)
    a = fam.mu_eta(eta) / fam.variance(fam.linkinv(eta))
    f64 = lambda k: df[c[k]].to_numpy().astype(np.float64)
    P, ybar = f64("w"), f64("y")
    b = w * e / P - a * ybar
    q = a * a * f64("s2") + 2.0 * a * b * f64("s1") + b * b * f64("p2")
    return np.sqrt(np.maximum(q, 0.0))


def _write_glm_step(plan: Plan, shard_id: int, df, n0: int, eta: np.ndarray, xb: np.ndarray) -> int:
    """IRLS: from the fitted linear predictor (xb + d, every FE included) on the estimation
    rows, write the next working response z and weights w for all raw rows (null off the
    sample), and this shard's deviance at the new mean (glm-NNNNN.json). xb, the regressors'
    part of eta, is written too, so a rejected step can be split into its regressor and FE
    parts (glm.shard_glm_block_halve)."""
    from . import glm as _glm

    g = plan.glm
    if g["family"] == "ir":
        return _write_ir_step(plan, shard_id, df, eta)
    fam = _glm.FAMILIES[g["family"]]
    y = df[g["y"]].to_numpy().astype(np.float64)
    eta = np.clip(eta, *fam.eta_bounds)
    mu = fam.linkinv(eta)
    z, w = fam.working(y, eta, mu)
    rows = df["__row"].to_numpy()
    import pyarrow.parquet as pq

    n0 = pq.ParquetFile(sidecar_path(plan.sidecar_dir, shard_id)).metadata.num_rows  # raw rows
    pw = _glm._prior(g, shard_id, n0)  # fit_glm(weights=): w and the deviance carry them
    pw = pw[rows] if pw is not None else 1.0
    w = w * pw
    dev = float((pw * fam.deviance(y, mu)).sum())
    zf = np.full(n0, np.nan)
    wf = np.full(n0, np.nan)
    zf[rows], wf[rows] = z, w
    ef = np.full(n0, np.nan)
    ef[rows] = eta
    xf = np.full(n0, np.nan)
    xf[rows] = xb
    zc, wc = plan.sidecar_cols
    # eta and xb too: a step the deviance rejects is halved from the previous one (glm.shard_glm_halve)
    out = pl.DataFrame({zc: zf, wc: wf, _glm.ETA: ef, _glm.XB: xf}).with_columns(pl.all().fill_nan(None))
    path = sidecar_path(g["out"], shard_id)
    tmp = path.with_suffix(".parquet.tmp")
    out.write_parquet(tmp)
    os.replace(tmp, path)
    stats = {"deviance": dev, "n": len(y), "sum_y": float(y.sum())}
    stats["max_abs_eta"] = float(np.abs(eta).max(initial=0.0))
    jp = Path(g["out"]) / f"glm-{shard_id:05d}.json"
    jp.write_text(json.dumps(stats))
    return len(y)


def _write_ir_step(plan: Plan, shard_id: int, df, uh: np.ndarray) -> int:
    """One step of the iterative rectifier (glm._ir_separation): from the fitted values u^ of
    the weighted regression of the working regressand u (the sidecar's first column), write
    both candidates for the next u, the coordinator choosing by the global leak:

        IR_UC  deferred correction: u - u^ on y > 0 rows (drives u^ there to 0), u elsewhere
        IR_UR  the rectifier step: min(u^, 0) on y = 0 rows (|u^| < eps taken as 0), u elsewhere

    and the stats (glm-NNNNN.json: leak = max |u^| on y > 0; of the y = 0 rows, n_sep with
    u^ < -tau (separated), n_pos with u^ > delta and n_und with -tau <= u^ <= -delta (not yet
    decided); fix = max |u - u^| on them) and the raw positions of the n_sep rows
    (ir-NNNNN.npy). eps only drives the iteration; rows are classified by tau (glm.IR_TAU)."""
    from . import glm as _glm

    g = plan.glm
    eps, tau, delta = (float(g["ir"][k]) for k in ("eps", "tau", "delta"))
    zc, wc = plan.sidecar_cols
    u = df[zc].to_numpy().astype(np.float64)
    w = df[wc].to_numpy().astype(np.float64)
    zero = df[g["y"]].to_numpy().astype(np.float64) <= 0
    uh0 = np.where(np.abs(uh) < eps, 0.0, uh)
    rows = df["__row"].to_numpy()
    import pyarrow.parquet as pq

    n0 = pq.ParquetFile(sidecar_path(plan.sidecar_dir, shard_id)).metadata.num_rows
    cols = {}
    for name, v in ((_glm.IR_UC, np.where(zero, u, u - uh)), (_glm.IR_UR, np.where(zero, np.minimum(uh0, 0.0), u)),
                    (_glm.IR_W, w)):  # fmt: skip
        full = np.full(n0, np.nan)
        full[rows] = v
        cols[name] = full
    out = pl.DataFrame(cols).with_columns(pl.all().fill_nan(None))
    path = sidecar_path(g["out"], shard_id)
    tmp = path.with_suffix(".parquet.tmp")
    out.write_parquet(tmp)
    os.replace(tmp, path)
    sep = rows[zero & (uh < -tau)]
    np.save(Path(g["out"]) / f"ir-{shard_id:05d}.npy", np.sort(sep).astype(np.int64))
    stats = {"leak": float(np.abs(uh[~zero]).max(initial=0.0)), "n_pos": int((zero & (uh > delta)).sum()),
             "n_und": int((zero & (uh >= -tau) & (np.abs(uh) >= delta)).sum()), "n_sep": int(len(sep)),
             "fix": float(np.abs(u - uh)[zero].max(initial=0.0)), "n": int(len(u))}  # fmt: skip
    (Path(g["out"]) / f"glm-{shard_id:05d}.json").write_text(json.dumps(stats))
    return len(u)


def shard_round2(plan: Plan, shard_id: int, files: list[str], lin: dict) -> dict:
    """Residuals, RSS and meats from linear maps of the shard's columns
    T = [outcome block, Z[:, lin["cols"]]] (outcome block: outcomes, then IV's endogenous
    regressors; built by estimate._ols_solve or iv._round2_maps).

    For each equation j of an equation group (lin itself: the outcomes; lin["fs"]: IV's
    first stages, one per endogenous regressor):
        residual            T @ A[:, j] - D~ G[:, j]
        score regressors    T @ H - D~ GH          (shared by the group's equations)
    D~ (the sparse crossing-FE path only) is the dummy block with the local FE partialled
    out, and G, GH are the dummies' coefficients, so the scores are the regressors with the
    dummies partialled out (Frisch-Waugh-Lovell: the reported block of the full sandwich).
    Elsewhere the dummies are columns of Z and G, GH are None. H may be column indices."""
    t0 = time.perf_counter()
    T = {}
    if plan.cache_dir and _cache_path(plan, shard_id).exists():
        with np.load(_cache_path(plan, shard_id)) as d:
            Yt, Zt, w, cl = d["Y"], d["Z"], d["w"], d["cl"]
        extra = None
    else:  # no cache: recompute the round-1 transformation, without plan C's part of A
        # (round 1 has summed it; taxi2009: rebuilding 100M+ nonzeros per shard here, outside
        # the task memory estimate, killed 24 GB workers)
        rplan = replace(plan, level_nnz=0, part_nnz=0) if plan.level_nnz else plan
        _, (Yt, Zt, w, cl, extra) = _round1(rplan, shard_id, files, write_cache=False)
    T["read"] = time.perf_counter() - t0

    t = time.perf_counter()
    cols = np.asarray(lin["cols"])
    if Yt.base is not None and Yt.base is Zt.base and np.array_equal(cols, np.arange(Zt.shape[1])) \
            and Yt.base.shape == (len(Yt), Yt.shape[1] + Zt.shape[1]):
        Tm = Yt.base  # every column kept: round 1's [Y Z] itself
    else:
        Tm = np.hstack([Yt, Zt[:, cols]])
    del Yt, Zt
    groups = [("", lin)] + ([("fs_", lin["fs"])] if lin.get("fs") else [])
    out = {"shard": shard_id, "n": len(w)}
    dterms = {}
    if lin.get("G") is not None:  # sparse path: one demeaning of every dummy term
        local_codes, Dm = extra
        blocks = []
        for _, g in groups:
            blocks += [g["G"], g["GH"]]
        B = np.hstack(blocks)
        if len(w):
            V = demean(Dm @ B, local_codes, w, plan.fe_tol, plan.fe_maxiter, plan.fe_method, overwrite_x=True)[0]
        else:
            V = np.zeros((0, B.shape[1]))
        o = 0
        for prefix, g in groups:
            ne, kk = g["G"].shape[1], g["GH"].shape[1]
            dterms[prefix] = (V[:, o : o + ne], V[:, o + ne : o + ne + kk])
            o += ne + kk
    for prefix, g in groups:
        E = Tm @ g["A"]
        X = _apply(Tm, g["H"])
        if prefix in dterms:
            E = E - dterms[prefix][0]
            D = dterms.pop(prefix)[1]  # X - D~ GH into D~ GH's own columns (V's): no third copy
            if D.flags.writeable:
                np.subtract(X, D, out=D)
                X = D
            else:
                X = X - D
        if prefix == "" and plan.predict_dir:
            t_p = time.perf_counter()
            out["predicted"] = _write_prediction(plan, shard_id, files, g, E)
            T["predict"] = time.perf_counter() - t_p
        hw = None
        if prefix == "" and plan.cells_glm and "hetero" in plan.vcov_types:
            hw = _cells_hetero(plan, shard_id, files, w, E[:, 0])
        if plan.cluster2 is None or "CRV1" not in plan.vcov_types:  # no CRV1: no cluster sums
            _meat(plan, X, E, w, cl if plan.cluster2 is None else cl[:, 0], out, prefix, hw)
            continue
        # two-way (Cameron, Gelbach and Miller): the meats of a, b and the intersection a&b
        # (codes a * levels_b + b, nested in the partition if either is), combined on the
        # coordinator as V_a + V_b - V_ab
        a, b = cl[:, 0], cl[:, 1]
        _meat(plan, X, E, w, a, out, prefix, hw)
        crv_only = ("CRV1",)
        nb = SimpleNamespace(vcov_types=crv_only, cluster=plan.cluster2, cluster_local=plan.cluster2_local)
        _meat(nb, X, E, w, b, out, prefix + "c1_")
        local_ab = plan.cluster_local or plan.cluster2_local
        nab = SimpleNamespace(vcov_types=crv_only, cluster=("ab", None, None), cluster_local=local_ab)
        _meat(nab, X, E, w, a * int(plan.cluster2[2]) + b, out, prefix + "c2_")
    T["meat"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t0
    T["maxrss_gb"] = _maxrss_gb()
    out["timing"] = T
    return out
