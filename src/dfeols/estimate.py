# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Coordinator: plan the fit, run two map/reduce rounds, compute inference."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve

from . import iv as _iv
from . import rowhash
from .demean import CHECK_TOL
from .executors import Reduce, SerialExecutor, holds_pool
from .formula import fe_components, parse
from .linalg import (
    absorbed,
    centered_ss,
    centered_y,
    collinear_keep,
    merge_centered,
    reference_ss,
    solve_spd,
)
from .prep import Dataset
from .progress import Progress, banner, done_text, fmt_td, plural, warn_logged
from .results import Result
from .vcov import df_k as _df_k
from .vcov import one_cluster_note, vcov_crv1, vcov_hetero, vcov_iid
from .worker import (
    Plan,
    factor_made,
    iter_cache_keep,
    merge_minmax,
    merge_present,
    plan_columns,
    shard_cells,
    shard_matvec,
    shard_round1,
    shard_round2,
    shard_singletons,
    term_names,
)

log = logging.getLogger("dfeols")


def _norm(name: str) -> str:
    return "^".join(fe_components(name))


def _levels_task(paths: list[str], cols: list[str], subset: str | None = None) -> dict:
    t = time.perf_counter()
    lf = pl.scan_parquet(paths)
    if subset:  # fit(subset=): the levels present in the subset's rows, as fixest's i()
        from .expr import condition

        lf = lf.filter(condition(subset))
    frames = pl.collect_all([lf.select(c).drop_nulls().unique() for c in cols], engine="streaming")
    return {
        "levels": {c: fr[c].to_list() for c, fr in zip(cols, frames)},
        "timing": {"total": time.perf_counter() - t},
    }


def category_levels(ds: Dataset, cols: list[str], executor=None, subset: str | None = None) -> dict[str, list]:
    """Sorted levels of each i() variable, read on the executor's workers and
    cached in <shard_dir>/_levels/ (the dataset never changes after prep). With a
    fit(subset=) condition, the levels in the rows where it holds (cached per condition), so
    i()'s reference level is the subset's first, as with a prep of those rows.

    Reading one column of every shard on the coordinator took 55 minutes at
    1e10 rows on Lustre, before any worker started; as tasks over batches of
    shards it is a short map/reduce, and later fits on the same data reuse it."""
    out, todo = {}, []
    cache = ds.root / "_levels"
    if subset:
        from .expr import canonical

        subset_key = canonical(subset)
        sfx = "." + hashlib.sha1(subset_key.encode()).hexdigest()[:12]
    else:
        subset_key, sfx = None, ""
    for c in cols:
        f = cache / f"{c}{sfx}.json"
        try:
            d = json.loads(f.read_text())
            if d.get("n_rows") == ds.n_rows and d.get("subset") == subset_key:
                out[c] = d["levels"]
                continue
        except (FileNotFoundError, ValueError, KeyError):
            pass
        todo.append(c)
    if not todo:
        return out
    executor = executor or SerialExecutor()
    n_tasks = max(1, min(len(ds.shards), 4 * int(getattr(executor, "max_workers", None) or 1)))
    groups: list[list[dict]] = [[] for _ in range(n_tasks)]
    for i, s in enumerate(ds.shards):
        groups[i % n_tasks].append(s)
    tasks = [
        (i, max(sum(s["rows"] for s in g), 1), ([p for s in g for p in ds.shard_paths(s)], todo, subset))
        for i, g in enumerate(groups)
        if g
    ]
    found: dict[str, set] = {c: set() for c in todo}
    seen: set = set()

    def on_result(tid, r):
        if tid in seen:
            return
        seen.add(tid)
        for c in todo:
            found[c].update(r["levels"][c])

    t0 = time.time()
    prog = Progress(None, label="levels", every=60)
    prog.add_stage("levels", {tid: rows for tid, rows, _ in tasks})
    prog.start("levels")
    executor.run(_levels_task, tasks, on_result, prog, "levels")
    prog.finish("levels")
    cache.mkdir(exist_ok=True)
    for c in todo:
        out[c] = sorted(found[c])
        try:
            tmp = cache / f".{c}{sfx}.json.tmp"
            tmp.write_text(json.dumps({"levels": out[c], "n_rows": ds.n_rows, "subset": subset_key}))
            os.replace(tmp, cache / f"{c}{sfx}.json")
        except (TypeError, ValueError, OSError):  # unusual level types: just don't cache
            pass
    log.info("fit: levels of %s from %d tasks (%.0fs)", ", ".join(todo), len(tasks), time.time() - t0)
    return out


def cluster_names(cluster) -> list[str]:
    """One cluster, or two for two-way clustering ("a+b" or ["a", "b"]), each normalised."""
    if not cluster:
        return []
    parts = [p.strip() for p in cluster.split("+")] if isinstance(cluster, str) else list(cluster)
    out = [_norm(p) for p in parts if p]
    if len(out) > 2:
        raise NotImplementedError(f"clustering on {len(out)} variables: one or two (two-way) only")
    if len(set(out)) < len(out):
        raise ValueError(f"cluster {cluster!r} names a variable twice")
    return out


def cluster_key(cluster) -> str | None:
    """The cluster as fingerprints and records name it: as given for one (so one-way spec ids
    are unchanged), "a+b" for two."""
    names = cluster_names(cluster)
    if len(names) < 2:
        return cluster if isinstance(cluster, str) or cluster is None else (names[0] if names else None)
    return "+".join(names)


def build_plan(
    ds: Dataset,
    formula: str,
    *,
    cluster=None,
    vcov=None,
    weights=None,
    cache_dir=None,
    max_dummy_levels: int = 2000,
    drop_singletons=True,
    fe_tol: float = 1e-10,
    fe_method: str = "auto",
    crossing_fe: str = "auto",
    executor=None,
    extra_columns: tuple[str, ...] = (),
    subset: str | None = None,
    factor: dict | None = None,
    as_crossing: tuple[str, ...] = (),
) -> Plan:
    """Resolve a specification against a dataset into the plan `fit` runs.

    Used by `fit`; call it directly to see how a formula's FEs will be absorbed without
    running anything. Arguments are `fit`'s, plus:

    Parameters
    ----------
    cache_dir : path, optional
        Where demeaned arrays are cached between passes.
    extra_columns : tuple of str
        Columns supplied per shard at load time (GLM sidecars), not in `ds`.
    subset : str, optional
        `fit`'s row condition (`i()` levels are the subset's).
    factor : dict, optional
        A cell column made at load time (`Plan.factor`; `dfeols.sunab`).
    as_crossing : tuple of str
        FEs nested in the partition to absorb as crossing ones (dummies, sparse sums or CG;
        `dfeols.did2s` keeps one nested FE, its unit). Their codes must be dense (not hash
        ids from distributed prep).

    Returns
    -------
    Plan
    """
    f = parse(formula)
    local, glob, slopes = [], [], {}
    for t in f.fe_terms:
        key = t.base
        if key not in ds.fes:
            raise KeyError(f"FE {t.base!r} was not encoded by prep(); available: {list(ds.fes)}")
        m = ds.fes[key]
        if m["nested_in_partition"] and key in as_crossing and (m.get("id") == "hash" or not m.get("n_levels")):
            raise NotImplementedError(
                f"FE {key!r} has hash ids (distributed prep, {m.get('n_levels') or '?'} levels): it can only "
                "be absorbed nested in the partition"
            )
        if m["nested_in_partition"] and key not in as_crossing:
            local.append((key, m["column"]))
        else:
            glob.append((key, m["column"], m["n_levels"]))
        if t.slopes:
            slopes[key] = (t.slopes, t.intercept)
    # Dense dummies cost rows x levels x 8 bytes per shard; the sparse path keeps
    # per-level sums instead, so only it takes crossing FEs above max_dummy_levels
    big = [(k, L) for k, _, L in glob if L > max_dummy_levels]
    n_dum = _n_dummy(local, glob, slopes)
    if slopes and glob:
        # varying slopes with crossing FEs: dense dummies only (Decisions 2026-11-10); the
        # per-level sums of the sparse path and plan C have no slope columns yet
        if crossing_fe in ("sparse", "iterate"):
            raise NotImplementedError(
                f"crossing_fe={crossing_fe!r} does not take varying slopes (fe[x]) yet; "
                "with slopes, crossing FEs are dense dummies (crossing_fe='dense' or 'auto')"
            )
        if big:
            raise NotImplementedError(
                f"FE {big[0][0]!r} crosses partitions and has {big[0][1]:,} levels (> "
                f"max_dummy_levels={max_dummy_levels}); with varying slopes (fe[x]) in the "
                "model, crossing FEs are dense dummies only, so they must fit max_dummy_levels"
            )
        crossing_fe = "dense"
    iterate = _use_iterate(crossing_fe, local, glob, bool(big), n_dum)
    if big and not iterate and not (local and crossing_fe != "dense"):
        big_fe, big_L = big[0]
        raise NotImplementedError(
            f"FE {big_fe!r} crosses partitions and has {big_L:,} levels (> max_dummy_levels="
            f"{max_dummy_levels}). Crossing FEs that large need the sparse path, which needs "
            f"at least one FE nested in the partition key (this spec has {len(local)}"
            + (", and crossing_fe='dense'" if crossing_fe == "dense" else "")
            + "). Dense dummies would need about rows x levels x 8 bytes per shard."
        )
    names_cl = cluster_names(cluster)
    resolved = []
    for key in names_cl:
        if key not in ds.clusters:
            raise KeyError(f"cluster {key!r} was not encoded by prep(); available: {list(ds.clusters)}")
        c = ds.clusters[key]
        resolved.append(((key, c["column"], c["n_levels"]), bool(c["nested_in_partition"])))
    (cl, cl_local), (cl2, cl2_local) = (resolved + [(None, False)] * 2)[:2]
    if vcov is None:
        vcov = ["CRV1"] if cluster else ["iid"]
    vcov = tuple([vcov] if isinstance(vcov, str) else vcov)
    for v in vcov:
        if v not in ("iid", "hetero", "CRV1"):
            raise ValueError(f"vcov {v!r} not supported (iid, hetero, CRV1)")
        if v == "CRV1" and not cluster:
            raise ValueError("CRV1 needs cluster=")

    made = factor_made(factor)  # the cell column (levels: the cells, 0 for no cell) and demeaned copies
    cats = sorted({t.cat for t in (*f.terms, *f.endog, *f.instruments) if t.cat} - made)
    missing_cats = set(cats) - set(ds.columns)
    if missing_cats:
        raise KeyError(f"Variables not in the prepared data: {sorted(missing_cats)}")
    cat_levels = category_levels(ds, cats, executor, subset=subset)
    if factor:
        cat_levels[factor["name"]] = list(range(int(factor["n"]) + 1))
    needed = (f.variables - made) | ({weights} if weights else set())
    if factor:
        needed |= {factor["cohort"], factor["period"]}
    missing = needed - set(ds.columns) - set(extra_columns)
    if missing:
        raise KeyError(f"Variables not in the prepared data: {sorted(missing)}")

    # an FE with an intercept absorbs the constant; with slope-only FEs (fe[[x]]) the model
    # keeps it as a reported regressor, as fixest does
    colnames = plan_columns(f, cat_levels, has_fe=any(t.intercept for t in f.fe_terms))
    # the spec's raw columns (FE and cluster components, not their codes) identify its rows
    key = needed
    for name in [*(t.base for t in f.fe_terms), *names_cl]:
        key.update(fe_components(name))
    row_key_cols = tuple(sorted(c for c in key if c in ds.columns))
    from . import expr as _expr

    # the subset is part of the spec: the singleton masks and the shard cache are keyed by it
    # (ZTF base6 diagnose: per-field subsets in one workdir reused each other's masks)
    spec_id = f.fingerprint(
        cluster=cluster_key(cluster), weights=weights, singletons=drop_singletons,
        **({"subset": _expr.canonical(subset)} if subset is not None else {}),
        **({"factor": repr(sorted(factor.items()))} if factor else {}),
    )  # fmt: skip
    return Plan(
        formula=f,
        spec_id=spec_id,
        local_fes=local,
        global_fes=glob,
        cluster=cl,
        cluster_local=cl_local,
        cluster2=cl2,
        cluster2_local=cl2_local,
        weights=weights,
        cat_levels=cat_levels,
        colnames=colnames,
        n_dummy=n_dum,
        vcov_types=vcov,
        cache_dir=str(cache_dir) if cache_dir else None,
        drop_singletons=drop_singletons,
        fe_tol=fe_tol,
        fe_method=fe_method,
        sparse_global=iterate or _use_sparse(crossing_fe, local, glob, bool(big)),
        crossing_iterate=iterate,
        row_key_cols=row_key_cols,
        endog_names=term_names(f.endog, cat_levels),
        inst_names=term_names(f.instruments, cat_levels),
        slopes=slopes,
        factor=factor,
    )


def _n_dummy(local, glob, slopes) -> int:
    """Columns of the dummy block: each crossing FE's dummies (first level dropped; none for a
    slope-only FE), each slope variable times every level, and the hidden constant when a
    crossing FE has dummies and no local FE an intercept (worker.Plan.const_hidden)."""
    n, dummies = 0, False
    for key, _, L in glob:
        v, ic = slopes.get(key, ((), True))
        n += (L - 1 if ic else 0) + L * len(v)
        dummies = dummies or ic
    return n + int(dummies and not any(slopes.get(k, ((), True))[1] for k, _ in local))


_BUILD_SAID: set = set()


def _say_build(quiet: bool = False) -> None:
    """The dfeols build, once a process at INFO (it was on every fit's header, five times a
    job); `quiet` (an IRLS step's fit) logs it at debug and leaves it unsaid."""
    t = _build_text()
    if quiet:
        log.debug("%s", t)
    elif t not in _BUILD_SAID:
        log.info("%s", t)
        _BUILD_SAID.add(t)


def _build_text() -> str:
    """Which dfeols this is: version, commit and where it was imported from, so a log shows a
    stale install (OSCER job 35625064 ran an older copy from a venv, not the reinstall)."""
    from . import __version__
    from .record import dfeols_source

    src = dfeols_source()
    commit = src.get("commit", "")[:7] or "commit unknown"
    dirty = " (uncommitted changes)" if src.get("dirty") else ""
    return f"dfeols {__version__} {commit}{dirty} from {Path(__file__).resolve().parent}"


# Peak memory of a shard task's arrays, by fit path: (copies of [Y Z] that grow with the shard,
# GB that do not). A copy is rows x (outcomes + endogenous + dense regressor columns) x 8
# bytes. Measured with tracemalloc on two shards of 300,000 and of 600,000 rows x 200 regressors,
# every path in its own process (2026-12-25, the data project's docs/worker_memory_paths.md;
# scripts/measure_worker_paths.py there repeats it), then rounded up:
#   dense   local FEs by any method (exact, PCG, demean_fx, pyfixest's core), varying slopes,
#           IV, no FE, crossing FEs as dense dummies: 2.0-2.1 copies + 0.3-0.8 GB of blocks
#           (demean.BLOCK_BYTES); round 2 from the disk cache 3.0 flat; dense dummies 2.8 + 0.3
#   sparse  crossing FEs as per-level sums, and plan C's rounds: round 1 2.1 + 0.5-0.9,
#           round 2 3.1 + 0.5-0.8 (the dummy terms D~ G are one more copy); a CG step is less
#   glm     an IRLS step of fit_glm with the warm start: 5.1 + 0.8 (the warm copy of [Y Z],
#           the saved offsets and their sorted copy)
#   numpy   DFEOLS_DEMEAN=pyfixest without pyfixest's compiled core (demean._map_numpy): 9.1
# One number (4) for every path let a wide design through at 9 copies (2026-12-24) and would
# have missed the sparse path's 6 and fe[x]'s 10 before they worked in blocks.
WORKER_COPIES = {
    "dense": (3.1, 0.5),
    "sparse": (3.2, 1.0),
    "glm": (3.2, 1.0),
    "numpy": (9.2, 0.5),
}


def worker_path(plan: Plan) -> str:
    """The row of WORKER_COPIES a fit of this plan is on."""
    if len(plan.local_fes) >= 2 and not plan.slopes and os.environ.get("DFEOLS_DEMEAN") == "pyfixest":
        from . import demean as _dm

        if _dm._pf_demean is None:
            return "numpy"
    sparse = plan.sparse_global or plan.crossing_iterate
    if plan.glm_warm:
        return "glm"
    return "sparse" if sparse else "dense"


def estimate_worker_gb(plan: Plan, rows: int, n_cols: int, cells: bool = False) -> float:
    """Peak worker memory for one shard of `rows` rows, by the fit's path (WORKER_COPIES).

    Columns held densely: outcomes and reported regressors always; crossing-FE
    dummies only on the dense path (the sparse path keeps per-level sums, a
    groups x levels block, instead). The process and read terms (worker_gb) were calibrated
    on OSCER: 2M rows, 7 dense columns -> 2.8-3.4 GB observed (Polars read buffers, numpy
    temporaries, Dask worker overhead ~1 GB)."""
    m = len(plan.formula.depvars) + len(plan.endog_names)
    if cells:
        return cells_worker_gb(rows, n_cols, m + plan.k_x, len(plan.local_fes) + len(plan.global_fes) + 1 + bool(plan.factor))
    path = worker_path(plan)
    scores = cluster_scores_gb(plan, rows)
    if plan.crossing_iterate:
        # the regressor block as on the sparse path, plus the arrays over every crossing level
        return worker_gb(rows, n_cols, m, plan.k_x, 0, path=path) + iterate_level_gb(plan, rows) + scores
    levels = sum(L for *_, L in plan.global_fes) if plan.sparse_global else 0
    return worker_gb(rows, n_cols, m, plan.k_x, plan.n_dummy, levels, path=path) + scores


def cluster_scores_gb(plan: Plan, rows: int) -> float:
    """Round 2's score sums for a cluster that is not nested in the shards (worker._meat's Sg):
    one row per cluster present in the shard, equations x clusters x score regressors doubles,
    where a nested cluster needs only k x k. Counted twice: the array the task builds, and a
    finished task's result waiting in the worker's memory for the coordinator to fetch it. The
    clusters in a shard are not known before it is read, so min(rows, the cluster's levels)
    stands for them: exact for a fine cluster, generous for a coarse one. Two-way clustering
    returns the second cluster's and the intersection's sums too; fit(scores=True) a nested
    cluster's. Measured: 60,000 rows x 100 regressors, 20,000 clusters, 4 outcomes: a 0.10 GB
    result (2 copies of [Y Z]) that the estimate did not count before 2026-12-27."""
    if not plan.cluster or "CRV1" not in plan.vcov_types:
        return 0.0
    m = len(plan.formula.depvars) + len(plan.endog_names)
    sparse = plan.sparse_global or plan.crossing_iterate
    k = plan.k_x + (0 if sparse else plan.n_dummy)

    def levels(c):
        return min(rows, int(c[2])) if c[2] else rows

    n = 0
    if not plan.cluster_local or getattr(plan, "keep_scores", False):
        n += levels(plan.cluster)
    if plan.cluster2:
        if not plan.cluster2_local:
            n += levels(plan.cluster2)
        if not (plan.cluster_local or plan.cluster2_local):
            n += rows  # the intersection: up to one per row
    return 2 * m * n * k * 8 / 1e9


def iterate_level_gb(plan: Plan, rows: int) -> float:
    """Plan C's round 1 (worker._round1_sparse with crossing_iterate) also builds arrays over
    every crossing level, whatever the shard holds: D'W [X Y] and its stacked copy, D'W 1 and
    the Jacobi diagonal (P x (2(k+m) + 4) doubles), plus the sparse level matrix D, its
    transpose and the local-FE product C (~48 bytes a row per crossing FE). D11 R1 L2 (6.24M
    levels, job 35991256): ~0.6 GB a task on top of the rest, which the estimate missed.
    Since Kilts 37299226, D'W [X Y] is built on the levels the shard has (min(P, rows) a
    crossing FE), and with level space the shard's part of A counts at its budget
    (NNZ_BYTES a nonzero): there the estimate said 22.4 GB for tasks that passed ~30 GB. Since
    Kilts 37306740 the part is built within that (worker._projected_part: ~28 bytes a nonzero
    at its peak, against ~140 as one product of sparse matrices)."""
    P = sum(L for *_, L in plan.global_fes)
    m = len(plan.formula.depvars) + len(plan.endog_names)
    g = len(plan.global_fes)
    # D'W [X Y] is built on the shard's own levels only (worker._round1_sparse, since Kilts
    # 37299226): at most one a row per crossing FE, at most all P; with its result copy
    present = min(P, rows * g)
    nbytes = P * 4 * 8 + present * 2 * (plan.k_x + m) * 8 + rows * g * 48
    if getattr(plan, "level_nnz", 0):  # the shard's part of A, up to its budget (and held until it is summed)
        from .crossing import NNZ_BYTES

        lim = min(plan.level_nnz, plan.part_nnz) if plan.part_nnz else plan.level_nnz
        nbytes += NNZ_BYTES * lim
    return nbytes / 1e9


def task_slot_gb(plan: Plan, need_gb: float, executor) -> float:
    """Memory a task asks of its worker (DaskExecutor's MEMORY resource). Plan C's workers
    also keep shard state between CG steps (worker._ITER_CACHE, up to plan.iter_cache_bytes),
    which no task's estimate holds, so round 1's tasks (the ones building arrays over every
    crossing level) share what is left: scale the estimate by W / (W - cache). Job 35991256
    ran 4 L2 round-1 tasks a worker next to a 6 GB cache (15.4 GB peak) and lost 14 workers at
    once; the cause isn't confirmed, so this is a precaution. CG steps keep the plain estimate."""
    if not plan.crossing_iterate or not plan.iter_cache_bytes:
        return need_gb
    from .crossing import worker_bytes

    W = worker_bytes(executor)
    if not W:
        return need_gb
    from .worker import _iter_cache_bytes

    cache = min(_iter_cache_bytes(plan), 0.5 * W)
    return need_gb * W / (W - cache)


def durable_held_fraction(plan: Plan, P: int, c: int, executor) -> float:
    """Share of a worker's memory its durable CG running sums hold through a step (on only with
    DFEOLS_DURABLE_CG and a CG checkpoint; crossing.step_fold_bytes): CG step tasks share what
    is left, so their MEMORY requests are scaled by 1 / (1 - this). Capped at 0.5, with a
    warning: workers that small should be bigger, or run without durable sums."""
    if not os.environ.get("DFEOLS_DURABLE_CG") or not getattr(plan, "cg_checkpoint", None):
        return 0.0
    from . import crossing as cx

    W = cx.worker_bytes(executor)
    if not W:
        return 0.0
    f = cx.step_fold_bytes(P, c) / W
    if f > 0.5:
        log.warning("durable CG sums: a worker's running sums (up to %.1f GB) are %.0f%% of its "
                    "memory; counting 50%%. Use bigger workers or turn DFEOLS_DURABLE_CG off",
                    cx.step_fold_bytes(P, c) / 1e9, 100 * f)
    return min(f, 0.5)


def worker_gb(
    rows: int, n_cols: int, m: int, k_x: int, n_dummy: int, sparse_levels: int = 0, path: str | None = None
) -> float:
    """estimate_worker_gb from counts alone (the planner has no Plan): `m` outcomes and
    endogenous regressors, `k_x` regressor-block columns, `n_dummy` crossing-FE dummies,
    `sparse_levels` the crossing FEs' levels on the sparse path (0 = dense path), and `path`
    the row of WORKER_COPIES (default: "sparse" with sparse_levels, else "dense")."""
    dense = m + k_x + (0 if sparse_levels else n_dummy)
    copies, fixed = WORKER_COPIES[path or ("sparse" if sparse_levels else "dense")]
    gb = 1.5  # worker process, Dask, libraries
    gb += rows * n_cols * 8 * 1.5 / 1e9  # Parquet read and filtered copy
    gb += rows * dense * 8 * copies / 1e9 + fixed  # [Y Z], its demeaned copy, the kernels' blocks
    if sparse_levels:
        from .worker import SPARSE_GRAM_LEVELS

        levels = sparse_levels
        if 200 < levels <= SPARSE_GRAM_LEVELS:
            gb += rows * 0.05 * levels * 8 / 1e9  # group x level block
        gb += (min(levels, SPARSE_GRAM_LEVELS) ** 2 + k_x * levels) * 8 * 3 / 1e9  # Gram blocks
    return gb


def cells_worker_gb(rows: int, n_cols: int, p: int, n_keys: int) -> float:
    """Peak worker memory for worker.shard_cells: no dummies, just the `p` outcome and
    regressor columns, their deviations from the cell means and `n_keys` key columns per
    row, then per cell (at most one per row) the means and p(p+1)/2 cross-products. On
    OSCER: 494k rows, p 4, 4 keys -> 1.1 GB observed (job 35624287)."""
    gb = 1.5 + rows * n_cols * 8 * 1.5 / 1e9
    gb += rows * (n_keys + 1 + 2 * p) * 8 * 2 / 1e9  # frame and the deviations
    gb += rows * (3 + p + p * (p + 1) // 2 + n_keys) * 8 / 1e9  # the cells (n, W, sum of w^2)
    return gb


def estimate_coordinator_gb(plan: Plan) -> float:
    """Rough coordinator memory for the dense Gram matrix of regressors and crossing-FE
    dummies: the accumulator, its kept-column copy, the Cholesky factor, the inverse and
    the dummy block solved for round 2's maps (about 6 copies). Plan C keeps only
    level x column blocks (CG's iterate, residual, direction and product)."""
    if plan.crossing_iterate:
        P = sum(L for *_, L in plan.global_fes)
        return coordinator_gb(plan.k_x) + P * (plan.k_x + len(plan.formula.depvars)) * 8 * 8 / 1e9
    return coordinator_gb(plan.k_x + plan.n_dummy)


def coordinator_gb(k_tot: int) -> float:
    """estimate_coordinator_gb for a Gram matrix of `k_tot` columns."""
    return k_tot**2 * 8 * 6 / 1e9


# Dask's nanny kills a worker at 95% of its memory limit and pauses it at 80%
# (distributed.worker.memory.terminate / .pause)
WORKER_KILL_SHARE = 0.95
WORKER_PAUSE_SHARE = 0.80


def _fit_iter_cache(plan: Plan, executor, label: str, need_gb: float) -> float:
    """Plan C's CG cache a worker keeps (GB), after making room for one task beside it.

    The cache fills during round 1, so later round-1 tasks (and every CG step) run next to it:
    a task's need plus the cache must stay under the point where Dask pauses a worker. Kilts
    37292279: 48 GB workers, the default 19.2 GB cache and round-1 tasks of ~30 GB; three
    workers killed 3 times each. The default budget (crossing.ITER_CACHE_SHARE of a worker)
    shrinks to fit, and says so; DFEOLS_ITER_CACHE_GB, set by hand, is kept (the memory check
    counts it)."""
    from .crossing import worker_bytes
    from .worker import _iter_cache_bytes

    if os.environ.get("DFEOLS_ITER_CACHE_GB"):
        return _iter_cache_bytes(plan) / 1e9
    W = worker_bytes(executor) / 1e9 if getattr(executor, "worker_memory", None) or getattr(
        executor, "profile", None) is not None else 0.0
    have = plan.iter_cache_bytes / 1e9 if plan.iter_cache_bytes else _iter_cache_bytes(plan) / 1e9
    if not W:
        return have
    room = max(WORKER_PAUSE_SHARE * W - need_gb, 0.0)
    if room < have:
        log.info("fit %s: CG cache %.1f GB a worker (default %.1f GB), so a %.1f GB task fits beside it "
                 "under Dask's pause point (%.0f%% of %.1f GB); shards past it are read again at each CG "
                 "step (DFEOLS_ITER_CACHE_GB sets it)", label, room, have, need_gb,
                 100 * WORKER_PAUSE_SHARE, W)
        plan.iter_cache_bytes = max(int(room * 1e9), 1)  # 0 would mean "the default"
        return room
    return have


def _check_worker_memory(executor, label: str, rows: int, need_gb: float, cache_gb: float = 0.0) -> None:
    """Fail before submitting work that cannot fit on a worker.

    A shard that exceeds worker memory kills every worker that tries it (the scheduler
    retries it on a fresh worker each time), which wastes the queue wait of each one, and a
    fit can die hours in (D11 H, 2026-11-18: "peak worker memory roughly 23.9 GB" logged at
    the start, workers of 22.35 GiB = 24.0 GB, killed in round 2 after 2.5 h). So refuse when
    the estimate passes the point where Dask's nanny kills a worker (WORKER_KILL_SHARE of the
    workers' memory: the executor's worker_memory, else the profile's), and warn above the
    point where it pauses one. DFEOLS_MEMORY_CHECK=warn turns the refusal into a warning (the
    estimate is rough: an override for a run known to fit)."""
    have = getattr(executor, "worker_memory", None)
    prof = getattr(executor, "profile", None)
    mem = getattr(prof, "worker", {}).get("memory") if prof is not None else None
    if not have and mem:
        from .cluster import _memory_bytes

        have = _memory_bytes(mem)
    if not have:
        return
    have_gb = have / 1e9
    where = f"profile {prof.name!r} gives workers {mem}" if mem else "workers have"
    beside = f" beside the {cache_gb:.1f} GB CG cache" if cache_gb > 0 else ""
    need_gb = need_gb + cache_gb
    msg = (
        f"fit {label}: the largest shard ({rows:,} rows) needs roughly {need_gb - cache_gb:.1f} GB{beside}, and "
        f"{where} {have_gb:.1f} GB ({have / 2**30:.2f} GiB), of which Dask kills a worker past "
        f"{WORKER_KILL_SHARE:.0%} ({WORKER_KILL_SHARE * have_gb:.1f} GB)"
    )
    if need_gb > WORKER_KILL_SHARE * have_gb:
        if os.environ.get("DFEOLS_MEMORY_CHECK", "").lower() == "warn":
            log.warning("%s; going ahead (DFEOLS_MEMORY_CHECK=warn): workers may be killed", msg)
            return
        raise MemoryError(
            msg + ". Re-prep with a smaller target_rows or a partition key without one huge "
            "group (`dfeols info <shard_dir>` shows shard sizes), or raise [worker] memory; "
            "DFEOLS_MEMORY_CHECK=warn goes ahead anyway."
        )
    if need_gb > WORKER_PAUSE_SHARE * have_gb:
        log.warning("%s; past %.0f%% Dask pauses it: workers may stall or run out of memory", msg,
                    100 * WORKER_PAUSE_SHARE)


def tasks_at_once(executor, need_gb: float) -> tuple[int, float] | None:
    """(shard tasks a worker runs at once, its memory in GB) for tasks of `need_gb`, or None
    when the executor does not place tasks by memory. Each task reserves its estimate times
    DaskExecutor.MARGIN of the worker's MEMORY resource, so a 4-core 48 GB worker runs four
    9.2 GB tasks together and one 20 GB task alone: the check above compares one task with
    the worker because the others wait for what it reserves."""
    have = getattr(executor, "worker_memory", None)
    if not have or need_gb <= 0:
        return None
    n = max(int(have // (need_gb * 1e9 * getattr(executor, "MARGIN", 1.0))), 1)
    prof = getattr(executor, "profile", None)
    cores = (getattr(prof, "worker", None) or {}).get("cores") if prof is not None else None
    return (min(n, int(cores)) if cores else n), have / 1e9


# Above this many crossing-FE dummies the coordinator's dense solve gives way to conjugate
# gradient (plan C). Was 30k (about 43 GB): EVE contracts market r1, 28,879 dummies, took 306 s
# dense (588 s on OSCER) against 15 s by CG in 21 steps; at 5k the dense Gram is 0.2 GB and its
# solve a few seconds (Ted 2026-11-17)
DENSE_SOLVE_LEVELS = 5_000


def _use_iterate(crossing_fe: str, local, glob, big: bool, n_dummy: int) -> bool:
    """Plan C: the crossing-FE coefficients by distributed conjugate gradient. "auto" takes
    it when no direct path fits: more than DENSE_SOLVE_LEVELS dummies, or a crossing FE
    above max_dummy_levels with no FE nested in the partition."""
    if crossing_fe == "iterate":
        if not glob:
            raise ValueError("crossing_fe='iterate' needs a crossing FE")
        return True
    return crossing_fe == "auto" and bool(glob) and (n_dummy > DENSE_SOLVE_LEVELS or (big and not local))


def _use_sparse(crossing_fe: str, local, glob, big: bool = False) -> bool:
    """Crossing (dummy) FEs via per-level sums. Needs a local FE; "auto" takes it with
    exactly one (closed-form projection) or when a crossing FE exceeds max_dummy_levels
    (several local FEs: per-component Schur solves, worker._projected_dummy_gram)."""
    if crossing_fe not in ("auto", "sparse", "dense", "iterate"):
        raise ValueError("crossing_fe must be auto, sparse, dense or iterate")
    ok = len(local) >= 1 and len(glob) > 0
    use = ok and (crossing_fe == "sparse" or (crossing_fe == "auto" and (len(local) == 1 or big)))
    n_dummy = sum(L - 1 for *_, L in glob)
    if not use and n_dummy > 300 and crossing_fe != "dense":
        log.warning(
            "%d crossing-FE dummy columns will be built densely (crossing_fe='sparse' takes "
            "them as per-level sums when an FE is nested in the partition); watch worker memory",
            n_dummy,
        )
    if crossing_fe == "sparse" and not ok:
        raise ValueError(
            "crossing_fe='sparse' needs an FE nested in the partition and at least one crossing FE"
        )
    return use


ROUND1_VERSION = 1
ROUND1_CHECKPOINT = "round1_checkpoint.pkl"
# Plan fields round 1's sums depend on (not paths, tokens or budgets of where state is kept)
_ROUND1_FIELDS = (
    "spec_id", "local_fes", "global_fes", "cluster", "cluster_local", "cluster2", "cluster2_local",
    "weights", "cat_levels", "colnames", "n_dummy", "drop_singletons", "fe_tol", "fe_maxiter",
    "fe_method", "sparse_global", "crossing_iterate", "level_nnz", "xtab", "row_key_cols",
    "endog_names", "inst_names", "filter_vars", "created", "slopes", "subset", "factor",
)


def _round1_checkpointed(plan: Plan) -> bool:
    """Round 1 is saved for plan C with a pass per step (D11 H: 2.5 h, lost with the fit when
    CG failed). Not with level space (its A is summed in round 1 too, and those fits are
    short), nor for GLM's IRLS fits, whose sidecar columns change between fits of one spec."""
    return plan.crossing_iterate and not plan.level_nnz and not plan.glm and not plan.sidecar_dir


def _round1_digest(plan: Plan, ds: Dataset) -> str:
    key = {"version": ROUND1_VERSION, "singletons": _singletons_digest(plan, ds),
           "plan": {k: getattr(plan, k) for k in _ROUND1_FIELDS}}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=repr).encode()).hexdigest()


def _round1_load(plan: Plan, ds: Dataset, wd: Path, label: str):
    """An earlier run's round 1 (its sums and peak worker memory) if it is for this plan and
    these shards, else None."""
    import pickle

    p = wd / ROUND1_CHECKPOINT
    if not p.exists():
        return None
    try:
        with open(p, "rb") as fh:
            rec = pickle.load(fh)
    except Exception as e:  # noqa: BLE001 (a damaged checkpoint costs a rerun, not the fit)
        log.warning("fit %s: cannot read round 1's checkpoint %s (%r): rerunning round 1", label, p, e)
        return None
    if not isinstance(rec, dict) or rec.get("digest") != _round1_digest(plan, ds):
        log.info("round 1's checkpoint in %s is for another plan or shards: rerunning round 1", wd)
        return None
    return rec


def _round1_save(plan: Plan, ds: Dataset, wd: Path, acc: dict, peak: float, seconds: float, label: str,
                 rate: float | None = None, stage2_prior_frac: float | None = None) -> None:
    """rate (worker-seconds a row) and stage2_prior_frac let a resumed fit project round 2's
    time (Progress.snapshot) without rerunning round 1."""
    import pickle

    p = wd / ROUND1_CHECKPOINT
    tmp = p.with_suffix(".tmp")
    t = time.time()
    try:
        with open(tmp, "wb") as fh:
            pickle.dump({"digest": _round1_digest(plan, ds), "acc": acc, "peak": peak, "seconds": seconds,
                         "rate": rate, "stage2_prior_frac": stage2_prior_frac}, fh, protocol=5)
        tmp.replace(p)
    except Exception as e:  # noqa: BLE001 (the checkpoint is a convenience)
        log.warning("fit %s: could not save round 1's checkpoint (%r)", label, e)
        tmp.unlink(missing_ok=True)
        return
    log.debug("round 1 saved to %s (%.1f GB, %.0f s)", p, p.stat().st_size / 1e9, time.time() - t)


# Bump when shard_singletons' masks change meaning: a fit then recomputes them instead of
# reusing an earlier run's (_singletons_done)
SINGLETONS_VERSION = 1
SINGLETONS_DONE = "DONE.json"


def _singletons_digest(plan: Plan, ds: Dataset) -> str:
    """What the keep masks depend on: the spec (its FEs, sample, weights and singleton rule:
    spec_id), the shards (ids, rows, files) and the source's checksum."""
    src = (ds.meta or {}).get("source") or {}
    key = {
        "version": SINGLETONS_VERSION,
        "spec": plan.spec_id,
        "shards": [[s["id"], s["rows"], list(s["files"])] for s in ds.shards],
        "source": src.get("checksum") if isinstance(src, dict) else None,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def _singletons_done(plan: Plan, ds: Dataset, label: str) -> dict | None:
    """The record of an earlier run's finished singleton passes in plan.keep_dir, if it is
    for this spec and these shards and every shard's mask is there: the passes are then not
    rerun (D11 H L2, job 36294727: 7:21 of singleton passes lost when CG failed after them)."""
    p = Path(plan.keep_dir) / SINGLETONS_DONE
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if rec.get("digest") != _singletons_digest(plan, ds):
        log.info("the singleton masks in %s are for another spec or shards: recomputing", plan.keep_dir)
        return None
    from .worker import _keep_path

    miss = [s["id"] for s in ds.shards if not _keep_path(plan, s["id"]).exists()]
    if miss:
        log.warning("fit %s: %d shards' singleton masks are missing from %s: recomputing", label, len(miss), plan.keep_dir)
        return None
    return rec


def _drop_singletons(plan: Plan, ds: Dataset, executor, prog: Progress, rows: dict, label: str) -> dict:
    """Singletons over all FEs, as fixest and reghdfe do, when some FE crosses the
    partition (a shard can't see a crossing FE's other rows). Pass 1 drops singletons
    of the local FEs and counts the crossing FEs' levels; each later pass drops rows
    whose level count (from the previous pass) is 1, within shards iterating to a
    fixed point, until a pass drops nothing. Usually two or three passes.

    The masks stay in plan.keep_dir until the fit is done, with a record of the finished passes
    (SINGLETONS_DONE): a rerun of the same spec on the same shards (same workdir) reuses them."""
    rec = _singletons_done(plan, ds, label)
    if rec is not None:
        log.info(
            "singletons: an earlier run's masks (%s), %s rows dropped in %d passes",
            plan.keep_dir,
            f"{rec['dropped']:,}",
            rec["passes"],
        )
        return {"passes": 0, "seconds": 0.0, "reused": True, "dropped": rec["dropped"]}
    done = Path(plan.keep_dir) / SINGLETONS_DONE
    done.unlink(missing_ok=True)  # a run that stops in the passes leaves no record
    t0 = time.time()
    gcount, p, total = None, 0, 0
    more = prog.more
    prog.more = True  # passes until one drops nothing, then the caller's stages: no total yet
    # each shard's kept rows after the last pass: a pass's drops are counted from them, not from
    # the task's own "dropped", which is 0 when the task ran twice (a worker lost after the mask
    # was written: H L2 36294727 undercounted by 5,078 rows, and a pass so undercounted to 0
    # would end the passes early)
    kept: dict = {}
    while True:
        p += 1
        name = f"singletons{p}"
        acc = {"g": [np.zeros(L, np.int64) for *_, L in plan.global_fes], "dropped": 0}

        def on(tid, r, acc=acc, p=p):
            k = r.get("kept")
            if k is None or p == 1 or tid not in kept:
                acc["dropped"] += r["dropped"]
            else:
                acc["dropped"] += kept[tid] - k
            if k is not None:
                kept[tid] = k
            for i, (lv, c) in enumerate(r["gcount"]):  # sparse: this shard's levels
                np.add.at(acc["g"][i], lv, c)

        tasks = [
            (s["id"], rows[s["id"]], (plan, s["id"], ds.shard_paths(s), gcount, p == 1)) for s in ds.shards
        ]
        prog.add_stage(name, rows, title=f"singletons pass {p}")
        prog.start(name)
        executor.run(shard_singletons, tasks, on, prog, name)
        prog.finish(name)
        total += acc["dropped"]
        if p > 1 and acc["dropped"] == 0:
            break
        gcount = acc["g"]
    prog.more = more
    log.info(
        "singletons: %s rows dropped (%d passes, %s)",
        f"{total:,}",
        p,
        fmt_td(time.time() - t0),
    )
    done.parent.mkdir(parents=True, exist_ok=True)
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps({"digest": _singletons_digest(plan, ds), "passes": p, "dropped": int(total),
                               "seconds": time.time() - t0, "written": time.strftime("%Y-%m-%d %H:%M:%S")}))
    tmp.replace(done)
    return {"passes": p, "seconds": time.time() - t0, "reused": False, "dropped": int(total)}


def _at(ref, idx):
    return None if ref is None else ref[idx]


def _references(plan: Plan, acc: dict) -> None:
    """The collinearity test's scale (linalg.reference_ss): each Z column's and outcome-block
    column's centered sum of squares before the FEs, in acc["ref"] and acc["ref_y"]. Only with
    local FEs: they are what the columns are demeaned by. Without, the Gram's columns are the
    raw ones (crossing dummies enter as columns), so their own diagonal is the scale."""
    if not plan.local_fes:
        acc["ref"] = acc["ref_y"] = None
        return
    if not any(plan.local_intercept):  # slope-only local FEs (fe[[x]]) keep the mean
        acc["ref"] = np.asarray(acc["raw_s2"], np.float64)
        acc["ref_y"] = np.asarray(acc["sum_wy2"], np.float64)
        return
    if "ss_z" in acc:  # merged centered sums (linalg.merge_centered)
        acc["ref"] = centered_ss(acc["ss_z"], len(acc["raw_s1"]))
        acc["ref_y"] = centered_ss(acc["ss_y"], len(acc["sum_wy"]))
        return
    # a round-1 checkpoint from before the centered sums: the raw ones
    acc["ref"] = reference_ss(acc["raw_s1"], acc["raw_s2"], acc["sumw"])
    acc["ref_y"] = reference_ss(acc["sum_wy"], acc["sum_wy2"], acc["sumw"])



def _zero_absorbed(plan: Plan, acc: dict, collin_tol: float) -> None:
    """Plan C: a regressor or outcome the local FEs absorb is rounding noise net of them, and
    its conjugate-gradient column could not reach a relative tolerance; its right-hand side
    is set to zero (Gamma 0), and the collinearity test then drops it."""
    if acc.get("ref") is None:
        return
    k = plan.k_x
    gone = np.r_[
        absorbed(np.diag(acc["ZtZ"]), acc["ref"], collin_tol),
        absorbed(np.diag(acc["YtY"]), acc["ref_y"], collin_tol),
    ]
    gone = gone[: acc["DR"].shape[1]]
    if gone.any():
        acc["DR"][:, gone] = 0.0
        log.debug("plan C: %d columns absorbed by the local FEs (k=%d)", int(gone.sum()), k)


def _ols_solve(plan: Plan, acc: dict, collin_tol: float) -> _iv.Solution:
    """OLS from the round-1 cross-products, and round 2's maps (worker.shard_round2):
    residuals Y - Z beta, score regressors the kept columns (on the sparse path, the
    reported ones with the dummies partialled out)."""
    m = len(plan.formula.depvars)
    k_rep = len(plan.colnames)
    if plan.crossing_iterate:
        return _ols_solve_iterate(plan, acc, collin_tol)
    # dummies first, so a regressor the crossing FEs absorb is the column dropped (as fixest
    # does); in Z order it was kept and a dummy dropped, which reports an unidentified b
    k_x, k_tot = plan.k_x, acc["ZtZ"].shape[0]
    order = np.r_[np.arange(k_x, k_tot), np.arange(k_x)]
    keep = np.zeros(k_tot, bool)
    ref = acc.get("ref")
    keep[order[collinear_keep(acc["ZtZ"][np.ix_(order, order)], collin_tol, ref_diag=_at(ref, order))]] = True
    beta_k, bread = solve_spd(acc["ZtZ"][np.ix_(keep, keep)], acc["ZtY"][keep])
    dropped = [plan.colnames[i] for i in range(k_rep) if not keep[i]]
    kept = np.flatnonzero(keep)
    rep_idx = np.flatnonzero(keep[:k_rep])  # reported & kept, in Z order
    pos_in_kept = np.cumsum(keep) - 1
    rep_kept_pos = pos_in_kept[rep_idx]
    if plan.sparse_global:
        from .worker import _global_layout

        _, zpos, P = _global_layout(plan)
        dum_kept_pos = pos_in_kept[kept[kept >= k_rep]]
        dum_z = kept[kept >= k_rep]
        level_of_z = {int(z): i for i, z in enumerate(zpos) if z >= 0}
        lv = np.array([level_of_z[int(z)] for z in dum_z], np.int64)
        A = acc["ZtZ"][np.ix_(kept, kept)]
        gamma = np.zeros((P, m))
        gamma[lv] = beta_k[dum_kept_pos]
        pi = np.zeros((P, len(rep_idx)))
        if len(dum_kept_pos):
            pi[lv] = np.linalg.solve(
                A[np.ix_(dum_kept_pos, dum_kept_pos)], A[np.ix_(dum_kept_pos, rep_kept_pos)]
            )
        lin = {
            "cols": rep_idx,
            "A": np.vstack([np.eye(m), -beta_k[rep_kept_pos]]),
            "H": m + np.arange(len(rep_idx)),
            "G": gamma,
            "GH": pi,
        }
        bread_use = bread[np.ix_(rep_kept_pos, rep_kept_pos)]
        meat_idx = np.arange(len(rep_idx))  # meat is already reported-only
    else:
        lin = {"cols": kept, "A": np.vstack([np.eye(m), -beta_k]), "H": m + np.arange(len(kept))}
        lin["G"] = lin["GH"] = None
        bread_use = bread
        meat_idx = rep_kept_pos
    lin["kept_z"] = kept  # every kept column of Z, dummies too (did2s's Gamma solve)
    names = [plan.colnames[i] for i in rep_idx]
    return _iv.Solution(names, beta_k[rep_kept_pos], [bread_use] * m, meat_idx, lin, dropped)


def _ols_solve_iterate(plan: Plan, acc: dict, collin_tol: float) -> _iv.Solution:
    """Plan C: OLS by Frisch-Waugh-Lovell from the CG solution Gamma of
    (D~'W D~) Gamma = D~'W [X~ Y~]: the regressors and outcomes net of the dummies
    are X~ - D~ Gamma_X and Y~ - D~ Gamma_Y, so
        X^'W X^ = X~'W X~ - (D~'W X~)' Gamma_X,   X^'W Y^ = X~'W Y~ - (D~'W X~)' Gamma_Y
    and round 2 subtracts D~ (Gamma_Y - Gamma_X beta) from the residuals and D~ Gamma_X
    from the scores (lin["G"], lin["GH"]), as on the sparse path."""
    m = len(plan.formula.depvars)
    k = plan.k_x
    Gam, R = acc["Gamma"], acc["DR"]
    XX = acc["ZtZ"] - R[:, :k].T @ Gam[:, :k]
    XX = (XX + XX.T) / 2
    XY = acc["ZtY"] - R[:, :k].T @ Gam[:, k:]
    ref = acc.get("ref")
    keep = collinear_keep(XX, collin_tol, ref_diag=np.diag(acc["ZtZ"]) if ref is None else ref)
    kept = np.flatnonzero(keep)
    beta, bread = solve_spd(XX[np.ix_(kept, kept)], XY[kept])
    lin = {
        "cols": kept,
        "A": np.vstack([np.eye(m), -beta]),
        "H": m + np.arange(len(kept)),
        "G": Gam[:, k:] - Gam[:, kept] @ beta,
        "GH": Gam[:, kept],
    }
    dropped = [plan.colnames[i] for i in range(k) if not keep[i]]
    names = [plan.colnames[i] for i in kept]
    return _iv.Solution(names, beta, [bread] * m, np.arange(len(kept)), lin, dropped)


def _iv_solve_iterate(plan: Plan, acc: dict, N: int, estimator, fuller, collin_tol: float) -> _iv.Solution:
    """Plan C IV: the CG solution Gamma covers every column, [Z~ (exogenous, instruments),
    Y~ (outcomes, endogenous)], so their cross-products net of the crossing FEs are
    Z^'W Z^ = Z~'W Z~ - (D~'W Z~)' Gamma_Z and the like (as _ols_solve_iterate), and the
    k-class solve runs on those with no dummy block (iv.solve, as sessions do). Round 2
    subtracts each map's dummy part, D~ Gamma_T A, from the residuals and scores (lin["G"],
    lin["GH"], for the outcomes and the first stages)."""
    import dataclasses

    k = plan.k_x
    Gam, R = acc["Gamma"], acc["DR"]
    net = {
        "ZtZ": (lambda a: (a + a.T) / 2)(acc["ZtZ"] - R[:, :k].T @ Gam[:, :k]),
        "ZtY": acc["ZtY"] - R[:, :k].T @ Gam[:, k:],
        "YtY": (lambda a: (a + a.T) / 2)(acc["YtY"] - R[:, k:].T @ Gam[:, k:]),
        "ref": acc.get("ref"),
        "ref_y": acc.get("ref_y"),
    }
    flat = dataclasses.replace(plan, sparse_global=False, crossing_iterate=False)
    sol = _iv.solve(flat, net, N, estimator=estimator, fuller=fuller, collin_tol=collin_tol)
    lin = sol.lin
    gam_t = np.hstack([Gam[:, k:], Gam[:, lin["cols"]]])  # T = [Y block, kept Z columns]
    for g in (lin, lin["fs"]):
        H = g["H"] if np.ndim(g["H"]) == 2 else np.eye(gam_t.shape[1])[:, g["H"]]
        g["G"], g["GH"] = gam_t @ g["A"], gam_t @ H
    return sol


def _crossing_values(plan: Plan, sol: _iv.Solution, acc: dict, m: int) -> dict:
    """fit(fixef=...): each crossing FE's values per level code, {fe: {"value": (L, m) or None
    (fe[[x]]), "slopes": {x: (L, m)}}}, NaN for levels with no rows. The sparse path and plan
    C carry them in lin["G"] (level space, the dummies' coefficients; no slopes there); the
    dense path has them among the kept columns' coefficients, -A[m:]: per FE its dummies
    (a dropped first level is 0), then each slope variable's L columns (_n_dummy's layout).
    A hidden constant (no local FE intercept) goes into the first crossing FE with an
    intercept, so the values sum to round 2's d with the local FEs."""
    from .worker import _global_layout

    if not plan.global_fes:
        return {}
    lin = sol.lin
    offs, _, P = _global_layout(plan)
    out: dict = {}
    if lin.get("G") is not None:
        lev = np.array(lin["G"], np.float64)
        for i, ((name, _, L), o) in enumerate(zip(plan.global_fes, offs)):
            v = lev[o : o + L].copy()
            v[~np.asarray(acc["gpresent"][i], bool)] = np.nan
            out[name] = {"value": v, "slopes": {}}
        return out
    k_tot = acc["ZtZ"].shape[0]
    beta = np.zeros((k_tot, m))
    beta[lin["cols"]] = -np.asarray(lin["A"])[m:]
    zo = plan.k_x
    const_done = not plan.const_hidden
    for i, (name, _, L) in enumerate(plan.global_fes):
        absent = ~np.asarray(acc["gpresent"][i], bool)
        cv: dict = {"value": None, "slopes": {}}
        if plan.fe_intercept(name):
            v = np.zeros((L, m))
            v[1:] = beta[zo : zo + L - 1]
            zo += L - 1
            if not const_done:
                v += beta[k_tot - 1]
                const_done = True
            v[absent] = np.nan
            cv["value"] = v
        for x in plan.fe_slopes(name):
            v = beta[zo : zo + L].copy()
            zo += L
            v[absent] = np.nan
            cv["slopes"][x] = v
        out[name] = cv
    return out


def _xb_coefs(plan: Plan, sol, m: int) -> tuple[np.ndarray, np.ndarray]:
    """The reported exogenous regressors' columns among plan.colnames and their coefficients
    (k, m); IV's endogenous ones are left out (_endog_coefs)."""
    names = list(sol.coefnames)
    coef = np.asarray(sol.coef).reshape(len(names), m)
    ex = [i for i, n in enumerate(names) if n in plan.colnames]
    idx = np.array([plan.colnames.index(names[i]) for i in ex], dtype=np.int64)
    return idx, coef[ex]


def _fixef_refit(ds, plan: Plan, sol, executor, prog, rows, wd: Path, fixef_dir: Path, label: str, *, N: int,
                 **kw) -> tuple[dict, dict]:  # fmt: skip
    """fit(fixef=...) with IV or cells=True: r = y - x'b (IV: the endogenous regressors' own
    values) as a sidecar per shard, then `y ~ 0 | fes` on it, on the row path, whose FE
    values are the model's (dfeols.fixef)."""
    from . import fixef as _fx

    m = len(plan.formula.depvars)
    idx, beta = _xb_coefs(plan, sol, m)
    names = list(sol.coefnames)
    coef = np.asarray(sol.coef).reshape(len(names), m)
    endog_beta = None
    if plan.endog_names:
        endog_beta = np.zeros((len(plan.endog_names), m))
        for i, n in enumerate(names):
            if n in plan.endog_names and n not in plan.colnames:
                endog_beta[plan.endog_names.index(n)] = coef[i]
    side = wd / "fixef_resid"
    shutil.rmtree(side, ignore_errors=True)
    side.mkdir(parents=True)
    # every row listwise deletion keeps: the refit drops the same singletons as the model
    rplan = dataclasses.replace(plan, keep_dir=None, drop_singletons=False, cache_dir=None, predict_keep=("__row",))
    st = {"xb_idx": idx, "xb_beta": beta, "endog_beta": endog_beta, "dir": str(side)}
    tasks = [(s["id"], rows[s["id"]], (rplan, s["id"], ds.shard_paths(s), st)) for s in ds.shards]
    prog.add_stage("fixef_resid", rows, title="fixef residuals")
    prog.start("fixef_resid")
    executor.run(_fx.shard_resid, tasks, lambda tid, r: None, prog, "fixef_resid")
    prog.finish("fixef_resid")
    ys = list(plan.formula.depvars)
    fes = " + ".join(t.label for t in plan.formula.fe_terms)
    r = fit(ds, f"{' + '.join(ys)} ~ 0 | {fes}", vcov="iid", executor=executor, workdir=str(wd / "fixef_fit"),
            label=f"{label}:fixef", record=False, fixef=fixef_dir, _sidecar={"read": str(side), "cols": ys},
            **kw)  # fmt: skip
    shutil.rmtree(side, ignore_errors=True)
    if r.N != N:
        raise RuntimeError(f"fixef: the residual's fit has {r.N:,} rows, the model {N:,}")
    return r.fixef, dict(r.run.get("fixef", {}), refit=True)


def _tss(plan: Plan, acc: dict, m: int, collin_tol: float, cols=None) -> np.ndarray:
    """Each outcome's weighted sum of squares net of all the FEs (as fixest's within R2,
    and the cell path's), so it does not depend on which FEs the partition makes local:
    Y~'W Y~ less its projection on the crossing-FE dummies D~ (from the CG solution on
    plan C, else from the dummy block of Z'WZ). With no FEs, about the weighted mean. `cols`
    (default the first m) picks other outcome-block columns: IV's endogenous regressors."""
    cols = np.arange(m) if cols is None else np.asarray(cols, np.int64)
    if not (plan.local_fes or plan.global_fes):
        return centered_y(acc, cols)
    yy = np.diag(acc["YtY"])[cols].copy()
    # cells: Y~ is net of every FE; with slope-only local FEs the dummy block may be only the
    # hidden constant
    if acc.get("all_absorbed") or not plan.n_dummy:
        return yy
    k = plan.k_x
    if plan.crossing_iterate:
        return yy - np.einsum("ij,ij->j", acc["DR"][:, k + cols], acc["Gamma"][:, k + cols])
    DD, DY = acc["ZtZ"][k:, k:], acc["ZtY"][k:, cols]
    d = collinear_keep(DD, collin_tol, ref_diag=_at(acc.get("ref"), slice(k, None)))
    g = cho_solve(cho_factor(DD[np.ix_(d, d)], lower=True), DY[d])
    return yy - np.einsum("ij,ij->j", DY[d], g)


# Plan C with a pass per step: CG's state is written at most this often (a rerun resumes from
# it; crossing.Checkpoint)
CG_CHECKPOINT_EVERY_S = 300.0


def _durable_cg_sums(plan, P: int, n_trees: int) -> dict:
    """Reduce fields for durable CG step sums (executors.Reduce.store), when DFEOLS_DURABLE_CG
    is set and the fit has a work directory (its CG checkpoint's): each worker writes its sum
    to `<work dir>/cg_sums/` at least every DFEOLS_DURABLE_FLUSH_S (default 1800) seconds and
    at the end of the step. Off by default: the extra /scratch writes are being measured
    (docs/idea_execution_layer.md, IO budget)."""
    from . import crossing as cx

    ck = getattr(plan, "cg_checkpoint", None)
    if not os.environ.get("DFEOLS_DURABLE_CG") or not ck:
        return {}
    bounds = None if n_trees == 1 else cx.tree_bounds(P, n_trees)
    return {
        "store": str(Path(ck).parent / "cg_sums"),
        "fold": functools.partial(cx.step_fold, P=P, bounds=bounds),
        "seal": cx.step_seal,
        "flush_s": float(os.environ.get("DFEOLS_DURABLE_FLUSH_S", "1800")),
    }


ROUND1_FLUSH_S = 3600.0  # durable round-1 sums: a worker's writes in mid-round, at most hourly


def _durable_round1_sums(plan, wd, P: int, c: int, n_trees: int, wbytes: int) -> dict:
    """Reduce fields for durable round-1 sums, with DFEOLS_DURABLE_CG and a checkpointed round 1
    (_round1_checkpointed, a work directory): each worker folds its shards' per-level sums and
    cross-tab into one running sum (crossing.round1_fold) and writes it to
    `<work dir>/round1_sums/` every DFEOLS_DURABLE_ROUND1_FLUSH_S seconds (default an hour, Ted
    2026-12-16: fewer mid-round writes, so only rounds of hours write more than once) and at the
    end of the round. A worker lost in round 1 then costs its shards since its last write, not
    every shard under its part of the combine trees (H L3 36853632: one worker killed at 00:00
    Dec 15, 10,218 shards recomputed, then lost again with the pool, ~12 h)."""
    from . import crossing as cx

    if not os.environ.get("DFEOLS_DURABLE_CG") or not wd or not _round1_checkpointed(plan):
        return {}
    bounds = None if n_trees == 1 else cx.tree_bounds(P, n_trees)
    return {
        "store": str(Path(wd) / "round1_sums"),
        "fold": functools.partial(cx.round1_fold, P=P, bounds=bounds, worker_bytes=wbytes or None,
                                  token=plan.iter_token),
        "seal": functools.partial(cx.round1_seal, worker_bytes=wbytes or None, token=plan.iter_token),
        "flush_s": float(os.environ.get("DFEOLS_DURABLE_ROUND1_FLUSH_S", str(ROUND1_FLUSH_S))),
    }


def _cg_scale(acc: dict, diag: np.ndarray, act: np.ndarray, c: int) -> np.ndarray | None:
    """Per column of the CG right-hand side R = D~'W [Z~ Y~]: the size it would have without
    cancellation, sqrt(max diag A) x sqrt(the column's Z~'W Z~ or Y~'W Y~), an upper bound on
    |R|'s column up to A's largest eigenvalue against its largest diagonal (crossing.pcg)."""
    if "ZtZ" not in acc or "YtY" not in acc:  # Session solves: the plain relative criterion
        return None
    ss = np.r_[np.diag(acc["ZtZ"]), np.diag(acc["YtY"]), acc.get("extra_ss", np.zeros(0))]
    if len(ss) != c:
        return None
    dmax = float(diag[act].max(initial=0.0)) if act.any() else 0.0
    return np.sqrt(dmax * np.clip(ss, 0.0, None))


def _cg_steps_left(hist: list[float], tol: float, window: int = 30) -> int | None:
    """Steps until the residual reaches tol at its average rate of fall over the last
    `window` steps (CG residuals stall and drop, so this is rough); None before 3 steps
    or while the residual is not falling."""
    if len(hist) < 4:
        return None
    h = np.log(hist[-window - 1 :])
    fall = (h[0] - h[-1]) / (len(h) - 1)
    return max(int(np.ceil((h[-1] - np.log(tol)) / fall - 1e-9)), 0) if fall > 0 else None


def _cg_hist_save(path: Path, first: int, hist: list[float]) -> None:
    """The CG residuals by step (hist[0] is step `first`'s), written after each step."""
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps({"first": first, "hist": hist}))
        os.replace(tmp, path)
    except OSError:
        pass  # only the ETA after a resume needs it


def _cg_hist_load(path: Path | None, it: int) -> tuple[int, list[float]]:
    """(first step, residuals through step `it`) from _cg_hist_save, or (it + 1, []) when
    there is none: then the resumed steps build their own history."""
    try:
        d = json.loads(path.read_text())
        first, h = int(d["first"]), [float(x) for x in d["hist"]]
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        return it + 1, []
    h = h[: it - first + 1]  # the history file can be ahead of the checkpoint's last write
    return (first, h) if h and first + len(h) - 1 == it else (it + 1, [])


def _crossing_cg(
    plan: Plan,
    ds: Dataset,
    executor,
    prog: Progress,
    rows: dict,
    acc: dict,
    label: str,
    tol: float,
    maxiter: int,
    precond: str = "auto",
    keep_checkpoint: bool = False,
) -> np.ndarray:
    """Plan C: solve A Gamma = D~'W [X~ Y~], A = D~'W D~, by preconditioned conjugate gradient,
    one column per regressor and outcome (crossing.pcg). In level space (A summed from the
    shards' parts in round 1, acc["gram"]) every step is a product on the coordinator; otherwise
    each step is one map/reduce round (worker.shard_matvec), and dfeols warns that convergence
    may be slow. The preconditioner follows A's block structure (crossing.choose_method).

    `keep_checkpoint`: a converged solve's checkpoint stays (acc["cg_checkpoint"]) for the
    caller to remove once the whole fit is done, so a fit that dies after CG (in round 2)
    resumes with CG converged and no step to redo (D11 H 2026-11-18: killed in round 2 after
    2.5 h, the checkpoint already deleted). Otherwise it is removed on convergence."""
    from . import crossing as cx

    t0 = time.time()
    R = acc["DR"]
    P, c = R.shape
    offs = np.r_[0, np.cumsum([L for *_, L in plan.global_fes])].astype(np.int64)
    names = [n for n, *_ in plan.global_fes]
    gram = acc.get("gram")
    A, blocks = gram.finish() if gram is not None else (None, None)
    level = A is not None
    if not level:
        why = gram.reason if gram is not None else "level space is off (level_space_gb=0)"
        if gram is not None and gram.blocks_reason:
            why += "; without its diagonal blocks the preconditioner is Jacobi"
        msg = (
            f"fit {label}: the crossing-FE system is too large to solve on the coordinator ({why}), "
            "so each conjugate-gradient step is a pass over the shards and convergence may be slow. "
            "A partition key that nests the largest crossing FE makes the system smaller "
            "(`dfeols plan` compares keys); level_space_gb raises the budget"
        )
        warn_logged(log, msg, cx.SlowConvergenceWarning, stacklevel=3)
    if level:
        diag = A.diagonal()
    elif blocks is not None:
        diag = np.concatenate([b.diagonal() for b in blocks])
    else:
        diag = acc["ddiag"]
    solvers = None
    if blocks is not None and precond != "jacobi":
        singular = bool(plan.local_fes)
        solvers = [cx.BlockSolve(b, singular, n) for b, n in zip(blocks, names)]
    xtab = None
    xt = acc.pop("xtab", None)
    xtab_dropped = acc.pop("xtab_dropped", None)
    if isinstance(xt, dict):  # round 1 gave the cross-tab up (crossing.level_sums_combine)
        xtab_dropped, xt = xt.get("reason") or "the cross-tab was dropped in round 1", None
    if xtab_dropped:
        log.warning(
            "fit %s: no cross-tab preconditioner: %s; CG uses Jacobi (many more passes: raise the "
            "workers' memory, --worker-memory, to keep it)",
            label,
            xtab_dropped,
        )
    if xt is not None and len(offs) == 3 and (precond == "xtab" or (precond == "auto" and not level)):
        P1 = int(offs[1])
        xtab = cx.XtabSolve(xt[0], xt[1], P1, P - P1, " x ".join(names))
    del xt
    method = cx.choose_method(solvers, level, precond, xtab)
    M = cx.make_precond(method, diag, offs, solvers, A, xtab)
    act = diag > 1e-12 * max(float(diag.max(initial=0.0)), 1.0)
    t_setup = time.time() - t0
    log.info(
        "crossing-FE CG %s, %s preconditioner%s (setup %s)",
        "in level space" if level else "with a pass per step",
        {"jacobi": "Jacobi", "bjacobi": "block-Jacobi", "sgs": "AP-sweep", "xtab": "cross-tab"}[method],
        f"; A {A.nnz:,} nonzeros over {P:,} levels" if level else "",
        fmt_td(t_setup),
    )

    step = {"it": 0, "t": time.time()}
    run_params = inspect.signature(executor.run).parameters
    affinity = {"affinity": plan.iter_token} if "affinity" in run_params else {}
    if "affinity_prune" in run_params:  # a task that moved leaves a stale copy behind
        affinity["affinity_prune"] = iter_cache_keep
    # a step's task holds only its shard's own levels (worker.shard_matvec), not round 1's
    # arrays over all of them; it shares the worker with the cache like round 1's. Each task
    # asks for its own shard's rows, the cache counted once: D6 r4 (36113346) asked 14.7 GB
    # of a 24 GB worker for every task (the largest shard's 6.6M rows, and the cache scaling
    # applied to round 1's already scaled estimate), so a worker ran one step task at a time
    # and a CG step averaged 4-5 tasks running on 34 workers
    gb_round = prog.task_gb
    gb_step = gb_round
    gb_step_of = None
    if gb_round is not None and not level:
        n_cols = len(ds.columns)

        held = durable_held_fraction(plan, P, c, executor)
        if held:
            log.debug("durable CG sums hold up to %.1f GB a worker; "
                     "CG step tasks ask %.0f%% more memory",
                     cx.step_fold_bytes(P, c) / 1e9, 100 * held / (1 - held))

        def gb_step_of(r, n_cols=n_cols):
            need = estimate_worker_gb(plan, r, n_cols) - iterate_level_gb(plan, r)
            return task_slot_gb(plan, max(need, 0.5), executor) / (1 - held)

        gb_step = gb_step_of(max(rows.values(), default=1))

    # each step's sums in level-range trees when one tree's top combine would crowd a worker
    n_trees = cx.reduce_trees(P, c, cx.worker_bytes(executor))
    if n_trees > 1 and not level:
        log.debug("each CG step's sums in %d trees of level ranges", n_trees)

    # a large block goes to the workers as a file in the run folder, of which each task reads
    # its shard's rows (crossing.BlockFile), not as an argument every worker holds whole
    block_dir = Path(plan.cg_checkpoint).parent / "cg_block" if getattr(plan, "cg_checkpoint", None) else None
    block_run = uuid.uuid4().hex[:8]
    if block_dir is not None and block_dir.is_dir():
        for old in block_dir.glob("p-*.bin*"):  # a run that died mid-step left its block
            old.unlink(missing_ok=True)
    by_file = {"said": False}

    def matvec_pass(p):
        Ap = np.zeros((P, p.shape[1]))  # block CG's blocks narrow as columns converge
        p_arg, p_path = p, None
        if block_dir is not None and p.nbytes >= cx.block_file_bytes():
            p_path = block_dir / f"p-{block_run}-{step['it'] + 1}.bin"
            t_w = time.time()
            p_arg = cx.BlockFile.write(p_path, p)
            if not by_file["said"]:
                by_file["said"] = True
                log.info("crossing-FE CG: each step's block (%.1f GB here) goes to the workers as a file in "
                         "%s (written in %.0f s); a task reads its shard's rows of it "
                         "(DFEOLS_CG_BLOCK_FILE_GB)", p.nbytes / 1e9, block_dir, time.time() - t_w)

        def on(tid, res, Ap=Ap):
            Ap[res["idx"]] += res["S"]

        def done(total, Ap=Ap):
            for t in total if n_trees > 1 else [total]:
                if t is not None:
                    Ap[t[0]] += t[1]

        name = f"cg{step['it'] + 1}"
        tasks = [(s["id"], rows[s["id"]], (plan, s["id"], ds.shard_paths(s), p_arg)) for s in ds.shards]
        # each step keeps its ETA (settle=False)
        title = f"FE solve step {step['it'] + 1}"
        prog.add_stage(name, rows, before="round2", title=title, settle=False)
        prog.start(name)
        prog.task_gb, prog.task_gb_of = gb_step, gb_step_of
        if "reduce" in inspect.signature(executor.run).parameters:
            # the shards' sums in a tree on the workers: one block reaches the coordinator
            red = Reduce(
                get=cx.step_part if n_trees == 1 else functools.partial(cx.step_part_slice, bounds=cx.tree_bounds(P, n_trees)),
                strip=cx.step_strip,
                combine=functools.partial(cx.step_combine, P=P),
                done=done,
                combine_gb=cx.step_combine_gb(P, c) / n_trees,
                trees=n_trees,
                **_durable_cg_sums(plan, P, n_trees),
            )
            run = functools.partial(executor.run, shard_matvec, tasks, lambda tid, res: None, prog, name,
                                    reduce=red, **affinity)
        else:
            run = functools.partial(executor.run, shard_matvec, tasks, on, prog, name, **affinity)
        try:
            run()
        finally:
            if p_path is not None:
                p_path.unlink(missing_ok=True)
        prog.task_gb, prog.task_gb_of = gb_round, None
        prog.finish(name, log=False)
        return Ap

    more = prog.more  # stages of the caller's to come (a session's partial_out)
    prog.more = True  # steps to come, unknown until _cg_steps_left has an estimate
    hist = [1.0]  # relative residuals, starting from the right-hand side
    hist_from = [0]  # the step hist[0] belongs to
    hist_path = None  # beside the checkpoint, so a resume knows how fast the residual fell

    def on_step(it, rel):
        step["it"] = it
        hist.append(float(rel.max()))
        if hist_path is not None:
            _cg_hist_save(hist_path, hist_from[0], hist)
        left = _cg_steps_left(hist, tol)
        dt = time.time() - step["t"]
        step["t"] = time.time()
        prog.extra_eta = None if left is None else left * dt
        prog.more = more or left is None
        # how many columns are done: frozen ones still ride every pass, so the spread says
        # what a block without them would save
        n_done = int((rel <= tol).sum())
        # short: it follows a status line that is already wide. No step number: the stage
        # title names the step running, and this is the residual the one before it left
        # (the row stays under the ~115 characters set in d04526a, a Kilts-sized one included)
        cols = f", {n_done}/{len(rel)} done" if len(rel) > 1 else ""
        # the tolerance, fixed for the solve, is the note's header (Ted 2027-01-01)
        prog.note_header = f"residual (to {tol:g})"
        prog.note = f"{rel.max():.1e}{cols}" + (
            f", ~{left} steps" if left is not None else ""
        )
        # a printed row each time the residual reaches a new power of ten, else the live line
        prog.mark = str(int(np.floor(np.log10(max(min(hist), 1e-300)))))
        if it == 1 or it % (100 if level else 10) == 0:
            log.debug("fit %s: crossing-FE CG step %d, largest relative residual %.1e, %d of %d columns done",
                      label, it, rel.max(), n_done, len(rel))

    # a pass per step can take hours: its state is kept after each step, and a rerun of the
    # same solve (same right-hand side, tolerance, preconditioner) resumes from it
    ck = state = None
    # DFEOLS_BLOCK_CG: with a pass per step, the columns share one search space
    # (crossing.block_pcg). Off by default while it is measured (Kilts, 2026-12-29); its
    # checkpoints are its own
    block = bool(os.environ.get("DFEOLS_BLOCK_CG")) and not level and c > 1
    if block:
        log.info("crossing-FE CG: block CG, the %d columns share their search directions "
                 "(DFEOLS_BLOCK_CG)", c)
    if not level and getattr(plan, "cg_checkpoint", None):
        ck = cx.Checkpoint(plan.cg_checkpoint, R, tol, method + ("+block" if block else ""),
                           every_s=CG_CHECKPOINT_EVERY_S)
        hist_path = Path(ck.path).with_suffix(".hist.json")
        state = ck.load()
        if state is not None:
            log.info("crossing-FE CG resumes at step %d (%s)", int(state["it"]), ck.path)
            # the history up to the resumed step, kept beside the checkpoint, so the steps
            # left (and 'all left') are known at once. Without it, the rate of fall is the
            # resumed steps' own: the 1.0 at the start of hist is step 0's, so after a resume
            # at step 808 it read as 808 steps' fall in a few
            hist_from[0], kept = _cg_hist_load(hist_path, int(state["it"]))
            hist[:] = kept
    mv = cx.level_matvec(A) if level else matvec_pass
    trial = None
    if level and precond == "auto" and method != "jacobi" and A.nnz >= cx.PRECOND_TRIAL_MIN_NNZ:
        # the structural choice against Jacobi, by the clock (crossing.precond_trial)
        cands = {"jacobi": cx.make_precond("jacobi", diag, offs), method: M}
        method, t_state, trial = cx.precond_trial(mv, R, act, tol, maxiter, cands, prefer=method)
        M = cands[method]
        names_ = {"jacobi": "Jacobi", "bjacobi": "block-Jacobi", "sgs": "AP-sweep", "xtab": "cross-tab"}
        log.info(
            "preconditioner trial: %s; using %s",
            "; ".join(
                f"{names_[k]} {v['steps']} steps {v['seconds'] / max(v['steps'], 1):.2f} s a step, "
                f"residual {v['residual']:.1e}, "
                + (
                    "stopped (cannot win)"
                    if v["stopped"]
                    else f"about {fmt_td(v['est_seconds'])} to tol"
                    if np.isfinite(v["est_seconds"])
                    else "not falling"
                )
                for k, v in trial.items()
            ),
            names_[method],
        )
        if t_state is not None:
            state = t_state  # the winner's trial steps are kept
            hist.append(trial[method]["residual"])
    scale = _cg_scale(acc, diag, act, c)
    X, it, rel = (cx.block_pcg if block else cx.pcg)(
        mv,
        R,
        M,
        act,
        tol,
        maxiter,
        on_step,
        state=state,
        on_state=ck.save if ck else None,
        scale=scale,
        stall_steps=cx.STALL_STEPS,
    )
    if level and hasattr(mv, "pool"):
        mv.pool.shutdown(wait=False)
    if ck is not None:
        if rel <= tol and not keep_checkpoint:
            ck.remove()
        else:
            ck.flush()  # the latest state, converged or not, is on disk
            if rel <= tol:
                acc["cg_checkpoint"] = ck
    prog.note, prog.note_header, prog.extra_eta, prog.more = "", "", None, more
    if rel > tol and it < maxiter:
        raise RuntimeError(
            f"fit {label}: crossing-FE CG stalled at step {it}: its largest relative residual "
            f"({rel:.1e} > {tol:g}) had no new low in {cx.STALL_STEPS} steps, so it is at the "
            "rounding level of the shards' sums; a looser iter_tol, or partition so more FEs "
            "are nested in the key"
        )
    if rel > tol:
        raise RuntimeError(
            f"fit {label}: crossing-FE CG did not converge in {maxiter} steps (largest relative "
            f"residual {rel:.1e} > {tol:g}); raise iter_maxiter, or partition so more FEs "
            "are nested in the key"
        )
    log.info("crossing-FE CG converged in %d steps (%s)", it, fmt_td(time.time() - t0))
    acc["cg"] = {
        "steps": it,
        "seconds": time.time() - t0,
        "setup_seconds": t_setup,
        "max_relative_residual": rel,
        "mode": "level" if level else "pass",
        "preconditioner": method,
        "passes": 0 if level else it - (int(state["it"]) if state is not None else 0),
        "resumed_from": int(state["it"]) if state is not None and not level else None,
        "precond_trial": trial,
        "A_nnz": int(A.nnz) if level else None,
        "parts_nnz": int(gram.parts_nnz) if gram is not None else None,  # the shards' parts, summed
        "shipped_nnz": int(gram.shipped_nnz) if gram is not None else None,  # what reached the coordinator
        "block_nnz": [int(b.nnz) for b in blocks] if blocks is not None else None,
        "fallback_reason": None if level else (gram.reason if gram is not None else "level_space_gb=0"),
        "xtab_dropped": xtab_dropped,  # why round 1 gave the cross-tab up (None: it did not)
    }
    return X


def _fit_cells(
    plan: Plan,
    ds: Dataset,
    executor,
    prog: Progress,
    rows: dict,
    label: str,
    *,
    collin_tol: float,
    tol: float,
    maxiter: int,
    level_space_gb: float | None,
    precond: str,
    estimator: str = "2sls",
    fuller: float | None = None,
) -> dict:
    """fit(cells=True): one pass of worker.shard_cells; on the coordinator dfeols.cells absorbs
    every FE from the cells, giving round 1's Gram matrices exactly, so OLS and IV are solved
    as on rows (_ols_solve, iv.solve), and round 2's RSS and CRV1 meats (one- or two-way, IV
    first stages) are the solve's linear maps applied to each cell's sums (cells.meats)."""
    from . import cells as _cells
    from .crossing import level_space_budget

    parts: list = []
    acc = {
        "rows_in": 0,
        "load": {"rows": 0, "missing": 0, "non_finite": 0, "zero_weights": 0},
        "row_key": [],
        "converged": True,
    }
    peak = {"rss": 0.0}

    def on(tid, r):
        peak["rss"] = max(peak["rss"], r["timing"].get("maxrss_gb", 0.0))
        parts.append(r)
        acc["rows_in"] += r["rows_in"]
        for key, v in r.get("load", {}).items():
            acc["load"][key] = acc["load"].get(key, 0) + v
        if r.get("row_key"):
            acc["row_key"].append(r["row_key"])

    prog.add_stage("cells", rows, title=TITLES["cells"])
    tasks = [(s["id"], rows[s["id"]], (plan, s["id"], ds.shard_paths(s))) for s in ds.shards]
    prog.start("cells")
    executor.run(shard_cells, tasks, on, prog, "cells")
    prog.finish("cells")
    t1 = time.time()
    c1_local = bool(plan.cluster and plan.cluster_local)
    c2_local = bool(plan.cluster2 and plan.cluster2_local)
    df = _cells.combine(parts, len(plan.local_fes), c1_local, c2_local)
    parts.clear()  # the cells live in df now
    nl = len(plan.local_fes)
    fe_cols = [["shard", f"l{i}"] for i in range(nl)] + [[f"g{i}"] for i in range(len(plan.global_fes))]
    f = plan.formula
    mY = len(f.depvars) + len(plan.endog_names)
    a = _cells.absorb(
        df,
        fe_names=plan.fe_labels,
        fe_cols=fe_cols,
        p=mY + plan.k_x,
        drop_singletons=plan.drop_singletons,
        collin_tol=collin_tol,
        tol=tol,
        maxiter=maxiter,
        max_nnz=level_space_budget(executor, level_space_gb),
        precond=precond,
        label=label,
    )
    df = a["df"]
    N = a["N"]
    acc["rows_in"] = a["rows"]
    check_sample(int(N), acc["rows_in"], acc["load"])
    ZZ, ref = a["ZZ"], a["ref"]
    # round 1's accumulators, net of every FE (no dummy block: the cells absorb them all)
    acc.update(
        n=N,
        sumw=float(a["W"].sum()),
        ZtZ=ZZ[mY:, mY:],
        ZtY=ZZ[mY:, :mY],
        YtY=ZZ[:mY, :mY],
        ref=ref[mY:],
        ref_y=ref[:mY],
        all_absorbed=True,
    )
    if f.iv:
        sol = _iv.solve(plan, acc, N, estimator=estimator, fuller=fuller, collin_tol=collin_tol)
    else:
        sol = _ols_solve(plan, acc, collin_tol)

    # clusters over the cells: codes, counts, FE nesting; two-way adds the second and a&b
    fe_levels = a["levels"]
    clusters, G, nested, two_way = [], None, [], None
    if plan.cluster:
        c1_cols = ["shard", "cl"] if c1_local else ["cl"]
        c1, G, nested = _cells.cluster_codes(df, c1_cols, a["codes"], fe_levels)
        clusters = [c1]
        if plan.cluster2:
            c2, G2, nested2 = _cells.cluster_codes(
                df, ["shard", "cl2"] if c2_local else ["cl2"], a["codes"], fe_levels
            )
            ab = np.unique(c1 * max(G2, 1) + c2, return_inverse=True)[1]
            clusters = [c1, c2, ab]
            a_, b_ = plan.cluster[0], plan.cluster2[0]
            two_way = {
                "n_clusters": {a_: G, b_: G2},
                "fe_nested_in": {
                    n: [c for c, ok in ((a_, n1), (b_, n2)) if ok]
                    for n, n1, n2 in zip(plan.fe_labels, nested, nested2)
                },
            }
            nested = [n1 or n2 for n1, n2 in zip(nested, nested2)]
            G = min(G, G2)
    crv = "CRV1" in plan.vcov_types
    acc2: dict = {}
    groups = [("", sol.lin)] + ([("fs_", sol.lin["fs"])] if sol.lin.get("fs") else [])
    hc1_rows = []  # equation groups whose HC1 needs the rows (a regressor varies in a cell)
    for pre, g in groups:
        r = _cells.meats(g, sol.lin["cols"], mY, a, clusters if crv else [], "hetero" in plan.vcov_types)
        acc2[pre + "rss"] = r["rss"]
        acc2[pre + "hetero"] = r["hetero"]
        if "hc1_rows" in r:
            hc1_rows.append((pre, r["hc1_rows"]))
        if crv:
            acc2[pre + "crv"] = r["crv"][0] + (r["crv"][1] - r["crv"][2] if plan.cluster2 else 0.0)
        else:
            acc2[pre + "crv"] = None
    if hc1_rows:  # one pass over the rows, each netted of the FEs by its cell's FE part
        from .worker import shard_cells_hc1

        p_all = mY + plan.k_x
        F = df.select([f"m{j}" for j in range(p_all)]).to_numpy() - a["Zh"]
        kn = [c for c in df.columns if c[0] in "lg" or c in ("cl", "cl2", "fac")]
        table = df.select(kn).with_columns([pl.Series(f"f{j}", F[:, j]) for j in range(p_all)])
        by_shard = bool(nl or c1_local or c2_local)  # keys dense within a shard: its own cells only
        if by_shard:
            table = table.with_columns(df["shard"].alias("_shard"))
        gl = [g_ for _, g_ in hc1_rows]
        tasks = []
        for s_ in ds.shards:
            t_ = table.filter(pl.col("_shard") == s_["id"]).drop("_shard") if by_shard else table
            tasks.append((s_["id"], rows[s_["id"]], (plan, s_["id"], ds.shard_paths(s_), t_, gl)))
        got: dict = {}
        prog.add_stage("hc1", rows, title="HC1 on the rows")
        prog.start("hc1")
        executor.run(shard_cells_hc1, tasks, lambda tid, r_: got.__setitem__(tid, r_), prog, "hc1")
        prog.finish("hc1")
        if sum(r_["n"] for r_ in got.values()) != N:
            raise RuntimeError(f"fit {label}: the HC1 pass found {sum(r_['n'] for r_ in got.values()):,} "
                               f"rows of the fit's cells, the fit has {N:,}")  # fmt: skip
        for q, (pre, _) in enumerate(hc1_rows):
            acc2[pre + "hetero"] = sum(r_["meats"][q] for r_ in got.values())
    info = a["info"]
    if "hetero" in plan.vcov_types:  # HC1 from the cells' sums, or with a pass over the rows
        info["hc1"] = "rows" if hc1_rows else "cells"
    log.info(
        "%s rows in %s cells; %s absorbed, crossing %s (%s, %s steps); solve %s",
        f"{N:,}",
        f"{info['cells']:,}",
        info["absorbed"],
        ", ".join(info["crossing"]) or "none",
        info["mode"],
        info["steps"],
        fmt_td(time.time() - t1),
    )
    # the regressors' weighted sums on the sample, and each factor level's sum of w^2: what
    # the row path's round 1 gives dfeols.sunab and eventstudy (_internals)
    Mx = df.select([f"m{j}" for j in range(mY, mY + plan.k_x)]).to_numpy()
    acc["raw_s1"] = (a["W"][:, None] * Mx).sum(axis=0) if len(Mx) else np.zeros(plan.k_x)
    if plan.factor:
        acc["factor_w2"] = np.bincount(df["fac"].to_numpy(), weights=df["W2"].to_numpy(),
                                       minlength=int(plan.factor["n"]) + 1)  # fmt: skip
    st = prog.stages["cells"]
    return {
        "acc": acc,
        "sol": sol,
        "acc2": acc2,
        "N": N,
        "G": G,
        "fe_levels": fe_levels,
        "nested": nested,
        "two_way": two_way,
        "info": info,
        "peak_rss": peak["rss"],
        "timing": {
            "cells_seconds": st.finished - st.started,
            "solve_seconds": time.time() - t1,
            "singleton_passes": info["singleton_passes"],
            "singleton_seconds": 0.0,
        },
    }


def check_sample(n: int, rows_in: int, load: dict) -> None:
    """Raise a ValueError naming where the rows went when none are left to estimate on."""
    if n > 0:
        return
    parts = [
        f"{load.get(k, 0):,} {what}"
        for k, what in (
            ("subset", "outside subset="),
            ("missing", "with a missing value"),
            ("non_finite", "non-finite"),
            ("zero_weights", "with a zero weight"),
        )
        if load.get(k)
    ]
    if rows_in - n:
        parts.append(f"{rows_in - n:,} singletons")
    why = "; dropped " + ", ".join(parts) if parts else ""
    raise ValueError(f"no rows left in the estimation sample ({load.get('rows', 0):,} rows read{why})")


def _fe_key(plan: Plan, ds: Dataset) -> str:
    """These data, FEs and weights: earlier fits with the same key absorbed the same FEs."""
    meta_sha = hashlib.sha256((ds.root / "dfeols_meta.json").read_bytes()).hexdigest()
    return hashlib.sha256(
        json.dumps([meta_sha, sorted(plan.fe_labels), plan.weights], sort_keys=True).encode()
    ).hexdigest()[:16]


# the stages' names in the progress lines (status.json keeps the short names)
TITLES = {"round1": "demean + X'X", "round2": "residuals + SEs", "cells": "cell sums"}


def _fit_path(plan: Plan, cells: bool) -> tuple[str, str | None]:
    """The fit's path and plan C's solve as the timings record names them (solve: a guess
    before CG, from whether level space is on)."""
    dense = bool(plan.global_fes) and not plan.sparse_global
    path = (
        "cells"
        if cells
        else "iterate"
        if plan.crossing_iterate
        else "sparse"
        if plan.sparse_global
        else "dense"
        if dense
        else "local"
    )
    solve = ("level" if plan.level_nnz else "fallback") if plan.crossing_iterate else None
    return path, solve


def _plan_text(
    plan: Plan,
    ds: Dataset,
    wd: Path,
    label: str,
    tol: float,
    executor=None,
    *,
    cells: bool = False,
    columns: int | None = None,
    runs: list[dict] | None = None,
    head: str | None = None,
) -> str:
    """The fit's stages as a list, before the first one starts, so each progress line's stage
    names something already said (Ted 2026-11-27: 'round 1' and 'cg' said nothing), with what
    is known ahead of each: the data and workers, a wall-time range from earlier runs on this
    site, and the latest fit of these FEs on these data (timings record)."""
    from . import timings
    from .progress import plan_text, plural

    try:
        runs = timings.history() if runs is None else runs
        key = _fe_key(plan, ds)
        same = [e for e in runs if e.get("fe_key") == key]
    except Exception:  # the record is a hint; never fails the fit
        runs, same = [], []
    last = same[-1] if same else None
    sing_last = next((e["singleton_passes"] for e in reversed(same) if e.get("singleton_passes")), None)
    cg_last = next((e["cg_steps"] for e in reversed(same) if e.get("cg_steps")), None)
    workers = None
    if executor is not None:
        try:
            running, most = executor.slots()
            workers = int(most or running or 0) or None
        except Exception:
            workers = None
    # one short line a step (Ted 2026-12-01: several ran over two lines); the data and FEs
    # are on the lines above the plan
    out: list = []  # the workers are on the cluster's line
    if cells:
        out.append("cell sums: one pass summing each cell's moments; then solved on the coordinator")
    else:
        if plan.drop_singletons and any(plan.fe_intercept(n) for n, *_ in plan.global_fes):
            t = "drop singletons: passes until one drops nothing"
            if plan.keep_dir and (Path(plan.keep_dir) / SINGLETONS_DONE).exists():
                t += " (an earlier run's masks are in the workdir)"
            elif sing_last:
                t += f" (last fit: {sing_last} passes)"
            out.append(t)
        r1 = f"{TITLES['round1']}: one pass"
        if plan.global_fes and not plan.crossing_iterate:
            r1 += f", the crossing FEs as {plan.n_dummy:,} dummy columns"
        if _round1_checkpointed(plan) and (wd / ROUND1_CHECKPOINT).exists():
            r1 += " (an earlier run's checkpoint is in the workdir)"
        out.append(r1)
        if plan.crossing_iterate:
            t = f"FE solve: conjugate gradient to {tol:g}"
            t += f" (last fit: {cg_last} steps)" if cg_last else ", steps left estimated from step 3"
            out.append(t)
        out.append(f"{TITLES['round2']}: one pass")
    if last:
        w = int(last.get("workers") or 1)
        out.append(
            f"last fit of these FEs: {fmt_td(last['seconds'])} at {plural(w, 'worker')} "
            f"({str(last.get('when', '?'))[:10]})"
        )
    if runs and columns and workers:
        try:
            path, solve = _fit_path(plan, cells)
            est = timings.estimate_fit(
                ds.n_rows, columns, path, solve=solve, crossing=bool(plan.global_fes),
                workers=workers, shards=len(ds.shards), runs=runs,
            )  # fmt: skip
        except Exception:
            est = None
        from .planner import useful_estimate

        if useful_estimate(est):  # a range too wide to plan by is left out
            out.append(f"estimate: {fmt_td(est['low'])} to {fmt_td(est['high'])} ({est['basis']})")
    return plan_text(head if head is not None else "", out)  # under the fit's banner


PURGE_SLACK_S = 86400.0  # warn a day early: queue waits and a slower run than the last
_purge_warned: set = set()  # dataset roots already warned about in this process


def _shards_purge_check(plan: Plan, ds: Dataset, executor, label: str, runs: list[dict] | None = None,
                        now: float | None = None) -> str | None:
    """Warn when the site may purge the shards before this fit ends (OSCER 36737422,
    2026-12-10: H L3 lost its 21-day-old shards at CG start). Only where the profile sets
    `scratch_purge_days` and the shards are on the same filesystem as its `scratch`; the purge
    goes by when a file was written (reads don't renew it, rsync -t keeps the date), so the
    oldest shard file counts, plus the last fit of these FEs' wall time (timings record) and a
    day's slack. Once per dataset in a process. Returns the message, or None. Never fails a fit."""
    try:
        p = getattr(executor, "profile", None)
        days = getattr(p, "scratch_purge_days", None)
        scratch = getattr(p, "scratch", None)
        if not days or not scratch or not Path(scratch).exists():
            return None
        root = Path(ds.root)
        if root.stat().st_dev != Path(scratch).stat().st_dev:
            return None  # not on the purged filesystem (e.g. /ourdisk)
        key = (str(root.resolve()), float(days))
        if key in _purge_warned:
            return None
        written = min(
            (os.stat(root / f).st_mtime for sh in ds.shards for f in sh["files"]), default=None
        )
        if written is None:
            return None
        from . import timings

        try:
            runs = timings.history() if runs is None else runs
            fe_key = _fe_key(plan, ds)
            same = [e for e in runs if e.get("fe_key") == fe_key and e.get("seconds")]
        except Exception:
            same = []
        expect = float(same[-1]["seconds"]) if same else 0.0
        now = time.time() if now is None else now
        purge = written + float(days) * 86400.0
        if now + expect + PURGE_SLACK_S < purge:
            return None
        _purge_warned.add(key)
        fmt = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t))  # noqa: E731
        age = (now - written) / 86400.0
        run = (f"; the last fit of these FEs took {fmt_td(expect)}, so this one may end after it" if expect
               else "")
        when = "is past" if now >= purge else f"is ~{fmt(purge)}"
        msg = (f"fit {label}: the oldest shard in {root} was written {fmt(written)} ({age:.1f} days ago); "
               f"the site purges scratch files {days} days after they were written (profile "
               f"{getattr(p, 'name', '?')!r}: scratch_purge_days), so their purge date {when}{run}. A fit that "
               f"loses shards fails mid-run: copy them again from a permanent copy, or prep again, first")
        log.warning("%s", msg)
        return msg
    except Exception:  # a hint; never fails the fit
        log.debug("fit: shard purge check skipped", exc_info=True)
        return None


def _record_timing(res, plan, ds, executor, acc, sing, cells, f) -> None:
    """Append this run to the local record (timings.py) for the planner's estimates, and
    point to a session when the same FEs, data and weights were just absorbed for another
    specification (planner.md: a suggestion, not a switch). Never fails the fit."""
    from . import timings

    try:
        cg = acc.get("cg") or {}
        dense = bool(plan.global_fes) and not plan.sparse_global
        path = _fit_path(plan, cells)[0]
        solve = ("level" if cg.get("mode") == "level" else "fallback") if plan.crossing_iterate else None
        passes = 1 if cells else 2 + int(sing.get("passes", 0)) + int(cg.get("passes") or 0)
        running, most = executor.slots()
        fe_key = _fe_key(plan, ds)
        entry = {
            "path": path,
            "solve": solve,
            "crossing": bool(plan.global_fes),
            "rows": int(acc.get("rows_in") or res.N),
            "columns": len(f.depvars) + len(plan.endog_names) + plan.k_x + (plan.n_dummy if dense else 0),
            "passes": passes,
            "singleton_passes": int(sing.get("passes", 0)),
            "cg_steps": cg.get("steps"),
            "seconds": res.seconds,
            "workers": int(running or most or 1),
            "shards": len(ds.shards),
            "iv": bool(res.iv),
            "fe_key": fe_key,
            "formula": res.formula,
        }
        earlier = [
            e for e in timings.history() if e.get("fe_key") == fe_key and e.get("formula") != res.formula
        ]
        timings.log_fit(entry)
        if earlier and path in ("iterate", "sparse", "dense"):
            log.warning(
                "fit %s: these FEs (%s) on this dataset were absorbed for another specification "
                "before (%s); a session absorbs them once for many: dfeols session start <name> "
                "--data %s --fe %r --vars <every variable you need>",
                res.label,
                " + ".join(res.fe),
                earlier[-1]["formula"],
                ds.root,
                " + ".join(res.fe),
            )
    except Exception:
        log.debug("fit: timing not recorded", exc_info=True)


def _save_influence(wd: Path, ds: Dataset, plan, sol, S, ys: list, N: int, G, dfk: int, label) -> None:
    """fit(scores=True): each cluster's influence psi_g = c^(1/2) S_g B on the reported
    coefficients (dfeols.influence), from round 2's per-cluster score sums `S` (outcomes x
    cluster levels x meat columns); a level with no rows is left out."""
    from . import influence as _influence

    (wd / _influence.FILE).unlink(missing_ok=True)
    if S is None or not G or G < 2:
        log.warning("fit %s: scores=True but no per-cluster scores to keep (G=%s)", label, G)
        return
    rows = np.flatnonzero(np.any(S != 0, axis=(0, 2)))
    c = _influence.crv1_factor(N, dfk, G)
    psi = {y: np.sqrt(c) * (S[j][rows] @ sol.bread[j])[:, sol.meat_idx] for j, y in enumerate(ys)}
    meta_sha = hashlib.sha256((Path(ds.root) / "dfeols_meta.json").read_bytes()).hexdigest()
    _influence.save(wd / _influence.FILE, rows, psi, list(sol.coefnames), plan.cluster[0], meta_sha,
                    str(ds.root), factor=c, N=N, G=G)  # fmt: skip


# per thread: the run folders its fits hold (resolved paths; a fit inside a fit, as glm and
# fixef make, may use its caller's folder) and one list of locks per fit call in progress
_RUNS = threading.local()


def _runs() -> tuple[set, list]:
    if not hasattr(_RUNS, "held"):
        _RUNS.held, _RUNS.stack = set(), []
    return _RUNS.held, _RUNS.stack


def _releases_run_locks(fn):
    """Release the run-folder locks (_lock_run) a fit took, however it ends."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        held, stack = _runs()
        mine: list = []
        stack.append(mine)
        try:
            return fn(*args, **kwargs)
        finally:
            stack.pop()
            for lk, key in reversed(mine):
                held.discard(key)
                lk.release()

    return wrapper


def _lock_run(wd: Path, explicit: bool, label: str) -> Path:
    """Lock the fit's run folder for the rest of the call (lock.DirLock), so two fits never
    share checkpoints, singleton masks or result.json, nor delete each other's. The default
    folder (runs/<spec id>) leaves out options such as vcov, so a second fit of the same
    model running at once gets a folder of its own (and cannot resume the first's round 1).

    A holder refreshes its lock every RUN_LOCK_BEAT seconds and is taken for dead after
    RUN_LOCK_STALE without one, so a job requeued after its node died resumes in its folder:
    a lock that has missed a beat, or any lock on a `workdir` given explicitly, is waited on
    until it is free or stale; an explicit workdir still held then raises LockedError."""
    from .lock import DirLock, LockedError

    held, stack = _runs()
    key = str(wd.resolve())
    if key in held:
        return wd
    lockfile = wd.parent / f"{wd.name}.lock"
    deadline = time.time() + RUN_LOCK_STALE + RUN_LOCK_BEAT
    while True:
        lk = DirLock(wd, heartbeat=RUN_LOCK_BEAT, stale=RUN_LOCK_STALE, what="fit run folder")
        try:
            lk.acquire()
            break
        except LockedError:
            try:
                age = time.time() - lockfile.stat().st_mtime
            except FileNotFoundError:
                continue  # released just now
            if (explicit or age > 1.5 * RUN_LOCK_BEAT) and time.time() < deadline:
                time.sleep(min(RUN_LOCK_BEAT / 3, max(deadline - time.time(), 0.1)))
                continue
            if explicit:
                raise
            alt = wd.with_name(f"{wd.name}.{uuid.uuid4().hex[:8]}")
            log.info("%s is in use by another fit; this one runs in %s", wd, alt)
            wd, explicit = alt, True  # a fresh folder: nobody else's to wait for
            wd.mkdir(parents=True, exist_ok=True)
            lockfile = wd.parent / f"{wd.name}.lock"
            key = str(wd.resolve())
    held.add(key)
    stack[-1].append((lk, key))
    return wd


RUN_LOCK_BEAT, RUN_LOCK_STALE = 30.0, 90.0


@holds_pool(open_ended=False)
@_releases_run_locks
def fit(
    ds: Dataset | str,
    formula: str,
    *,
    cluster: str | None = None,
    vcov=None,
    weights: str | None = None,
    subset: str | None = None,
    executor=None,
    workdir: str | None = None,
    cache: bool | str = "auto",
    keep_cache: bool = False,
    keep_checkpoints: bool = False,
    max_dummy_levels: int = 2000,
    drop_singletons: bool = True,
    fe_tol: float = 1e-10,
    fe_method: str = "auto",
    crossing_fe: str = "auto",
    collin_tol: float = 1e-9,
    iter_tol: float = 1e-8,
    iter_maxiter: int = 5_000,
    level_space_gb: float | None = None,
    crossing_precond: str = "auto",
    cells: bool = False,
    label: str | None = None,
    log_every: float = 30.0,
    record: bool | str | os.PathLike = True,
    publication: dict | None = None,
    redact: bool = False,
    record_level: int | None = None,
    purpose: str | list[str] | None = None,
    estimator: str = "2sls",
    fuller: float | None = None,
    predict: str | os.PathLike | None = None,
    predict_keep: list[str] | tuple[str, ...] = (),
    fixef: bool | str | os.PathLike = False,
    scores: bool = False,
    _glm: dict | None = None,
    _fixef_crossing: bool = False,
    _sidecar: dict | None = None,
    _internals: dict | None = None,
    _cg_rhs=None,
    _factor: dict | None = None,
    _as_crossing: tuple[str, ...] = (),
) -> Result:
    """Estimate an HDFE OLS or IV model on a prepared, sharded dataset.

    Parameters
    ----------
    ds : Dataset or str
        The prepared dataset, or its shard directory (opened with `Dataset.open`).
    formula : str
        `y ~ x1 + x2 | fe1 + fe2` for OLS, `y ~ x | fe | d ~ z1 + z2` for IV. Several
        outcomes (`y1 + y2 ~ ...`) are fitted on a common sample. Every FE must have been
        encoded by `prep`.
    cluster : str or list of str, optional
        Cluster variable (encoded in prep); the default vcov is then CRV1. Two (`"a+b"` or
        `["a", "b"]`) for two-way clustering (Cameron, Gelbach and Miller: V_a + V_b - V_ab,
        each scaled with G the smaller count, as fixest and pyfixest). Not with `cells=True`.
    vcov : str or list of str, optional
        `"iid"`, `"hetero"`, `"CRV1"` or a list of them, all computed in one pass. Default
        `"CRV1"` with a cluster, else `"iid"`.
    weights : str, optional
        Column of analytic weights.
    subset : str, optional
        A row condition on the dataset's columns, e.g. `"vanished == 1"` or
        `"duration < 365 & is_buy == 0"` (comparisons joined by `&`, `|`, `!`; expression
        syntax as `dfeols.expr`). Rows where it does not hold, or where a column it reads is
        null or not finite, are left out before listwise deletion and singletons, so one prep
        serves every sample. Recorded as the record's sample restriction, and part of the
        spec id (and so of `workdir`).
    executor : SerialExecutor or DaskExecutor, optional
        Where the shard tasks run. Default `SerialExecutor()`; `dfeols.executor(profile)`
        gives a `DaskExecutor` on the cluster's scheduler.
    workdir : str, optional
        Where `status.json` and the demeaned cache go. Default `<shard_dir>/runs/<spec id>`.
        Put it on shared scratch.
    cache : bool or "auto", default "auto"
        Keep each shard's demeaned arrays on disk between the two passes. `"auto"` caches
        only when demeaning is iterative (three or more FEs nested in the partition, or two
        with `fe_method="iterate"`); otherwise recomputing is cheaper than writing and
        re-reading the arrays.
    keep_cache : bool, default False
        Leave the demeaned cache in `workdir` after the fit (it is deleted by default).
    keep_checkpoints : bool, default False
        Leave the restart checkpoints in `workdir` after the fit: the singleton masks
        (`singletons/`), round 1's sums (`round1_checkpoint.pkl`) and the crossing-FE CG
        solution (`cg_checkpoint.npz`). They are deleted by default once the result is saved.
        A later fit of the same spec on the same shards in the same `workdir` then starts
        where they end; a kept CG solution is the converged one, so that fit's CG takes no
        steps (delete `cg_checkpoint.npz` to time CG steps again). A dfeols version that
        changes a checkpoint's format recomputes it.
    max_dummy_levels : int, default 2000
        Largest crossing FE (one that crosses the partition) absorbed as dense dummy columns.
        Larger crossing FEs take the sparse or iterative path (`crossing_fe`).
    drop_singletons : bool, default True
        Drop observations alone in a FE group, as fixest and pyfixest do.
    fe_tol : float, default 1e-10
        Convergence tolerance of the iterative within-shard demeaning: the relative residual
        of the Schur PCG, or for alternating projections the largest change of a sweep
        (columns are scaled to unit RMS first). Every result must also pass an independent
        check (fereg's): in every FE level, the weighted residual mean is negligible, at
        max(1e-8, fe_tol) (`Result.run["fe_check"]`).
    fe_method : {"auto", "exact", "pcg", "iterate"}, default "auto"
        Within-shard demeaning. One FE is always one exact pass. `"auto"`: with two FEs, an
        exact Schur-complement solve when every connected component has at most 2,000 levels
        on the smaller side; otherwise, and with three or more FEs, the FE with the most levels
        eliminated and the others solved by preconditioned conjugate gradients (`"pcg"`), with
        fixest's alternating projections as the fallback (`"iterate"` uses them always).
        `"exact"`: the exact two-way solve up to 20,000 levels a component.
    crossing_fe : {"auto", "dense", "sparse", "iterate"}, default "auto"
        How FEs that cross the partition are absorbed: `"dense"` dummy columns, `"sparse"`
        per-level sums with a dense solve on the coordinator, `"iterate"` conjugate gradient
        across shards (`iter_tol`, `iter_maxiter`), or `"auto"` to pick from the FE
        structure (conjugate gradient above 5,000 crossing-FE dummies).
    collin_tol : float, default 1e-9
        A regressor whose sum of squares net of the FEs is at most this share of its centered
        sum of squares is absorbed by the FEs, and dropped as collinear.
    iter_tol : float, default 1e-8
        With `"iterate"`: CG stops when every column's residual is below this, relative to its
        right-hand side.
    iter_maxiter : int, default 5000
        With `"iterate"`: most CG steps.
    level_space_gb : float, optional
        With `"iterate"`: coordinator memory for A = D~'W D~, built in round 1 so CG runs with no
        further passes. Default a quarter of the profile's coordinator memory, or of this
        machine's; 0 turns it off. Above it each CG step is a pass over the shards, and dfeols
        warns (`crossing.SlowConvergenceWarning`).
    crossing_precond : {"auto", "jacobi", "bjacobi", "sgs", "xtab"}, default "auto"
        With `"iterate"`, the preconditioner: `"auto"` picks from A's block structure and, in
        level space, keeps that choice only if a short trial against `"jacobi"` says it reaches
        `iter_tol` sooner; `"sgs"` is an alternating-projections sweep, level space only.
        `"xtab"` solves the two crossing FEs' cross-tab D'WD exactly (two crossing FEs only;
        round 1 sums it over the shards); `"auto"` takes it when there are two crossing FEs and
        a pass per step (`level_space_gb=0`), where it costs no extra pass.
    cells : bool, default False
        Fit from per-cell sums (`dfeols.cells`): one pass groups each shard's rows by every
        FE key and the cluster, and the coordinator solves on the cells, exactly. Pays when
        the data compress (DB1B's market table: 32x). OLS and IV (2SLS, LIML, Fuller); vcov
        CRV1 (one- or two-way), iid and HC1: from the cells' sums when every regressor is
        constant within them, else with one more pass over the rows (each netted of the FEs
        by its cell's FE part; no demeaning).
    label : str, optional
        Name of the fit in the log, `status.json` and the record. Default the spec id.
    log_every : float, default 30.0
        Seconds between progress updates: `status.json`, and the log line or live line as
        `dfeols.set_verbosity` says (by default a log line only at milestones, every 5% of
        a stage and every 10 minutes).
    record : bool or path, default True
        Write `estimation` records, one per response. True puts them at
        `<workdir>/result.estrec.json` (`result.<y>.estrec.json` with several responses), a
        path puts them there, False skips them.
    publication : dict, optional
        `publication` block for the record (citation, locator, links).
    redact : bool, default False
        Leave identifying details (user, host, paths, job ids) out of the record.
    record_level : int, optional
        Disclosure level of the record, 1-5 (estimation spec 4.9). Default the executor
        profile's `record_level`, else `$DFEOLS_RECORD_LEVEL`, else 4 (or what `purpose`
        needs). 5 keeps the scheduler, timing, hosts and every package.
    purpose : str or list of str, optional
        Purpose profiles the record is for, e.g. `"dcas/0.1"`.
    estimator : {"2sls", "liml"}, default "2sls"
        Estimator for IV formulas (`y ~ x | fe | d ~ z`).
    fuller : float, optional
        Fuller's modified LIML with constant a (`estimator="liml"`); a = 1 is common.
    predict : path, optional
        A folder: round 2 also writes each estimation row's in-sample prediction there, one
        `part-NNNNN.parquet` per shard, with the columns `predict_keep`, `xb` (reported
        regressors x coefficients), `d` (the sum of the row's FE terms, local and crossing:
        fixest's `predict()` is xb + d) and `resid` (y - xb - d); with several outcomes,
        `xb_<y>`, `d_<y>`, `resid_<y>`. Part files already in the folder are replaced. OLS
        only.
    predict_keep : list of str, optional
        Raw columns carried into the `predict` files unchanged, e.g. a row id. `"__row"` is
        the row's position in its shard's files (UInt32, before any row is dropped): with the
        part file's shard number it identifies the row when the data have no id.
    fixef : bool or path, default False
        Estimate every FE's value per level, as fixest's `fixef()`: `True` writes them to
        `<workdir>/fixef/`, a path to that folder (replaced). One Parquet file per FE,
        `<fe>.parquet`, a row per level in the sample: its code (`__fe__<fe>`), raw columns,
        `component` (connected component of the FE graph), `value` and `slope_<x>` per slope
        variable (`value_<y>`, `slope_<x>_<y>` with several outcomes); `Result.fixef_table(fe)`
        reads one. The crossing FEs are also in `Result.fixef` (`{fe: {y: array by level
        code}}`, slopes as `fe[[x]]`, NaN for a level with no rows). Normalised as fixest
        does: in each connected component the first FE with an intercept absorbs the level,
        and every other FE with an intercept is 0 at its lowest-coded level (fixest picks other
        reference levels, so its values differ by a constant per component and FE); slopes are
        identified. The FEs nested in the partition take one more pass over the shards. With
        IV (the residual with the endogenous regressors' own values, as fixest) and
        `cells=True`, the residual is fitted on the FEs alone, a second fit on the row path.
        See `dfeols.fixef`.
    scores : bool, default False
        Keep each cluster's influence on the coefficients, psi_g = c^(1/2) S_g B (S_g the
        cluster's score sum, B the bread, c the CRV1 small-sample factor), in
        `<workdir>/influence.npz` (`Result.influence()`): G x k numbers per outcome, from
        the pass that computes the variance. `dfeols.suest` combines several fits' influence
        into their joint covariance. Needs a one-way `cluster` and CRV1; OLS and IV, not
        `cells=True`.

    Returns
    -------
    Result
        Coefficients, variance matrices and fit statistics for each outcome.
    """
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    t_start = time.time()
    cpu_start = time.process_time()

    probe = parse(formula)
    if cache == "auto":
        # Caching demeaned arrays between rounds only pays when demeaning is
        # expensive: iterative (3+ local FEs, or 2 with fe_method="iterate"). With one local FE the
        # exact one-pass demean is cheaper than writing and re-reading
        # n x k doubles on shared scratch.
        n_local = sum(1 for t in probe.fe_terms
                      if ds.fes.get(t.base, {}).get("nested_in_partition") and t.base not in _as_crossing)  # fmt: skip
        cache = n_local >= 3 or (n_local == 2 and fe_method in ("iterate", "pcg"))
    cache = bool(cache)
    iv_opts = {"estimator": estimator, "fuller": fuller} if probe.iv else {}
    if not probe.iv and (estimator != "2sls" or fuller is not None):
        raise ValueError("estimator= and fuller= apply to IV formulas (y ~ x | fe | d ~ z)")
    if subset is not None:
        from . import expr as _expr

        _expr.condition(subset)  # raises ExpressionError unless a row condition
        # kept as written (the record's restriction); the spec id uses its canonical form
        subset = subset.strip()
        miss = [c for c in _expr.columns(subset) if c not in ds.columns]
        if miss:
            raise KeyError(f"subset: not in the dataset: {miss}")
    spec_id = probe.fingerprint(
        cluster=cluster_key(cluster), weights=weights, singletons=drop_singletons, **iv_opts,
        **({"subset": _expr.canonical(subset)} if subset is not None else {}),
        **({"factor": repr(sorted(_factor.items()))} if _factor else {}),
        **({"as_crossing": sorted(_as_crossing)} if _as_crossing else {}),
    )
    wd = Path(workdir) if workdir else ds.root / "runs" / spec_id
    wd.mkdir(parents=True, exist_ok=True)
    wd = _lock_run(wd, bool(workdir), label or spec_id)
    plan = build_plan(
        ds,
        formula,
        cluster=cluster,
        vcov=vcov,
        weights=weights,
        cache_dir=(wd / "cache") if cache else None,
        max_dummy_levels=max_dummy_levels,
        drop_singletons=drop_singletons,
        fe_tol=fe_tol,
        fe_method=fe_method,
        crossing_fe=crossing_fe,
        executor=executor,
        extra_columns=tuple(_glm["cols"]) if _glm else tuple(_sidecar["cols"]) if _sidecar else (),
        subset=subset,
        factor=_factor,
        as_crossing=tuple(_as_crossing),
    )
    if _sidecar:  # fixef with IV or cells: the residual, fitted on the FEs alone (dfeols.fixef)
        plan = dataclasses.replace(plan, sidecar_dir=str(_sidecar["read"]), sidecar_cols=tuple(_sidecar["cols"]))
    if _glm:  # one IRLS step of dfeols.glm: z and w come from sidecar files per shard
        plan = dataclasses.replace(
            plan,
            sidecar_dir=str(_glm["read"]),
            sidecar_cols=tuple(_glm["cols"]),
            glm_warm=(str(_glm["read"]), str(_glm["write"])) if _glm.get("warm", True) else None,
            cells_glm=_glm.get("cells"),
        )
    if subset is not None:
        plan = dataclasses.replace(plan, subset=subset)
    if scores:
        plan = dataclasses.replace(plan, keep_scores=True)
    if predict is not None:
        if cells:
            raise ValueError("predict= needs each row's residual; not with cells=True")
        if probe.iv:
            raise NotImplementedError("predict= is OLS only for now")
        miss = [c for c in predict_keep if c not in ds.columns and c != "__row"]
        if miss:
            raise KeyError(f"predict_keep: not in the dataset: {miss}")
        pdir = Path(predict)
        pdir.mkdir(parents=True, exist_ok=True)
        for old in list(pdir.glob("part-*.parquet")) + list(pdir.glob("part-*.parquet.tmp")):
            old.unlink()
    if fixef is not False and fixef is not None and not probe.fe_terms:
        raise ValueError("fixef= needs fixed effects in the formula")
    if scores:
        if cells:
            raise NotImplementedError("scores=True: the row path only, not cells=True")
        if not cluster or len(cluster_names(cluster)) != 1:
            raise ValueError("scores=True needs a one-way cluster= (the influence is per cluster)")
        if vcov is not None and "CRV1" not in ([vcov] if isinstance(vcov, str) else list(vcov)):
            raise ValueError("scores=True needs the CRV1 vcov (its influence is what is kept)")
    if _fixef_crossing and (cells or probe.iv):
        raise NotImplementedError("_fixef_crossing: OLS on the row path")
    fixef_dir = None
    if fixef is not False and fixef is not None:
        if _glm:
            raise NotImplementedError("fixef= is not available inside a GLM's IRLS steps")
        fixef_dir = (wd / "fixef") if fixef is True else Path(fixef)
    if cells:
        from . import cells as _cells

        bad = [v for v in plan.vcov_types if v not in _cells.VCOV]
        if bad:
            raise ValueError(
                f"cells=True computes vcov {', '.join(_cells.VCOV)}; not {', '.join(bad)}"
            )
        if not (plan.local_fes or plan.global_fes):
            raise ValueError("cells=True needs at least one fixed effect")
        if plan.slopes:
            raise NotImplementedError("cells=True does not take varying slopes (fe[x]); use cells=False")
        plan.crossing_iterate = plan.sparse_global = False
        plan.cache_dir = None
        cache = False
    if plan.sparse_global and plan.cache_dir:
        plan.cache_dir = None  # recomputing is cheap on this path
        cache = False
    if plan.crossing_iterate:
        from .crossing import iter_cache_budget, level_space_budget, part_budget, worker_bytes

        plan.iter_token = f"{wd}:{uuid.uuid4().hex}"
        plan.iter_cache_bytes = iter_cache_budget(worker_bytes(executor))
        plan.level_nnz = level_space_budget(executor, level_space_gb)
        plan.part_nnz = part_budget(worker_bytes(executor)) if plan.level_nnz else 0
        # two crossing FEs: their cross-tab for the cross-tab preconditioner (crossing.XtabSolve),
        # which "auto" takes with a pass per step (level space keeps its own choice)
        plan.xtab = len(plan.global_fes) == 2 and (
            crossing_precond == "xtab" or (crossing_precond == "auto" and not plan.level_nnz)
        )
    f = plan.formula
    # the workdir's name when given, so a driver's fits are told apart; else the spec id
    label = label or (Path(workdir).name if workdir else spec_id)
    m = len(f.depvars)
    mY = m + len(plan.endog_names)  # outcome block: outcomes, then IV's endogenous regressors
    k_rep = len(plan.colnames)
    k_tot = plan.k_x + (0 if plan.crossing_iterate else plan.n_dummy)
    # the fit's header (Ted 2026-12-22, one design for OLS and fit_glm, less prose): a
    # banner with the label and formula, then short data / FEs / memory lines. An IRLS
    # step says none of it: fit_glm's own banner and plan cover it (it repeated per fit)
    say = log.debug if _glm else log.info
    _say_build(quiet=bool(_glm))
    say("%s", banner(label, f.text))
    say("data: %s rows in %s%s; %s", f"{ds.n_rows:,}", plural(len(ds.shards), "shard"),
        f" by {', '.join(map(str, ds.partition))}" if ds.partition else "", ds.root)  # fmt: skip
    fe_bits = []
    if plan.local_fes:
        fe_bits.append(", ".join(str(n) for n, *_ in plan.local_fes) + " nested in the shards")
    if plan.global_fes:
        cx = ", ".join(f"{n} ({L:,})" for n, *_, L in plan.global_fes)
        if plan.crossing_iterate:
            how = "level space" if plan.level_nnz else "a pass a step"
            cx += f" crossing, by CG ({how})"
        else:
            cx += " crossing, as dummies"
        fe_bits.append(cx)
    say("FEs: %s; %s", "; ".join(fe_bits) or "none", plural(k_rep, "regressor"))

    biggest = max(s["rows"] for s in ds.shards)
    need_gb = estimate_worker_gb(plan, biggest, len(ds.columns), cells=cells)
    mem = [f"~{need_gb:.1f} GB a shard task (largest shard {biggest:,} rows)"]
    scores_gb = 0.0 if cells else cluster_scores_gb(plan, biggest)
    if scores_gb >= 0.1:  # a cluster crossing the shards: its score sums, per task and waiting
        mem[0] += f", {scores_gb:.1f} GB of it the cluster's score sums"
    together = tasks_at_once(executor, need_gb)
    if together:  # workers place tasks by memory: say how many share one
        mem.append(f"up to {together[0]} at once on a {together[1]:.1f} GB worker")
    if plan.crossing_iterate:  # DFEOLS_ITER_CACHE_GB when set, as the workers and the check use
        from .worker import _iter_cache_bytes

        mem.append(f"CG cache {_iter_cache_bytes(plan) / 1e9:.1f} GB a worker")
    if cache:
        mem.append(f"disk cache ~{ds.n_rows * (m + k_tot + 2) * 8 / 1e9:.1f} GB")
    cache_gb = _fit_iter_cache(plan, executor, label, need_gb) if plan.crossing_iterate else 0.0
    mem = [f"CG cache {cache_gb:.1f} GB a worker" if x.startswith("CG cache ") else x for x in mem]
    say("memory: %s", "; ".join(mem))
    _check_worker_memory(executor, label, biggest, need_gb, cache_gb)
    coord_gb = estimate_coordinator_gb(plan)
    if coord_gb > 4 and not cells:  # the cell path builds no Gram matrix of dummies
        log.warning(
            "fit %s: %d crossing-FE dummies: the coordinator needs roughly %.0f GB for the Gram matrix",
            label,
            plan.n_dummy,
            coord_gb,
        )

    prog = Progress(wd, label=label, every=log_every, round2_recomputes=not cache)
    prog.settle_frac = 0.10  # one pass a stage: its first rows/s are the quick shards' (H:L3)
    prog.quiet = bool(_glm)  # an IRLS iteration: fit_glm logs a line for it; rows on the live line
    prog.task_gb = need_gb  # workers run as many shards at once as this fits
    rows = {s["id"]: max(s["rows"], 1) for s in ds.shards}
    sing = {"passes": 0, "seconds": 0.0}
    dense = bool(plan.global_fes) and not plan.sparse_global
    plan_cols = mY + plan.k_x + (plan.n_dummy if dense else 0)  # as the timings record counts them
    if cells:
        if not _glm:  # an IRLS step: fit_glm printed its plan
            log.info("%s", _plan_text(plan, ds, wd, label, iter_tol, executor, cells=True, columns=plan_cols))
            _shards_purge_check(plan, ds, executor, label)
        cres = _fit_cells(
            plan,
            ds,
            executor,
            prog,
            rows,
            label,
            collin_tol=collin_tol,
            tol=iter_tol,
            maxiter=iter_maxiter,
            level_space_gb=level_space_gb,
            precond=crossing_precond,
            estimator=estimator,
            fuller=fuller,
        )
        acc, sol, acc2, N, G = cres["acc"], cres["sol"], cres["acc2"], cres["N"], cres["G"]
        fe_levels, nested, two_way = cres["fe_levels"], cres["nested"], cres["two_way"]
        dropped = sol.dropped
        if dropped:
            log.info("dropped collinear regressors: %s", dropped)
        cross_values = {}  # fixef with cells=True: a second fit (_fixef_refit)
        if _internals is not None:  # sunab and eventstudy: the cells' weights and layout
            _internals.update(plan=plan, lin=sol.lin, coefnames=list(sol.coefnames), coef=np.asarray(sol.coef),
                              raw_s1=acc["raw_s1"], load=dict(acc["load"]), factor_w2=acc.get("factor_w2"))  # fmt: skip
        peak = {"rss": cres["peak_rss"]}
        timing = cres["timing"]
    else:
        if plan.drop_singletons and any(plan.fe_intercept(n) for n, *_ in plan.global_fes):
            plan.keep_dir = str(wd / "singletons")
        if not _glm:  # an IRLS step: fit_glm printed its plan
            log.info("%s", _plan_text(plan, ds, wd, label, iter_tol, executor, columns=plan_cols))
            _shards_purge_check(plan, ds, executor, label)
        if plan.drop_singletons and any(plan.fe_intercept(n) for n, *_ in plan.global_fes):
            sing = _drop_singletons(plan, ds, executor, prog, rows, label)
        prog.add_stage("round1", rows, title=TITLES["round1"])
        prog.add_stage("round2", rows, title=TITLES["round2"])

        # ---------------- round 1 ----------------
        acc = {
            "ZtZ": np.zeros((k_tot, k_tot)),
            "ZtY": np.zeros((k_tot, mY)),
            "YtY": np.zeros((mY, mY)),
            "sum_wy": np.zeros(mY),
            "sum_wy2": np.zeros(mY),
            "raw_s1": np.zeros(k_tot),
            "raw_s2": np.zeros(k_tot),
            "ss_z": None,  # merged centered sums (linalg.merge_centered)
            "ss_y": None,
            "n": 0,
            "rows_in": 0,
            "sumw": 0.0,
            "converged": True,
            "fe_check": np.zeros(len(plan.local_fes)),
            "fe_retried": 0,
            "fe_levels": np.zeros(len(plan.local_fes), np.int64),
            "local_nested": np.ones(len(plan.local_fes), bool),
            "gpresent": [np.zeros(L, bool) for *_, L in plan.global_fes],
            "glo": [np.full(L, np.iinfo(np.int64).max) for *_, L in plan.global_fes],
            "ghi": [np.full(L, np.iinfo(np.int64).min, np.int64) for *_, L in plan.global_fes],
            "cpresent": (
                np.zeros(plan.cluster[2], bool) if plan.cluster and not plan.cluster_local else None
            ),
            "G_local": 0,
            "c2": (
                {
                    "cpresent": None if plan.cluster2_local else np.zeros(plan.cluster2[2], bool),
                    "G_local": 0,
                    "local_nested": np.ones(len(plan.local_fes), bool),
                    "glo": [np.full(L, np.iinfo(np.int64).max) for *_, L in plan.global_fes],
                    "ghi": [np.full(L, np.iinfo(np.int64).min, np.int64) for *_, L in plan.global_fes],
                }
                if plan.cluster2
                else None
            ),
            "row_n": {},
            "load": {"rows": 0, "missing": 0, "non_finite": 0, "zero_weights": 0},
            "row_key": [],
        }
        if plan.crossing_iterate:
            P_lev = sum(L for *_, L in plan.global_fes)
            acc["DR"] = np.zeros((P_lev, k_tot + mY))
            acc["ddiag"] = np.zeros(P_lev)
            if plan.level_nnz:
                from .crossing import LevelGram

                offs = np.r_[0, np.cumsum([L for *_, L in plan.global_fes])].astype(np.int64)
                acc["gram"] = LevelGram(offs, [n for n, *_ in plan.global_fes], plan.level_nnz)

        peak = {"rss": 0.0}

        def on1(tid, r):
            peak["rss"] = max(peak["rss"], r["timing"].get("maxrss_gb", 0.0))
            g = r["ZtZ"]
            if hasattr(g, "row"):  # sparse path with many levels: unique (row, col) pairs
                acc["ZtZ"][g.row, g.col] += g.data
            else:
                acc["ZtZ"] += g
            for key in ("ZtY", "YtY", "sum_wy", "sum_wy2", "raw_s1", "raw_s2"):
                acc[key] += r[key]
            acc["ss_z"] = merge_centered(acc["ss_z"], r["sumw"], r["raw_s1"], r["raw_m2"])
            acc["ss_y"] = merge_centered(acc["ss_y"], r["sumw"], r["sum_wy"], r["m2_wy"])
            acc["n"] += r["n"]
            acc["n_count"] = acc.get("n_count", 0) + r.get("n_count", 0)
            acc["rows_in"] += r["rows_in"]
            for key, v in r.get("load", {}).items():
                acc["load"][key] = acc["load"].get(key, 0) + v
            if r.get("row_key"):
                acc["row_key"].append(r["row_key"])
            acc["sumw"] += r["sumw"]
            if "factor_w2" in r:
                acc["factor_w2"] = acc["factor_w2"] + r["factor_w2"] if "factor_w2" in acc else r["factor_w2"].copy()
            if "crossing" in r:
                cr = r["crossing"]
                if "DR" in cr:  # else summed on the workers (reduce below)
                    acc["DR"][cr["idx"]] += cr["DR"]
                    acc["ddiag"][cr["idx"]] += cr["ddiag"]
                if cr.get("xtab") is not None:  # likewise
                    from .crossing import xtab_combine

                    acc["xtab"] = xtab_combine(acc.get("xtab"), cr["xtab"])  # a dropped one stays dropped
                if "gram" in acc and "part" in cr:  # else summed on the workers (reduce below)
                    acc["gram"].add(cr["part"], tid)
            acc["row_n"][tid] = r["n"]
            acc["converged"] &= r["converged"]
            if r.get("fe_check") is not None and len(r["fe_check"]) == len(acc["fe_check"]):
                acc["fe_check"] = np.maximum(acc["fe_check"], r["fe_check"])
            acc["fe_retried"] += int(r.get("fe_retried", 0))
            acc["fe_levels"] += np.asarray(r["fe_levels"], np.int64)
            for i, p in enumerate(r["global_present"]):
                merge_present(acc["gpresent"][i], p)
            if plan.cluster:
                if plan.cluster_local:
                    # nested in the partition key: each cluster lives in one shard,
                    # so counts add up (ids may be hashes, not dense codes)
                    acc["G_local"] += len(r["cluster_present"])
                else:
                    acc["cpresent"][r["cluster_present"]] = True
                if r["n"]:
                    acc["local_nested"] &= np.asarray(r["local_fe_nested_in_cluster"], bool)
                for i, mm in enumerate(r["global_cluster_minmax"]):
                    merge_minmax(acc["glo"][i], acc["ghi"][i], mm)
            if plan.cluster2:
                c2, rc = acc["c2"], r["cluster2"]
                if plan.cluster2_local:
                    c2["G_local"] += len(rc["present"])
                else:
                    c2["cpresent"][rc["present"]] = True
                if r["n"]:
                    c2["local_nested"] &= np.asarray(rc["local_nested"], bool)
                for i, mm in enumerate(rc["global_minmax"]):
                    merge_minmax(c2["glo"][i], c2["ghi"][i], mm)

        # CG's steps follow round 1, their count unknown: no total, no stage count (as in the
        # singleton passes) until the steps left are estimated (_crossing_cg)
        prog.more = bool(plan.crossing_iterate)
        r1 = _round1_load(plan, ds, wd, label) if _round1_checkpointed(plan) else None
        if r1 is not None:  # an earlier run of this fit got past round 1: its sums
            acc, peak["rss"] = r1["acc"], r1["peak"]
            # its rate, for round 2's projection (checkpoints before 7a69832 have none)
            prog.round1_rate_prior = r1.get("rate")
            prog.stage2_prior_frac = r1.get("stage2_prior_frac")
            prog.start("round1")
            prog.finish("round1", log=False)
            log.info("round 1 from the checkpoint of an earlier run (%s; it took %s)",
                     wd / ROUND1_CHECKPOINT, fmt_td(r1["seconds"]))
        else:
            tasks = [(s["id"], rows[s["id"]], (plan, s["id"], ds.shard_paths(s))) for s in ds.shards]
            prog.start("round1")
            prog.task_gb = task_slot_gb(plan, need_gb, executor)  # round 1 builds the level arrays
            reduce = None
            if plan.crossing_iterate and plan.level_nnz:
                from .crossing import combine_parts, part_of, without_part, worker_bytes

                prog.task_gb = None  # each shard's part of A is not in the estimate: a whole worker
                gram = acc["gram"]
                reduce = Reduce(
                    get=part_of,
                    strip=without_part,
                    combine=functools.partial(
                        combine_parts,
                        offs=gram.offs,
                        max_nnz=plan.level_nnz,
                        worker_bytes=worker_bytes(executor),
                        token=plan.iter_token,
                    ),
                    done=lambda part: gram.add(part, None),  # None: a shard could not form its part
                )
            elif plan.crossing_iterate:
                # no level space: the per-level sums still go in a tree on the workers, so the
                # coordinator takes one block, not a shard's at a time (D11 L3 job 36016180: 27 min
                # fetching ~98 MB results one by one after the workers had finished)
                from .crossing import level_sums_combine, level_sums_of, step_combine_gb, without_level_sums, worker_bytes

                from .crossing import combine_need_gb, join_xtabs, level_sums_slice, reduce_trees, tree_bounds

                P_all, c1 = len(acc["ddiag"]), acc["DR"].shape[1] + 1
                wb = worker_bytes(executor)
                # level ranges summed in trees of their own, so no combine holds the whole sum
                # (crossing.reduce_trees; D11 H L3 on 24 GB workers: 8)
                k1 = reduce_trees(P_all, c1, wb, xtab=plan.xtab)

                def level_sums_done(total):
                    xts = []
                    for t in total if k1 > 1 else [total]:
                        if t is not None:
                            (idx, S), xt = t
                            acc["DR"][idx] += S[:, :-1]
                            acc["ddiag"][idx] += S[:, -1]
                            xts.append(xt)
                    xt = join_xtabs(xts)
                    if xt is not None:
                        acc["xtab"] = xt

                if k1 > 1:
                    P1x = int(plan.global_fes[0][2])
                    get = functools.partial(
                        level_sums_slice,
                        bounds=tree_bounds(P_all, k1),
                        xbounds=tree_bounds(P1x, k1) * (P_all - P1x) if plan.xtab else None,
                    )
                    log.debug("round 1's sums in %d trees of level ranges (a combine ~%.1f GB, workers %.0f GB)",
                             k1, combine_need_gb(P_all, c1, plan.xtab) / k1, wb / 1e9)
                else:
                    get = level_sums_of
                reduce = Reduce(
                    get=get,
                    strip=without_level_sums,
                    # the cross-tabs' sum counts against the worker's memory: past it the
                    # cross-tab is dropped (CG with Jacobi) rather than the worker killed
                    combine=functools.partial(
                        level_sums_combine,
                        P=P_all,
                        worker_bytes=wb if plan.xtab else None,
                        token=plan.iter_token,
                    ),
                    done=level_sums_done,
                    # one tree: the cross-tab's size is not known before round 1, so a whole worker
                    # for its combines; several: each its share of the estimate
                    combine_gb=None if plan.xtab and k1 == 1 else combine_need_gb(P_all, c1, plan.xtab) / k1,
                    trees=k1,
                    **_durable_round1_sums(plan, wd, P_all, c1, k1, wb),
                )
                if reduce.store and wb:
                    # the running sums are held beside the worker's tasks all round 1: the
                    # tasks share the rest of its memory (as durable_held_fraction for CG)
                    from .crossing import round1_fold_bytes

                    held = min(round1_fold_bytes(P_all, c1, wb) / wb, 0.5)
                    if prog.task_gb is not None:
                        prog.task_gb = prog.task_gb / (1 - held)
                    log.debug("durable round 1 sums hold up to %.1f GB a worker, written every "
                             "%s; round 1 tasks ask %.0f%% more memory", round1_fold_bytes(P_all, c1, wb) / 1e9, fmt_td(reduce.flush_s) if reduce.flush_s
                             else "pass end", 100 * held / (1 - held))
            params = inspect.signature(executor.run).parameters
            # plan C: round 1 leaves each shard's state in its worker's cache, where the CG steps go
            aff = {"affinity": plan.iter_token} if plan.crossing_iterate and "affinity" in params else {}
            if reduce and "reduce" in params:
                executor.run(shard_round1, tasks, on1, prog, "round1", reduce=reduce, **aff)
            else:  # an executor without reduce: each shard's part reaches on1
                executor.run(shard_round1, tasks, on1, prog, "round1", **aff)
            prog.task_gb = need_gb
            prog.finish("round1")
            if _round1_checkpointed(plan):
                st = prog.stages["round1"]
                _round1_save(plan, ds, wd, acc, peak["rss"], st.finished - st.started, label,
                             rate=st.rate(), stage2_prior_frac=prog.stage2_prior_frac)
        if not acc["converged"]:
            log.warning("fit %s: FE demeaning did not converge in some shards", label)

        N = acc["n"]
        check_sample(N, acc["rows_in"], acc["load"])
        if plan.cells_glm:  # fit_glm(cells=True): N, the df and the SEs' factors count rows
            N = int(acc["n_count"])
        _references(plan, acc)
        if plan.crossing_iterate:
            plan.cg_checkpoint = str(wd / "cg_checkpoint.npz")
            _zero_absorbed(plan, acc, collin_tol)
            n_extra = 0
            if _cg_rhs is not None:
                # did2s: more right-hand sides for the same A (its Gamma), solved in the same CG
                # run; CG freezes each column on its own, so the fit's columns are unchanged
                extra, extra_ss = _cg_rhs(plan, acc)
                n_extra = extra.shape[1]
                acc["DR"] = np.hstack([acc["DR"], extra])
                acc["extra_ss"] = np.asarray(extra_ss, np.float64)
            prog.more = False  # round 2 follows the steps (round 1 set it for them)
            acc["Gamma"] = _crossing_cg(
                plan,
                ds,
                executor,
                prog,
                rows,
                acc,
                label,
                iter_tol,
                iter_maxiter,
                crossing_precond,
                keep_checkpoint=True,
            )
            if n_extra:
                acc["Gamma_extra"] = acc["Gamma"][:, -n_extra:]
                acc["Gamma"] = acc["Gamma"][:, :-n_extra]
                acc["DR"] = acc["DR"][:, :-n_extra]
                acc.pop("extra_ss")
        if f.iv and plan.crossing_iterate:
            sol = _iv_solve_iterate(plan, acc, N, estimator, fuller, collin_tol)
        elif f.iv:
            sol = _iv.solve(plan, acc, N, estimator=estimator, fuller=fuller, collin_tol=collin_tol)
        else:
            sol = _ols_solve(plan, acc, collin_tol)
        dropped = sol.dropped
        if dropped:
            log.info("dropped collinear regressors: %s", dropped)
        cross_values = _crossing_values(plan, sol, acc, m) if (fixef_dir or _fixef_crossing) and not f.iv else {}
        if _internals is not None:  # did2s: stage 1's Gram and layout, for its GMM variance
            _internals.update(plan=plan, ZtZ=acc.get("ZtZ"), lin=sol.lin, coefnames=list(sol.coefnames),
                              coef=np.asarray(sol.coef), Gamma=acc.get("Gamma"), DR=acc.get("DR"),
                              Gamma_extra=acc.get("Gamma_extra"), cg=acc.get("cg"),
                              raw_s1=acc.get("raw_s1"), load=dict(acc.get("load") or {}),
                              factor_w2=acc.get("factor_w2"))

        # ---------------- round 2 ----------------
        acc2: dict = {}
        kk = sol.bread[0].shape[0]
        shapes = {"": (m, kk)}
        if f.iv:
            shapes["fs_"] = (len(sol.lin["fs"]["index"]), sol.fs["q"])  # exact first stages skipped
        for pre, (ne, k_) in shapes.items():
            acc2[pre + "rss"] = np.zeros(ne)
            acc2[pre + "hetero"] = np.zeros((ne, k_, k_)) if "hetero" in plan.vcov_types else None
            acc2[pre + "crv"] = np.zeros((ne, k_, k_)) if "CRV1" in plan.vcov_types else None
        # CRV1 meats per cluster: "" the (first) cluster; two-way adds "c1_" the second and
        # "c2_" the intersection, combined below as V_a + V_b - V_ab (the sandwich is linear in
        # the meat). A cluster crossing the partition is summed by its scores per level: densely
        # when its levels are known, else (the intersection) by the codes the shards return.
        cps = [("", plan.cluster_local, plan.cluster[2] if plan.cluster else None)]
        if plan.cluster2:
            cps += [
                ("c1_", plan.cluster2_local, plan.cluster2[2]),
                ("c2_", plan.cluster_local or plan.cluster2_local, None),
            ]
        scores: dict = {}
        parts2: dict = {}
        if "CRV1" in plan.vcov_types:
            if plan.keep_scores:  # scores=True: the workers return a local cluster's sums too
                cps[0] = ("", False, cps[0][2])
            dense_levels = sum(L for _, loc, L in cps if not loc and L)
            need = dense_levels * sum(ne * k_ for ne, k_ in shapes.values()) * 8
            if need > 8e9:
                log.warning(
                    "fit %s: cluster-score accumulator needs %.1f GB on the coordinator", label, need / 1e9
                )
            for pre, (ne, k_) in shapes.items():
                for cp, loc, L in cps:
                    acc2[pre + cp + "crv"] = np.zeros((ne, k_, k_))
                    if not loc and L:
                        scores[pre + cp] = np.zeros((ne, L, k_))
                    elif not loc:
                        parts2[pre + cp] = []

        def on2(tid, r):
            peak["rss"] = max(peak["rss"], r["timing"].get("maxrss_gb", 0.0))
            for pre in shapes:
                acc2[pre + "rss"] += r[pre + "rss"]
                if acc2[pre + "hetero"] is not None:
                    acc2[pre + "hetero"] += r[pre + "meat_hetero"]
                if "CRV1" not in plan.vcov_types:  # two-way: workers sum the clusters anyway
                    continue
                for cp, *_ in cps:
                    px = pre + cp
                    if px + "meat_crv" in r:
                        acc2[px + "crv"] += r[px + "meat_crv"]
                    elif px + "cluster_scores" in r and px in scores:
                        for j in range(len(scores[px])):
                            np.add.at(scores[px][j], r[px + "cluster_codes"], r[px + "cluster_scores"][j])
                    elif px + "cluster_scores" in r:
                        parts2[px].append((r[px + "cluster_codes"], r[px + "cluster_scores"]))

        plan2, lin2 = plan, sol.lin
        if predict is not None:
            plan2 = dataclasses.replace(
                plan,
                predict_dir=str(pdir),
                predict_keep=tuple(predict_keep),
                glm={"family": _glm["family"], "y": _glm["y"], "out": str(_glm["write"]),
                     "prior": _glm.get("prior"), **({"ir": _glm["ir"]} if "ir" in _glm else {})} if _glm else None,
            )
            idx = np.array([plan.colnames.index(n) for n in sol.coefnames], dtype=np.int64)
            # reshaped by m: k may be 0 (y ~ 1 | fe)
            lin2 = dict(sol.lin, xb_idx=idx, xb_beta=np.asarray(sol.coef).reshape(len(idx), m))
        tasks2 = [(s["id"], rows[s["id"]], (plan2, s["id"], ds.shard_paths(s), lin2)) for s in ds.shards]
        prog.start("round2")
        executor.run(shard_round2, tasks2, on2, prog, "round2")
        for px, sc in scores.items():
            for j in range(len(sc)):
                acc2[px + "crv"][j] = sc[j].T @ sc[j]
        for px, pp in parts2.items():
            if not pp:
                continue
            uniq, inv = np.unique(np.concatenate([c_ for c_, _ in pp]), return_inverse=True)
            for j in range(acc2[px + "crv"].shape[0]):
                sc = np.zeros((len(uniq), acc2[px + "crv"].shape[1]))
                np.add.at(sc, inv, np.concatenate([s_[j] for _, s_ in pp]))
                acc2[px + "crv"][j] = sc.T @ sc
        if plan.cluster2 and "CRV1" in plan.vcov_types:
            for pre in shapes:
                acc2[pre + "crv"] = acc2[pre + "crv"] + acc2[pre + "c1_crv"] - acc2[pre + "c2_crv"]
        prog.finish("round2")

        # FE levels, their nesting in the cluster(s) and the cluster counts, from round 1
        fe_levels = list(map(int, acc["fe_levels"]))
        nested = list(map(bool, acc["local_nested"])) if plan.cluster else []
        for i in range(len(plan.global_fes)):
            pres = acc["gpresent"][i]
            fe_levels.append(int(pres.sum()))
            if plan.cluster:
                nested.append(bool((acc["glo"][i][pres] == acc["ghi"][i][pres]).all()))
        G = (acc["G_local"] if plan.cluster_local else int(acc["cpresent"].sum())) if plan.cluster else None
        two_way = None
        if plan.cluster2:  # each count and nesting; G the smaller, an FE nested if in either
            c2 = acc["c2"]
            G2 = c2["G_local"] if plan.cluster2_local else int(c2["cpresent"].sum())
            nested2 = list(map(bool, c2["local_nested"]))
            for i in range(len(plan.global_fes)):
                pres = acc["gpresent"][i]
                nested2.append(bool((c2["glo"][i][pres] == c2["ghi"][i][pres]).all()))
            fe_names = plan.fe_labels
            a_, b_ = plan.cluster[0], plan.cluster2[0]
            two_way = {
                "n_clusters": {a_: G, b_: G2},
                "fe_nested_in": {
                    n: [c for c, ok in ((a_, n1), (b_, n2)) if ok]
                    for n, n1, n2 in zip(fe_names, nested, nested2)
                },
            }
            nested = [n1 or n2 for n1, n2 in zip(nested, nested2)]
            G = min(G, G2)

        timing = {
            "round1_seconds": prog.stages["round1"].finished - prog.stages["round1"].started,
            "round2_seconds": prog.stages["round2"].finished - prog.stages["round2"].started,
            "solve_seconds": prog.stages["round2"].started - prog.stages["round1"].finished,
            "singleton_passes": sing["passes"],
            "singleton_seconds": sing["seconds"],
            "singletons_reused": bool(sing.get("reused")),
            "round1_reused": r1 is not None,
        }

    # ---------------- inference ----------------
    k = len(sol.coefnames)
    out = {}
    has_fe = bool(plan.local_fes or plan.global_fes)
    # varying slopes: per FE its slope count and intercept, for the df (vcov.df_k)
    fe_shape = (
        ([len(plan.fe_slopes(n)) for n in plan.fe_keys], [plan.fe_intercept(n) for n in plan.fe_keys])
        if plan.slopes
        else ()
    )
    tss_all = _tss(plan, acc, len(f.depvars), collin_tol)
    if f.iv:  # the first stages' R2 net of every FE too, whichever the partition makes local
        acc["fs_tss"] = _tss(
            plan, acc, len(f.depvars), collin_tol, cols=len(f.depvars) + np.arange(len(plan.endog_names))
        )
    meat_idx = sol.meat_idx
    overid = _iv.overid(sol, acc2["rss"], N) if f.iv else None
    if "CRV1" in plan.vcov_types and one_cluster_note(G):
        log.warning("fit %s: %s", label, one_cluster_note(G))
    for j, y in enumerate(f.depvars):
        b = sol.coef[:, j]
        bread_use = sol.bread[j]
        V = {}
        dfk_plain = _df_k(k, fe_levels, None, *fe_shape)
        if "iid" in plan.vcov_types:
            V["iid"] = (vcov_iid(bread_use, acc2["rss"][j], N, dfk_plain), N - dfk_plain)
        if "hetero" in plan.vcov_types:
            V["hetero"] = (vcov_hetero(bread_use, acc2["hetero"][j], N, dfk_plain), N - dfk_plain)
        if "CRV1" in plan.vcov_types:
            dfk_cl = _df_k(k, fe_levels, nested, *fe_shape)
            V["CRV1"] = (vcov_crv1(bread_use, acc2["crv"][j], N, dfk_cl, G), G - 1)
        V = {t: (v[np.ix_(meat_idx, meat_idx)], df) for t, (v, df) in V.items()}
        tss = tss_all[j]
        out[y] = {
            "coef": b,
            "vcov": V,
            "rss": float(acc2["rss"][j]),
            "tss": float(tss),
            # a response with no variation left (did2s stage 1 on brand_share: 1 on every untreated
            # row) has no R2; nan, without numpy's 0/0 warning
            "r2_within" if has_fe else "r2": float(1 - acc2["rss"][j] / tss) if tss > 0 else float("nan"),
        }
        if f.iv:
            out[y]["kappa"] = float(sol.kappa[j])
            out[y]["overid"] = overid[j]
    iv_info = {}
    if f.iv:
        iv_info = {
            "estimator": "fuller" if fuller is not None else estimator,
            "fuller": fuller,
            "endogenous": list(plan.endog_names),
            "instruments": list(plan.inst_names),
            "first_stage": _iv.first_stage(plan, sol, acc, acc2, N, fe_levels, nested, G, fe_shape),
        }
    coefnames = sol.coefnames

    fixef_values, fixef_info = {}, {}
    if _fixef_crossing:
        from . import fixef as _fx

        fixef_values = _fx.in_memory(plan, cross_values)
    elif fixef_dir is not None:  # before the singleton masks go: the pass reads them
        t_fx = time.time()
        if f.iv or cells:
            fixef_values, fixef_info = _fixef_refit(
                ds, plan, sol, executor, prog, rows, wd, fixef_dir, label, weights=weights,
                drop_singletons=drop_singletons, crossing_fe=crossing_fe, max_dummy_levels=max_dummy_levels,
                fe_tol=fe_tol, fe_method=fe_method, iter_tol=iter_tol, iter_maxiter=iter_maxiter,
                level_space_gb=level_space_gb, crossing_precond=crossing_precond, log_every=log_every, N=N,
            )  # fmt: skip
        else:
            from . import fixef as _fx

            idx, beta = _xb_coefs(plan, sol, m)
            fixef_info = _fx.recover(plan, ds, executor, prog, rows, cross_values, idx, beta, fixef_dir, label)
            fixef_values = _fx.in_memory(plan, cross_values)
        fixef_info["seconds"] = time.time() - t_fx
        log.info("fixed effects in %s (%s), %s", fixef_dir,
                 plural(fixef_info["components"], "connected component"), fmt_td(fixef_info["seconds"]))  # fmt: skip

    if cache and not keep_cache:
        shutil.rmtree(wd / "cache", ignore_errors=True)
    if plan.keep_dir and not keep_checkpoints:
        shutil.rmtree(plan.keep_dir, ignore_errors=True)

    from . import record as _record

    t_end = time.time()
    options = {
        "cluster": cluster_key(cluster),
        "vcov": list(plan.vcov_types),
        "weights": weights,
        "drop_singletons": bool(drop_singletons),
        "fe_tol": fe_tol,
        "fe_maxiter": plan.fe_maxiter,
        "fe_method": fe_method,
        "crossing_fe": "cells"
        if cells
        else "iterate"
        if plan.crossing_iterate
        else ("sparse" if plan.sparse_global else ("dense" if plan.global_fes else None)),
        "max_dummy_levels": max_dummy_levels,
        "collin_tol": collin_tol,
        "cache": cache,
        **iv_opts,
        **({"subset": plan.subset} if plan.subset else {}),
    }
    if cells:
        options.update(
            cells=True,
            iter_tol=iter_tol,
            iter_maxiter=iter_maxiter,
            level_space_gb=level_space_gb,
            crossing_precond=crossing_precond,
            cells_solve=cres["info"],
        )
    if plan.crossing_iterate:
        options.update(
            iter_tol=iter_tol,
            iter_maxiter=iter_maxiter,
            level_space_gb=level_space_gb,
            crossing_precond=crossing_precond,
            crossing_cg=acc["cg"],
        )
    run = _record.run_info(
        ds,
        executor,
        started=t_start,
        finished=t_end,
        cpu_seconds=(time.process_time() - cpu_start) if isinstance(executor, SerialExecutor) else None,
    )
    run["sample"] = {
        "rows_input": acc["load"]["rows"],
        "dropped": {
            k: acc["load"][k] for k in ("subset", "missing", "non_finite", "zero_weights") if k in acc["load"]
        },
    }
    if plan.subset:
        run["restriction"] = f"rows where {plan.subset} (fit subset=; null or non-finite inputs excluded)"
    src_rows = (ds.meta.get("source") or {}).get("rows")
    if src_rows is not None and src_rows >= ds.n_rows:
        # prep drops rows with a missing partition, FE or cluster key
        run["sample"]["rows_input"] = int(src_rows)
        run["sample"]["dropped"] = {"missing_keys": int(src_rows - ds.n_rows), **run["sample"]["dropped"]}
    run["fit_id"] = str(uuid.uuid4())
    if plan.row_key_cols:
        rk = rowhash.combine(acc["row_key"])
        run["row_key"] = {
            "algorithm": rowhash.ALGORITHM,
            "value": rowhash.hexdigest(rk),
            "rows": rk["rows"],
            "columns": list(plan.row_key_cols),
        }
    run["converged"] = bool(acc["converged"])
    if "fe_check" in acc and len(plan.local_fes):
        # fereg's accuracy check of the local demeaning (demean.accuracy_check), worst over
        # shards and columns, per local FE; columns demeaned again at a tighter tolerance
        lab = dict(zip(plan.fe_keys, plan.fe_labels))
        run["fe_check"] = {
            "statistic": {lab.get(k, str(k)): float(v) for (k, _), v in zip(plan.local_fes, acc["fe_check"])},
            "tolerance": max(CHECK_TOL, float(plan.fe_tol)),
            "retried_columns": int(acc.get("fe_retried", 0)),
        }
    run["fe_nested_in_cluster"] = nested
    if two_way:  # as sessions write it: each count, and which clusters each nested FE is in
        run.update(two_way)
    run["n_local_fes"] = len(plan.local_fes)
    labels = dict(zip(plan.fe_keys, plan.fe_labels))
    run["absorption"] = {
        **{
            labels[n]: {"method": "cells" if cells else "local", "nested_in_partition": True}
            for n, _ in plan.local_fes
        },
        **{
            labels[n]: {
                "method": "cells"
                if cells
                else "crossing_iterate"
                if plan.crossing_iterate
                else ("crossing_sparse" if plan.sparse_global else "crossing_dense"),
                "nested_in_partition": False,
            }
            for n, *_ in plan.global_fes
        },
    }
    run["factor_terms"] = _record.factor_terms(f, plan.cat_levels)
    if fixef_info:
        run["fixef"] = fixef_info
    if weights:
        run["sum_weights"] = float(acc["sumw"])
    res = Result(
        formula=f.text,
        label=label,
        coefnames=coefnames,
        outcomes=out,
        N=N,
        N_dropped=acc["rows_in"] - N,
        G=G,
        cluster="+".join(c[0] for c in (plan.cluster, plan.cluster2) if c) or None,
        fe=plan.fe_labels,
        fe_levels=fe_levels,
        collinear=dropped,
        vcov_default=plan.vcov_types[0],
        seconds=time.time() - t_start,
        workdir=str(wd),
        timing={
            **timing,
            "max_worker_rss_gb": peak["rss"],
            "n_shards": len(ds.shards),
            "worker_seconds": sum(sum(st.done.values()) for st in prog.stages.values()),
        },
        options=options,
        terms=_record.term_rows(f, plan.cat_levels, has_fe=any(t.intercept for t in f.fe_terms)),
        run=run,
        iv=iv_info,
        fixef=fixef_values,
        fixef_dir=str(fixef_dir) if fixef_dir is not None else "",
    )
    if plan.keep_scores:
        _save_influence(wd, ds, plan, sol, scores.get(""), list(f.depvars), N, G,
                        _df_k(k, fe_levels, nested, *fe_shape), label)  # fmt: skip
    res.save(wd / "result.json")
    if keep_checkpoints:
        log.info("restart checkpoints kept in %s (keep_checkpoints)", wd)
    else:
        if acc.get("cg_checkpoint") is not None:  # kept through round 2 (_crossing_cg)
            acc.pop("cg_checkpoint").remove()
        (wd / ROUND1_CHECKPOINT).unlink(missing_ok=True)  # kept, like CG's, until the result is saved
    _record_timing(res, plan, ds, executor, acc, sing, cells, f)
    if record:
        rpath = wd / "result.estrec.json" if record is True else Path(record)
        try:
            res.write_estimation(
                rpath,
                publication=publication,
                redact=redact,
                level=_record.record_level(record_level, executor),
                purpose=purpose,
            )
            log.info("record: %s", rpath)
        except Exception:  # the fit is done and saved; a record can be rewritten from result.json
            log.exception("fit %s: writing the estimation record failed", label)
    late, won = getattr(prog, "late_copies", (0, 0))
    copies = f" ({late:,} late tasks copied to another worker; the copy won {won:,})" if late else ""
    if _glm:  # an IRLS step: its time is on fit_glm's iteration row
        (log.info if late else log.debug)("%s: %s", label, copies.strip(" ()") or "done")
    else:
        log.info("%s", done_text(label, res, res.seconds, copies))
    return res
