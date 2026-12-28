# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""GLMs with high-dimensional fixed effects by IRLS: Poisson (log link) and binary cloglog.

    r = dfeols.fit_glm(ds, "unf ~ lfeat:i(tbin) + lposts | id_f + id_a + week",
                       family="poisson", cluster="id_a")

Each iteration is an ordinary weighted dfeols fit of the working response on the same
regressors and FEs,

    z = eta + (y - mu) / mu'(eta),     w = mu'(eta)^2 / V(mu),

so every FE path (local demeaning, crossing dummies, sparse sums, plan C) and every
executor work unchanged. The fit's round 2 already forms each row's residual net of every
FE, so the new linear predictor eta = z - resid (= xb + d, all FEs included) is computed in
the shard and written straight into the next iteration's working columns: per-shard
"sidecar" Parquet files aligned to the shard's raw rows, joined at load time. Nothing is
gathered on the coordinator but each shard's deviance.

Before the first iteration, rows in FE groups whose outcome never varies are dropped
(separation: a Poisson group with y = 0 throughout, a binary one with all 0 or all 1; their
FE runs to -inf/+inf and their rows carry no information), repeated until no group changes,
as ppmlhdfe and fixest do. Each shard runs that loop to convergence itself for the FEs nested in
the partition (their groups are all in the shard) and sends back only the levels it dropped;
FEs that cross partitions go through the coordinator, a pass at a time, and the shards settle
the nested ones again after each. With every FE nested it is one pass. Rows separated by a
combination of FEs or regressors are checked only with separation="lp" (FE combinations, every
FE nested) or "ir" (any combination: the iterative rectifier, _ir_separation).

Standard errors are those of the converged weighted fit: its bread is (X~' W X~)^-1 and its
CRV1 / HC1 meat is built from w * (z - eta) = (y - mu) mu' / V, the GLM score, so the
clustered and heteroskedasticity-robust sandwiches are the GLM ones with fixest's small-sample
factors; the iid VCE is the bread times (N - 1)/(N - K) (dispersion 1 for both families).
All three equal pyfixest's fepois. Prior weights (weights=, a sidecar of their own written
once, wd/prior) multiply w and each row's deviance in every step, as fixest's.

Convergence: |dev - dev_prev| / (0.1 + |dev|) < tol (fixest's rule), default 1e-8.

Two safeguards, as fixest's feglm and ppmlhdfe have: each iteration's local demeaning starts
from the previous iteration's solution (worker._warm_start; exact, it only moves the starting
point), and a step that raises the deviance (or makes it non-finite) is halved toward the
previous linear predictor until it doesn't, up to MAX_HALVINGS times (shard_glm_halve).

When every FE is nested in the partition (halving="auto" or "block"), a rejected step is first
shortened per partition block: the new coefficients are kept, and only the blocks whose
deviance rose get a fraction of their FE step (shard_glm_block_halve); the whole step is halved
only if the total still rose. With one coefficient shared by thousands of blocks (BACI BYZ
products, OSCER 36487273: 40 iterations, global halving in 18), one block's overshoot otherwise
halves every block's step.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from .executors import holds_pool
from .formula import parse

log = logging.getLogger(__name__)

Z, W, ETA, XB = "_glm_z", "_glm_w", "_glm_eta", "_glm_xb"
PW = "_glm_pw"  # fit_glm(weights=): the prior weights, one sidecar per shard (wd/prior), null off the sample
# fit_glm(cells=True): the cell data's columns (shard_glm_cells), per cell over its rows: the rows,
# the sum of y, the prior weight P = sum pw (the cell fit's weight; the outcome column is the
# weighted mean sum pw y / P), sums of pw^2 y^2, pw^2 y and pw^2 (HC1, worker._cells_hetero),
# and of pw y log y and pw lgamma(y + 1) (Poisson's deviance and log-likelihood constants)
CN, CSY, CW, CS2, CS1, CP2, CYL, CLG = (
    "_cell_n", "_cell_sy", "_cell_w", "_cell_s2", "_cell_s1", "_cell_p2", "_cell_ylogy", "_cell_lgamma",
)


def _prior(spec: dict, sid: int, n: int) -> np.ndarray | None:
    """The shard's prior weights on its raw rows (NaN off the sample), or None without weights."""
    if not spec.get("prior"):
        return None
    from .worker import sidecar_path

    pw = pl.read_parquet(sidecar_path(spec["prior"], sid), columns=[PW])[PW].cast(pl.Float64).to_numpy()
    if len(pw) != n:
        raise RuntimeError(f"shard {sid}: prior weights and shard differ in rows ({len(pw)}, {n})")
    return pw
# separation="ir", the iterative rectifier (_ir_separation): its working columns, the weight on
# y > 0 rows, the zero threshold, and the leak (|u^| on y > 0) a rectifier step may start from,
# as a fraction of IR_EPS. In-memory against an exact LP (fereg review, proposal 4): 80 random
# FE-combination and regressor cases and two 87k-row ones, identical rows with K 1e3-1e4 and eps
# 1e-6-1e-8; plain large K (no correction) went wrong silently at 87k rows (K 1e12: none found)
IR_UC, IR_UR, IR_W = "_ir_uc", "_ir_ur", "_ir_w"
IR_K = 1e4
# eps drives the iteration only; rows are classified by tau, and a step ends the run once every
# y = 0 row is decided (|u^| < delta or u^ < -tau) with the separated count unchanged. On BACI
# (D13 jb_rta chains 0-2) non-separated rows settle at 1-2.4 x eps, not at 0, and separated
# ones at 0.4 and below (u starts at -1): eps 1e-7 as the classifier flagged 3 rows a chain that
# an exact LP (and each row's own LP) shows are not separated
IR_EPS = 1e-8
IR_TAU = 1e-4
IR_DELTA = 1e-6
IR_MARGIN = 1e-2
IR_MAXCORR = 50  # deferred corrections in a row before giving up
IR_MAXSTEPS = 500
IR_ROUNDS = 5  # IR runs, each followed by the group check, until one finds nothing new
MAX_HALVINGS = 20
_BETA_STREAK = 3  # full IRLS steps in a row under beta_tol before the coefficient rule stops
_BETA_DEV_GATE = 1e-6  # ... each with the deviance changing by less than max(100 * tol, this)
BLOCK_HALVINGS = 12  # a block's FE step is tried at 1, 1/2, ..., 2^-12 and 0 (shard_glm_block_halve)
# ... and if none of those lowers its deviance, at the fractions that move its eta by at most
# 2^5, 2^4, ..., 2^-40 (the step's largest entry scaled to each)
BLOCK_SCALED = (5, -40)
_WARM = True  # IRLS warm start of the local demeaning (tests switch it off to compare)
_LOCAL_SEPARATION = True  # separation over FEs nested in the partition within each shard (tests compare)
# adaptive_tol: an IRLS step's inner tolerances (fe_tol, iter_tol) are
# max(target, min(_TOL_START, _TOL_FACTOR * the last relative deviance change))
_TOL_START = 1e-4
_TOL_FACTOR = 1e-4  # 1e-2 tightened too slowly: 15 IRLS steps against 8 (pass mode 805 s, 1e-4 555 s)


@dataclass(frozen=True)
class Family:
    name: str
    linkinv: Callable
    mu_eta: Callable  # d mu / d eta
    variance: Callable
    deviance: Callable  # per-row unit deviance
    start: Callable  # (y, ybar) -> eta0
    eta_bounds: tuple[float, float]
    binary: bool

    def working(self, y, eta, mu):
        d = self.mu_eta(eta)
        return eta + (y - mu) / d, d * d / self.variance(mu)


def _xlogy(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, x * np.log(np.where(x > 0, x, 1.0) / y), 0.0)


def _ylogy(y):
    """y log y, 0 at y = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0)), 0.0)


_EPS = 1e-15

def _pois_inv(eta):
    """exp(eta), floored at machine epsilon below eta = -36, as fixest (poisson_linkinv in
    parallel_funs.cpp). The floor keeps working weights (w = mu) from vanishing on rows whose
    fit runs off to minus infinity, which otherwise leaves their FE coefficients unconditioned."""
    with np.errstate(over="ignore"):
        return np.where(eta < -36.0, np.finfo(float).eps, np.exp(eta))


POISSON = Family(
    "poisson",
    linkinv=_pois_inv,
    mu_eta=_pois_inv,
    variance=lambda mu: mu,
    deviance=lambda y, mu: 2.0 * (_xlogy(y, mu) - (y - mu)),
    # R's poisson()$initialize, which fixest uses: each row starts near its own y. ppmlhdfe's
    # (y + ybar) / 2 pulls every row toward the grand mean and, on sparse products (BACI R0),
    # sent rows with small positive y to mu ~ e^-40, from which IRLS steps overshoot.
    start=lambda y, ybar: np.log(y + 0.1),
    eta_bounds=(-np.inf, np.inf),  # not clipped, as fixest: overflow gives a non-finite deviance, which step halving handles
    binary=False,
)


def _cll_inv(eta):
    return np.clip(-np.expm1(-np.exp(eta)), _EPS, 1 - _EPS)


CLOGLOG = Family(
    "cloglog",
    linkinv=_cll_inv,
    mu_eta=lambda eta: np.maximum(np.exp(eta - np.exp(eta)), _EPS),
    variance=lambda mu: mu * (1.0 - mu),
    deviance=lambda y, mu: -2.0 * (y * np.log(mu) + (1.0 - y) * np.log1p(-mu)),
    start=lambda y, ybar: np.log(-np.log1p(-(y + 0.5) / 2.0)),
    eta_bounds=(-30.0, 3.6),  # mu within 2e-16 of 1 beyond
    binary=True,
)

FAMILIES = {"poisson": POISSON, "cloglog": CLOGLOG}


# ---------------------------------------------------------------------------- shard tasks
def shard_glm_init(sid: int, files: list[str], spec: dict, mine: dict | None = None) -> dict:
    """One pass over a shard's raw rows (the order dfeols's loader reads them in).

    mode "scan": per FE, the alive rows' levels with their outcome sums and counts
    (sparse), for the separation check. mode "write": the first working columns z0, w0
    (null on rows that are missing, invalid or separated) as the shard's sidecar. `mine`: this
    shard's own dropped levels of FEs nested in the partition (spec["local"]), on top of
    spec["dead"]; in scan mode the shard settles those FEs itself (_separate_local)."""
    t0 = time.perf_counter()
    fam = FAMILIES[spec["family"]]
    wcol = spec.get("weights")
    cells = bool(spec.get("cells"))  # rows are cells (shard_glm_cells): counts and sums are their rows'
    cols = sorted(set([spec["y"], *spec["vars"], *spec["fes"], *([wcol] if wcol else [])]))
    if cells:
        cols = sorted(set(cols) | {CN, CSY, CYL, CLG})
    sub = spec.get("subset")
    if sub:  # fit(subset=): the rows outside it are not in the sample (worker._load drops them too)
        from .expr import columns as _expr_columns, condition as _condition

        df = pl.read_parquet(files, columns=sorted(set(cols) | set(_expr_columns(sub))))
    else:
        df = pl.read_parquet(files, columns=cols)
    ok = pl.all_horizontal(
        [pl.col(c).is_not_null() & (pl.col(c).is_finite() if df.schema[c].is_float() else True) for c in cols]
    )
    if sub:
        ok = ok & _condition(sub)
    valid = df.select(ok).to_series().to_numpy()
    y = df[spec["y"]].cast(pl.Float64).fill_null(0.0).to_numpy()
    bad = valid & (
        (y < 0) | ((y != np.round(y)) if fam.binary and not cells else False) | ((y > 1) if fam.binary else False)
    )
    if bad.any():
        raise ValueError(
            f"{spec['family']}: outcome {spec['y']!r} must be {'0 or 1' if fam.binary else '>= 0'} "
            f"({int(bad.sum())} rows in shard {sid} are not)"
        )
    pw = None
    if wcol:  # prior weights: a row of weight 0 is not in the sample (as fit); negative ones are refused
        pw = df[wcol].cast(pl.Float64).fill_null(np.nan).to_numpy()
        if (valid & (pw < 0)).any():
            raise ValueError(f"weights {wcol!r}: {int((valid & (pw < 0)).sum())} rows in shard {sid} are negative")
        zero_w = valid & (pw == 0)
        valid &= ~zero_w
    alive = valid.copy()
    # FE ids as int64 everywhere: hash ids are UInt64, and np.isin(uint64, int64) compares as
    # float64, so an id >= 2**63 never matched its own (wrapped) entry in the dead list and the
    # separation loop never ended (baci_byz_v1 p1, OSCER job 36480215: 800+ passes, needs 14)
    ids = {c: df[c].to_numpy().astype(np.int64, copy=False) for c in spec["fes"]}
    dead_all = {**spec["dead"], **(mine or {})}
    ir_file = Path(spec["ir_dir"]) / f"ir-{sid:05d}.npy" if spec.get("ir_dir") else None
    if ir_file is not None and ir_file.exists():  # rows the iterative rectifier found separated
        alive[np.load(ir_file)] = False
    for c in spec["fes"]:
        dead = dead_all.get(c)
        if dead is not None and len(dead):
            alive &= ~np.isin(ids[c], dead)
    local = [c for c in spec.get("local", ()) if c in ids] if spec["mode"] == "scan" else []
    cnt = df[CN].cast(pl.Float64).to_numpy() if cells else None  # a cell's rows
    sy = df[CSY].cast(pl.Float64).to_numpy() if cells else None  # and their y, unweighted
    sing = spec.get("singletons", True)
    dead_local = _separate_local(ids, y, alive, local, fam.binary, sing, cnt, sy) if local else {}
    lp_file = Path(spec["lp_dir"]) / f"lp-{sid:05d}.npy" if spec.get("lp_dir") else None
    lp_rows = 0
    if lp_file is not None and spec["mode"] == "scan":
        # separation by FE combinations (every FE nested in the partition, so the shard holds
        # all of each group): exact LP, then the group loop again, until neither drops a row
        dropped = np.zeros(len(y), bool)
        while alive.any():
            sep = _lp_separated(ids, y, alive, local)
            if not sep.any():
                break
            dropped |= sep
            alive &= ~sep
            more = _separate_local(ids, y, alive, local, fam.binary, sing, cnt, sy)
            for c, lv in more.items():
                dead_local[c] = np.union1d(dead_local.get(c, np.zeros(0, np.int64)), lv)
        lp_rows = int(dropped.sum())
        np.save(lp_file.with_suffix(".tmp.npy"), np.flatnonzero(dropped))
        lp_file.with_suffix(".tmp.npy").replace(lp_file)
    elif lp_file is not None:  # write: the rows the scan's LP dropped (same rows, same order)
        alive[np.load(lp_file)] = False
    rows_of = (lambda m: int(cnt[m].sum())) if cells else (lambda m: int(m.sum()))
    out = {"shard": sid, "n": rows_of(alive), "sum_y": float(y[alive].sum()), "n_valid": rows_of(valid),
           "lp_rows": lp_rows, "zero_weights": int(zero_w.sum()) if pw is not None else 0}  # fmt: skip
    if cells:
        out["cells"] = int(alive.sum())
    if spec["mode"] == "scan":
        out["dead_local"] = dead_local
        out["levels"] = {}
        for c in spec["fes"]:
            if c in local:  # settled in this shard: only its dropped levels go back
                continue
            codes = ids[c][alive]
            lv, inv = np.unique(codes, return_inverse=True)
            if cells:
                out["levels"][c] = (lv, np.bincount(inv, weights=sy[alive]), np.bincount(inv, weights=cnt[alive]))
            else:
                out["levels"][c] = (lv, np.bincount(inv, weights=y[alive]), np.bincount(inv))
    elif spec["mode"] == "irwrite":  # the rectifier's start: u = -1 on zeros, 0 else; weights 1, K
        from .worker import sidecar_path

        zero = y <= 0
        u = np.where(alive, np.where(zero, -1.0, 0.0), np.nan)
        w = np.where(alive, np.where(zero, 1.0, spec["ir_k"]), np.nan)
        path = sidecar_path(spec["out"], sid)
        side = pl.DataFrame({IR_UC: u, IR_UR: u, IR_W: w}).with_columns(pl.all().fill_nan(None))
        side.write_parquet(path.with_suffix(".parquet.tmp"))
        path.with_suffix(".parquet.tmp").replace(path)
    else:
        eta = np.full(df.height, np.nan)
        eta[alive] = fam.start(y[alive], spec["ybar"])
        mu = fam.linkinv(eta[alive])
        z = np.full(df.height, np.nan)
        w = np.full(df.height, np.nan)
        z[alive], w[alive] = fam.working(y[alive], eta[alive], mu)
        from .worker import sidecar_path

        if pw is not None:
            w[alive] *= pw[alive]
            pp = sidecar_path(spec["prior"], sid)
            pl.DataFrame({PW: np.where(alive, pw, np.nan)}).with_columns(pl.all().fill_nan(None)).write_parquet(
                pp.with_suffix(".parquet.tmp"))  # fmt: skip
            pp.with_suffix(".parquet.tmp").replace(pp)
        path = sidecar_path(spec["out"], sid)
        xb = np.where(alive, 0.0, np.nan)  # the start is all "FE part" (no regressor step yet)
        side = pl.DataFrame({Z: z, W: w, ETA: eta, XB: xb}).with_columns(pl.all().fill_nan(None))
        side.write_parquet(path.with_suffix(".parquet.tmp"))
        path.with_suffix(".parquet.tmp").replace(path)
        if not fam.binary and cells:  # the rows' sums: sum pw (y log y - y - lgamma(y + 1))
            f64 = lambda k: df[k].cast(pl.Float64).to_numpy()[alive]
            ya, pa = y[alive], pw[alive]
            out["ll_saturated"] = float((f64(CYL) - pa * ya - f64(CLG)).sum())
            # the rows' deviance less the cell's (y its weighted mean): 2 (sum pw y log y - P y log y)
            out["dev0"] = float(2.0 * (f64(CYL) - pa * _ylogy(ya)).sum())
        elif not fam.binary:  # the saturated Poisson log-likelihood: log_lik = it - deviance / 2
            from scipy.special import gammaln

            ya = y[alive]
            pa = pw[alive] if pw is not None else 1.0
            out["ll_saturated"] = float((pa * (_ylogy(ya) - ya - gammaln(ya + 1.0))).sum())
    out["timing"] = {"total": time.perf_counter() - t0}
    return out


def _cells_sample(sid: int, files: list[str], spec: dict, keep: tuple = ()):
    """fit_glm(cells=True): a shard's rows in the sample (the subset, then no missing or
    non-finite outcome, key or weight, then weight > 0), with `keep` columns carried along and
    `__row`, each row's position in the shard; and the rows read, in the subset, and valid."""
    from .expr import columns as _expr_columns, condition as _condition

    y, keys, wcol, sub = spec["y"], list(spec["keys"]), spec.get("weights"), spec.get("subset")
    need = sorted(set([y, *keys, *([wcol] if wcol else [])]))
    keep = [c for c in keep if c != "__row"]
    read = set(need) | set(keep) | (set(_expr_columns(sub)) if sub else set())
    df = pl.read_parquet(files, columns=sorted(read)).with_row_index("__row")
    n_read = df.height
    if sub:
        df = df.filter(_condition(sub))
    n_sub = df.height
    df = df.select(["__row", *need, *(c for c in keep if c not in need)]).drop_nulls(subset=need)
    num = [c for c in need if df.schema[c].is_float()]
    if num:
        df = df.filter(pl.all_horizontal([pl.col(c).is_finite() for c in num]))
    n_ok = df.height
    if wcol:
        neg = int((df[wcol] < 0).sum())
        if neg:
            raise ValueError(f"weights {wcol!r}: {neg} rows in shard {sid} are negative")
        df = df.filter(pl.col(wcol) > 0)
    return df, (n_read, n_sub, n_ok)


def shard_glm_cells_predict(sid: int, files: list[str], spec: dict) -> dict:
    """fit_glm(cells=True, predict=): each estimation row's prediction is its cell's (the rows
    of a cell share eta); the row's own residual y - mu. Joins the shard's sample rows to the
    cell fit's predictions (spec["cells"], one part a shard, keyed by the cell columns)."""
    t0 = time.perf_counter()
    keys, keep = list(spec["keys"]), list(spec["keep"])
    df, _ = _cells_sample(sid, files, spec, tuple(keep))
    cp = Path(spec["cells"]) / f"part-{sid:05d}.parquet"
    cell = pl.read_parquet(cp).select([*keys, "xb", "d", "eta", "mu"]) if cp.exists() else None
    if cell is None or not df.height:
        j = pl.DataFrame()
    else:
        j = df.join(cell, on=keys, how="inner").sort("__row")
    cols = {}
    if j.height:
        for c in keep:
            cols[c] = j["__row"].cast(pl.UInt32) if c == "__row" else j[c]
        mu = j["mu"].to_numpy()
        cols.update(xb=j["xb"], d=j["d"], eta=j["eta"], mu=j["mu"],
                    resid=j[spec["y"]].cast(pl.Float64).to_numpy() - mu)  # fmt: skip
        out = pl.DataFrame(cols)
    else:
        out = pl.DataFrame({**{c: [] for c in keep}, **{c: pl.Series(c, [], pl.Float64)
                                                       for c in ("xb", "d", "eta", "mu", "resid")}})  # fmt: skip
    path = Path(spec["out"]) / f"part-{sid:05d}.parquet"
    out.write_parquet(path.with_suffix(".parquet.tmp"))
    path.with_suffix(".parquet.tmp").replace(path)
    return {"shard": sid, "n": out.height, "timing": {"total": time.perf_counter() - t0}}


def shard_glm_cells(sid: int, files: list[str], spec: dict) -> dict:
    """fit_glm(cells=True): the shard's rows in the sample as one row per cell, a distinct value
    of spec["keys"] (every FE code, cluster code, regressor and partition column), with the
    weighted mean outcome and the sums of the cell columns (CN ... CLG). Rows in a cell share
    eta, so their IRLS steps are one weighted row's; the sums give back what is not."""
    from scipy.special import gammaln

    t0 = time.perf_counter()
    fam = FAMILIES[spec["family"]]
    y, keys, wcol = spec["y"], list(spec["keys"]), spec.get("weights")
    df, (n_read, n_sub, n_ok) = _cells_sample(sid, files, spec)
    yv = df[y].cast(pl.Float64).to_numpy()
    bad = (yv < 0) | ((yv != np.round(yv)) | (yv > 1) if fam.binary else False)
    if bad.any():
        raise ValueError(
            f"{spec['family']}: outcome {y!r} must be {'0 or 1' if fam.binary else '>= 0'} "
            f"({int(bad.sum())} rows in shard {sid} are not)"
        )
    pw = df[wcol].cast(pl.Float64).to_numpy() if wcol else np.ones(df.height)
    df = df.select(keys).with_columns(
        pl.Series("_y", yv), pl.Series("_pw", pw), pl.Series("_ylogy", pw * _ylogy(yv)),
        pl.Series("_lg", pw * gammaln(yv + 1.0)),
    )  # fmt: skip
    py, p2 = pl.col("_pw") * pl.col("_y"), pl.col("_pw") * pl.col("_pw")
    aggs = [pl.len().alias(CN), pl.col("_y").sum().alias(CSY), pl.col("_pw").sum().alias(CW), py.sum().alias("_py"),
            (p2 * pl.col("_y") ** 2).sum().alias(CS2), (p2 * pl.col("_y")).sum().alias(CS1), p2.sum().alias(CP2),
            pl.col("_ylogy").sum().alias(CYL), pl.col("_lg").sum().alias(CLG)]  # fmt: skip
    g = df.group_by(keys, maintain_order=True).agg(aggs) if keys else df.select(aggs)
    g = g.with_columns((pl.col("_py") / pl.col(CW)).alias(y)).drop("_py")
    g = g.with_columns(pl.col(CN).cast(pl.Int64))
    path = Path(spec["out"]) / f"part-{sid:06d}.parquet"
    g.write_parquet(path.with_suffix(".parquet.tmp"))
    path.with_suffix(".parquet.tmp").replace(path)
    return {"shard": sid, "cells": g.height, "rows": df.height, "read": n_read, "subset": n_read - n_sub,
            "missing": n_sub - n_ok, "zero_weights": n_ok - df.height,
            "timing": {"total": time.perf_counter() - t0}}  # fmt: skip


def _cells_dataset(ds, res: dict, root: Path, keys: list, y: str):
    """The cell data (shard_glm_cells' files under root/data) as a prepared dataset: the
    parent's FEs, clusters and partition, one shard a parent shard."""
    from .prep import META, Dataset

    meta = dict(ds.meta)
    shards = [dict(s, files=[f"data/part-{s['id']:06d}.parquet"], rows=res[s["id"]]["cells"]) for s in ds.shards]
    meta.update(
        shards=shards,
        n_rows=sum(r["cells"] for r in res.values()),
        columns=list(dict.fromkeys([*keys, y, CN, CSY, CW, CS2, CS1, CP2, CYL, CLG])),
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        glm_cells={
            "parent": str(Path(ds.root).resolve()),
            "parent_meta_sha256": hashlib.sha256((Path(ds.root) / META).read_bytes()).hexdigest(),
            "rows": sum(r["rows"] for r in res.values()),
        },
    )
    meta.pop("partition_plan", None)
    (root / (META + ".tmp")).write_text(json.dumps(meta, indent=1, default=str))
    os.replace(root / (META + ".tmp"), root / META)
    return Dataset.open(root)


def _bad_groups(S, C, binary: bool, singletons: bool):
    """FE groups to drop, from their outcome sums S and row counts C: an outcome that never
    varies (Poisson: all 0; binary: all 0 or all 1), and with `singletons` a group of one row."""
    bad = (S <= 0) | ((S >= C) if binary else False)
    if singletons:
        bad |= C == 1
    return bad


def _separate_local(ids: dict, y, alive, local: list, binary: bool, singletons: bool, cnt=None, sy=None) -> dict:
    """The separation loop, run to convergence within one shard over the FEs nested in the
    partition (`local`): each of their groups has all its rows in this shard, so this is the
    same as the coordinator's loop over those FEs. Updates `alive` in place; returns each local
    FE's dropped levels (int64). Dropping is monotone (a group bad on some rows stays bad on
    fewer), so the order does not matter and the result is the same fixed point.

    BACI BYZ p1 (786,687,380 rows, 158 shards, every FE nested): 10-14 passes of ~25-30 s each in
    the coordinator, which gathered every shard's levels (~70M) and np.unique'd them. On cells
    (fit_glm cells=True) `cnt` and `sy` are each cell's rows and their sum of y."""
    rows = np.flatnonzero(alive)
    yy = (sy if sy is not None else y)[rows]
    cc = cnt[rows] if cnt is not None else None
    keep = np.ones(len(rows), bool)
    lvs, invs, dead = {}, {}, {}
    for c in local:
        lvs[c], invs[c] = np.unique(ids[c][rows], return_inverse=True)
        dead[c] = np.zeros(len(lvs[c]), bool)
    changed = True
    while changed:
        changed = False
        for c in local:
            inv = invs[c][keep]
            L = len(lvs[c])
            S = np.bincount(inv, weights=yy[keep], minlength=L)
            C = np.bincount(inv, weights=None if cc is None else cc[keep], minlength=L)
            bad = _bad_groups(S, C, binary, singletons) & (C > 0)
            if bad.any():
                dead[c] |= bad
                keep &= ~bad[invs[c]]
                changed = True
    alive[rows[~keep]] = False
    return {c: lvs[c][dead[c]] for c in local}


def _lp_separated(ids: dict, y, alive, fes: list) -> np.ndarray:
    """Rows separated by a combination of the FEs `fes` (Correia, Guimaraes & Zylkin 2019), for
    rows `alive` whose FE groups all lie in this shard: z = D g with z = 0 on rows with y > 0
    and z >= 0 on rows with y = 0 (D: the FE dummies); a row with z > 0 has mean 0 at the MLE.
    Certificates form a cone, so maximising sum(min(z, 1)) over the zeros finds their union.
    One LP (HiGHS) per connected component of the FE graph. Poisson only: for a binary
    outcome the y = 1 side needs the mirror certificate, not done here. Returns a row mask."""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    from scipy.sparse.csgraph import connected_components

    out = np.zeros(len(y), bool)
    rows = np.flatnonzero(alive)
    if not len(rows) or not fes:
        return out
    codes, off = [], 0
    for c in fes:
        _, inv = np.unique(ids[c][rows], return_inverse=True)
        codes.append(inv + off)
        off += int(inv.max()) + 1
    # levels joined by sharing a row: each row links its first FE's level to the others'
    a = np.concatenate([codes[0]] * (len(codes) - 1)) if len(codes) > 1 else codes[0]
    b = np.concatenate(codes[1:]) if len(codes) > 1 else codes[0]
    g = sp.csr_matrix((np.ones(len(a)), (a, b)), shape=(off, off))
    _, comp = connected_components(g, directed=False)
    rc = comp[codes[0]]
    yy = y[rows]
    order = np.argsort(rc, kind="stable")
    bounds_ = np.flatnonzero(np.diff(rc[order])) + 1
    for part in np.split(order, bounds_):
        zero = yy[part] <= 0
        if not zero.any() or zero.all():
            continue
        n = len(part)
        cols = np.concatenate([cd[part] for cd in codes])
        uc, cinv = np.unique(cols, return_inverse=True)
        ri = np.tile(np.arange(n), len(codes))
        D = sp.csr_matrix((np.ones(len(ri)), (ri, cinv)), shape=(n, len(uc)))
        k, zr, pr = D.shape[1], np.flatnonzero(zero), np.flatnonzero(~zero)
        nz = len(zr)
        DZ = D[zr]
        A_ub = sp.vstack([sp.hstack([-DZ, sp.identity(nz)]), sp.hstack([-DZ, sp.csr_matrix((nz, nz))])])
        A_ub = A_ub.tocsr()
        A_eq = sp.hstack([D[pr], sp.csr_matrix((len(pr), nz))]).tocsr()
        res = None
        for method in ("highs", "highs-ds", "highs-ipm"):  # one method can fail on a component
            res = linprog(
                np.r_[np.zeros(k), -np.ones(nz)], A_ub=A_ub, b_ub=np.zeros(2 * nz), A_eq=A_eq,
                b_eq=np.zeros(len(pr)), bounds=[(None, None)] * k + [(0, 1)] * nz, method=method,
            )  # fmt: skip
            if res.status == 0:
                break
        if res.status != 0:
            log.warning("fit_glm: separation LP failed on a component of %d rows (%s); its rows are kept",
                        n, res.message)  # fmt: skip
            continue
        out[rows[part[zr[res.x[k:] > 1e-6]]]] = True
    return out


def shard_glm_halve(sid: int, files: list[str], spec: dict) -> dict:
    """Step halving: eta = (eta_prev + eta_new) / 2 on the rows the new step covers, from the
    sidecars in spec["prev"] (the step's input) and spec["cur"] (its output, rewritten here
    with the halved z, w, eta and the shard's deviance at the halved mean)."""
    from .worker import sidecar_path

    t0 = time.perf_counter()
    fam = FAMILIES[spec["family"]]
    cur_p = sidecar_path(spec["cur"], sid)
    cur = pl.read_parquet(cur_p)
    prev = pl.read_parquet(sidecar_path(spec["prev"], sid), columns=[ETA, XB])
    y = pl.read_parquet(files, columns=[spec["y"]])[spec["y"]].cast(pl.Float64).to_numpy()
    if not (cur.height == prev.height == len(y)):
        raise RuntimeError(
            f"shard {sid}: sidecars and shard differ in rows ({cur.height}, {prev.height}, {len(y)})"
        )
    en, ep = _f64(cur[ETA]), _f64(prev[ETA])
    xn, xp = _f64(cur[XB]), _f64(prev[XB])
    on = np.isfinite(en)
    both = on & np.isfinite(ep)
    eta = np.full(len(y), np.nan)
    eta[on] = np.where(both[on], 0.5 * (ep[on] + en[on]), en[on])
    eta[on] = np.clip(eta[on], *fam.eta_bounds)
    xb = np.where(both, 0.5 * (xp + xn), xn)  # eta's regressor part, halved with it
    mu = fam.linkinv(eta[on])
    z, w = np.full(len(y), np.nan), np.full(len(y), np.nan)
    z[on], w[on] = fam.working(y[on], eta[on], mu)
    pw = _prior(spec, sid, len(y))
    pon = pw[on] if pw is not None else 1.0
    w[on] *= pon
    if spec.get("diag"):
        _halve_diag(spec, sid, y, ep, en, fam)
    side = pl.DataFrame({Z: z, W: w, ETA: eta, XB: xb}).with_columns(pl.all().fill_nan(None))
    side.write_parquet(cur_p.with_suffix(".parquet.tmp"))
    cur_p.with_suffix(".parquet.tmp").replace(cur_p)
    stats = {"deviance": float((pon * fam.deviance(y[on], mu)).sum()), "n": int(on.sum())}
    stats["sum_y"] = float(y[on].sum())
    stats["max_abs_eta"] = float(np.abs(eta[on]).max(initial=0.0))
    (Path(spec["cur"]) / f"glm-{sid:05d}.json").write_text(json.dumps(stats))
    return {"shard": sid, "n": stats["n"], "timing": {"total": time.perf_counter() - t0}}


def _f64(s: pl.Series) -> np.ndarray:
    return s.cast(pl.Float64).fill_null(np.nan).to_numpy()


# shortened blocks a shard records per step (largest full-step deviance rise first)
BLOCK_RECORD_MAX = 2_000


def shard_glm_block_halve(sid: int, files: list[str], spec: dict) -> dict:
    """Step control per block, for a rejected IRLS step when every FE is nested in the
    partition: a block (one value of the partition key) shares no FE level with any other, so
    with the step's regressor part xb kept for every row, each block's FE part can move by its
    own fraction s of the step and the result is still one point of the model (one coefficient
    vector, per-block FE values):

        eta = xb_new + d_prev + s_b (d_new - d_prev),   d = eta - xb (the FE part)

    s_b = 1 if the block's deviance did not rise, else the largest of 1/2, ..., 2^-BLOCK_HALVINGS
    that brings it back to its previous deviance. Failing those, s_b is the fraction, among
    2^h / max|step| for h = BLOCK_SCALED[0], ..., BLOCK_SCALED[1], with the lowest deviance below
    the previous one, else the s (0 included) with the lowest deviance. Rows whose previous eta
    is missing keep the full step.

    The scaled fractions are for steps with a huge entry: rows at the Poisson mean's floor
    (eta < -36, w = eps) get z - eta = (y - mu) / eps, and the FE levels they carry move by up to
    1e7 or more. Every fraction down to 2^-12 then overflows, the block takes s = 0, and since
    that leaves its eta as it was, the next step is the same one: the block is stuck for good
    (BYZ jackknife d1 B x B, 37264370: product 890130 at s = 0 from iteration 6 to 24, deviance
    7.86e8, the whole 3.7% by which that fit ended above 9954c4d's). Rewrites spec["cur"] as
    shard_glm_halve does; the coordinator still halves the whole step if the total rose."""
    from .worker import sidecar_path

    t0 = time.perf_counter()
    fam = FAMILIES[spec["family"]]
    cur_p = sidecar_path(spec["cur"], sid)
    cur = pl.read_parquet(cur_p)
    prev = pl.read_parquet(sidecar_path(spec["prev"], sid), columns=[ETA, XB])
    raw = pl.read_parquet(files, columns=sorted({spec["y"], *spec["blocks"]}))
    y = raw[spec["y"]].cast(pl.Float64).to_numpy()
    if not (cur.height == prev.height == len(y)):
        raise RuntimeError(
            f"shard {sid}: sidecars and shard differ in rows ({cur.height}, {prev.height}, {len(y)})"
        )
    en, ep, xn, xp = _f64(cur[ETA]), _f64(prev[ETA]), _f64(cur[XB]), _f64(prev[XB])
    on = np.isfinite(en)
    both = on & np.isfinite(ep) & np.isfinite(xn) & np.isfinite(xp)
    idx = np.flatnonzero(both)
    keys = raw.select(pl.struct(spec["blocks"]).hash(seed=0)).to_series().to_numpy()[idx]
    _, blk = np.unique(keys, return_inverse=True)  # a hash collision only merges two blocks
    nb = int(blk.max(initial=-1)) + 1
    base = xn[idx] + (ep[idx] - xp[idx])  # the new coefficients with the previous FE part
    step = (en[idx] - xn[idx]) - (ep[idx] - xp[idx])
    yb = y[idx]
    pw = _prior(spec, sid, len(y))
    pb = pw[idx] if pw is not None else 1.0

    def block_dev(e):
        d = pb * fam.deviance(yb, fam.linkinv(np.clip(e, *fam.eta_bounds)))
        return np.bincount(blk, weights=np.where(np.isfinite(d), d, np.inf), minlength=nb)

    with np.errstate(over="ignore", invalid="ignore"):
        ref = block_dev(ep[idx])  # each block's deviance before the step
        fracs = [1.0] + [0.5**h for h in range(1, BLOCK_HALVINGS + 1)] + [0.0]
        devs = np.vstack([block_dev(base + s * step) for s in fracs])  # (fracs, blocks)
    ok = devs <= ref * (1 + 1e-12) + 1e-12
    pick = np.where(ok.any(axis=0), ok.argmax(axis=0), np.nanargmin(np.where(np.isfinite(devs), devs, np.inf), axis=0))
    s = np.asarray(fracs)[pick]
    best = devs[pick, np.arange(nb)]
    stuck = (s == 0) | ~ok.any(axis=0)  # no fraction > 0 of the ladder keeps the block's deviance down
    n_scaled = 0
    if stuck.any():
        sub = np.flatnonzero(stuck[blk])
        big = np.zeros(nb)
        np.maximum.at(big, blk[sub], np.abs(step[sub]))
        cand = stuck & (big > 0) & np.isfinite(big)
        bs, ss, scaled = blk[sub], step[sub], np.zeros(nb, bool)
        for h in range(BLOCK_SCALED[0], BLOCK_SCALED[1] - 1, -1):
            sh = np.where(cand, np.ldexp(1.0, h) / np.where(cand, big, 1.0), 0.0)
            sh = np.where(sh < fracs[BLOCK_HALVINGS], sh, 0.0)  # only fractions below the ladder's
            if not sh.any():
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                d = fam.deviance(yb[sub], fam.linkinv(np.clip(base[sub] + sh[bs] * ss, *fam.eta_bounds)))
                d = d * (pb[sub] if pw is not None else 1.0)
            dv = np.bincount(bs, weights=np.where(np.isfinite(d), d, np.inf), minlength=nb)
            better = (sh > 0) & (dv < ref) & (dv < best)
            s, best, scaled = np.where(better, sh, s), np.where(better, dv, best), scaled | better
        n_scaled = int(scaled.sum())
    eta = en.copy()
    eta[idx] = np.clip(base + s[blk] * step, *fam.eta_bounds)
    mu = fam.linkinv(eta[on])
    z, w = np.full(len(y), np.nan), np.full(len(y), np.nan)
    z[on], w[on] = fam.working(y[on], eta[on], mu)
    pon = pw[on] if pw is not None else 1.0
    w[on] *= pon
    side = pl.DataFrame({Z: z, W: w, ETA: eta, XB: xn}).with_columns(pl.all().fill_nan(None))
    side.write_parquet(cur_p.with_suffix(".parquet.tmp"))
    cur_p.with_suffix(".parquet.tmp").replace(cur_p)
    stats = {"deviance": float((pon * fam.deviance(y[on], mu)).sum()), "n": int(on.sum())}
    stats["sum_y"] = float(y[on].sum())
    stats["max_abs_eta"] = float(np.abs(eta[on]).max(initial=0.0))
    stats["blocks"], stats["blocks_halved"] = nb, int((s < 1).sum())
    stats["blocks_zero"] = int((s == 0).sum())
    stats["blocks_scaled"] = n_scaled
    # which blocks (their partition key) and by how much: fit_glm's glm_path.json lists them
    # (BYZ jackknife 37198478: 6-9 products at a 1e26-1e224 full-step deviance, then 200-2,000
    # a step, and no record of which)
    short = np.flatnonzero(s < 1)
    if len(short):
        order = short[np.argsort(-(devs[0][short] - ref[short]), kind="stable")][:BLOCK_RECORD_MAX]
        _, first = np.unique(blk, return_index=True)
        keyvals = raw[spec["blocks"]][idx[first[order]]].to_dicts()

        def num(v):
            return float(v) if np.isfinite(v) else None

        stats["halved"] = [dict(kv, s=float(s[b]), dev_before=num(ref[b]), dev_full=num(devs[0][b]))
                           for kv, b in zip(keyvals, order)]
    (Path(spec["cur"]) / f"glm-{sid:05d}.json").write_text(json.dumps(stats))
    return {"shard": sid, "n": stats["n"], "timing": {"total": time.perf_counter() - t0}}


_BLOCK_STATS = ("s", "dev_before", "dev_full")


def _block_name(h: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in h.items() if k not in _BLOCK_STATS)


def _frozen_blocks(coef_path: list) -> list:
    """The blocks that took no FE step (s = 0) in each of the last _BETA_STREAK iterations, as
    their last record in coef_path (partition key, s, dev_before, dev_full), largest deviance
    first. Such a block is where it was then: a fit can stop with it short of its optimum
    (37264370, product 890130 at 7.86e8 from iteration 6), and "converged" does not show it."""
    if len(coef_path) < _BETA_STREAK:
        return []
    last = coef_path[-_BETA_STREAK:]

    def zero(p):
        return {_block_name(h): h for h in p.get("blocks") or [] if h["s"] == 0}

    keys = set(zero(last[0]))
    for p in last[1:]:
        keys &= set(zero(p))
    now = zero(last[-1])
    return sorted((now[k] for k in keys), key=lambda h: -(h["dev_before"] or 0.0))


def _halve_diag(spec, sid, y, ep, en, fam, top=200):
    """Diagnostics (DFEOLS_GLM_DIAG=<dir>): the rows behind a rejected step, i.e. those whose
    eta reached the upper bound and the `top` largest deviance increases, with their shard row
    position (to join back to the shard for the FE ids), y, eta before and after the step, and
    the prior working weight."""
    from .worker import sidecar_path

    both = np.isfinite(ep) & np.isfinite(en)
    idx = np.flatnonzero(both)
    dp = fam.deviance(y[idx], fam.linkinv(ep[idx]))
    dn = fam.deviance(y[idx], fam.linkinv(np.clip(en[idx], *fam.eta_bounds)))
    inc = dn - dp
    pick = set(idx[(en[idx] >= fam.eta_bounds[1] - 1e-9) | (np.abs(en[idx] - ep[idx]) > 20)].tolist())
    pick |= set(idx[np.argsort(-inc)[:top]].tolist())
    rows = np.array(sorted(pick), dtype=np.int64)
    pos = np.searchsorted(idx, rows)
    w_prev = pl.read_parquet(sidecar_path(spec["prev"], sid), columns=[W])[W].cast(pl.Float64).to_numpy()
    out = pl.DataFrame({"shard": np.full(len(rows), sid), "row": rows, "y": y[rows],
                        "eta_prev": ep[rows], "eta_new": en[rows], "w_prev": w_prev[rows],
                        "dev_prev": dp[pos], "dev_new": dn[pos]})  # fmt: skip
    d = Path(spec["diag"])
    d.mkdir(parents=True, exist_ok=True)
    out.write_parquet(d / f"{spec['tag']}-{sid:05d}.parquet")
    tot = {"shard": sid, "tag": spec["tag"], "n": int(both.sum()), "dev_prev": float(dp.sum()),
           "dev_new": float(dn.sum()), "n_at_cap": int((en[idx] >= fam.eta_bounds[1] - 1e-9).sum()),
           "n_step_gt20": int((np.abs(en[idx] - ep[idx]) > 20).sum()),
           "max_eta_step": float(np.abs(en[idx] - ep[idx]).max(initial=0.0))}  # fmt: skip
    (d / f"{spec['tag']}-{sid:05d}.json").write_text(json.dumps(tot))
    if (tot["n_at_cap"] or tot["n_step_gt20"]) and spec["tag"].endswith("_h1"):  # the step's input, to redo its demeaning offline
        shutil.copyfile(sidecar_path(spec["prev"], sid), d / f"{spec['tag']}-{sid:05d}-input.parquet")


class _IterationLines(logging.Filter):
    """While on, drops the INFO lines an IRLS step's fit narrates (its header, plan, CG and
    collinearity notes: modules in _NARRATORS), and with `rows` its progress rows too: fit_glm
    gives each iteration a table row of its own (OSCER 36487273: 22 iterations, 3,000 lines;
    BYZ 37164698 repeated iteration 1's header in each of five fits). Iteration 1 keeps its
    progress rows (its pass can take an hour). Warnings pass, and so do the executor's and
    cluster's lines; fit_glm's own lines are dfeols.glm's, which a filter on the "dfeols"
    logger does not see."""

    _NARRATORS = frozenset({"estimate", "crossing", "cells", "planner", "fixef", "worker", "demean"})

    def __init__(self, label: str):
        super().__init__()
        self.label = label
        self.rows = False

    def filter(self, record):
        if record.levelno >= logging.WARNING:
            return True
        run = getattr(record, "dfeols_run", None)
        if run is not None:  # a progress row or header
            return not (self.rows and str(run).startswith(f"{self.label}:it"))
        return record.module not in self._NARRATORS

    def on(self, active: bool = True, rows: bool = True):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            lg = logging.getLogger("dfeols")
            self.rows = rows
            if active:
                lg.addFilter(self)
            try:
                yield
            finally:
                lg.removeFilter(self)

        return ctx()


LAST = "glm_last.json"  # the last run of this model in its workdir: what the next plan quotes


def _ir_separation(ds, executor, prog, spec_of, base_spec, zf_rhs, y, wd, label, fit_kw):
    """Rows separated by any combination of the regressors and FEs, by the iterative rectifier
    (Correia, Guimaraes & Zylkin, arXiv:1903.01633, section 3.3): u = -1 on y = 0 rows and 0 on
    y > 0, weights 1 and IR_K; repeat a weighted dfeols fit of u on the model's regressors and
    FEs, u^ its fitted values, and u = min(u^, 0) on the y = 0 rows (|u^| < IR_EPS taken as 0),
    until u^ <= 0 everywhere; the rows with u^ < 0 are separated, all others are not.

    The paper's weighting method needs K > N0 / eps^2 to hold u^ at 0 on y > 0 rows; a K that
    large leaves the y = 0 rows, which decide everything, solved only to sqrt(K) x the FE
    tolerance (in memory, K = 1e12 at 87k rows found none of 10 separated rows). So K stays
    moderate and the leak is removed by deferred correction (Van Loan): while max |u^| on y > 0
    exceeds IR_MARGIN x IR_EPS, the next fit's targets there are u - u^. Each step is one fit
    (two passes); each shard writes both candidate next columns (worker._write_ir_step) and the
    leak decides which the next step reads. Returns ({shard: raw row positions}, steps)."""
    from .estimate import fit

    dirs = [wd / "ir0", wd / "ir1"]
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    _run(executor, shard_glm_init, ds, lambda sid: spec_of(sid, dict(base_spec, mode="irwrite", out=str(dirs[0]),
                                                                     ir_k=IR_K)),
         prog, "ir_init", "rectifier: working columns")  # fmt: skip
    kw = {k: v for k, v in fit_kw.items() if k not in ("fe_tol", "iter_tol")}
    hush = _IterationLines(label)
    cur, corr, prev_sep = IR_UC, 0, None
    for step in range(1, IR_MAXSTEPS + 1):
        read, write = dirs[(step - 1) % 2], dirs[step % 2]
        for old in list(write.glob("glm-*.json")) + list(write.glob("ir-*.npy")):
            old.unlink()
        with hush.on(rows=step > 1):
            fit(
                ds, f"{cur} ~{zf_rhs}", weights=IR_W, executor=executor, workdir=wd / "irfit", record=False,
                predict=wd / "irpred", predict_keep=[y], label=f"{label}:itir{step}", fe_tol=1e-12, iter_tol=1e-11,
                _glm={"cols": (cur, IR_W), "read": read, "write": write, "family": "ir", "y": y, "warm": False,
                      "plan": step == 1, "ir": {"eps": IR_EPS, "tau": IR_TAU, "delta": IR_DELTA}}, **kw,
            )  # fmt: skip
        st = [json.loads(p.read_text()) for p in write.glob("glm-*.json")]
        leak = max((x["leak"] for x in st), default=0.0)
        n_pos, n_sep = sum(x["n_pos"] for x in st), sum(x["n_sep"] for x in st)
        n_und, fix = sum(x["n_und"] for x in st), max((x["fix"] for x in st), default=0.0)
        log.debug("fit_glm %s: rectifier step %d: leak %.1e, %d rows separated, %d undecided, %d positive",
                  label, step, leak, n_sep, n_und, n_pos)  # fmt: skip
        if leak > IR_MARGIN * IR_EPS:
            corr += 1
            if corr > IR_MAXCORR:
                raise RuntimeError(
                    f"fit_glm {label}: separation='ir': the fitted values on y > 0 rows stayed at {leak:.1e} "
                    f"(need {IR_MARGIN * IR_EPS:.0e}) after {IR_MAXCORR} corrections"
                )
            cur = IR_UC
            continue
        corr = 0
        decided = n_pos == 0 and n_und == 0 and n_sep == prev_sep
        prev_sep = n_sep
        if decided or fix < IR_EPS:
            found = {int(p.stem.split("-")[1]): np.load(p) for p in write.glob("ir-*.npy")}
            shutil.rmtree(wd / "irpred", ignore_errors=True)
            return found, step
        cur = IR_UR
    raise RuntimeError(
        f"fit_glm {label}: separation='ir' did not settle in {IR_MAXSTEPS} steps ({n_sep:,} rows separated, "
        f"{n_und + n_pos:,} undecided); the rectifier converges slowly on some data (BACI chain 3: "
        "still undecided after 400 steps), so use separation='lp' where every FE is nested"
    )


def _run(executor, fn, ds, args_of, prog, name, title, *, more=False, note=None):
    """One pass over the shards as stage `name` of `prog` (one Progress for the GLM's own
    passes, so its rows follow on from each other: a Progress a pass printed only the pass's
    first status, '0/158 calibrating', and a header each time). `note(res)` goes on the pass's
    last row."""
    rows = {s["id"]: max(s["rows"], 1) for s in ds.shards}

    def args(sid):  # args_of gives the task's spec, or (spec, more args)
        a = args_of(sid)
        return a if isinstance(a, tuple) else (a,)

    prog.add_stage(name, rows, title=title)
    prog.more = more
    prog.start(name)
    res = {}
    tasks = [(s["id"], rows[s["id"]], (s["id"], ds.shard_paths(s), *args(s["id"]))) for s in ds.shards]
    executor.run(fn, tasks, lambda tid, r: res.__setitem__(tid, r), prog, name)
    if note is not None:
        prog.note = note(res)
    prog.finish(name)
    prog.note = ""
    return res


_ITER_HEADER = "%4s  %16s  %8s  %10s  %8s  %s" % ("iter", "deviance", "change", "coef moved", "time", "step")
_SEP_HINT_SAID = [False]
_PLANS_SAID: dict[str, str] = {}  # a plan's text without the last-run hints -> the first fit's label


def _plan(label, family, fam, y, fes, ds, executor, tol, maxiter, separation, drop_singletons, last,
          local=False, all_local=False) -> str:
    """The plan under fit_glm's banner, one short bullet a step (Ted 2026-12-22: less prose);
    a later fit of the same model in this process says 'plan: as for <label>' instead
    (BYZ 37164698 printed the same five bullets for each of five fits)."""
    from .progress import fmt_td, plan_text

    items: list = []
    if separation:
        never = "y = 0 throughout" if not fam.binary else "y constant"
        t = f"separation: drop FE groups with {never}" + (" and singletons" if drop_singletons else "")
        if all_local:
            t += ", one pass (FEs nested in the shards)"
            if separation == "lp":
                t += ", then an LP per component for FE combinations"
        else:
            t += ", passes until none is dropped"
        items.append(t)
    items.append(f"IRLS: until the deviance changes < {tol:g} (at most {maxiter} iterations), one row each")
    items.append("a step that raises the deviance is shortened (FE blocks, then halving)")
    key = plan_text("", items)
    if key in _PLANS_SAID and _PLANS_SAID[key] != label:
        return f"plan: as for {_PLANS_SAID[key]}"
    _PLANS_SAID.setdefault(key, label)
    if last and last.get("iterations"):
        each = f", {fmt_td(last['seconds'] / last['iterations'])} each" if last.get("seconds") else ""
        items.append(f"last run: {last['iterations']} iterations{each}"
                     + (f", {fmt_td(last['seconds'])} in all" if last.get("seconds") else ""))
    return plan_text("", items)


# ---------------------------------------------------------------------------- driver
@holds_pool(open_ended=True)
def fit_glm(
    ds,
    formula: str,
    family: str = "poisson",
    *,
    cluster=None,
    vcov=None,
    executor=None,
    workdir=None,
    tol: float = 1e-8,
    maxiter: int = 50,
    beta_tol: float | None = 1e-5,
    separation: bool | str = True,
    keep_sidecars: bool = False,
    halving: str = "auto",
    adaptive_tol: bool | str = "auto",
    fixef: bool | str | os.PathLike = False,
    record: bool | str | os.PathLike = True,
    publication: dict | None = None,
    redact: bool = False,
    record_level: int | None = None,
    purpose: str | list[str] | None = None,
    **fit_kw,
):
    """Fit a Poisson or binary cloglog model with high-dimensional FEs, by IRLS.

    Each iteration is a weighted dfeols `fit` of the working response, so every FE path and
    executor works unchanged. Before the first, rows in FE groups whose outcome never varies
    are dropped (separation), as ppmlhdfe and fixest do. Standard errors equal pyfixest's
    `fepois`.

    Parameters
    ----------
    ds : Dataset or str
        The prepared dataset, or its shard directory.
    formula : str
        As in `fit`, e.g. `"y ~ x1 + x2 | fe1 + fe2"`.
    family : {"poisson", "cloglog"}, default "poisson"
        Poisson with a log link, or binary with a complementary log-log link.
    cluster, vcov : optional
        As in `fit`.
    executor : optional
        As in `fit`.
    workdir : str or path, optional
        Folder for the iterations' fits and working columns. fit_glm writes `glm_path.json`
        there after every iteration: deviance, change, b and how far it moved, the step taken,
        and with block halving the blocks shortened (their partition key, the fraction kept,
        and the block's deviance before and with the full step; the worst BLOCK_RECORD_MAX).
    tol : float, default 1e-8
        Converged when the deviance changes by less than this, relative to 0.1 + deviance.
    maxiter : int, default 50
        Most IRLS iterations; a warning is logged if it has not converged.
    beta_tol : float or None, default 1e-5
        Also converged when, for 3 full IRLS steps in a row, no coefficient moves by more than
        beta_tol * (1 + |b|) and the deviance changes by less than max(100 * tol, 1e-6). This
        ends fits whose deviance keeps creeping down while b has settled: slow convergence of the
        FE part, or rows separated by a combination of FEs that the all-zero-group check misses
        (their FEs run to -inf; separation="lp" drops them). On BACI the stopped b was within
        1e-6 (relative) of the deviance-converged one. Logged as information after the exact
        check, as a warning naming that check otherwise. The scale is the
        demeaning's: with fe_tol 1e-6, a converged fit's coefficients still move by 1e-6 to 1e-5
        a step (BACI, 2026-12-07). `options["glm"]["stopped_by"]` is "deviance" or
        "coefficients". None: the deviance rule only.
    separation : {True, "lp", "ir", "auto", False}, default True
        True: drop FE groups whose outcome never varies (and singleton groups) before fitting,
        as fixest and pyfixest do. "lp" (Poisson, every FE nested in the partition) also drops
        rows separated by a combination of FEs, which no single group shows, by an exact linear
        program per connected component of the FE graph (Correia, Guimaraes & Zylkin 2019), so N
        and the deviance are those of the MLE; b is the same. It costs one pass with an LP per
        component, and its time grows about as rows^2.5 per component (BACI products: 19k rows
        21 s, 50k rows 400 s), so it suits small components (BACI RTA pairs, 8.35M rows in 837
        chains: 13 min at 6 workers), not product-level panels. "auto": "lp" where it applies,
        else True. "ir" (Poisson, any FEs): after the group check, the iterative rectifier
        (Correia, Guimaraes & Zylkin, arXiv:1903.01633; ppmlhdfe's `sep(ir)`) finds every row
        separated by any combination of the regressors and FEs, a regressor that is nonzero
        only on some y = 0 rows included, which neither the group check nor the LP sees. Each
        step is one weighted dfeols fit (two passes). It can need hundreds of steps, and on
        some data many more (BACI chain 3, 6k rows: not settled after 400), when it raises
        rather than return a partial answer; with every FE nested, "lp" is the faster exact
        check. The group check runs again on what is left. False: no check. `options["glm"]["separation"]` is
        the mode used; `["lp_separated_rows"]` and `["ir_separated_rows"]` count their rows.
    keep_sidecars : bool, default False
        Keep the per-shard working-column files after the fit.
    halving : {"auto", "block", "global"}, default "auto"
        Step control for an IRLS step that raises the deviance. "global" halves the whole
        step (fixest, ppmlhdfe). "block", possible when every FE is nested in the partition,
        first shrinks the FE part of the step only in the partition blocks (e.g. products)
        whose deviance rose, keeping the new coefficients, and halves the whole step only if
        the total still rose; the other blocks keep their full step. Same estimate at
        convergence, fewer iterations when many blocks share one coefficient. "auto": block
        where possible.
    fixef : bool or path, default False
        Estimate every FE's value per level, as fixest's `fixef()` on `fepois`/`feglm`: `True`
        writes one Parquet file per FE to `<workdir>/fixef/`, a path writes there (replaced).
        As in `fit(fixef=...)`: same columns and normalisation, `Result.fixef_table(fe)`,
        crossing FEs also in `Result.fixef`. Levels dropped as separated have no value. One
        more fit, of the converged linear predictor's FE part `eta - x'b` on the FEs alone.
    record : bool or path, default True
        Write the estimation record (profiles glm/0.1, inference/0.1, dfeols/0.1): True to
        `<workdir>/result.estrec.json`, a path there, False none. It has the family and link,
        deviance, log-likelihood, rows dropped as separated, and the IRLS convergence.
    publication, redact, record_level, purpose : optional
        As in `fit`, for the record.
    adaptive_tol : {"auto", True, False}, default "auto"
        Solve the early IRLS steps' FE problems loosely, as ppmlhdfe and fereg do: a step's
        `fe_tol` and `iter_tol` are max(target, min(1e-4, 1e-4 x the last relative deviance
        change)), the targets being the values given (or `fit`'s defaults). The stopping rules
        count only steps solved at the targets whose weights came from such a step, so the
        standard errors come from a fit as strict as without it. It pays only where the FE solve
        dominates a step: crossing FEs by CG with a pass over the shards per step (600k rows:
        921 s -> 555 s); elsewhere the extra IRLS steps cost more than the looser solves save
        (nested FEs 63 -> 73 s, CG in level space 19 -> 25 s). "auto" solves the first step
        loosely and keeps on only if its crossing-FE CG ran with a pass per step.
    **fit_kw
        Other `fit` options (`fe_tol`, `crossing_fe`, ...). `weights=` names a column of prior
        weights, as fixest's `weights =`: they multiply each row's working weight and its
        deviance (the log-likelihood is the weighted sum of the rows'), so whole-number weights
        give the coefficients and deviance of each row repeated that many times. Rows with
        weight 0 are left out; a negative weight is an error. `predict=<folder>` writes each
        estimation row's `xb`, `d` (the FE part, eta - xb), `eta`, `mu` (fixest's `predict()`)
        and `resid` (y - mu) there, one `part-NNNNN.parquet` per shard, with the
        `predict_keep=` columns (`"__row"`: the row's position in its shard), as `fit`'s.
        `cells=True` first collapses the sample to one row per cell, a distinct value of every
        FE, cluster and regressor (one pass), and fits the cells with their rows' prior weight
        and mean outcome. Separation, singletons, N, the df, HC1, the deviance and the
        log-likelihood count the cells' rows, so the fit is the rows' fit; it pays when the
        regressors are discrete (dummies, `i()` terms). `predict=` gives each row its cell's
        prediction and its own y - mu (one more pass over the rows).

    Returns
    -------
    Result
        The converged fit, with `options["glm"]` holding the family, iterations, deviance,
        convergence and the rows dropped as separated.
    """
    from .estimate import fit
    from .executors import SerialExecutor
    from .prep import Dataset

    if family not in FAMILIES:
        raise ValueError(f"family must be one of {sorted(FAMILIES)}, got {family!r}")
    fam = FAMILIES[family]
    if not isinstance(ds, Dataset):
        ds = Dataset.open(ds)
    executor = executor or SerialExecutor()
    prior = fit_kw.pop("weights", None)
    if prior is not None and prior not in ds.columns:
        raise KeyError(f"fit_glm: weights {prior!r} is not a column of the prepared data")
    predict, predict_keep = fit_kw.pop("predict", None), tuple(fit_kw.pop("predict_keep", ()) or ())
    if predict is None and predict_keep:
        raise ValueError("predict_keep= goes with predict=")
    miss = [c for c in predict_keep if c not in ds.columns and c != "__row"]
    if miss:
        raise KeyError(f"predict_keep: not in the dataset: {miss}")
    cells = bool(fit_kw.pop("cells", False))
    on_cells = bool(fit_kw.pop("_cells", False))  # this fit is on fit_glm(cells=True)'s cell data
    f = parse(formula)
    if f.iv or len(f.depvars) != 1:
        raise ValueError("fit_glm takes one outcome and no IV part")
    if any(t.slopes for t in f.fe_terms):
        raise NotImplementedError("fit_glm does not take varying slopes (fe[x]) yet")
    y = f.depvars[0]
    want_fixef = fixef is not False and fixef is not None
    if want_fixef and not f.fe_terms:
        raise ValueError("fixef= needs fixed effects in the formula")
    rhs, _, fe_part = formula.partition("~")[2].partition("|")
    fes = [ds.fes[t.base]["column"] for t in f.fe_terms]
    if halving not in ("auto", "block", "global"):
        raise ValueError(f"halving must be 'auto', 'block' or 'global', got {halving!r}")
    nested = bool(f.fe_terms) and all(ds.fes[t.base].get("nested_in_partition") for t in f.fe_terms)
    nested = nested and bool(ds.partition) and all(c in ds.columns for c in ds.partition)
    if halving == "block" and not nested:
        raise ValueError("fit_glm halving='block' needs every FE nested in the partition")
    blocks = list(ds.partition) if halving != "global" and nested else None
    names = cluster.split("+") if isinstance(cluster, str) else list(cluster or [])
    clus_cols = [ds.clusters[c.strip()]["column"] for c in names if c.strip() in ds.clusters]
    xvars = sorted((set(f.variables) - {y} - {t.base for t in f.fe_terms}) | set(clus_cols))
    xvars = [v for v in xvars if v in ds.columns]

    subset = fit_kw.get("subset")
    if subset is not None:
        from . import expr as _expr

        _expr.condition(subset)
    tag = hashlib.sha1(
        f"{formula}|{family}|{cluster}".encode()
        + (f"|w={prior}".encode() if prior else b"")
        + (f"|{_expr.canonical(subset)}".encode() if subset is not None else b"")
    ).hexdigest()[:12]
    wd = Path(workdir) if workdir else ds.root / "runs" / f"glm-{tag}"
    sides = [wd / "side0", wd / "side1"]
    # the workdir's name when given: a driver's fits are then told apart without a label
    # (BYZ 37164698: five fits, all 'glm_poisson')
    label = fit_kw.pop("label", None) or (Path(workdir).name if workdir else f"glm_{family}")
    try:
        last = json.loads((wd / LAST).read_text())
    except (OSError, ValueError):
        last = None
    prior_dir = wd / "prior" if prior else None
    if cells:
        from .formula import fe_components

        # the FEs' raw columns too (one value a code: no more cells), as FE values label levels by them
        raw = [c for t in f.fe_terms for c in fe_components(t.base) if c in ds.columns]
        # the partition's columns only for block halving (every FE nested: they split no cell)
        part = [c for c in (ds.partition or ()) if c in ds.columns] if blocks else []
        keys = [*fes, *raw, *xvars, *part]
        fac = fit_kw.get("_factor")
        if fac:  # the event-time cell column is made at load from the cohort and period
            keys += [fac["cohort"], fac["period"]]
        return _fit_glm_cells(
            ds, formula, family, y, list(dict.fromkeys(keys)), prior, subset, wd, label, executor,
            dict(fit_kw, **({"predict": predict, "predict_keep": predict_keep} if predict is not None else {})),
            dict(cluster=cluster, vcov=vcov, tol=tol, maxiter=maxiter, beta_tol=beta_tol, separation=separation,
                 keep_sidecars=keep_sidecars, halving=halving, adaptive_tol=adaptive_tol, fixef=fixef),
            dict(record=record, publication=publication, redact=redact, record_level=record_level, purpose=purpose),
        )  # fmt: skip
    for d in sides + ([prior_dir] if prior_dir else []):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    t0 = time.time()

    # separation: drop FE groups whose outcome never varies, and (unless drop_singletons=False)
    # singleton groups, until none changes; each can create the other, so they share one loop
    drop_singletons = fit_kw.get("drop_singletons", True)
    dead: dict[str, np.ndarray] = {c: np.zeros(0, np.int64) for c in fes}
    passes, n0, n_prev = 0, None, None
    fe_names = [t.base for t in f.fe_terms]
    # FEs nested in the partition: each shard runs the loop over them to convergence itself and
    # sends back only the levels it dropped, kept per shard (no other shard has those groups)
    local = [ds.fes[t.base]["column"] for t in f.fe_terms if ds.fes[t.base].get("nested_in_partition")]
    local = list(dict.fromkeys(local)) if separation and _LOCAL_SEPARATION else []
    glob = [c for c in dict.fromkeys(fes) if c not in local]
    if separation not in ("auto", True, False, "lp", "ir"):
        raise ValueError(f"separation must be 'auto', True, False, 'lp' or 'ir', got {separation!r}")
    if separation == "ir" and family != "poisson":
        raise ValueError("separation='ir' is for family='poisson'")
    separation_arg = separation
    if separation == "auto":  # the exact check wherever it applies
        separation = "lp" if family == "poisson" and local and not glob else True
    lp_dir = None
    if separation == "lp":
        if family != "poisson":
            raise ValueError("separation='lp' is for family='poisson'")
        if not local or glob:
            raise ValueError("separation='lp' needs every FE nested in the partition")
        lp_dir = wd / "lpsep"
        shutil.rmtree(lp_dir, ignore_errors=True)
        lp_dir.mkdir(parents=True)
    ir_dir = None
    if separation == "ir":
        ir_dir = wd / "irsep"
        shutil.rmtree(ir_dir, ignore_errors=True)
        ir_dir.mkdir(parents=True)
    dead_local: dict[int, dict[str, np.ndarray]] = {}
    spec = {"family": family, "y": y, "vars": xvars, "fes": fes, "dead": dead, "mode": "scan",
            "subset": subset, "local": local, "singletons": drop_singletons, "weights": prior, "cells": on_cells,
            "prior": str(prior_dir) if prior_dir else None,
            "lp_dir": str(lp_dir) if lp_dir else None, "ir_dir": str(ir_dir) if ir_dir else None}  # fmt: skip

    def spec_of(sid, base=None):  # one shared spec (scattered once if large) and the shard's own levels
        return (base or spec, dead_local.get(sid, {}))

    plan = _plan(
        label, family, fam, y, fe_names, ds, executor, tol, maxiter, separation, drop_singletons, last,
        local=bool(local), all_local=bool(local) and not glob,
    )  # fmt: skip
    from .progress import Progress, banner, done_text, fmt_td, plural
    from .progress import lines_logged as _progress_lines

    from .estimate import _say_build

    _say_build()
    log.info("%s", banner(label, f"{family} {formula}"))
    log.info("data: %s rows in %s%s; %s", f"{ds.n_rows:,}", plural(len(ds.shards), "shard"),
             f" by {', '.join(map(str, ds.partition))}" if ds.partition else "", ds.root)  # fmt: skip
    log.info("%s", plan)

    prog = Progress(wd, label=label, every=fit_kw.get("log_every", 30.0))
    prog.quiet = True  # a line a step from fit_glm itself; the passes on the live line
    prog.settle_frac = 0.10  # one pass a stage: its first rows/s are the quick shards'
    ir_rows, ir_steps = 0, 0
    for ir_round in range(IR_ROUNDS + 1):
        while True:
            passes += 1
            res = _run(
                executor, shard_glm_init, ds, spec_of, prog, f"separation{passes}",
                f"separation pass {passes}", more=separation,
                note=lambda res: f"{sum(r['n'] for r in res.values()):,} rows left",
            )  # fmt: skip
            n_alive = sum(r["n"] for r in res.values())
            if n0 is None:  # before any drop (pass 1 already settled the local FEs in each shard)
                n0 = sum(r.get("n_valid", r["n"]) for r in res.values())
            elif n_alive >= n_prev:  # the last pass dropped groups, so rows must have gone
                raise RuntimeError(
                    f"fit_glm: separation pass {passes} removed no rows ({n_alive:,} alive) after groups "
                    "were dropped; the shards' FE ids don't match the dropped levels"
                )
            n_prev = n_alive
            changed = False
            if not separation:
                break
            for sid, r in res.items():
                for c, lv in r.get("dead_local", {}).items():
                    if len(lv):
                        have = dead_local.setdefault(sid, {}).get(c)
                        dead_local[sid][c] = lv if have is None else np.union1d(have, lv)
            # each shard is settled over the local FEs given `dead`; only the crossing FEs can drop
            # more, and then the shards settle the local ones again on the next pass
            for c in glob:
                lv = np.concatenate([r["levels"][c][0] for r in res.values()])
                sy = np.concatenate([r["levels"][c][1] for r in res.values()])
                ct = np.concatenate([r["levels"][c][2] for r in res.values()])
                u, inv = np.unique(lv, return_inverse=True)
                S, C = np.bincount(inv, weights=sy), np.bincount(inv, weights=ct)
                # singletons in the same loop, so a singleton drop that leaves an all-zero group is caught (as fixest)
                bad = _bad_groups(S, C, fam.binary, drop_singletons)
                if bad.any():
                    dead[c] = np.union1d(dead[c], u[bad])
                    changed = True
            if not changed:
                break
        if not ir_dir:
            break
        if ir_round == IR_ROUNDS:
            raise RuntimeError(f"fit_glm {label}: separation='ir' still found rows after {IR_ROUNDS} rounds")
        zf_rhs = f"{rhs}|{fe_part}" if fe_part else rhs
        found, steps = _ir_separation(ds, executor, prog, spec_of, spec, zf_rhs, y, wd, label, fit_kw)
        ir_steps += steps
        new_rows = sum(len(v) for v in found.values())
        log.info("separation='ir': %s rows separated (%d steps)", f"{new_rows:,}", steps)
        if not new_rows:
            break
        ir_rows += new_rows
        for sid, pos in found.items():
            if len(pos):
                f_ = ir_dir / f"ir-{sid:05d}.npy"
                old = np.load(f_) if f_.exists() else np.zeros(0, np.int64)
                np.save(f_.with_suffix(".tmp.npy"), np.union1d(old, pos))
                f_.with_suffix(".tmp.npy").replace(f_)
    ybar = sum(r["sum_y"] for r in res.values()) / max(n_alive, 1)
    lp_sep_rows = sum(r.get("lp_rows", 0) for r in res.values())
    if n_alive == 0:
        raise ValueError(f"fit_glm: no rows left after the separation check ({passes} passes)")
    log.info("rows: %s (%s separated%s; %s, %s)", f"{n_alive:,}", f"{n0 - n_alive:,}",
             f", {lp_sep_rows:,} by the LP" if lp_dir else "", f"{passes} pass{'es' if passes != 1 else ''}",
             fmt_td(time.time() - t0))  # fmt: skip
    wspec = dict(spec, mode="write", ybar=ybar, out=str(sides[0]))
    init = _run(executor, shard_glm_init, ds, lambda sid: spec_of(sid, wspec), prog, "glm_init",
                "working columns")  # fmt: skip
    ll_sat = sum(r_["ll_saturated"] for r_ in init.values()) if not fam.binary else 0.0
    # on cells: the rows' deviance is the cells' plus a constant (Poisson; 0 for a binary outcome)
    dev0 = sum(r_.get("dev0", 0.0) for r_ in init.values())
    n_cells = sum(r_.get("cells", r_["n"]) for r_ in init.values())  # rows fitted (cells on cells)

    zf = f"{Z} ~{rhs}|{fe_part}" if fe_part else f"{Z} ~{rhs}"
    import inspect

    fit_defaults = inspect.signature(fit).parameters
    tgt = {k: float(fit_kw.get(k, fit_defaults[k].default)) for k in ("fe_tol", "iter_tol")}
    inner_tols = []  # per step: (fe_tol, iter_tol) it was solved at
    adaptive_on = bool(adaptive_tol)  # "auto": decided after the first step
    rel_last = None
    dev_prev, it, converged, r, history, halvings, block_halved = None, 0, False, None, [], [], []
    b_prev, b_streak, b_changes, stopped_by = None, 0, [], None
    coef_path = []  # per iteration: deviance, b, how far b moved, the shortened blocks (glm_path.json)
    hdr_at = [None]
    hush = _IterationLines(label)  # iteration 2 on: their fits' lines are said by the plan
    for it in range(1, maxiter + 1):
        t_it = time.time()
        read, write = sides[(it - 1) % 2], sides[it % 2]
        for old in write.glob("glm-*.json"):
            old.unlink()
        for old in write.glob("warm-*.npz"):  # this step's round 1 writes its own
            old.unlink()
        if adaptive_on and fe_part:  # without FEs nothing is solved iteratively: no gain
            loose = _TOL_START if rel_last is None else min(_TOL_START, _TOL_FACTOR * rel_last)
            step_tol = {k: max(v, loose) for k, v in tgt.items()}
        else:
            step_tol = dict(tgt)
        # strict: this step and the one before it (whose eta gave this step's weights) solved at
        # the targets; only strict steps can stop the loop, so the SEs' fit is as without
        # adaptive_tol (with only this step strict, R etwfe's SEs differed by 7e-7)
        at_target = all(step_tol[k] <= tgt[k] for k in tgt)
        strict = at_target and (not inner_tols or all(a <= b for a, b in zip(inner_tols[-1], tgt.values())))
        inner_tols.append((step_tol["fe_tol"], step_tol["iter_tol"]))
        kw = {k: v for k, v in fit_kw.items() if k not in step_tol}
        cells_glm = None
        if on_cells:  # separation settled the singletons in rows; N, df and HC1 count rows
            kw["drop_singletons"] = False
            cells_glm = {"n": CN, "w": CW, "s2": CS2, "s1": CS1, "p2": CP2, "y": y}
        with hush.on(rows=it > 1):
            r = fit(
                ds, zf, weights=W, cluster=cluster, vcov=vcov, executor=executor, workdir=wd / "fit",
                record=False, predict=wd / "pred", predict_keep=[y], label=f"{label}:it{it}",
                _glm={"cols": (Z, W), "read": read, "write": write, "family": family, "y": y, "warm": _WARM,
                      "plan": it == 1, "prior": spec["prior"], "cells": cells_glm}, **step_tol, **kw,
            )  # fmt: skip
        if adaptive_tol == "auto" and it == 1:
            adaptive_on = (r.options.get("crossing_cg") or {}).get("mode") == "pass"
        dev = _deviance(write) + dev0
        dev_full = dev
        # step halving (fixest, ppmlhdfe): a step that raises the deviance, or makes it
        # non-finite, goes halfway back toward the previous linear predictor until it doesn't
        nh, nblk, nscaled, halved_now = 0, 0, 0, []

        def rose(dev):
            return not np.isfinite(dev) or (dev_prev is not None and (dev - dev_prev) / (0.1 + abs(dev)) > tol)

        if blocks and rose(dev):
            # first only the blocks whose deviance rose, keeping the new coefficients
            bspec = {"family": family, "y": y, "prev": str(read), "cur": str(write), "blocks": blocks,
                     "prior": spec["prior"]}  # fmt: skip
            _run(executor, shard_glm_block_halve, ds, lambda sid, b=bspec: b, prog, f"blockhalve{it}",
                 f"it{it} step control")  # fmt: skip
            dev = _deviance(write) + dev0
            gst = [json.loads(p.read_text()) for p in sorted(write.glob("glm-*.json"))]
            nblk = sum(g.get("blocks_halved", 0) for g in gst)
            nscaled = sum(g.get("blocks_scaled", 0) for g in gst)
            halved_now = [h for g in gst for h in g.get("halved", [])]

            def rise(h):  # a non-finite full step first
                a, b = h.get("dev_full"), h.get("dev_before")
                return float("inf") if a is None or b is None else a - b

            halved_now = sorted(halved_now, key=rise, reverse=True)[:BLOCK_RECORD_MAX]
            log.debug("fit_glm %s: iteration %d, deviance %.10g after shrinking the FE step in %d blocks",
                      label, it, dev, nblk)  # fmt: skip
        while rose(dev):
            if nh == MAX_HALVINGS:
                raise RuntimeError(
                    f"fit_glm {family}: iteration {it}: the deviance ({dev:.10g}, previous {dev_prev}) "
                    f"did not fall after {MAX_HALVINGS} step halvings"
                )
            nh += 1
            log.debug("fit_glm %s: iteration %d, deviance %.10g rose; halving the step (%d)",
                      label, it, dev, nh)  # fmt: skip
            hspec = {"family": family, "y": y, "prev": str(read), "cur": str(write), "prior": spec["prior"],
                     "diag": os.environ.get("DFEOLS_GLM_DIAG"), "tag": f"it{it:03d}_h{nh}"}  # fmt: skip
            _run(executor, shard_glm_halve, ds, lambda sid, h=hspec: h, prog, f"halve{it}_{nh}",
                 f"it{it} step halving {nh}")  # fmt: skip
            dev = _deviance(write) + dev0
        halvings.append(nh)
        block_halved.append(nblk)
        history.append(dev)
        rel = None if dev_prev is None else abs(dev - dev_prev) / (0.1 + abs(dev))
        # coefficient rule, on full steps and on steps shortened only by block halving: that keeps
        # the step's coefficients (each block's FE part moves by its own fraction), so the point is
        # one of the model at r's b. A globally halved step's r is the fit before it. Without the
        # block-shortened steps, a fit where some blocks are shortened every step (FE-combination
        # separation: BYZ jackknife, 6 of 12 subpanels, 37198478 / 37255547) ran to maxiter with b
        # settled to 1e-16 from iteration 26 on
        b = np.asarray(r.coef(Z), np.float64)
        db = None
        if nh == 0 and b.size:
            if b_prev is not None and strict:
                db = float(np.max(np.abs(b - b_prev) / (1.0 + np.abs(b))))
                small = rel is not None and rel < max(100 * tol, _BETA_DEV_GATE)
                b_streak = b_streak + 1 if beta_tol is not None and db <= beta_tol and small else 0
            elif not strict:  # a loosely solved step's b moves by its inner tolerance: no evidence
                b_streak = 0
            b_prev = b
        else:
            b_streak = 0
        b_changes.append(db)
        if rel is not None:
            rel_last = rel
        # the path, every step (shortened ones too), written each iteration so a fit that stops or
        # runs to maxiter still shows whether b had settled (BYZ jackknife 37198478)
        b_any = None
        if b.size and coef_path:
            b_any = float(np.max(np.abs(b - np.asarray(coef_path[-1]["b"])) / (1.0 + np.abs(b))))
        coef_path.append({"iteration": it, "deviance": float(dev) if np.isfinite(dev) else None,
                          "full_step_deviance": float(dev_full) if np.isfinite(dev_full) else None,
                          "change": rel, "b": [float(v) for v in b], "b_moved": b_any,
                          "block_halved": nblk, "block_scaled": nscaled, "step_halvings": nh,
                          "fe_tol": step_tol["fe_tol"],
                          "blocks": halved_now})
        _write_path(wd, label, list(getattr(r, "coefnames", []) or []), coef_path)
        # one table row an iteration (Ted 2026-12-22: the same design as OLS, less prose)
        step = "full"
        if nblk:
            step = f"shorter ({nblk} block{'s' if nblk != 1 else ''}"
            step += f", {nscaled} scaled)" if nscaled else ")"
        if nh:
            step = (step + ", " if nblk else "") + f"halved {nh}x"
        if not at_target:
            step += f"; FE tol {step_tol['fe_tol']:.0e}"
        if nblk or nh:
            log.debug("fit_glm %s: iteration %d's full step had deviance %.4g", label, it, dev_full)
        hdr_now = _progress_lines()
        if hdr_now != hdr_at[0]:  # first row, or progress rows came between: the header again
            log.info("%s", _ITER_HEADER)
        log.info("%4d  %16.10g  %8s  %10s  %8s  %s", it, dev, "" if rel is None else f"{rel:.1e}",
                 "" if db is None else f"{db:.1e}", fmt_td(time.time() - t_it), step)
        hdr_at[0] = _progress_lines()
        # not on a shortened step: r is the fit before it, so iterate once more from it
        if nh == 0 and nblk == 0 and dev_prev is not None and abs(dev - dev_prev) / (0.1 + abs(dev)) < tol:
            if strict:
                converged, stopped_by = True, "deviance"
                log.info("converged: deviance change %.1e < %g", rel, tol)
                break
            rel_last = 0.0  # settled while loose: the next step at the targets decides
        if b_streak >= _BETA_STREAK:
            converged, stopped_by = True, "coefficients"
            msg = (f"converged by the coefficients: they moved <= {db:.1e} (beta_tol {beta_tol:g}) for "
                   f"{_BETA_STREAK} iterations; the deviance still changes {rel:.1e} (tol {tol:g})")  # fmt: skip
            if lp_dir:  # separation by FE combinations was ruled out: just slow convergence
                log.info("%s", msg)
            else:  # the hint once a process (BYZ 37164698 repeated it in each of five fits)
                hint = "" if _SEP_HINT_SAID[0] else (
                    "; separation='lp' finds rows separated by FE combinations, which can cause this")
                _SEP_HINT_SAID[0] = True
                log.warning("fit_glm %s: %s%s", label, msg, hint)
            break
        dev_prev = dev
    if not converged:
        log.warning("fit_glm %s: not converged after %d iterations (last deviances %s)", label, it,
                    ", ".join(f"{d:.10g}" for d in history[-3:]))
    frozen = _frozen_blocks(coef_path)
    if frozen:
        fdev = sum(h["dev_before"] or 0.0 for h in frozen)
        log.warning(
            "fit_glm %s: %d block%s took no FE step in the last %d iterations (%s); no fraction of the IRLS "
            "step lowered their deviance, %.4g (%.2g of the total), so the fit may be short of the optimum "
            "in them", label, len(frozen), "s" if len(frozen) != 1 else "", _BETA_STREAK,
            ", ".join(_block_name(h) for h in frozen[:5]) + (", ..." if len(frozen) > 5 else ""),
            fdev, fdev / history[-1] if np.isfinite(history[-1]) and history[-1] else float("nan"))  # fmt: skip
    fixef_values, fixef_info, fixef_dir = {}, {}, None
    if want_fixef:  # before the sidecars go: the FE part of the last eta is in them
        fixef_dir = (wd / "fixef") if fixef is True else Path(fixef)
        with hush.on(rows=False):  # its fit's header and plan: fit_glm says what it does
            fixef_values, fixef_info = _fixef(ds, executor, prog, wd, write, y, fe_part, fixef_dir, label,
                                              n_cells if on_cells else r.N, fit_kw)  # fmt: skip
    if predict is not None:  # before the sidecars go: the converged eta and xb are in them
        pdir = Path(predict)
        pdir.mkdir(parents=True, exist_ok=True)
        for old in list(pdir.glob("part-*.parquet")) + list(pdir.glob("part-*.parquet.tmp")):
            old.unlink()
        pspec = {"family": family, "y": y, "cur": str(write), "keep": list(predict_keep), "out": str(pdir)}
        pres = _run(executor, shard_glm_predict, ds, lambda sid: pspec, prog, "glm_predict", "predictions")
        if sum(r_["n"] for r_ in pres.values()) != r.N:
            log.warning("fit_glm %s: predictions for %s rows, the fit has %s", label,
                        f"{sum(r_['n'] for r_ in pres.values()):,}", f"{r.N:,}")  # fmt: skip
    if not keep_sidecars:
        for d in sides + [wd / "pred"] + ([prior_dir] if prior_dir else []):
            shutil.rmtree(d, ignore_errors=True)

    # the converged weighted fit, relabelled as the GLM
    out = r.outcomes.pop(Z)
    _iid_to_glm(out, r)
    out["deviance"] = history[-1]
    for k in ("rss", "r2", "adj_r2", "r2_within", "adj_r2_within"):
        out.pop(k, None)
    r.outcomes = {y: out}
    r.formula = formula
    r.label = label  # the GLM's, not its last IRLS step's (label:itN)
    r.options = dict(r.options, weights=prior)
    if want_fixef:
        r.fixef, r.fixef_dir = fixef_values, str(fixef_dir)
        r.run["fixef"] = fixef_info
    # log-likelihood: the saturated model's less half the deviance (0 for a binary outcome), on
    # the rows the working columns were written for; unknown if the fit then dropped more
    log_lik = ll_sat - history[-1] / 2.0 if r.N == n_alive and np.isfinite(history[-1]) else None
    r.options["glm"] = {
        "family": family,
        "link": "log" if family == "poisson" else "cloglog",
        "log_lik": log_lik,
        "maxiter": maxiter,
        "separation": separation,
        "iterations": it,
        "converged": converged,
        "stopped_by": stopped_by,
        "beta_tol": beta_tol,
        "coef_changes": b_changes,
        "coef_path": [p["b"] for p in coef_path],
        "coef_moved": [p["b_moved"] for p in coef_path],
        "deviance": history[-1],
        "deviance_history": history,
        "step_halvings": halvings,
        "halving": "block" if blocks else "global",
        "block_halvings": block_halved,
        "frozen_blocks": frozen[:BLOCK_RECORD_MAX],
        "tol": tol,
        "adaptive_tol": adaptive_tol,
        "adaptive_tol_used": bool(adaptive_on and fe_part),
        "inner_tols": inner_tols,
        "separated_rows": int(n0 - n_alive),
        "lp_separated_rows": int(lp_sep_rows) if lp_dir else None,
        "ir_separated_rows": int(ir_rows) if ir_dir else None,
        "ir_steps": int(ir_steps) if ir_dir else None,
        "separation_passes": passes,
        "seconds": round(time.time() - t0, 2),
    }
    call = _glm_call(formula, family, cluster, vcov, tol, maxiter, beta_tol, separation_arg, halving, fixef,
                     dict(fit_kw, **({"weights": prior} if prior else {})))  # fmt: skip
    r.run = dict(r.run or {}, call=call)
    if record:
        rpath = wd / "result.estrec.json" if record is True else Path(record)
        try:
            from . import record as _record

            level = _record.record_level(record_level, executor)
            r.write_estimation(rpath, publication=publication, redact=redact, level=level, purpose=purpose)
            log.info("record: %s", rpath)
        except Exception:  # the fit is done; a record can be rewritten with r.write_estimation
            log.exception("fit_glm %s: writing the estimation record failed", label)
    try:  # for the next run's plan
        running, most = executor.slots()
        (wd / LAST).write_text(json.dumps({
            "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **{k: r.options["glm"][k]
               for k in ("iterations", "separation_passes", "separated_rows", "seconds")},
            "workers": int(running or most or 1),
        }))  # fmt: skip
    except Exception as e:  # a hint for the next plan; never fails the fit
        log.debug("fit_glm %s: %s not written (%r)", label, LAST, e)
    log.info("%s", done_text(label, r, time.time() - t0, f"; {plural(it, 'iteration')}"))
    return r


# fit options that shape the FE solve, passed on to fixef's fit of eta - x'b
_FIXEF_KW = ("subset", "max_dummy_levels", "fe_tol", "fe_method", "crossing_fe", "collin_tol", "iter_tol",
             "iter_maxiter", "level_space_gb", "crossing_precond", "log_every", "cache")  # fmt: skip


def shard_glm_fixef(sid: int, files: list[str], spec: dict) -> dict:
    """The FE part of the converged linear predictor, eta - x'b (null where eta is: rows
    missing, invalid or separated), as a sidecar named as the outcome, for fixef's refit."""
    from .worker import sidecar_path

    t0 = time.perf_counter()
    cur = pl.read_parquet(sidecar_path(spec["cur"], sid), columns=[ETA, XB])
    out = cur.select((pl.col(ETA) - pl.col(XB)).alias(spec["y"]))
    p = sidecar_path(spec["out"], sid)
    out.write_parquet(p.with_suffix(".parquet.tmp"))
    p.with_suffix(".parquet.tmp").replace(p)
    n = int(out[spec["y"]].is_not_null().sum())
    return {"shard": sid, "n": n, "timing": {"total": time.perf_counter() - t0}}


def shard_glm_predict(sid: int, files: list[str], spec: dict) -> dict:
    """fit_glm(predict=): each estimation row's xb, d = eta - xb (the FE part), eta, mu and the
    response residual y - mu, from the converged sidecar (the rows where eta is not null), with
    the `keep` columns, as one part file a shard (fit's predict layout)."""
    from .worker import sidecar_path

    t0 = time.perf_counter()
    fam = FAMILIES[spec["family"]]
    cur = pl.read_parquet(sidecar_path(spec["cur"], sid), columns=[ETA, XB])
    raw_cols = [c for c in spec["keep"] if c != "__row"]
    raw = pl.read_parquet(files, columns=sorted({spec["y"], *raw_cols}))
    if raw.height != cur.height:
        raise RuntimeError(f"shard {sid}: sidecar and shard differ in rows ({cur.height}, {raw.height})")
    on = cur[ETA].is_not_null().to_numpy()
    eta, xb = _f64(cur[ETA])[on], _f64(cur[XB])[on]
    y = raw[spec["y"]].cast(pl.Float64).to_numpy()[on]
    mu = fam.linkinv(eta)
    cols = {}
    for c in spec["keep"]:
        cols[c] = pl.Series(c, np.flatnonzero(on).astype(np.uint32)) if c == "__row" else raw[c].filter(pl.Series(on))
    cols.update(xb=xb, d=eta - xb, eta=eta, mu=mu, resid=y - mu)
    path = Path(spec["out"]) / f"part-{sid:05d}.parquet"
    pl.DataFrame(cols).write_parquet(path.with_suffix(".parquet.tmp"))
    path.with_suffix(".parquet.tmp").replace(path)
    return {"shard": sid, "n": int(on.sum()), "timing": {"total": time.perf_counter() - t0}}


def _fixef(ds, executor, prog, wd: Path, cur: Path, y: str, fe_part: str, fixef_dir: Path, label: str, N: int,
           fit_kw: dict) -> tuple[dict, dict]:  # fmt: skip
    """fit_glm(fixef=...): eta - x'b is the sum of the FE values at the estimate (after step
    halving too: the halved eta is a mix of two such sums, and block halving scales only FEs
    nested in the blocks), so `y ~ 0 | fes` on it, unweighted, gives them back exactly, with
    fit(fixef=...)'s normalisation (dfeols.fixef)."""
    from .estimate import fit

    t0 = time.time()
    side = wd / "fixef_eta"
    shutil.rmtree(side, ignore_errors=True)
    side.mkdir(parents=True)
    _run(executor, shard_glm_fixef, ds, lambda sid: {"cur": str(cur), "out": str(side), "y": y}, prog,
         "fixef_eta", "fixef: FE part of eta")  # fmt: skip
    kw = {k: v for k, v in fit_kw.items() if k in _FIXEF_KW}
    # the sidecar is null off the GLM's sample, so the refit keeps exactly its rows: no more
    # singletons to drop (separation dropped them already, or the GLM kept them)
    rf = fit(ds, f"{y} ~ 0 | {fe_part.strip()}", vcov="iid", executor=executor, workdir=str(wd / "fixef_fit"),
             label=f"{label}:fixef", record=False, fixef=fixef_dir, drop_singletons=False,
             _sidecar={"read": str(side), "cols": [y]}, **kw)  # fmt: skip
    shutil.rmtree(side, ignore_errors=True)
    if rf.N != N:
        raise RuntimeError(f"fit_glm fixef: the FE part's fit has {rf.N:,} rows, the GLM {N:,}")
    info = dict(rf.run.get("fixef", {}), refit=True, seconds=time.time() - t0)
    from .progress import fmt_td, plural

    log.info("fixed effects in %s (%s), %s", fixef_dir,
             plural(info.get("components", 0), "connected component"), fmt_td(info["seconds"]))  # fmt: skip
    return rf.fixef, info


def _glm_call(formula, family, cluster, vcov, tol, maxiter, beta_tol, separation, halving, fixef,
              fit_kw) -> str:  # fmt: skip
    """The fit_glm call as the record states it: the arguments that differ from the defaults."""
    args = [repr(formula), repr(family)]
    for k, v, default in (("cluster", cluster, None), ("vcov", vcov, None), ("tol", tol, 1e-8),
                          ("maxiter", maxiter, 50), ("beta_tol", beta_tol, 1e-5),
                          ("separation", separation, True), ("halving", halving, "auto"),
                          ("fixef", fixef, False)):  # fmt: skip
        if v != default:
            args.append(f"{k}={v!r}" if k != "fixef" or isinstance(v, bool) else "fixef=<path>")
    args += [f"{k}={fit_kw[k]!r}" for k in sorted(fit_kw) if k in _CALL_KW]
    return f"dfeols.fit_glm(ds, {', '.join(args)})"


_CALL_KW = ("weights", "cells", "subset", "drop_singletons", "fe_tol", "fe_maxiter", "fe_method", "crossing_fe",
            "max_dummy_levels", "collin_tol", "iter_tol", "iter_maxiter")  # fmt: skip


def _fit_glm_cells(ds, formula, family, y, keys, prior, subset, wd, label, executor, fit_kw, args, rec):
    """fit_glm(cells=True): one pass collapses the sample to its cells (shard_glm_cells), and
    fit_glm runs on them with the cell's prior weight; separation and singletons, N, the df,
    HC1, the deviance and the log-likelihood count the cells' rows, so the fit is the rows'."""
    from . import record as _record
    from .progress import Progress, fmt_td

    t0 = time.time()
    cdir = wd / "cells"
    shutil.rmtree(cdir, ignore_errors=True)
    (cdir / "data").mkdir(parents=True)
    cspec = {"family": family, "y": y, "keys": keys, "weights": prior, "subset": subset, "out": str(cdir / "data")}
    prog = Progress(wd, label=label, every=fit_kw.get("log_every", 30.0))
    prog.quiet = True
    res = _run(executor, shard_glm_cells, ds, lambda sid: cspec, prog, "cells", "cells")
    tot = {k: sum(r[k] for r in res.values()) for k in ("cells", "rows", "read", "subset", "missing", "zero_weights")}
    if not tot["rows"]:
        raise ValueError(f"fit_glm {label}: no rows in the sample")
    log.info("cells: %s rows in %s cells (%.1f rows a cell), %s", f"{tot['rows']:,}", f"{tot['cells']:,}",
             tot["rows"] / max(tot["cells"], 1), fmt_td(time.time() - t0))  # fmt: skip
    cds = _cells_dataset(ds, res, cdir, keys, y)
    predict, keep = fit_kw.pop("predict", None), tuple(fit_kw.pop("predict_keep", ()) or ())
    kw = {k: v for k, v in fit_kw.items() if k != "subset"}
    cpred = cdir / "pred"
    if predict is not None:  # the cells' predictions, keyed by the cell columns
        kw.update(predict=str(cpred), predict_keep=list(keys))
    r = fit_glm(cds, formula, family, executor=executor, workdir=wd, record=False, weights=CW, label=label,
                _cells=True, **args, **kw)  # fmt: skip
    if predict is not None:  # each row its cell's prediction, with its own y - mu
        pdir = Path(predict)
        pdir.mkdir(parents=True, exist_ok=True)
        for old in list(pdir.glob("part-*.parquet")) + list(pdir.glob("part-*.parquet.tmp")):
            old.unlink()
        pspec = dict(cspec, keep=list(keep), cells=str(cpred), out=str(pdir))
        pres = _run(executor, shard_glm_cells_predict, ds, lambda sid: pspec, prog, "glm_predict", "predictions")
        if sum(r_["n"] for r_ in pres.values()) != r.N:
            log.warning("fit_glm %s: predictions for %s rows, the fit has %s", label,
                        f"{sum(r_['n'] for r_ in pres.values()):,}", f"{r.N:,}")  # fmt: skip
        shutil.rmtree(cpred, ignore_errors=True)
    # as on the rows: dropped after the separation check (its rows are options["glm"]["separated_rows"])
    r.N_dropped = tot["rows"] - r.options["glm"]["separated_rows"] - r.N
    r.options = dict(r.options, weights=prior, cells=True)
    r.options["glm"] = dict(r.options["glm"], cells={"cells": tot["cells"], "rows": tot["rows"]},
                            seconds=round(time.time() - t0, 2))  # fmt: skip
    info = _record.run_info(ds, executor, started=t0, finished=time.time(), cpu_seconds=None)
    call = _glm_call(formula, family, args["cluster"], args["vcov"], args["tol"], args["maxiter"],
                     args["beta_tol"], args["separation"], args["halving"], args["fixef"],
                     dict(fit_kw, cells=True, **({"weights": prior} if prior else {})))  # fmt: skip
    r.run = dict(r.run or {}, **info, call=call)
    r.run["sample"] = {"rows_input": tot["read"],
                       "dropped": {k: tot[k] for k in ("subset", "missing", "zero_weights") if tot[k]}}  # fmt: skip
    if rec["record"]:
        rpath = wd / "result.estrec.json" if rec["record"] is True else Path(rec["record"])
        try:
            level = _record.record_level(rec["record_level"], executor)
            r.write_estimation(rpath, publication=rec["publication"], redact=rec["redact"], level=level,
                               purpose=rec["purpose"])  # fmt: skip
            log.info("record: %s", rpath)
        except Exception:
            log.exception("fit_glm %s: writing the estimation record failed", label)
    return r


PATH_FILE = "glm_path.json"  # fit_glm's per-iteration path, in its workdir


def _write_path(wd: Path, label: str, names, path: list) -> None:
    """glm_path.json: the IRLS path so far (atomically replaced each iteration)."""
    doc = {"label": label, "coefnames": names, "iterations": path}
    tmp = Path(wd) / (PATH_FILE + ".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(Path(wd) / PATH_FILE)


def _deviance(folder: Path) -> float:
    return float(sum(json.loads(p.read_text())["deviance"] for p in folder.glob("glm-*.json")))


def _iid_to_glm(out: dict, r) -> None:
    """The weighted fit's iid VCE is bread * RSS/(N - K) (df_t = N - K); the GLM's has
    dispersion 1 and fixest's K adjustment: bread * (N - 1)/(N - K)."""
    v = out.get("vcov", {})
    if "iid" in v and out.get("rss"):
        V, df_t = v["iid"]
        v["iid"] = (V * (r.N - 1) / out["rss"], df_t)
