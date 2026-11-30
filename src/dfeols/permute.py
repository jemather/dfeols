# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Permutation (randomization) inference in sessions: `Session.permute`.

The treatment is reassigned as the design could have assigned it, `draws` times, and the
model refitted on each placebo. Each draw is a column made on the shards and demeaned on the
session's FEs like a created variable (`demean_once(placebo=...)`), in batches; nothing but
the draws' statistics is kept.

Assignment is by unit (`by=`): the units' treatment paths are shuffled among the units,
within strata (`within=`, constant within a unit) if given. With `time=`, a unit's path is its
treatment at each time, so a state that adopted in 2004 hands that path to another state
(staggered timing kept); without it the treatment must be constant within a unit. Each draw's
permutation comes from its own child of the seed's SeedSequence, so draws do not depend on the
batching.

Statistics: `"coef"`, the placebo coefficient, from the cross-products alone (no pass over the
data beyond demeaning the draws); `"t"`, the placebo t statistic under the model's vcov, which
for hetero and CRV1 takes one pass per batch for the meats. The p-value is two-sided,
(1 + #{|s_k| >= |s_obs|}) / (1 + K) over the K draws whose placebo was not collinear.

Fisher's randomization test; the studentized version is valid more broadly under
heterogeneous effects (Chung and Romano 2013, Ann. Statist. 41(2); DiCiccio and Romano 2017,
JASA 112(519)).
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

TREAT_COL = "__ptreat"
PLACEBO_COL = "__perm"
STATS = ("t", "coef")


# ---------------------------------------------------------------- shard side


def _lookup(series: pl.Series, keys: np.ndarray) -> np.ndarray:
    """Each value's position in the sorted `keys`, -1 where absent or null."""
    v = series.to_numpy()
    null = series.is_null().to_numpy()
    if not len(keys):
        return np.full(len(v), -1, np.int64)
    if null.any():
        v = v.copy()
        v[null] = keys[0]
    i = np.minimum(np.searchsorted(keys, v), len(keys) - 1)
    ok = (keys[i] == v) & ~null
    return np.where(ok, i, -1).astype(np.int64)


def placebo_columns(pz: dict, df: pl.DataFrame, loaded: dict | None) -> pl.DataFrame:
    """The batch's placebo treatments on a shard's settled rows: row i of unit u at time t gets
    P[donor[u, k], t] for draw k. Rows with no value (the donor not observed at t) are counted
    in loaded["created_missing"] (demean_once refuses the batch) and set to 0."""
    names = list(pz["names"])
    n = df.height
    u = _lookup(df[pz["by"]], pz["unit_keys"])
    bad = u < 0
    D = pz["donor"][np.where(bad, 0, u)]  # n x b
    if pz.get("time"):
        t = _lookup(df[pz["time"]], pz["time_keys"])
        bad |= t < 0
        V = pz["P"][D, np.where(t < 0, 0, t)[:, None]] if n else np.zeros((0, len(names)))
    else:
        V = pz["P"][D] if n else np.zeros((0, len(names)))
    V = np.asarray(V, np.float64).reshape(n, len(names))
    V[bad] = np.nan
    miss = ~np.isfinite(V)
    if loaded is not None:
        cm = loaded.setdefault("created_missing", {})
        for j, nm in enumerate(names):
            cm[nm] = cm.get(nm, 0) + int(miss[:, j].sum())
    V[miss] = 0.0
    return df.with_columns([pl.Series(nm, V[:, j]) for j, nm in enumerate(names)])


def assign_task(plan, sid: int, files: list[str], keys: list[str], within: str | None) -> dict:
    """Per shard: the treatment's min and max per (unit[, time]) on the session's rows, and
    the strata's per unit."""
    from .worker import _prepare

    df, _, _, _ = _prepare(
        plan, sid, files, {}, extra=tuple(dict.fromkeys([*keys, *([within] if within else [])]))
    )
    aggs = [pl.col(TREAT_COL).min().alias("dmin"), pl.col(TREAT_COL).max().alias("dmax")]
    if within:
        aggs += [pl.col(within).min().alias("wmin"), pl.col(within).max().alias("wmax")]
    return {"table": df.group_by(keys).agg(aggs), "n": df.height}


# ---------------------------------------------------------------- coordinator


def _sample_plan(spec, ds, base, created: tuple):
    """A Plan whose rows are the session's sample (its declared variables' listwise sample and
    singleton masks), with `created` columns computed on them."""
    from .formula import Formula
    from .session import _session_plan

    plan, _ = _session_plan(spec, ds, base.root / "sample")
    names = [n for n, _ in created]
    sample = base.root / "sample"
    plan = dataclasses.replace(
        plan,
        formula=Formula(
            text=f"{' + '.join(names)} ~ 1 | {' + '.join(spec.fe)}",
            depvars=tuple(names),
            terms=(),
            fes=tuple(spec.fe),
        ),
        filter_vars=tuple(spec.variables),
        created=created,
        keep_dir=str(sample) if plan.keep_dir else None,
        row_key_cols=(),
    )
    return plan


def assignment(
    spec, ds, base, executor, treat_expr: str, by: str, time_col: str | None, within: str | None, prog
):
    """The design's assignment over the session's rows: sorted unit keys, sorted time keys
    (or None), P (units x times, NaN where a unit is not observed; a vector without time),
    and each unit's stratum code. Refuses a treatment that varies within (unit[, time]) or
    strata that vary within a unit."""
    plan = _sample_plan(spec, ds, base, ((TREAT_COL, treat_expr),))
    keys = [by] + ([time_col] if time_col else [])
    parts: list[pl.DataFrame] = []

    def on(tid, r):
        if r["n"]:
            parts.append(r["table"])

    tasks = [
        (s["id"], max(s["rows"], 1), (plan, s["id"], ds.shard_paths(s), keys, within)) for s in ds.shards
    ]
    prog.add_stage("assignment", {s["id"]: max(s["rows"], 1) for s in ds.shards}, title="treatment paths")
    prog.start("assignment")
    executor.run(assign_task, tasks, on, prog, "assignment")
    prog.finish("assignment", log=False)
    if not parts:
        raise ValueError("the session's sample has no rows")
    aggs = [pl.col("dmin").min(), pl.col("dmax").max()]
    if within:
        aggs += [pl.col("wmin").min(), pl.col("wmax").max()]
    tab = pl.concat(parts).group_by(keys).agg(aggs).sort(keys)
    var = tab.filter((pl.col("dmax") - pl.col("dmin")).abs() > 1e-12 * (1 + pl.col("dmax").abs()))
    if var.height:
        where = f"({by}, {time_col})" if time_col else by
        hint = "" if time_col else "; for a treatment that changes over time pass time="
        raise ValueError(
            f"the treatment varies within {where} on {var.height:,} of {tab.height:,} cells "
            f"(e.g. {var.row(0, named=True)}){hint}: permutation reassigns whole units' paths"
        )
    units = tab.select(by).unique().sort(by)
    unit_keys = units[by].to_numpy()
    strata = np.zeros(len(unit_keys), np.int64)
    if within:
        st = tab.group_by(by).agg(pl.col("wmin").min(), pl.col("wmax").max()).sort(by)
        bad = st.filter(pl.col("wmin") != pl.col("wmax"))
        if bad.height:
            raise ValueError(
                f"within={within!r} varies within {bad.height:,} of the {by!r} units "
                f"(e.g. {bad.row(0, named=True)}): strata must be constant within a unit"
            )
        strata = st["wmin"].rank("dense").to_numpy().astype(np.int64) - 1
    ui = _lookup(tab[by], unit_keys)
    if time_col:
        time_keys = tab.select(time_col).unique().sort(time_col)[time_col].to_numpy()
        ti = _lookup(tab[time_col], time_keys)
        P = np.full((len(unit_keys), len(time_keys)), np.nan)
        P[ui, ti] = tab["dmin"].to_numpy()
    else:
        time_keys = None
        P = np.full(len(unit_keys), np.nan)
        P[ui] = tab["dmin"].to_numpy()
    return {"unit_keys": unit_keys, "time_keys": time_keys, "P": P, "strata": strata, "cells": tab.height}


def donors(strata: np.ndarray, seed: int, draws: range) -> np.ndarray:
    """units x len(draws): draw k's donor of each unit, a uniform permutation of the units
    within each stratum, from child k of SeedSequence(seed) (so a draw is the same whatever
    the batching)."""
    U = len(strata)
    base_order = np.argsort(strata, kind="stable")
    children = np.random.SeedSequence(seed).spawn(draws.stop)
    out = np.empty((U, len(draws)), np.int64)
    for j, k in enumerate(draws):
        rng = np.random.default_rng(children[k])
        order = np.lexsort((rng.random(U), strata))  # by stratum, randomly within
        col = np.empty(U, np.int64)
        col[base_order] = order
        out[:, j] = col
    return out


@dataclass
class Permutation:
    """A permutation test's result (`Session.permute`)."""

    model: str
    treatment: str
    stat: str
    vcov: str
    observed: dict  # outcome -> {"coef", "se", "stat"}
    draws: dict  # outcome -> list of the draws' statistic (NaN: placebo collinear)
    coefs: dict  # outcome -> list of the draws' coefficient
    p_value: dict  # outcome -> two-sided randomization p-value
    K: int
    by: str
    time: str | None
    within: str | None
    seed: int
    rows: int
    units: int
    timing: dict = field(default_factory=dict)
    path: str = ""

    def summary(self) -> str:
        lines = [
            f"permutation test: {self.model}, treatment {self.treatment}, {self.K} draws "
            f"of {self.units:,} {self.by} units"
            + (f" (paths over {self.time})" if self.time else "")
            + (f" within {self.within}" if self.within else "")
            + f", statistic {self.stat}"
            + (f" ({self.vcov})" if self.stat == "t" else "")
            + f", seed {self.seed}"
        ]
        for y, o in self.observed.items():
            c = np.asarray(self.coefs[y], float)
            c = c[np.isfinite(c)]
            lines.append(
                f"  {y}: coef {o['coef']:.6g} (analytic se {o['se']:.4g}); placebo coef sd "
                f"{c.std(ddof=1) if len(c) > 1 else float('nan'):.4g}; "
                f"randomization p = {self.p_value[y]:.4g}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @classmethod
    def load(cls, path) -> Permutation:
        doc = json.loads(Path(path).read_text())
        doc["path"] = str(path)
        return cls(**{k: doc[k] for k in cls.__dataclass_fields__ if k in doc})


def p_value(draws: np.ndarray, observed: float) -> float:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d) or not np.isfinite(observed):
        return float("nan")
    hit = np.abs(d) >= abs(observed) * (1 - 1e-12)
    return float((1 + hit.sum()) / (1 + len(d)))


def run(mgr, req: dict) -> dict:
    """Manager side of Session.permute."""
    from .linalg import collinear_keep, solve_spd
    from .prep import Dataset
    from .results import Result
    from .session import (
        _cluster_names,
        _cluster_setup,
        _MeatAcc,
        _model_terms,
        _now,
        _part_path,
        _write_json,
        demean_once,
        model_meat,
    )
    from .vcov import df_k as _df_k
    from .vcov import vcov_crv1, vcov_hetero, vcov_iid

    t0 = time.time()
    ref = req.get("model")
    entry = next((m for m in reversed(mgr.models) if m["label"] == ref or str(m["n"]) == str(ref)), None)
    if entry is None:
        raise KeyError(f"no model {ref!r} in this session ({', '.join(m['label'] for m in mgr.models)})")
    treat = req.get("treatment")
    by, time_col, within = req.get("by"), req.get("time"), req.get("within")
    stat = req.get("stat") or "t"
    K = int(req.get("draws") or 1000)
    batch = int(req.get("batch") or 20)
    if stat not in STATS:
        raise ValueError(f"stat must be one of {STATS}, not {stat!r}")
    if K < 1 or batch < 1:
        raise ValueError("draws and batch must be at least 1")
    if not by:
        raise NotImplementedError(
            "permutation of single rows (by=None) is not built yet: rows sit in different shards, "
            "so it needs a split of the treated count across shards first; pass by= (the unit "
            "the treatment was assigned to)"
        )
    d = mgr.data
    spec = mgr.spec
    ds = Dataset.open(spec.data)
    for c in (by, time_col, within):
        if c and c not in ds.columns:
            raise KeyError(f"{c!r} is not a column of the prepared data")
    formula = entry["formula"]
    factors, _ = mgr._factors(formula)
    _, ys, xs, endog, _ = _model_terms(formula, spec.fe, factors)
    if endog or entry.get("estimator"):
        raise NotImplementedError("permutation of IV models is not built yet")
    res = Result.load(mgr.dir / entry["dir"] / "result.json")
    kept = list(res.coefnames)
    if treat not in kept:
        raise ValueError(
            f"{treat!r} is not a regressor of {entry['label']}"
            + (" (dropped as collinear)" if treat in xs else "")
            + f": {', '.join(kept)}"
        )
    expr = treat if treat in d.declared else d.expression(treat)
    if expr is None:
        raise ValueError(f"{treat!r} is neither declared nor created in this session")
    seed = req.get("seed")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2**63))
    seed = int(seed)
    vtype = res.vcov_default
    names_cl = _cluster_names(res.cluster) if vtype == "CRV1" else []
    m = d.manifest
    N = int(m["rows"])
    fe_levels, cls, nested, G, cl = _cluster_setup(m, names_cl)

    from .progress import Progress

    ta = time.time()
    root = mgr.dir / "permutations" / f"run-{req.get('id') or int(t0)}"
    prog_dir = mgr.dir / "progress" / f"permute-{req.get('id') or int(t0)}"
    if req.get("id"):
        est = mgr._create_estimate(min(batch, K))
        lo, hi = est["estimate_range"]
        nb = -(-K // batch)
        _write_json(
            mgr.dir / "responses" / f"{req['id']}.accepted.json",
            {
                "model_dir": str(prog_dir.relative_to(mgr.dir)),
                "passes": None,
                "columns": K,
                "estimate_seconds": hi * nb,
                "estimate_range": [lo * nb, hi * nb],
                "basis": f"{nb} batches of up to {batch} draws; " + est["basis"],
                "workers": mgr._worker_counts(),
                "what": f"permuting {treat} in {entry['label']}, {K} draws",
                "accepted": _now(),
            },
        )
    prog = Progress(prog_dir, label=f"{entry['label']} permutation", every=mgr.progress_every)
    a = assignment(spec, ds, d, mgr.executor, expr, by, time_col, within, prog)
    t_assign = time.time() - ta

    others = [x for x in kept if x != treat]
    pos = {n: i for i, n in enumerate(d.names)}
    Gm = d.gram
    io, iy = [pos[o] for o in others], [pos[y] for y in ys]
    yy = np.diag(Gm)[iy]
    raw_o = None if d.raw_ss is None else d.raw_ss[io]
    k_reg = len(others) + 1
    dfk = _df_k(k_reg, fe_levels, nested if vtype == "CRV1" else None)
    j_t = kept.index(treat)
    observed = {}
    for y in ys:
        b = float(res.coef(y)[j_t])
        se = float(np.sqrt(res.vcov(y)[j_t, j_t]))
        observed[y] = {"coef": b, "se": se, "stat": b if stat == "coef" else b / se}

    stats = {y: np.full(K, np.nan) for y in ys}
    coefs = {y: np.full(K, np.nan) for y in ys}
    batches = []
    src_rows = {sh["id"]: sh["rows"] for sh in ds.shards}
    meat = stat == "t" and vtype in ("hetero", "CRV1")
    try:
        for start in range(0, K, batch):
            rng_k = range(start, min(K, start + batch))
            names = [f"{PLACEBO_COL}{k}" for k in rng_k]
            pz = {
                "names": names,
                "labels": [f"{treat} draw {k + 1}" for k in rng_k],
                "by": by,
                "time": time_col,
                "unit_keys": a["unit_keys"],
                "time_keys": a["time_keys"],
                "P": a["P"],
                "donor": donors(a["strata"], seed, rng_k),
            }
            out = root / f"b{start:06d}"
            tb = time.time()
            r = demean_once(
                spec,
                ds,
                out,
                mgr.executor,
                label=f"session {mgr.name}: permutation draws {start + 1}-{rng_k.stop} of {K}",
                log_every=mgr.progress_every,
                progress_dir=prog_dir,
                base=d,
                placebo=pz,
                cross_with=[*ys, *others],
                estimate=tuple(mgr._create_estimate(len(names))["estimate_range"]),
                estimate_basis=mgr._create_estimate(len(names))["basis"],
            )
            t_demean = time.time() - tb
            cn = r["cross_names"]
            co, cy = [cn.index(o) for o in others], [cn.index(y) for y in ys]
            Goo, Goy = Gm[np.ix_(io, io)], Gm[np.ix_(io, iy)]
            sols = []  # per draw: (j, coef (k x ny), bread) or None (collinear)
            for j in range(len(names)):
                gop = r["cross"][j, co]
                XX = np.block([[Goo, gop[:, None]], [gop[None, :], np.array([[r["gram"][j, j]]])]])
                Xy = np.vstack([Goy, r["cross"][j, cy][None, :]])
                ref_d = None
                if raw_o is not None and r["raw_ss"] is not None:
                    ref_d = np.r_[raw_o, r["raw_ss"][j]]
                keep = collinear_keep(XX, 1e-9, ref_diag=ref_d)
                if not keep[-1] or not keep.all():
                    sols.append(None)
                    continue
                coef, bread = solve_spd(XX, Xy)
                sols.append((j, coef, bread, XX, Xy))
            if meat:
                T = [*ys, *others, *names]
                maps = []
                ny, no = len(ys), len(others)
                for s in sols:
                    if s is None:
                        continue
                    j, coef = s[0], s[1]
                    A = np.zeros((len(T), ny))
                    A[:ny] = np.eye(ny)
                    A[ny : ny + no] = -coef[:no]
                    A[ny + no + j] = -coef[no]
                    H = np.zeros((len(T), k_reg))
                    H[ny : ny + no, :no] = np.eye(no)
                    H[ny + no + j, no] = 1.0
                    maps.append((f"k{j}_", A, H))
                accs = {gp: _MeatAcc(len(ys), k_reg, (vtype,), cls) for gp, *_ in maps}

                def on(tid, rr, accs=accs):
                    for gp, a_ in accs.items():
                        a_.add(rr, gp)

                tasks = [
                    (
                        sid,
                        src_rows.get(sid, 1),
                        (
                            [
                                *d.files(sid, [*ys, *others]),
                                (str(_part_path(out, sid)), [(n_, n_) for n_ in names]),
                            ],
                            T,
                            maps,
                            (vtype,),
                            cl,
                        ),
                    )
                    for sid in d.shards
                ]
                tm = time.time()
                if maps:
                    st = f"meat{start}"
                    prog.add_stage(
                        st, {sid: src_rows.get(sid, 1) for sid in d.shards}, title="SEs of the draws"
                    )
                    prog.start(st)
                    mgr.executor.run(model_meat, tasks, on, prog, st)
                    prog.finish(st, log=False)
                t_meat = time.time() - tm
                meats = {gp: a_.finish() for gp, a_ in accs.items()}
            else:
                t_meat = 0.0
            for s in sols:
                if s is None:
                    continue
                j, coef, bread, XX, Xy = s
                k = rng_k[j]
                for jy, y in enumerate(ys):
                    b = float(coef[-1, jy])
                    coefs[y][k] = b
                    if stat == "coef":
                        stats[y][k] = b
                        continue
                    if vtype == "iid":
                        c_ = coef[:, jy]
                        rss = yy[jy] - 2 * c_ @ Xy[:, jy] + c_ @ XX @ c_
                        V = vcov_iid(bread, rss, N, dfk)
                    elif vtype == "hetero":
                        V = vcov_hetero(bread, meats[f"k{j}_"]["hetero"][jy], N, dfk)
                    else:
                        V = vcov_crv1(bread, meats[f"k{j}_"]["crv"][jy], N, dfk, G)
                    stats[y][k] = b / np.sqrt(V[-1, -1])
            shutil.rmtree(out, ignore_errors=True)
            Path(f"{out}.cg_checkpoint.npz").unlink(missing_ok=True)
            batches.append(
                {
                    "draws": len(names),
                    "demean_seconds": t_demean,
                    "meat_seconds": t_meat,
                    "converged": r["converged"],
                    "max_worker_rss_gb": r["max_worker_rss_gb"],
                }
            )
    finally:
        shutil.rmtree(root, ignore_errors=True)
    n = sum(1 for _ in (mgr.dir / "permutations").glob("*.json")) + 1
    label = req.get("label") or f"{entry['label']}.permute"
    doc = {
        "format": "dfeols-permutation/1",
        "model": entry["label"],
        "label": label,
        "treatment": treat,
        "stat": stat,
        "vcov": vtype,
        "cluster": res.cluster,
        "observed": observed,
        "draws": {y: [None if not np.isfinite(v) else float(v) for v in stats[y]] for y in ys},
        "coefs": {y: [None if not np.isfinite(v) else float(v) for v in coefs[y]] for y in ys},
        "p_value": {y: p_value(stats[y], observed[y]["stat"]) for y in ys},
        "K": K,
        "collinear": int(sum(~np.isfinite(coefs[ys[0]]))),
        "by": by,
        "time": time_col,
        "within": within,
        "seed": seed,
        "rows": N,
        "units": int(len(a["unit_keys"])),
        "cells": int(a["cells"]),
        "timing": {
            "seconds": time.time() - t0,
            "assignment_seconds": t_assign,
            "batch": batch,
            "batches": batches,
            "session_demean_seconds": float(m.get("seconds") or 0.0),
            "session_variables": len(d.declared),
        },
        "finished": _now(),
    }
    path = mgr.dir / "permutations" / f"{n:03d}-{label}.json"
    _write_json(path, doc)
    mgr.event(
        "permutation",
        member=next(iter(entry["records"].values()))["id"] if entry.get("records") else None,
        detail={
            k: doc[k]
            for k in (
                "model",
                "label",
                "treatment",
                "stat",
                "vcov",
                "K",
                "by",
                "time",
                "within",
                "seed",
                "p_value",
            )
        }
        | {"seconds": doc["timing"]["seconds"]},
    )
    mgr._save_state()
    return {"permutation": {"path": str(path.relative_to(mgr.dir)), "seconds": doc["timing"]["seconds"]}}
