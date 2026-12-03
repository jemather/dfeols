# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""The estimated fixed effects, `fit(fixef=True)`: every FE's value per level, written to a
folder of Parquet files, one per FE (decided 2026-12-03).

**Crossing FEs** (not nested in the partition) are solved on the coordinator with the model,
as dummies (dense and sparse paths) or by conjugate gradient: `estimate._crossing_values`
reads them from the solution.

**FEs nested in the partition** are recovered in one more pass over the shards
(`shard_fixef`). With the coefficients b and the crossing FEs' values fixed, the nested FEs
are the least-squares fit, within the shard, of r = y - x'b - (crossing FEs) on their dummies
(and slope variables): h = r - (r net of the nested FEs) is that fit, the nested FEs' sum per
row, and it is split into each FE's values by alternating group regressions (one FE: one
step, exact).

**Normalisation** (fixest's convention, Ted 2026-12-03). Only sums along the FE graph are
identified: in each connected component of the graph whose nodes are the levels of the FEs
with an intercept, joined by the rows, one constant can move between FEs. The first FE with an
intercept, in formula order, absorbs it; every other FE with an intercept has its lowest-coded
level (prep's code, the `__fe__<name>` column) set to 0 in each component. Slope coefficients
(fe[x], fe[[x]]) are identified and not moved. fixest picks other reference levels (its own
graph traversal), so its values equal these after the same shift per component; with three or
more FEs the values can be unidentified beyond the components (fixest: "not regular"), and
only the row sums are then meaningful. The shard pass also returns its part of the graph: a
spanning forest of the crossing levels its rows join, and, per component within the shard,
the nested FEs' lowest code and its value; the coordinator joins them.

**IV and `cells=True`**: the residual r = y - x'b (IV: the endogenous regressors' own values,
as fixest's fixef() for IV) is written next to each shard (a sidecar file) and fitted on the
model's FEs alone, `y ~ 0 | fes`, on the row path; that fit's values are the model's.

Output, `<dir>/<fe>.parquet`, one row per level in the sample: the FE's code column
(`__fe__<name>`), its raw columns, `component` (the connected component, numbered from 0),
`value` (the FE's own value; absent for fe[[x]]) and `slope_<x>` per slope variable; with
several outcomes, `value_<y>` and `slope_<x>_<y>`.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

from .demean import demean, densify
from .formula import fe_column, fe_components

log = logging.getLogger("dfeols")

TMP = "_shards"


# ---------------------------------------------------------------------------------------
# within a shard
# ---------------------------------------------------------------------------------------


class GroupLS:
    """Least squares of z on one FE's design, per group: [1] (a plain FE), [1, S] (fe[x]) or
    [S] (fe[[x]]). coef(z) gives (levels, p, m) with the intercept first; fitted(coef) the
    rows' values. A singular group (x constant in it, or one row) takes the pseudo-inverse:
    the unidentified slope is 0, as SlopeProjector leaves it."""

    def __init__(
        self, g: np.ndarray, S: np.ndarray | None, w: np.ndarray, intercept: bool, rtol: float = 1e-12
    ):
        n = len(g)
        self.g, self.w, self.intercept = g, w, intercept
        self.ng = ng = int(g.max()) + 1 if n else 0
        sw = np.bincount(g, weights=w, minlength=ng)
        self.isw = np.divide(1.0, sw, out=np.zeros(ng), where=sw > 0)
        self.S0 = S
        if S is None:
            self.s = 0
            return
        self.s = s = S.shape[1]
        raw = np.zeros((ng, s))
        for a in range(s):
            raw[:, a] = np.bincount(g, weights=w * S[:, a] * S[:, a], minlength=ng)
        if intercept:
            self.Sbar = self._means(S)
            S = S - self.Sbar[g]
        self.S = S
        Sw = S * w[:, None]
        G = np.zeros((ng, s, s))
        for a in range(s):
            for b in range(a, s):
                G[:, a, b] = G[:, b, a] = np.bincount(g, weights=Sw[:, a] * S[:, b], minlength=ng)
        ev, V = np.linalg.eigh(G) if ng else (np.zeros((0, s)), np.zeros((0, s, s)))
        cut = rtol * np.maximum(raw.max(1, initial=0.0), ev.max(1, initial=0.0))[:, None]
        inv = np.divide(1.0, ev, out=np.zeros_like(ev), where=ev > cut)
        self.Ginv = np.einsum("gij,gj,gkj->gik", V, inv, V)

    @property
    def p(self) -> int:
        return int(self.intercept) + self.s

    def _means(self, z: np.ndarray) -> np.ndarray:
        out = np.zeros((self.ng, z.shape[1]))
        for j in range(z.shape[1]):
            out[:, j] = np.bincount(self.g, weights=self.w * z[:, j], minlength=self.ng)
        return out * self.isw[:, None]

    def coef(self, z: np.ndarray) -> np.ndarray:
        m = z.shape[1]
        out = np.zeros((self.ng, self.p, m))
        if self.s:
            R = np.zeros((self.ng, self.s, m))
            for a in range(self.s):
                wa = self.w * self.S[:, a]
                for j in range(m):
                    R[:, a, j] = np.bincount(self.g, weights=wa * z[:, j], minlength=self.ng)
            b = np.einsum("gab,gbk->gak", self.Ginv, R)
            out[:, int(self.intercept) :, :] = b
        if self.intercept:
            a0 = self._means(z)
            if self.s:  # z's mean less the slopes' part at the group's mean of S
                a0 = a0 - np.einsum("ga,gak->gk", self.Sbar, b)
            out[:, 0, :] = a0
        return out

    def fitted(self, c: np.ndarray) -> np.ndarray:
        c_rows = c[self.g]  # n x p x m
        out = np.zeros((len(self.g), c.shape[2]))
        o = 0
        if self.intercept:
            out += c_rows[:, 0, :]
            o = 1
        for a in range(self.s):
            out += self.S0[:, a : a + 1] * c_rows[:, o + a, :]
        return out


def decompose(
    h: np.ndarray, groups: list[GroupLS], tol: float, maxiter: int
) -> tuple[list[np.ndarray], bool]:
    """Each FE's coefficients from h (n x m), a sum of the FEs' terms (exactly in their span):
    alternating group regressions (backfitting) on the FEs' fitted values, accelerated as
    demean._iterate (Irons-Tuck), until h less the fitted sum is within tol of 0."""
    if len(groups) == 1:
        return [groups[0].coef(h)], True
    Q = len(groups)
    scale = max(1.0, float(np.abs(h).max(initial=0.0)))

    def sweep(F):
        F = F.copy()
        tot = F.sum(0)
        for q, gq in enumerate(groups):
            rest = tot - F[q]
            F[q] = gq.fitted(gq.coef(h - rest))
            tot = rest + F[q]
        return F

    F0 = np.zeros((Q, *h.shape))
    ok = False
    for _ in range(maxiter):
        F1 = sweep(F0)
        F2 = sweep(F1)
        d1 = F2 - F1
        d2 = d1 - (F1 - F0)
        den = (d2 * d2).sum((0, 1))
        c = np.divide((d1 * d2).sum((0, 1)), den, out=np.zeros_like(den), where=den > 0)
        F0 = sweep(F2 - c * d1)
        if np.abs(h - F0.sum(0)).max(initial=0.0) < tol * scale:
            ok = True
            break
    tot = F0.sum(0)
    return [gq.coef(h - (tot - F0[q])) for q, gq in enumerate(groups)], ok


def _shard_graph(nodes: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Connected components of the shard's FE graph: `nodes` holds each intercept FE's dense
    codes per row; a row joins its levels. Returns each node's component (FE after FE) and
    each FE's level -> component."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    sizes = [int(c.max()) + 1 if len(c) else 0 for c in nodes]
    offs = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    N = int(offs[-1])
    if len(nodes) > 1:
        a = nodes[0] + offs[0]
        key = np.unique(np.concatenate([a * N + (c + o) for c, o in zip(nodes[1:], offs[1:-1])]))
        g = sp.coo_matrix((np.ones(len(key)), (key // N, key % N)), shape=(N, N))
        _, lab = connected_components(g, directed=False)
    else:
        lab = np.arange(N)
    return lab, [lab[offs[i] : offs[i + 1]] for i in range(len(nodes))]


def shard_fixef(plan, shard_id: int, files: list[str], st: dict) -> dict:
    """The shard's nested FEs and its part of the FE graph (module docstring)."""
    from .worker import _maxrss_gb, _outcome_block, _prepare, _reported_columns

    t0 = time.perf_counter()
    names = [fe_components(k) for k, _ in plan.local_fes]
    extra = tuple(sorted({c for comps in names for c in comps}))
    df, _, local_codes, w = _prepare(plan, shard_id, files, extra=extra)
    n = df.height
    ys = list(plan.formula.depvars)
    m = len(ys)
    out: dict = {"shard": shard_id, "n": n, "timing": {}}
    if not n:
        out.update(edges=np.zeros((0, 2), np.int64), rep=np.zeros(0, np.int64), mins={}, local={})
        return out
    # r = y - x'b - the crossing FEs
    r = _outcome_block(plan, df, n)[:, :m].copy()
    if len(st["xb_idx"]):
        r -= _reported_columns(plan, df, n)[:, st["xb_idx"]] @ st["xb_beta"]
    gcodes = {}
    for name, col, _ in plan.global_fes:
        codes = df[col].to_numpy().astype(np.int64)
        gcodes[name] = codes
        cv = st["cross"][name]
        if cv.get("value") is not None:
            r -= cv["value"][codes]
        for v, arr in cv.get("slopes", {}).items():
            r -= df[v].to_numpy().astype(np.float64)[:, None] * arr[codes]
    # the nested FEs: their fit to r, split by FE
    coefs = []
    if plan.local_fes:
        S = plan.local_slope_columns(df) if plan.slopes else [None] * len(local_codes)
        rt, ok1 = demean(r, local_codes, w, plan.fe_tol, plan.fe_maxiter, plan.fe_method,
                         slopes=S if plan.slopes else None, intercept=plan.local_intercept)  # fmt: skip
        groups = [GroupLS(c, s, w, ic) for c, s, ic in zip(local_codes, S, plan.local_intercept)]
        coefs, ok2 = decompose(r - rt, groups, plan.fe_tol, plan.fe_maxiter)
        out["converged"] = bool(ok1 and ok2)
    # the graph: the levels of every FE with an intercept, in formula order
    order = st["order"]  # [(key, local index or None, crossing offset or None)]
    nodes, kinds = [], []
    for key, li, goff in order:
        if li is not None:
            nodes.append(local_codes[li])
        else:
            nodes.append(densify(gcodes[key])[0])
        kinds.append((key, li, goff))
    lab, per_fe = _shard_graph(nodes)
    ncomp = int(lab.max()) + 1 if len(lab) else 0
    # each component's first crossing level (rep), and every crossing level joined to it
    rep = np.full(ncomp, -1, np.int64)
    cx = []
    for (key, li, goff), comp in zip(kinds, per_fe):
        if li is not None:
            continue
        gidx = np.unique(gcodes[key]) + goff  # the shard's levels, in densify's order
        first = np.full(ncomp, -1, np.int64)
        idx = np.arange(len(gidx))[::-1]
        first[comp[idx]] = gidx[idx]
        rep = np.where(rep < 0, first, rep)
        cx.append((gidx, comp))
    E = (
        np.concatenate([np.column_stack([g_, rep[c_]]) for g_, c_ in cx])
        if cx
        else np.zeros((0, 2), np.int64)
    )
    out["edges"] = E[E[:, 0] != E[:, 1]]
    out["rep"] = rep
    # per nested FE: each level's value, and per component its lowest code and that value
    comp_of = {key: comp for (key, li, _), comp in zip(kinds, per_fe) if li is not None}
    mins, local = {}, {}
    tmp = Path(st["tmp"])
    for i, ((key, col), cf) in enumerate(zip(plan.local_fes, coefs)):
        g = local_codes[i]
        ng = cf.shape[0]
        firstrow = np.full(ng, -1, np.int64)
        firstrow[g[::-1]] = np.arange(n)[::-1]
        code = df[col].to_numpy()[firstrow].astype(np.int64)
        lcomp = comp_of[key] if key in comp_of else np.full(ng, -1, np.int64)
        cols = {fe_column(key): pl.Series(code, dtype=pl.UInt32)}
        for c in fe_components(key):
            cols[c] = df[c].gather(firstrow)
        cols["_lcomp"] = lcomp
        for name, arr in value_columns(plan, key, cf, ys).items():
            cols[name] = arr
        d = tmp / key
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"part-{shard_id:05d}.parquet"
        pt = p.with_suffix(".parquet.tmp")
        pl.DataFrame(cols).with_columns(pl.lit(shard_id, pl.Int64).alias("_shard")).write_parquet(pt)
        os.replace(pt, p)
        local[key] = ng
        if key in comp_of and plan.fe_intercept(key):
            o = np.lexsort((code, lcomp))  # by component, then code: each component's first is its lowest
            starts = np.flatnonzero(np.r_[True, lcomp[o][1:] != lcomp[o][:-1]])
            sel = o[starts]
            mins[key] = (lcomp[sel], code[sel], cf[sel, 0, :])
    out["mins"] = mins
    out["local"] = local
    out["timing"] = {"total": time.perf_counter() - t0, "maxrss_gb": _maxrss_gb()}
    return out


def value_columns(plan, key: str, cf: np.ndarray, ys: list[str]) -> dict:
    """An FE's coefficients (levels, p, m) as the output's columns."""
    cols = {}
    sfx = (lambda y: "") if len(ys) == 1 else (lambda y: f"_{y}")
    o = 0
    if plan.fe_intercept(key):
        for j, y in enumerate(ys):
            cols[f"value{sfx(y)}"] = cf[:, 0, j]
        o = 1
    for a, v in enumerate(plan.fe_slopes(key)):
        for j, y in enumerate(ys):
            cols[f"slope_{v}{sfx(y)}"] = cf[:, o + a, j]
    return cols


# ---------------------------------------------------------------------------------------
# on the coordinator
# ---------------------------------------------------------------------------------------


def graph_order(plan) -> list[tuple[str, int | None, int | None]]:
    """The FEs with an intercept, in formula order: (key, index among the local FEs or None,
    offset of a crossing FE's levels in _global_layout or None). The first absorbs."""
    from .worker import _global_layout

    offs = _global_layout(plan)[0]
    loc = {k: i for i, (k, _) in enumerate(plan.local_fes)}
    glo = {k: int(o) for (k, *_), o in zip(plan.global_fes, offs)}
    return [(t.base, loc.get(t.base), glo.get(t.base)) for t in plan.formula.fe_terms if t.intercept]


def recover(plan, ds, executor, prog, rows, cross: dict, xb_idx, xb_beta, out_dir: Path, label: str) -> dict:
    """The pass over the shards, the normalisation and the files (module docstring). `cross`
    is {crossing fe: {"value": (L, m) or None, "slopes": {x: (L, m)}}} from the solution,
    NaN for levels with no rows; it is normalised in place. Returns {"components",
    "converged"}."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    from .worker import _global_layout

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp = out_dir / TMP
    tmp.mkdir(parents=True)
    ys = list(plan.formula.depvars)
    m = len(ys)
    order = graph_order(plan)
    st = {"xb_idx": xb_idx, "xb_beta": xb_beta, "cross": cross, "order": order, "tmp": str(tmp)}
    res: list[dict] = []

    def on(tid, r):
        res.append(r)

    tasks = [(s["id"], rows[s["id"]], (plan, s["id"], ds.shard_paths(s), st)) for s in ds.shards]
    prog.add_stage("fixef", rows, title="fixed effects")
    prog.start("fixef")
    executor.run(shard_fixef, tasks, on, prog, "fixef")
    prog.finish("fixef")
    converged = all(r.get("converged", True) for r in res)
    if not converged:
        log.warning(
            "fit %s: splitting the nested FEs' sum did not converge on some shard (fe_maxiter)", label
        )

    # components: crossing levels joined by the shards' forests; a shard component without a
    # crossing level is one of its own
    offs, _, P = _global_layout(plan)
    E = np.concatenate([r["edges"] for r in res]) if res else np.zeros((0, 2), np.int64)
    g = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(P, P))
    _, clab = connected_components(g, directed=False) if P else (0, np.zeros(0, np.int64))
    used = np.zeros(P, bool)
    for key, li, goff in order:
        if li is None:
            L = next(L for k, _, L in plan.global_fes if k == key)
            v = cross[key]["value"]
            used[goff : goff + L] = ~np.isnan(v[:, 0])
    uniq, inv = np.unique(clab[used], return_inverse=True)
    gid = np.full(P, -1, np.int64)
    gid[used] = inv
    n_comp = len(uniq)
    maps = []  # (shard, lcomp, component)
    for r in res:
        rep = r["rep"]
        comp = np.where(rep >= 0, gid[np.maximum(rep, 0)] if P else -1, -1)
        own = comp < 0
        comp[own] = n_comp + np.arange(int(own.sum()))
        n_comp += int(own.sum())
        shard = np.full(len(rep), r["shard"], np.int64)
        lcomp = np.arange(len(rep), dtype=np.int64)
        maps.append(pl.DataFrame({"_shard": shard, "_lcomp": lcomp, "component": comp}))
    cmap = (
        pl.concat(maps)
        if maps
        else pl.DataFrame(schema={"_shard": pl.Int64, "_lcomp": pl.Int64, "component": pl.Int64})
    )
    comp_lookup = {}  # shard -> lcomp -> component
    for r, mp in zip(res, maps):
        comp_lookup[r["shard"]] = mp["component"].to_numpy()

    # each reference FE's value at its lowest-coded level per component
    shifts: dict[str, np.ndarray] = {}
    for key, li, goff in order[1:]:
        best_code = np.full(n_comp, np.iinfo(np.int64).max, np.int64)
        best_val = np.zeros((n_comp, m))
        if li is None:
            L = next(L for k, _, L in plan.global_fes if k == key)
            lev = np.flatnonzero(used[goff : goff + L])  # ascending: the first per component is the lowest
            cg = gid[goff + lev]
            first = np.unique(cg, return_index=True)[1]
            best_code[cg[first]] = lev[first]
            best_val[cg[first]] = cross[key]["value"][lev[first]]
        else:
            for r in res:
                if key not in r["mins"]:
                    continue
                lc, code, val = r["mins"][key]
                cg = comp_lookup[r["shard"]][lc]
                better = code < best_code[cg]
                best_code[cg[better]] = code[better]
                best_val[cg[better]] = val[better]
        shifts[key] = best_val
    total = sum(shifts.values()) if shifts else np.zeros((n_comp, m))

    def shift_of(key):
        if not order or key not in {k for k, *_ in order}:
            return None
        return total if key == order[0][0] else -shifts[key]

    # crossing FEs: shift in place, then write
    for (key, col, L), o in zip(plan.global_fes, offs):
        cv = cross[key]
        sh = shift_of(key)
        if sh is not None and cv.get("value") is not None:
            ok = ~np.isnan(cv["value"][:, 0])
            cv["value"][ok] += sh[gid[o : o + L][ok]]
        present = ~np.isnan(_any_values(cv)[:, 0])
        lev = np.flatnonzero(present)
        cols: dict = {col: pl.Series(lev, dtype=pl.UInt32)}
        comp = gid[o + lev] if plan.fe_intercept(key) else np.full(len(lev), -1, np.int64)
        cols["component"] = comp
        cf = _stack(plan, key, cv, lev, m)
        cols.update(value_columns(plan, key, cf, ys))
        labels = (
            ds.scan([col, *fe_components(key)])
            .group_by(col)
            .agg([pl.col(c).first() for c in fe_components(key)])
            .with_columns(pl.col(col).cast(pl.UInt32))
            .collect(engine="streaming")
        )
        frame = pl.DataFrame(cols).join(labels, on=col, how="left")
        frame = frame.select(
            [col, *fe_components(key), "component", *[c for c in cols if c not in (col, "component")]]
        )
        frame.write_parquet(out_dir / f"{key}.parquet")

    # nested FEs: each shard's part, its components and shift
    for key, _ in plan.local_fes:
        parts = sorted((tmp / key).glob("part-*.parquet"))
        if not parts:
            continue
        lf = pl.scan_parquet([str(p) for p in parts]).join(cmap.lazy(), on=["_shard", "_lcomp"], how="left")
        sh = shift_of(key)
        if sh is not None:
            names = list(value_columns(plan, key, np.zeros((0, 1 + len(plan.fe_slopes(key)), m)), ys))[:m]
            st_tab = pl.DataFrame({"component": np.arange(n_comp, dtype=np.int64),
                                   **{f"_sh{j}": sh[:, j] for j in range(m)}})  # fmt: skip
            lf = lf.join(st_tab.lazy(), on="component", how="left").with_columns(
                [(pl.col(nm) + pl.col(f"_sh{j}")).alias(nm) for j, nm in enumerate(names)]
            )
        if not plan.fe_intercept(key):
            lf = lf.with_columns(pl.lit(-1, pl.Int64).alias("component"))
        col = fe_column(key)
        vals = list(value_columns(plan, key, np.zeros((0, 1 + len(plan.fe_slopes(key)), m)), ys))
        lf = lf.select([col, *fe_components(key), "component", *vals]).sort(col)
        lf.sink_parquet(str(out_dir / f"{key}.parquet"), engine="streaming")
    shutil.rmtree(tmp, ignore_errors=True)
    return {"components": int(n_comp), "converged": converged}


def _any_values(cv: dict) -> np.ndarray:
    if cv.get("value") is not None:
        return cv["value"]
    return next(iter(cv["slopes"].values()))


def _stack(plan, key: str, cv: dict, lev: np.ndarray, m: int) -> np.ndarray:
    parts = []
    if plan.fe_intercept(key):
        parts.append(cv["value"][lev])
    for v in plan.fe_slopes(key):
        parts.append(cv["slopes"][v][lev])
    return np.stack(parts, axis=1) if parts else np.zeros((len(lev), 0, m))


def in_memory(plan, cross: dict) -> dict:
    """Result.fixef: each crossing FE's values by level code, {term: {y: array}}, the slopes
    as fixest names them (fe[[x]])."""
    ys = list(plan.formula.depvars)
    out = {}
    for key, cv in cross.items():
        if cv.get("value") is not None:
            out[key] = {y: cv["value"][:, j].copy() for j, y in enumerate(ys)}
        for v, arr in cv.get("slopes", {}).items():
            out[f"{key}[[{v}]]"] = {y: arr[:, j].copy() for j, y in enumerate(ys)}
    return out


# ---------------------------------------------------------------------------------------
# IV and cells: the residual, fitted on the FEs alone
# ---------------------------------------------------------------------------------------


def shard_resid(plan, shard_id: int, files: list[str], st: dict) -> dict:
    """r = y - x'b (IV: with the endogenous regressors' own values) on the shard's rows after
    listwise deletion, null elsewhere, as a sidecar aligned to the shard's raw rows. Columns
    are named as the outcomes, so the refit reads them in their place."""
    import pyarrow.parquet as pq

    from .worker import ROW, _load, _outcome_block, _reported_columns

    t0 = time.perf_counter()
    df = _load(plan, files, extra=(ROW,), shard_id=shard_id)
    n = df.height
    ys = list(plan.formula.depvars)
    m = len(ys)
    Yb = _outcome_block(plan, df, n)
    r = Yb[:, :m].copy()
    if len(st["xb_idx"]):
        r -= _reported_columns(plan, df, n)[:, st["xb_idx"]] @ st["xb_beta"]
    if st.get("endog_beta") is not None:
        r -= Yb[:, m:] @ st["endog_beta"]
    n0 = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    full = np.full((n0, m), np.nan)
    full[df[ROW].to_numpy()] = r
    out = pl.DataFrame({y: full[:, j] for j, y in enumerate(ys)}).with_columns(pl.all().fill_nan(None))
    p = Path(st["dir"]) / f"part-{shard_id:05d}.parquet"
    pt = p.with_suffix(".parquet.tmp")
    out.write_parquet(pt)
    os.replace(pt, p)
    return {"shard": shard_id, "n": n, "timing": {"total": time.perf_counter() - t0}}
