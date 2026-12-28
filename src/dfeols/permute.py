# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Permutation (randomization) inference and placebo dates in sessions: `Session.permute`,
`Session.placebo`.

The treatment is reassigned as the design could have assigned it, `draws` times, and the
model refitted on each placebo. Each draw is a column made on the shards and demeaned on the
session's FEs like a created variable (`demean_once(placebo=...)`), in batches; nothing but
the draws' statistics is kept.

Assignment is by unit (`by=`): the units' treatment paths are shuffled among the units,
within strata (`within=`, constant within a unit) if given. With `time=`, a unit's path is its
treatment at each time, so a state that adopted in 2004 hands that path to another state
(staggered timing kept); without it the treatment must be constant within a unit. With
`attribute=`, what is shuffled is an attribute of the units (an umpire's race), and the
treatment is recomputed from its expression on every row (the race match of umpire and
pitcher). Each draw's permutation comes from its own child of the seed's SeedSequence, so
draws do not depend on the batching.

Interactions of the treatment (`interactions=`, a regressor -> its expression in the
treatment's name, e.g. {"upm_x_q": "upm * questec"}; i() terms on the treatment by default)
are permuted jointly: each is recomputed from the draw's placebo treatment, and the draw
replaces the treatment and all of them in the model. The test is on `test=` (default the
treatment); every permuted term's draws and p-value are kept.

Without `by=`, single rows are permuted (within `within=` strata, a column of the rows): the
design randomized each observation. The treatment's values are a multiset over the rows, so a
uniform permutation of them is: split each value's count across the shards by a multivariate
hypergeometric draw (the coordinator, from draw k's seed), then shuffle each shard's share
over its rows (the shard, from the seed of draw k and shard). Exact for any treatment with at
most MAX_ROW_VALUES distinct values (binary, multi-arm, doses); a continuous one is refused.

Statistics: `"coef"`, the placebo coefficient, from the cross-products alone (no pass over the
data beyond demeaning the draws); `"t"`, the placebo t statistic under the model's vcov, which
for hetero and CRV1 takes one pass per batch for the meats. The p-value is two-sided,
(1 + #{|s_k| >= |s_obs|}) / (1 + K) over the K draws whose placebo was not collinear.

Fisher's randomization test; the studentized version is valid more broadly under
heterogeneous effects (Chung and Romano 2013, Ann. Statist. 41(2); DiCiccio and Romano 2017,
JASA 112(519)).

IV models (`_iv_draws`): the treatment is an excluded instrument or an exogenous regressor. Each
draw's k-class fit (2SLS, LIML, Fuller: the model's) is solved from the Gram matrix of the
outcomes, endogenous, exogenous and instruments with the draw's columns in the permuted ones'
places, as Session.fit solves it; for hetero and CRV1 the meat pass applies each draw's own maps
(residuals T A, score regressors T H). With an instrument permuted, the endogenous regressor's
statistic is tested: the randomization test of no effect (Imbens and Rosenbaum 2005). A draw
whose placebo instrument leaves the model unidentified, or a column collinear, counts as
collinear. Placebo dates of an IV model shift an instrument or exogenous regressor and add each
lead as one more exogenous regressor (PLACEBO_TERM), the real one kept: the reduced-form lead.

Placebo dates (`Session.placebo`) use the same machinery with each unit its own donor and the
path moved in time: shift -k puts the treatment k periods early (an event-study lead). The
shifted column is added to the model, next to the real treatment, so its coefficient is a
negative control: zero absent anticipation and pre-trends. Shifts move along the sorted times
observed in the sample (not calendar arithmetic); beyond the first or last time the path is
held at its end value, and those cells are counted. A unit not observed at a shifted time has
no path value there (refused). With `expression=`, the treatment as a formula in the time
column (e.g. `year >= entry`), the shifted treatment is that formula evaluated at time - shift
on each row (calendar arithmetic, in the time column's units): exact whatever the gaps, and no
end values.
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
CHECK_COLS = ("__pchk_e", "__pchk_t")  # prefixes: expression i, and what it must reproduce
MAX_ROW_VALUES = 1000  # distinct treatment values a row permutation splits across shards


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


def _row_values(pz: dict, df: pl.DataFrame, shard_id: int | None) -> np.ndarray:
    """Row permutation: n x b, each draw's share of the treatment values for this shard
    (pz["split"][shard_id], per stratum) shuffled over the shard's rows in that stratum."""
    n, b = df.height, len(pz["names"])
    V = np.zeros((n, b))
    if not n:
        return V
    if shard_id is None or shard_id not in pz["split"]:
        raise RuntimeError(f"row permutation: shard {shard_id} has rows but no share of the treatment")
    sidx, X = pz["split"][shard_id]
    codes = _lookup(df[pz["within"]], pz["strata_keys"]) if pz.get("within") else np.zeros(n, np.int64)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.r_[sidx, sidx + 1])
    want = X[:, :, 0].sum(1) if b else np.zeros(len(sidx), np.int64)
    got = bounds[len(sidx) :] - bounds[: len(sidx)]
    if (codes < 0).any() or got.sum() != n or (got != want).any():
        raise RuntimeError(
            f"row permutation: shard {shard_id}'s rows ({n:,}) are not the rows the assignment "
            f"pass counted ({int(want.sum()):,})"
        )
    vals = np.asarray(pz["values"], np.float64)
    for j, k in enumerate(pz["draws"]):
        rng = np.random.default_rng(np.random.SeedSequence(pz["seed"], spawn_key=(k, shard_id + 1)))
        for i in range(len(sidx)):
            rows = order[bounds[i] : bounds[len(sidx) + i]]
            v = np.repeat(vals, X[i, :, j])
            rng.shuffle(v)
            V[rows, j] = v
    return V


def placebo_columns(
    pz: dict, df: pl.DataFrame, loaded: dict | None, shard_id: int | None = None
) -> pl.DataFrame:
    """The batch's placebo treatments on a shard's settled rows. Paths: row i of unit u at time
    t gets P[donor[u, k], t - shift[k]] for draw k (shift 0 for permutations). Attributes: the
    treatment expression evaluated with the attribute column replaced by P[donor[u, k]]. Rows
    with no value are counted in loaded["created_missing"] (demean_once refuses the batch) and
    set to 0. With pz["extra"] (interactions of the treatment), each draw's terms too,
    named after the draw's column with a suffix _i."""
    names = list(pz.get("base") or pz["names"])
    n = df.height
    if pz.get("rows"):
        V = _row_values(pz, df, shard_id)
        return _with_terms(pz, df, names, V, loaded)
    u = _lookup(df[pz["by"]], pz["unit_keys"])
    bad = u < 0
    D = pz["donor"][np.where(bad, 0, u)]  # n x b
    if not n:
        V = np.zeros((0, len(names)))
    elif pz.get("calendar"):  # placebo dates from the treatment's formula at time - shift
        from .expr import compile as _expr

        e, tc = _expr(pz["expression"]), pz["time"]
        tv = df[tc].cast(pl.Float64)
        cols = [
            df.with_columns((tv - s).alias(tc)).select(e).to_series().cast(pl.Float64).to_numpy()
            for s in pz["shift"]
        ]
        V = np.column_stack(cols)
    elif pz.get("attribute"):
        from .expr import compile as _expr

        e = _expr(pz["expression"])
        cols = []
        for j in range(len(names)):
            a = np.asarray(pz["P"][D[:, j]], np.float64)
            a[bad] = np.nan
            col = pl.Series(pz["attribute"], a).fill_nan(None)
            cols.append(df.with_columns(col).select(e).to_series().cast(pl.Float64).to_numpy())
        V = np.column_stack(cols)
    elif pz.get("time"):
        t = _lookup(df[pz["time"]], pz["time_keys"])
        bad |= t < 0
        tt = np.where(t < 0, 0, t)[:, None]
        if pz.get("shift") is not None:
            tt = np.clip(tt - np.asarray(pz["shift"], np.int64)[None, :], 0, len(pz["time_keys"]) - 1)
        V = pz["P"][D, tt]
    else:
        V = pz["P"][D]
    V = np.asarray(V, np.float64).reshape(n, len(names))
    V[bad] = np.nan
    miss = ~np.isfinite(V)
    if loaded is not None:
        cm = loaded.setdefault("created_missing", {})
        for j, nm in enumerate(names):
            cm[nm] = cm.get(nm, 0) + int(miss[:, j].sum())
    V[miss] = 0.0
    return _with_terms(pz, df, names, V, loaded)


def _with_terms(pz: dict, df: pl.DataFrame, names: list, V: np.ndarray, loaded: dict | None):
    """The draws' columns, and each draw's interaction terms: pz["extra"]'s expressions with
    the treatment's column (pz["treat"]) replaced by the draw."""
    cols = [pl.Series(nm, V[:, j]) for j, nm in enumerate(names)]
    extra = pz.get("extra") or []
    if extra:
        from .expr import compile as _expr

        es = [_expr(e) for _, e in extra]
        cm = loaded.setdefault("created_missing", {}) if loaded is not None else None
        for j, nm in enumerate(names):
            d2 = df.with_columns(pl.Series(pz["treat"], V[:, j]))
            out = d2.select([e.cast(pl.Float64).alias(f"{nm}_{i}") for i, e in enumerate(es)])
            for c in out.columns:
                a = out[c].to_numpy().astype(np.float64)
                miss = ~np.isfinite(a)
                if cm is not None:
                    cm[c] = cm.get(c, 0) + int(miss.sum())
                a[miss] = 0.0
                cols.append(pl.Series(c, a))
    return df.with_columns(cols)


def assign_task(
    plan, sid: int, files: list[str], keys: list[str], within: str | None, rows: bool = False
) -> dict:
    """Per shard: the treatment's min and max per (unit[, time]) on the session's rows, and
    the strata's per unit; with `rows`, the count of rows per ([within,] treatment value)."""
    from .worker import _prepare

    df, _, _, _ = _prepare(
        plan, sid, files, {}, extra=tuple(dict.fromkeys([*keys, *([within] if within else [])]))
    )
    nchk = sum(1 for c in df.columns if c.startswith(CHECK_COLS[0]))
    chk = [0.0] * nchk  # each expression against what it must reproduce: largest difference
    if df.height and nchk:
        chk = list(
            df.select(
                [
                    (pl.col(f"{CHECK_COLS[0]}{i}") - pl.col(f"{CHECK_COLS[1]}{i}")).abs().max()
                    for i in range(nchk)
                ]
            )
            .fill_null(np.inf)
            .row(0)
        )
    if rows:
        g = [*([within] if within else []), TREAT_COL]
        return {"table": df.group_by(g).len("n").with_columns(sid=pl.lit(sid)), "n": df.height, "check": chk}
    aggs = [pl.col(TREAT_COL).min().alias("dmin"), pl.col(TREAT_COL).max().alias("dmax")]
    if within:
        aggs += [pl.col(within).min().alias("wmin"), pl.col(within).max().alias("wmax")]
    return {"table": df.group_by(keys).agg(aggs), "n": df.height, "check": chk}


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


def _created(treat_expr: str, check) -> tuple:
    out = ((TREAT_COL, treat_expr),)
    for i, (e, t) in enumerate(check or ()):
        out += ((f"{CHECK_COLS[0]}{i}", e), (f"{CHECK_COLS[1]}{i}", t))
    return out


def assignment(
    spec,
    ds,
    base,
    executor,
    treat_expr: str,
    by: str,
    time_col: str | None,
    within: str | None,
    prog,
    check: list[tuple[str, str]] | None = None,
    what: str = "the treatment",
):
    """The design's assignment over the session's rows: sorted unit keys, sorted time keys
    (or None), P (units x times, NaN where a unit is not observed; a vector without time),
    and each unit's stratum code. Refuses a treatment (`what`) that varies within
    (unit[, time]) or strata that vary within a unit. `check` [(expression, what it must
    reproduce)]: the largest absolute difference of each on the session's rows, as "check"."""
    plan = _sample_plan(spec, ds, base, _created(treat_expr, check))
    keys = [by] + ([time_col] if time_col else [])
    parts: list[pl.DataFrame] = []
    worst = [0.0] * len(check or ())

    def on(tid, r):
        if r["n"]:
            parts.append(r["table"])
            worst[:] = np.maximum(worst, r["check"]).tolist()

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
            f"{what} varies within {where} on {var.height:,} of {tab.height:,} cells "
            f"(e.g. {var.row(0, named=True)}){hint}: permutation reassigns whole units' "
            + ("values" if what != "the treatment" else "paths")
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
    return {
        "unit_keys": unit_keys,
        "time_keys": time_keys,
        "P": P,
        "strata": strata,
        "cells": tab.height,
        "check": worst,
    }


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


def row_assignment(spec, ds, base, executor, treat_expr: str, within: str | None, prog, check=None) -> dict:
    """Row permutation's assignment: the treatment's distinct values, the strata's keys, and
    per shard the strata it has and its count of each value in them ({sid: (strata, S x V)}).
    Refuses more than MAX_ROW_VALUES distinct values and null strata."""
    plan = _sample_plan(spec, ds, base, _created(treat_expr, check))
    parts: list[pl.DataFrame] = []
    worst = [0.0] * len(check or ())

    def on(tid, r):
        if r["n"]:
            parts.append(r["table"])
            worst[:] = np.maximum(worst, r["check"]).tolist()

    tasks = [
        (s["id"], max(s["rows"], 1), (plan, s["id"], ds.shard_paths(s), [], within, True)) for s in ds.shards
    ]
    prog.add_stage("assignment", {s["id"]: max(s["rows"], 1) for s in ds.shards}, title="treatment counts")
    prog.start("assignment")
    executor.run(assign_task, tasks, on, prog, "assignment")
    prog.finish("assignment", log=False)
    if not parts:
        raise ValueError("the session's sample has no rows")
    tab = pl.concat(parts)
    if within and tab[within].null_count():
        nn = int(tab.filter(pl.col(within).is_null())["n"].sum())
        raise ValueError(f"within={within!r} is missing on {nn:,} of the session's rows")
    values = tab[TREAT_COL].unique().sort().to_numpy()
    if len(values) > MAX_ROW_VALUES:
        raise ValueError(
            f"the treatment takes {len(values):,} distinct values on the session's rows: permuting "
            f"single rows splits each value's count across the shards, for at most "
            f"{MAX_ROW_VALUES:,} values (a discrete treatment); pass by= to permute units"
        )
    strata_keys = tab[within].unique().sort().to_numpy() if within else np.zeros(1, np.int64)
    vi = _lookup(tab[TREAT_COL], values)
    si = _lookup(tab[within], strata_keys) if within else np.zeros(tab.height, np.int64)
    sids = tab["sid"].to_numpy()
    cnt = tab["n"].to_numpy().astype(np.int64)
    counts = {}
    for sid in np.unique(sids):
        m = sids == sid
        sidx, inv = np.unique(si[m], return_inverse=True)
        C = np.zeros((len(sidx), len(values)), np.int64)
        np.add.at(C, (inv, vi[m]), cnt[m])
        counts[int(sid)] = (sidx.astype(np.int64), C)
    return {
        "values": values,
        "strata_keys": strata_keys,
        "counts": counts,
        "cells": int(cnt.sum()),
        "strata": len(strata_keys),
        "check": worst,
    }


def row_split(a: dict, seed: int, draws: range) -> dict:
    """{sid: (strata, S_h x V x len(draws))}: draw k's count of each treatment value on each
    shard's rows of each stratum. Within a stratum, shard by shard in id order, a multivariate
    hypergeometric draw of the shard's rows from the values not yet placed, from child k of
    SeedSequence(seed) (so a draw is the same whatever the batching); with the shards' shuffles
    (`_row_values`) a uniform permutation of the treatment over the stratum's rows."""
    V, S = len(a["values"]), len(a["strata_keys"])
    sids = sorted(a["counts"])
    tot = np.zeros((S, V), np.int64)
    for sidx, C in a["counts"].values():
        tot[sidx] += C
    out = {
        sid: (a["counts"][sid][0], np.zeros((*a["counts"][sid][1].shape, len(draws)), np.int64))
        for sid in sids
    }
    for j, k in enumerate(draws):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))
        rem = tot.copy()
        for sid in sids:
            sidx, C = a["counts"][sid]
            X = out[sid][1]
            for i, s in enumerate(sidx):
                n = int(C[i].sum())
                x = rem[s].copy() if n == rem[s].sum() else rng.multivariate_hypergeometric(rem[s], n)
                X[i, :, j] = x
                rem[s] -= x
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
    by: str | None  # None: single rows permuted
    time: str | None
    within: str | None
    seed: int
    rows: int
    units: int
    attribute: str | None = None
    expression: str | None = None
    test: str | None = None  # the tested regressor (default the treatment)
    interactions: dict = field(default_factory=dict)  # permuted jointly: regressor -> expression
    terms: dict = field(default_factory=dict)  # every permuted term: observed, draws, coefs, p_value
    ses: dict = field(default_factory=dict)  # outcome -> the draws' SEs (stat "t")
    timing: dict = field(default_factory=dict)
    path: str = ""

    def summary(self) -> str:
        what = f"{self.attribute} of" if self.attribute else "treatment of"
        lines = [
            f"permutation test: {self.model}, treatment {self.treatment}"
            + (f" = {self.expression}" if self.attribute else "")
            + (f", jointly with {', '.join(self.interactions)}" if self.interactions else "")
            + (f", testing {self.test}" if self.test and self.test != self.treatment else "")
            + (
                f", {self.K} draws of the {what} {self.units:,} {self.by} units"
                if self.by
                else f", {self.K} draws of the treatment over {self.rows:,} rows"
            )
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
                f"  {y}: coef {o['coef']:.6g} (analytic se {o['se']:.4g}); placebo coef mean "
                f"{c.mean() if len(c) else float('nan'):.4g}, sd "
                f"{c.std(ddof=1) if len(c) > 1 else float('nan'):.4g}; "
                f"randomization p = {self.p_value[y]:.4g}"
            )
        for o, t in self.terms.items():
            if o == (self.test or self.treatment):
                continue
            for y, ob in t["observed"].items():
                lines.append(f"  {y}, {o}: coef {ob['coef']:.6g}; randomization p = {t['p_value'][y]:.4g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @classmethod
    def load(cls, path) -> Permutation:
        doc = json.loads(Path(path).read_text())
        doc["path"] = str(path)
        return cls(**{k: _nan(doc[k]) for k in cls.__dataclass_fields__ if k in doc})


@dataclass
class Placebo:
    """Placebo dates' result (`Session.placebo`): for each shift, the shifted treatment's
    coefficient and SE in the model with the real treatment kept."""

    model: str
    treatment: str
    shifts: list
    unit: str
    time: str
    vcov: str
    observed: dict  # outcome -> the model's own {"coef", "se"} of the treatment (or of `estimate`)
    coef: dict  # outcome -> per shift
    se: dict  # outcome -> per shift
    edge_cells: dict  # shift -> unit-times whose shifted time is beyond the observed times
    rows: int
    units: int
    timing: dict = field(default_factory=dict)
    path: str = ""
    expression: str | None = None  # placebo dates from the treatment's formula at time - shift
    cluster: str | None = None
    influence: str | None = None  # file beside path: each shift's per-cluster influence
    estimate: str | None = None  # the coefficient `observed` is (default the treatment; IV: the endogenous)

    def influences(self):
        """Each shift's per-cluster influence (`dfeols.influence.Influence`, coefficients
        named as in `controls`), kept for one-way clustered placebos; None otherwise."""
        from . import influence as _influence

        if not (self.influence and self.path):
            return None
        return _influence.load(Path(self.path).parent / self.influence)

    def controls(self, y: str | None = None) -> list[tuple[str, float, float]]:
        """(name, coef, se) per shift: negative controls for `calibrate`."""
        y = y or next(iter(self.coef))
        return [
            (f"{self.treatment} {s:+d}", b, e)
            for s, b, e in zip(self.shifts, self.coef[y], self.se[y])
            if np.isfinite(b) and np.isfinite(e)
        ]

    def summary(self) -> str:
        how = (
            f"= {self.expression} at {self.time} - shift"
            if self.expression
            else f"shifted along {self.time} within {self.units:,} {self.unit} units"
        )
        lines = [
            f"placebo dates: {self.model}, {self.treatment} {how}, "
            f"added next to {self.treatment} ({self.vcov})"
        ]
        for y in self.coef:
            o = self.observed[y]
            lines.append(f"  {y}: {self.estimate or self.treatment} {o['coef']:.6g} (se {o['se']:.4g})")
            for s, b, e in zip(self.shifts, self.coef[y], self.se[y]):
                edge = self.edge_cells.get(str(s), 0)
                lines.append(
                    f"    shift {s:+d}: {b:.6g} (se {e:.4g}, t {b / e:.3g})"
                    + (f"; {edge:,} unit-times held at the end value" if edge else "")
                )
        t = [
            abs(b / e)
            for y in self.coef
            for b, e in zip(self.coef[y], self.se[y])
            if np.isfinite(b) and e > 0
        ]
        if t and max(t) >= 1.96:
            lines += [
                f"  note: placebo dates differ from zero (largest |t| {max(t):.3g}): the estimate",
                "  likely carries bias that more rows will not remove. With staggered adoption, TWFE's",
                "  leads can also come from comparisons with already-treated units: fit dfeols.did2s",
                "  with event-time terms (its first stage uses untreated rows only). Leads that remain",
                "  there point to a pre-trend.",
            ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @classmethod
    def load(cls, path) -> Placebo:
        doc = json.loads(Path(path).read_text())
        doc["path"] = str(path)
        return cls(**{k: _nan(doc[k]) for k in cls.__dataclass_fields__ if k in doc})


def _nan(v):
    """JSON null back to NaN in per-draw lists (and dicts of them)."""
    if isinstance(v, list):
        return [float("nan") if x is None else x for x in v]
    if isinstance(v, dict):
        return {k: _nan(x) for k, x in v.items()}
    return v


def _num(v: float):
    return None if not np.isfinite(v) else float(v)


def p_value(draws: np.ndarray, observed: float) -> float:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d) or not np.isfinite(observed):
        return float("nan")
    hit = np.abs(d) >= abs(observed) * (1 - 1e-12)
    return float((1 + hit.sum()) / (1 + len(d)))


def _shift_cells(P: np.ndarray, shifts: list[int]) -> dict:
    """Per shift: observed unit-times whose shifted time is beyond the observed times (held at
    the end value). Refuses a shift that lands on a time the unit is not observed."""
    obs = np.isfinite(P)
    T = P.shape[1]
    edge = {}
    for s in shifts:
        src = np.arange(T) - s
        out = (src < 0) | (src >= T)
        srcc = np.clip(src, 0, T - 1)
        gap = obs & ~obs[:, srcc]
        if gap.any():
            raise ValueError(
                f"shift {s:+d}: {int(gap.sum()):,} unit-times whose unit is not observed "
                f"{abs(s)} time{'s' if abs(s) > 1 else ''} {'later' if s < 0 else 'earlier'} "
                "(placebo dates need each unit observed at every time from its first to its last)"
            )
        edge[str(s)] = int(obs[:, out].sum())
    return edge


def _interaction_terms(given: dict, treat: str, kept: list, collinear: list, d) -> list[tuple[str, str]]:
    """The model's interactions of the treatment, each with its expression in the treatment's
    name: `given` ({regressor: expression}), and the i() terms on the treatment the session
    made (`c::level:treat`, (c == level) * treat). Refuses any other regressor named as one
    (a:b) and given ones that are not regressors."""
    import ast

    from .expr import columns as _expr_columns
    from .expr import parse as _parse

    out = []
    for o, e in given.items():
        if o == treat or o not in kept:
            why = (
                "is the treatment"
                if o == treat
                else ("was dropped as collinear" if o in collinear else "is not a regressor of the model")
            )
            raise ValueError(f"interactions: {o!r} {why}")
        if treat not in _expr_columns(e):
            raise ValueError(f"interactions: {o!r} = {e!r} does not use {treat!r}")
        out.append((o, e))
    for o in kept:
        parts = o.split(":")
        if o == treat or o in given or treat not in parts:
            continue
        stored = d.expression(o)
        if "::" in o and stored is not None:  # an i() term the session made: c::level:x:...
            node = _parse(stored)
            while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                node = node.left
            conts = o.split("::", 1)[1].split(":")[1:]
            out.append((o, " * ".join([f"({ast.unparse(node)})", *conts])))
            continue
        raise NotImplementedError(
            f"{o!r} involves {treat!r}: permuting {treat} alone would leave it at the observed "
            f"assignment; pass interactions={{{o!r}: <its expression in {treat}>}} to permute it jointly"
        )
    # created regressors built on the treatment (its column, or its expression spelled out)
    from .expr import canonical as _canon

    texp = d.expression(treat)
    done = {o for o, _ in out}
    for o in kept:
        e = d.expression(o)
        if o == treat or o in done or e is None:
            continue
        uses = (texp is None and treat in _expr_columns(e)) or (
            texp is not None and _canon(texp) in _canon(e) and _canon(texp) != _canon(e)
        )
        if uses:
            raise NotImplementedError(
                f"{o!r} = {e!r} is built on {treat!r}: permuting {treat} alone would leave it at "
                f"the observed assignment; pass interactions={{{o!r}: <its expression in {treat}>}}"
            )
    return out


PLACEBO_TERM = "__placebo"  # an IV placebo date's lead among the exogenous regressors (_iv_draws)


def _iv_draws(r, names, block, m_b, ys, endog, others_x, others_z, exog_set, Gm, pos, raw_ss, N, estimator,
              fuller, vtype, added: bool = False) -> list:  # fmt: skip
    """IV permutation (an instrument or exogenous regressor permuted): each draw's k-class fit
    from the cross-products, as Session.fit solves it (iv.solve on the Gram matrix of the
    outcomes, endogenous, exogenous and instruments, the draw's columns in the permuted ones'
    places; `added`, placebo dates: the draw is one more exogenous regressor, PLACEBO_TERM, next to
    the model's own). Per draw (j, Solution, its columns T_j for the meat's maps, RSS per outcome),
    or None when a column is collinear or the draw leaves the model unidentified."""
    from types import SimpleNamespace

    from . import iv as _iv

    base = [*ys, *endog, *others_x, *others_z]
    ib = [pos[n] for n in base]
    cn = r["cross_names"]
    cb = [cn.index(n) for n in base]
    Gbb = Gm[np.ix_(ib, ib)]
    raw_b = None if raw_ss is None else raw_ss[ib]
    out: list = []
    for j in range(len(names) // m_b):
        ix = list(range(j * m_b, (j + 1) * m_b))
        dn = [names[i] for i in ix]
        Gdb = r["cross"][np.ix_(ix, cb)]
        Gf = np.block([[Gbb, Gdb.T], [Gdb, r["gram"][np.ix_(ix, ix)]]])
        at = {n_: i for i, n_ in enumerate([*base, *dn])}
        rawf = None if raw_b is None or r.get("raw_ss") is None else np.r_[raw_b, r["raw_ss"][ix]]
        if added:
            xd, zd, xnames, znames = dn, [], [PLACEBO_TERM], []
        else:
            xd = [dn[i] for i, o in enumerate(block) if o in exog_set]
            zd = [dn[i] for i, o in enumerate(block) if o not in exog_set]
            xnames = [o for o in block if o in exog_set]  # reported under the model's names
            znames = [o for o in block if o not in exog_set]
        Xn = [*others_x, *xd]
        Zn, Yn = [*Xn, *others_z, *zd], [*ys, *endog]
        iz, iy = [at[n_] for n_ in Zn], [at[n_] for n_ in Yn]
        plan_iv = SimpleNamespace(
            formula=SimpleNamespace(depvars=tuple(ys)), endog_names=list(endog), colnames=[*others_x, *xnames],
            inst_names=[*others_z, *znames], k_x=len(Zn), sparse_global=False, local_fes=[("fe", "fe")],
            vcov_types=(vtype,),
        )  # fmt: skip
        acc = {"ZtZ": Gf[np.ix_(iz, iz)], "ZtY": Gf[np.ix_(iz, iy)], "YtY": Gf[np.ix_(iy, iy)],
               "ref": None if rawf is None else rawf[iz], "ref_y": None if rawf is None else rawf[iy]}  # fmt: skip
        try:
            sol = _iv.solve(plan_iv, acc, N, estimator=estimator, fuller=fuller)
        except (ValueError, np.linalg.LinAlgError):  # not identified by this draw's instrument
            out.append(None)
            continue
        if sol.dropped:
            out.append(None)
            continue
        T_j = [*Yn, *(Zn[i] for i in sol.lin["cols"])]
        it = [at[n_] for n_ in T_j]
        A = sol.lin["A"]
        rss = np.einsum("tj,tu,uj->j", A, Gf[np.ix_(it, it)], A)
        out.append((j, sol, T_j, rss))
    return out


def _iv_stats(s, rng_k, ys, tested, stat, vtype, meats, N, fe_levels, nested, G, C, S, SE, term=None,
              kept=None) -> dict:  # fmt: skip
    """One IV draw's coefficients and t statistics, under the model's vcov (as Session.fit).
    `term` maps a tested name to its coefficient's (placebo dates: the treatment -> PLACEBO_TERM).
    With `kept` (the meat's per-cluster score sums, CRV1): {y: psi} of the first tested term's
    coefficient (dfeols.influence), for calibrate."""
    from . import influence as _influence
    from .vcov import df_k as _df_k
    from .vcov import vcov_crv1, vcov_hetero, vcov_iid

    j, sol, _, rss = s
    k = rng_k[j]
    dfk = _df_k(len(sol.coefnames), fe_levels, nested if vtype == "CRV1" else None)
    mi = sol.meat_idx
    term = term or {}
    psi: dict = {}
    first = term.get(tested[0], tested[0])
    for jy, y in enumerate(ys):
        if kept is not None and first in sol.coefnames:
            c_ = np.sqrt(_influence.crv1_factor(N, dfk, G))
            psi[y] = c_ * (kept[1][jy] @ sol.bread[jy])[:, mi[sol.coefnames.index(first)]]
        V = None
        if stat == "t":
            bread = sol.bread[jy]
            if vtype == "iid":
                V = vcov_iid(bread, rss[jy], N, dfk)
            elif vtype == "hetero":
                V = vcov_hetero(bread, meats[f"k{j}_"]["hetero"][jy], N, dfk)
            else:
                V = vcov_crv1(bread, meats[f"k{j}_"]["crv"][jy], N, dfk, G)
            V = V[np.ix_(mi, mi)]
        for o in tested:
            n_ = term.get(o, o)
            if n_ not in sol.coefnames:
                continue
            i = sol.coefnames.index(n_)
            b = float(sol.coef[i, jy])
            C[o][y][k] = b
            if V is None:
                S[o][y][k] = b
                continue
            SE[o][y][k] = float(np.sqrt(V[i, i]))
            S[o][y][k] = b / SE[o][y][k]
    return psi


def run(mgr, req: dict) -> dict:
    """Manager side of Session.permute and Session.placebo."""
    from . import influence as _influence
    from .expr import columns as _expr_columns
    from .expr import expand as _expand
    from .linalg import collinear_keep, solve_spd
    from .prep import Dataset
    from .progress import Progress
    from .results import Result
    from .session import (
        _cluster_names,
        _cluster_setup,
        _MeatAcc,
        _now,
        _part_path,
        _write_json,
        demean_once,
        model_meat,
    )
    from .vcov import df_k as _df_k
    from .vcov import vcov_crv1, vcov_hetero, vcov_iid

    t0 = time.time()
    kind = "placebo" if req.get("type") == "placebo" else "permute"
    ref = req.get("model")
    entry = next((m for m in reversed(mgr.models) if m["label"] == ref or str(m["n"]) == str(ref)), None)
    if entry is None:
        raise KeyError(f"no model {ref!r} in this session ({', '.join(m['label'] for m in mgr.models)})")
    treat = req.get("treatment")
    batch = int(req.get("batch") or 20)
    attr = expression = None
    shifts: list[int] = []
    if kind == "permute":
        by, time_col, within = req.get("by"), req.get("time"), req.get("within")
        attr = req.get("attribute")
        stat = req.get("stat") or "t"
        K = int(req.get("draws") or 1000)
        if stat not in STATS:
            raise ValueError(f"stat must be one of {STATS}, not {stat!r}")
        if not by and (attr or time_col):
            raise ValueError(
                f"{'attribute=' if attr else 'time='} needs by= (the unit whose "
                f"{'attribute' if attr else 'path'} is shuffled); without by= single rows are permuted"
            )
        if attr and time_col:
            raise ValueError("attribute= permutes a fixed attribute of the units; time= does not apply")
    else:
        by, time_col, within = req.get("unit"), req.get("time"), None
        stat = "t"
        shifts = [int(s) for s in req.get("shifts") or []]
        expression = req.get("expression")
        if not by or not time_col:
            raise ValueError("placebo dates need unit= and time=")
        if not shifts or 0 in shifts or len(set(shifts)) != len(shifts):
            raise ValueError(f"shifts must be distinct nonzero integers, not {req.get('shifts')!r}")
        K = len(shifts)
    if K < 1 or batch < 1:
        raise ValueError("draws and batch must be at least 1")
    d = mgr.data
    spec = mgr.spec
    ds = Dataset.open(spec.data)
    for c in (by, time_col, within, attr):
        if c and c not in ds.columns:
            raise KeyError(f"{c!r} is not a column of the prepared data")
    # the model's terms from its Result: the stored formula has i() terms expanded to level
    # names (count::1), which do not parse as a formula again
    res = Result.load(mgr.dir / entry["dir"] / "result.json")
    is_iv = bool(res.iv or entry.get("estimator"))
    ys = list(res.outcomes)
    kept = list(res.coefnames)
    xs = kept + list(res.collinear)
    endog: list = []
    insts: list = []
    pool = kept  # what can be permuted: a regressor; IV: an exogenous regressor or an instrument
    if is_iv:
        endog = [e for e in res.iv["endogenous"] if e in kept]
        insts = [z for z in res.iv["instruments"] if z not in res.collinear]
        pool = [x for x in kept if x not in endog] + insts
        if treat in res.iv["endogenous"]:
            what = "permute" if kind == "permute" else "shift"
            raise ValueError(
                f"{treat!r} is endogenous in {entry['label']}: {what} an instrument (the estimate is then "
                f"{', '.join(endog)}'s) or an exogenous regressor"
            )
    if treat not in pool:
        raise ValueError(
            f"{treat!r} is not a regressor{' or instrument' if is_iv else ''} of {entry['label']}"
            + (" (dropped as collinear)" if treat in xs else "")
            + f": {', '.join(pool)}"
        )
    expr = treat if treat in d.declared else d.expression(treat)
    if expr is None:
        raise ValueError(f"{treat!r} is neither declared nor created in this session")
    replace = kind == "permute"  # the draw takes the treatment's place; placebo dates add to it
    defs = {c["name"]: c["expression"] for c in d.created}
    terms: list[tuple[str, str]] = []  # interactions: (regressor, expression in the treatment)
    test = req.get("test") or treat
    if is_iv and treat in insts and not req.get("test"):  # the instrument's effect: on the endogenous
        if len(endog) != 1:
            arg = "test=" if kind == "permute" else "estimate="
            raise ValueError(f"{arg} names the endogenous regressor ({', '.join(endog)})")
        test = endog[0]
    if replace:
        terms = _interaction_terms(req.get("interactions") or {}, treat, pool, list(res.collinear), d)
        if is_iv:
            pass  # checked once the permuted block is known (the endogenous are tested too)
        elif test != treat and test not in [o for o, _ in terms]:
            raise ValueError(
                f"test={test!r} is neither the treatment nor one of its interactions "
                f"({', '.join(o for o, _ in terms) or 'none'})"
            )
    elif req.get("interactions"):
        raise ValueError("interactions= is for permute; placebo dates add a lead of the treatment alone")
    if expression and time_col not in _expr_columns(expression):
        raise ValueError(
            f"expression {expression!r} does not use the time column {time_col!r}: placebo dates "
            "evaluate it at time - shift"
        )
    # on the shards: the expression with the session's other created variables spelled out
    # (the treatment's column is the draw's); the check: with the treatment's too, against
    # the regressor itself
    shard_terms = [(o, _expand(e, {k: v for k, v in defs.items() if k != treat})) for o, e in terms]
    checks = [(_expand(e, {treat: expr}) if expr != treat else e, defs.get(o, o)) for o, e in shard_terms]
    if attr:
        expression = req.get("expression") or (expr if expr != treat else None)
        if not expression:
            raise ValueError(
                f"attribute= needs expression=: how {treat} is computed from {attr!r} on each row "
                "(e.g. 'ump_race == pitcher_race')"
            )
        if attr not in _expr_columns(expression):
            raise ValueError(f"expression {expression!r} does not use the attribute {attr!r}")
    seed = req.get("seed")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2**63))
    seed = int(seed)
    vtype = res.vcov_default
    names_cl = _cluster_names(res.cluster) if vtype == "CRV1" else []
    m = d.manifest
    N = int(m["rows"])
    fe_levels, cls, nested, G, cl = _cluster_setup(m, names_cl)
    # placebo dates keep each shift's per-cluster influence for calibrate (dfeols.influence)
    keep_psi = bool(kind == "placebo" and vtype == "CRV1" and len(cls) == 1 and G and G > 1)
    if keep_psi:
        cls = [dict(cls[0], keep_scores=True)]
        cl = cls[0]
    psi_keep: dict = {}  # shift index k -> {y: psi over psi_codes}
    psi_codes = None

    ta = time.time()
    tag = req.get("id") or int(t0)
    root = mgr.dir / "permutations" / f"run-{tag}"
    prog_dir = mgr.dir / "progress" / f"{kind}-{tag}"
    what_req = (
        f"permuting {attr or treat} in {entry['label']}, {K} draws"
        if kind == "permute"
        else f"placebo dates of {treat} in {entry['label']}, {K} shifts"
    )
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
                "basis": f"{nb} batches of up to {batch} columns; " + est["basis"],
                "workers": mgr._worker_counts(),
                "what": what_req,
                "accepted": _now(),
            },
        )
    prog = Progress(prog_dir, label=f"{entry['label']} {kind}", every=mgr.progress_every)
    edge: dict = {}
    if attr:
        a = assignment(
            spec,
            ds,
            d,
            mgr.executor,
            attr,
            by,
            None,
            within,
            prog,
            check=[(expression, expr), *checks],
            what=f"the attribute {attr!r}",
        )
        if a["check"][0] > 1e-9:
            raise ValueError(
                f"{expression!r} differs from {treat} by up to {a['check'][0]:.3g} on the session's "
                "rows: the expression must reproduce the treatment"
            )
        a["check"] = a["check"][1:]
    elif not by:
        a = row_assignment(spec, ds, d, mgr.executor, expr, within, prog, check=checks)
    elif expression:  # placebo dates from a formula: check it reproduces the treatment
        a = assignment(
            spec, ds, d, mgr.executor, expr, by, time_col, within, prog, check=[(expression, expr)]
        )
        if a["check"][0] > 1e-9:
            raise ValueError(
                f"{expression!r} differs from {treat} by up to {a['check'][0]:.3g} on the session's "
                "rows: the expression must reproduce the treatment"
            )
        a["check"] = []
    else:
        a = assignment(spec, ds, d, mgr.executor, expr, by, time_col, within, prog, check=checks)
        if kind == "placebo":
            edge = _shift_cells(a["P"], shifts)
    for (o, e), c in zip(terms, a.get("check") or []):
        if c > 1e-9:
            raise ValueError(
                f"interaction {o}: {e!r} differs from {o} by up to {c:.3g} on the session's rows: "
                f"the expression (in {treat}) must reproduce the regressor"
            )
    t_assign = time.time() - ta
    U = len(a["unit_keys"]) if by else int(a["cells"])
    E = len(terms)
    block = [treat, *(o for o, _ in terms)] if replace else [treat]  # the draw's columns

    def make_pz(rng_k: range) -> dict:
        pz = _make_pz(rng_k)
        if E:
            pz["base"] = pz["names"]
            pz["names"] = [f"{nm}_{i}" if i >= 0 else nm for nm in pz["base"] for i in range(-1, E)]
            pz["labels"] = [
                lb if i < 0 else f"{terms[i][0]} {lb.split(' ', 1)[1]}"
                for lb in pz["labels"]
                for i in range(-1, E)
            ]
            pz["extra"] = shard_terms
            pz["treat"] = treat
        return pz

    def _make_pz(rng_k: range) -> dict:
        if not by:
            return {
                "names": [f"{PLACEBO_COL}{k}" for k in rng_k],
                "labels": [f"{treat} draw {k + 1}" for k in rng_k],
                "rows": True,
                "by": None,
                "within": within,
                "values": a["values"],
                "strata_keys": a["strata_keys"],
                "seed": seed,
                "draws": list(rng_k),
                "split": row_split(a, seed, rng_k),
            }
        pz = {
            "names": [f"{PLACEBO_COL}{k}" for k in rng_k],
            "by": by,
            "time": time_col,
            "unit_keys": a["unit_keys"],
            "time_keys": a["time_keys"],
            "P": a["P"],
        }
        if kind == "permute":
            pz["labels"] = [f"{attr or treat} draw {k + 1}" for k in rng_k]
            pz["donor"] = donors(a["strata"], seed, rng_k)
            if attr:
                pz |= {"attribute": attr, "expression": expression}
        else:
            pz["labels"] = [f"{treat} shifted {shifts[k]:+d}" for k in rng_k]
            pz["donor"] = np.repeat(np.arange(U)[:, None], len(rng_k), 1)
            pz["shift"] = [shifts[k] for k in rng_k]
            pz["missing_hint"] = "(the unit is not observed at the shifted time)"
            if expression:
                pz |= {"calendar": True, "expression": expression}
        return pz

    others = [x for x in kept if x not in block] if replace else list(kept)
    if is_iv:  # the model's columns besides the draw's: outcomes and endogenous, X1, instruments
        exog_set = {x for x in kept if x not in endog}
        others_x = [x for x in kept if x in exog_set and not (replace and x in block)]
        others_z = [z for z in insts if not (replace and z in block)]
        others = [*endog, *others_x, *others_z]
    pos = {n: i for i, n in enumerate(d.names)}
    Gm = d.gram
    io, iy = [pos[o] for o in others], [pos[y] for y in ys]
    yy = np.diag(Gm)[iy]
    raw_o = None if d.raw_ss is None else d.raw_ss[io]
    m_b = len(block) if replace else 1  # the draw's columns in the model
    k_reg = len(others) + m_b
    dfk = _df_k(k_reg, fe_levels, nested if vtype == "CRV1" else None)
    tested = block if replace else [treat]
    if is_iv and replace:  # the endogenous regressors, and the permuted columns that are regressors
        tested = [*endog, *(o for o in block if o in exog_set)]
        if test not in tested:
            raise ValueError(f"test={test!r} is not a tested coefficient ({', '.join(tested)})")
    if not replace and test not in kept:
        raise ValueError(f"the estimate placebo dates control for: one of {', '.join(kept)}, not {test!r}")
    obs_t = {}
    for o in dict.fromkeys([*(o for o in tested if o in kept), test]):
        j_t = kept.index(o)
        obs_t[o] = {}
        for y in ys:
            b = float(res.coef(y)[j_t])
            se = float(np.sqrt(res.vcov(y)[j_t, j_t]))
            obs_t[o][y] = {"coef": b, "se": se, "stat": b if stat == "coef" else b / se}
    observed = obs_t[test]

    S = {o: {y: np.full(K, np.nan) for y in ys} for o in tested}  # per term: statistic
    C = {o: {y: np.full(K, np.nan) for y in ys} for o in tested}  # coefficient
    SE = {o: {y: np.full(K, np.nan) for y in ys} for o in tested}
    stats, coefs, ses = (S[test], C[test], SE[test]) if test in S else (S[treat], C[treat], SE[treat])
    batches = []
    src_rows = {sh["id"]: sh["rows"] for sh in ds.shards}
    meat = stat == "t" and vtype in ("hetero", "CRV1")
    try:
        for start in range(0, K, batch):
            rng_k = range(start, min(K, start + batch))
            pz = make_pz(rng_k)
            names = pz["names"]
            out = root / f"b{start:06d}"
            tb = time.time()
            r = demean_once(
                spec,
                ds,
                out,
                mgr.executor,
                label=f"session {mgr.name}: {kind} columns {start + 1}-{rng_k.stop} of {K}",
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
            sols = []  # per draw: (j, coef (k x ny), bread, XX, Xy), IV (j, Solution, T, rss); None: collinear
            if is_iv:
                sols = _iv_draws(r, names, block, m_b, ys, endog, others_x, others_z, exog_set, Gm, pos,
                                 d.raw_ss, N, res.options.get("estimator") or "2sls", res.options.get("fuller"),
                                 vtype, added=not replace)  # fmt: skip
            co, cy = [cn.index(o) for o in others], [cn.index(y) for y in ys]
            Goo, Goy = Gm[np.ix_(io, io)], Gm[np.ix_(io, iy)]
            nb = len(names) // m_b
            for j in range(0 if is_iv else nb):
                ix = list(range(j * m_b, (j + 1) * m_b))  # the draw's columns in names
                gop = r["cross"][np.ix_(ix, co)]
                XX = np.block([[Goo, gop.T], [gop, r["gram"][np.ix_(ix, ix)]]])
                Xy = np.vstack([Goy, r["cross"][np.ix_(ix, cy)]])
                ref_d = None
                if raw_o is not None and r["raw_ss"] is not None:
                    ref_d = np.r_[raw_o, r["raw_ss"][ix]]
                keep = collinear_keep(XX, 1e-9, ref_diag=ref_d)
                if not keep.all():
                    sols.append(None)
                    continue
                coef, bread = solve_spd(XX, Xy)
                sols.append((j, coef, bread, XX, Xy))
            if meat:
                T = [*ys, *others, *names]
                maps = []
                ny, no = len(ys), len(others)
                at_T = {n_: i for i, n_ in enumerate(T)}
                for s in sols:
                    if s is None:
                        continue
                    if is_iv:  # the draw's own maps, over its columns T_j, placed in the batch's T
                        j, sol_, T_j, _ = s
                        rows_ = [at_T[n_] for n_ in T_j]
                        A = np.zeros((len(T), ny))
                        H = np.zeros((len(T), sol_.lin["H"].shape[1]))
                        A[rows_], H[rows_] = sol_.lin["A"], sol_.lin["H"]
                        maps.append((f"k{j}_", A, H))
                        continue
                    j, coef = s[0], s[1]
                    A = np.zeros((len(T), ny))
                    A[:ny] = np.eye(ny)
                    A[ny : ny + no] = -coef[:no]
                    H = np.zeros((len(T), k_reg))
                    H[ny : ny + no, :no] = np.eye(no)
                    for i in range(m_b):
                        A[ny + no + j * m_b + i] = -coef[no + i]
                        H[ny + no + j * m_b + i, no + i] = 1.0
                    maps.append((f"k{j}_", A, H))
                accs = {gp: _MeatAcc(len(ys), H_.shape[1], (vtype,), cls, keep_scores=keep_psi) for gp, _, H_ in maps}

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
                if is_iv:
                    kept_ = accs[f"k{s[0]}_"].kept if keep_psi and meat else None
                    if kept_ is not None and psi_codes is None:
                        psi_codes = kept_[0]
                    if kept_ is not None and not np.array_equal(kept_[0], psi_codes):
                        kept_ = None
                    psi_ = _iv_stats(s, rng_k, ys, tested, stat, vtype, meats if meat else None, N, fe_levels,
                                     nested, G, C, S, SE, term=None if replace else {treat: PLACEBO_TERM},
                                     kept=kept_)  # fmt: skip
                    if psi_:
                        psi_keep[rng_k[s[0]]] = psi_
                    continue
                j, coef, bread, XX, Xy = s
                k = rng_k[j]
                no = len(others)
                for jy, y in enumerate(ys):
                    V = None
                    if stat == "t":
                        if vtype == "iid":
                            c_ = coef[:, jy]
                            rss = yy[jy] - 2 * c_ @ Xy[:, jy] + c_ @ XX @ c_
                            V = vcov_iid(bread, rss, N, dfk)
                        elif vtype == "hetero":
                            V = vcov_hetero(bread, meats[f"k{j}_"]["hetero"][jy], N, dfk)
                        else:
                            V = vcov_crv1(bread, meats[f"k{j}_"]["crv"][jy], N, dfk, G)
                            kept_ = accs[f"k{j}_"].kept if keep_psi else None
                            if kept_ is not None:
                                codes_, S_ = kept_
                                if psi_codes is None:
                                    psi_codes = codes_
                                if np.array_equal(codes_, psi_codes):
                                    c_ = np.sqrt(_influence.crv1_factor(N, dfk, G))
                                    psi_keep.setdefault(k, {})[y] = c_ * (S_[jy] @ bread)[:, no]
                    for i, o in enumerate(tested):
                        b = float(coef[no + i, jy])
                        C[o][y][k] = b
                        if V is None:
                            S[o][y][k] = b
                            continue
                        SE[o][y][k] = float(np.sqrt(V[no + i, no + i]))
                        S[o][y][k] = b / SE[o][y][k]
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
    timing = {
        "seconds": time.time() - t0,
        "assignment_seconds": t_assign,
        "batch": batch,
        "batches": batches,
        "session_demean_seconds": float(m.get("seconds") or 0.0),
        "session_variables": len(d.declared),
    }
    folder = mgr.dir / ("permutations" if kind == "permute" else "placebos")
    folder.mkdir(parents=True, exist_ok=True)
    n = sum(1 for _ in folder.glob("*.json")) + 1
    label = req.get("label") or f"{entry['label']}.{kind}"
    if kind == "permute":
        doc = {
            "format": "dfeols-permutation/1",
            "model": entry["label"],
            "label": label,
            "treatment": treat,
            "attribute": attr,
            "expression": expression,
            "test": test,
            "interactions": dict(terms),
            "terms": {
                o: {
                    "observed": obs_t[o],
                    "draws": {y: [_num(v) for v in S[o][y]] for y in ys},
                    "coefs": {y: [_num(v) for v in C[o][y]] for y in ys},
                    "p_value": {y: p_value(S[o][y], obs_t[o][y]["stat"]) for y in ys},
                }
                for o in tested
            }
            if E
            else {},
            "stat": stat,
            "vcov": vtype,
            "cluster": res.cluster,
            "observed": observed,
            "draws": {y: [_num(v) for v in stats[y]] for y in ys},
            "coefs": {y: [_num(v) for v in coefs[y]] for y in ys},
            "ses": {y: [_num(v) for v in ses[y]] for y in ys} if stat == "t" else {},
            "p_value": {y: p_value(stats[y], observed[y]["stat"]) for y in ys},
            "K": K,
            "collinear": int(sum(~np.isfinite(coefs[ys[0]]))),
            "by": by,
            "time": time_col,
            "within": within,
            "seed": seed,
            "rows": N,
            "units": U,
            "cells": int(a["cells"]),
            "timing": timing,
            "finished": _now(),
        }
        keys = (
            "model",
            "label",
            "treatment",
            "attribute",
            "test",
            "interactions",
            "stat",
            "vcov",
            "K",
            "by",
            "time",
            "within",
            "seed",
            "p_value",
        )
    else:
        doc = {
            "format": "dfeols-placebo/1",
            "model": entry["label"],
            "label": label,
            "treatment": treat,
            "estimate": test,
            "shifts": shifts,
            "unit": by,
            "time": time_col,
            "expression": expression,
            "vcov": vtype,
            "cluster": res.cluster,
            "observed": {y: {"coef": o["coef"], "se": o["se"]} for y, o in observed.items()},
            "coef": {y: [_num(v) for v in coefs[y]] for y in ys},
            "se": {y: [_num(v) for v in ses[y]] for y in ys},
            "edge_cells": edge,
            "rows": N,
            "units": U,
            "timing": timing,
            "finished": _now(),
        }
        keys = ("model", "label", "treatment", "shifts", "unit", "time", "vcov", "coef", "se")
    path = folder / f"{n:03d}-{label}.json"
    if kind == "placebo" and psi_keep and psi_codes is not None:
        names = [f"{treat} {s_:+d}" for s_ in shifts]  # Placebo.controls' names
        nan = np.full(len(psi_codes), np.nan)
        psi = {y: np.column_stack([psi_keep.get(k, {}).get(y, nan) for k in range(K)]) for y in ys}
        ip = folder / f"{n:03d}-{label}.{_influence.FILE}"
        _influence.save(ip, psi_codes, psi, names, names_cl[0], m["dataset"]["meta_sha256"],
                        m["dataset"]["root"])  # fmt: skip
        doc["influence"] = ip.name
    _write_json(path, doc)
    mgr.event(
        "permutation" if kind == "permute" else "placebo",
        member=next(iter(entry["records"].values()))["id"] if entry.get("records") else None,
        detail={k: doc[k] for k in keys} | {"seconds": timing["seconds"]},
    )
    mgr._save_state()
    return {
        kind if kind == "placebo" else "permutation": {
            "path": str(path.relative_to(mgr.dir)),
            "seconds": timing["seconds"],
        }
    }
