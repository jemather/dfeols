# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""The data's evidence on clustered assignment: `Session.cluster_diagnostic`.

Whether to cluster has two halves (Abadie, Athey, Imbens and Wooldridge 2023, QJE 138(1)):
clustered sampling, which the data cannot reveal, and clustered assignment, which they can.
For the treatment and each cluster variable this reports the between-cluster share of the
treatment's variance (the R2 of the treatment on cluster dummies; for a binary treatment,
the variance of the clusters' treated shares over W(1 - W)), the number of clusters whose
rows do not all share one treatment value, and the rows in them. A share of 1 with no
cluster varying is fully clustered assignment: cluster SEs, and the FE-CCV variance has
nothing to gain. A small share with most clusters varying is assignment below the cluster.

With `time=`, the same on (cluster, time) cells, for a treatment that changes over time
(staggered adoption assigns a state's path, so the treatment varies within a state but not
within a state-year).

One pass over the session's rows (the model's sample before any model-specific missing
values: the declared variables' listwise sample and singleton masks), unweighted.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from .permute import TREAT_COL, _sample_plan

W = TREAT_COL


def diag_task(plan, sid: int, files: list[str], keys: list[list[str]]) -> dict:
    """Per shard and grouping: rows, the treatment's sum, sum of squares, min and max."""
    from .worker import _prepare

    cols = tuple(dict.fromkeys(c for k in keys for c in k))
    df, _, _, _ = _prepare(plan, sid, files, {}, extra=cols)
    aggs = [
        pl.len().alias("n"),
        pl.col(W).sum().alias("s"),
        (pl.col(W) ** 2).sum().alias("s2"),
        pl.col(W).min().alias("lo"),
        pl.col(W).max().alias("hi"),
        pl.col(W).null_count().alias("miss"),
    ]
    return {"n": df.height, "tables": [df.group_by(k).agg(aggs) for k in keys]}


@dataclass
class ClusterDiagnostic:
    """`Session.cluster_diagnostic`'s result: one row per grouping."""

    treatment: str
    expression: str
    rows: int
    mean: float
    variance: float
    binary: bool
    groups: list  # [{"by", "clusters", "varying", "rows_varying", "between_share", ...}]
    time: str | None = None
    seconds: float = 0.0
    path: str = ""
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"clustered assignment of {self.treatment}"
            + (f" = {self.expression}" if self.expression != self.treatment else "")
            + f": {self.rows:,} rows, mean {self.mean:.4g}, variance {self.variance:.4g}"
            + (" (binary)" if self.binary else ""),
            f"  {'by':<28} {'clusters':>10} {'varying':>10} {'rows in them':>13} {'between share':>14}",
        ]
        for g in self.groups:
            lines.append(
                f"  {g['by']:<28} {g['clusters']:>10,} {g['varying']:>10,} "
                f"{g['rows_varying'] / max(self.rows, 1):>12.1%} {g['between_share']:>14.4f}"
            )
        for g in self.groups:
            if g["varying"] == 0:
                lines.append(
                    f"  {g['by']}: {self.treatment} is constant within every cluster (fully clustered "
                    "assignment at this level or above): cluster SEs; CCV cannot narrow them"
                )
        lines += [f"  {n}" for n in self.notes]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    @classmethod
    def load(cls, path) -> ClusterDiagnostic:
        doc = json.loads(Path(path).read_text())
        doc["path"] = str(path)
        return cls(**{k: doc[k] for k in cls.__dataclass_fields__ if k in doc})


def _combine(parts: list[pl.DataFrame], key: list[str]) -> pl.DataFrame:
    return (
        pl.concat(parts)
        .group_by(key)
        .agg(
            pl.col("n").sum(),
            pl.col("s").sum(),
            pl.col("s2").sum(),
            pl.col("lo").min(),
            pl.col("hi").max(),
            pl.col("miss").sum(),
        )
    )


def summarize(tab: pl.DataFrame, by: str, N: int, S: float, S2: float) -> dict:
    """One grouping's row from its combined cells."""
    n = tab["n"].to_numpy().astype(np.float64)
    s = tab["s"].to_numpy()
    tss = S2 - S * S / N
    between = float((s * s / n).sum() - S * S / N)
    vary = (tab["hi"] - tab["lo"]).abs().to_numpy() > 1e-12 * (1 + np.abs(tab["hi"].to_numpy()))
    return {
        "by": by,
        "clusters": int(tab.height),
        "varying": int(vary.sum()),
        "rows_varying": int(n[vary].sum()),
        "between_share": float(np.clip(between / tss, 0.0, 1.0)) if tss > 0 else float("nan"),
        "rows_per_cluster": {
            "min": int(n.min()),
            "median": float(np.median(n)),
            "max": int(n.max()),
        },
    }


def run(mgr, req: dict) -> dict:
    """Manager side of Session.cluster_diagnostic."""
    from .prep import Dataset
    from .progress import Progress
    from .session import _now, _write_json

    t0 = time.time()
    treat = req.get("treatment")
    d = mgr.data
    spec = mgr.spec
    ds = Dataset.open(spec.data)
    expr = treat if treat in d.declared else d.expression(treat)
    if expr is None:
        raise ValueError(f"{treat!r} is neither declared nor created in this session")
    clusters = list(req.get("clusters") or spec.clusters)
    if not clusters:
        raise ValueError("no clusters: pass clusters= (columns of the prepared data, or a^b)")
    time_col = req.get("time")
    keys, names = [], []
    for c in clusters:
        parts = c.split("^")
        keys.append(parts)
        names.append(c)
        if time_col:
            keys.append([*parts, time_col])
            names.append(f"{c} x {time_col}")
    for c in {x for k in keys for x in k}:
        if c not in ds.columns:
            raise KeyError(f"{c!r} is not a column of the prepared data")
    plan = _sample_plan(spec, ds, d, ((W, expr),))
    parts: list[list[pl.DataFrame]] = [[] for _ in keys]

    def on(tid, r):
        if r["n"]:
            for i, t in enumerate(r["tables"]):
                parts[i].append(t)

    tag = req.get("id") or int(t0)
    prog = Progress(
        mgr.dir / "progress" / f"clustering-{tag}", label=f"{treat} clustering", every=mgr.progress_every
    )
    tasks = [(s["id"], max(s["rows"], 1), (plan, s["id"], ds.shard_paths(s), keys)) for s in ds.shards]
    prog.add_stage("groups", {s["id"]: max(s["rows"], 1) for s in ds.shards}, title="treatment by cluster")
    prog.start("groups")
    mgr.executor.run(diag_task, tasks, on, prog, "groups")
    prog.finish("groups", log=False)
    if not parts[0]:
        raise ValueError("the session's sample has no rows")
    tabs = [_combine(p, k) for p, k in zip(parts, keys)]
    t1 = tabs[0]
    miss = int(t1["miss"].sum())
    if miss:
        raise ValueError(f"{treat} is missing on {miss:,} of the session's rows")
    N = int(t1["n"].sum())
    S, S2 = float(t1["s"].sum()), float(t1["s2"].sum())
    lo, hi = float(t1["lo"].min()), float(t1["hi"].max())
    binary = bool(lo >= 0 and hi <= 1 and float(t1["s2"].sum()) == S)  # 0/1 values only
    groups = [summarize(t, nm, N, S, S2) for t, nm in zip(tabs, names)]
    notes = []
    if not binary:
        notes.append(
            f"{treat} is not binary: the between share is the R2 of {treat} on cluster dummies "
            "(AAIW 2023's CCV is for a binary treatment)"
        )
    doc = {
        "format": "dfeols-cluster-diagnostic/1",
        "treatment": treat,
        "expression": expr,
        "rows": N,
        "mean": S / N,
        "variance": (S2 - S * S / N) / N,
        "binary": binary,
        "groups": groups,
        "time": time_col,
        "seconds": time.time() - t0,
        "notes": notes,
        "finished": _now(),
    }
    folder = mgr.dir / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    n = sum(1 for _ in folder.glob("*.json")) + 1
    path = folder / f"{n:03d}-{treat}.clustering.json"
    _write_json(path, doc)
    mgr.event("cluster_diagnostic", detail={k: doc[k] for k in ("treatment", "rows", "groups", "time")})
    mgr._save_state()
    return {"diagnostic": {"path": str(path.relative_to(mgr.dir)), "seconds": doc["seconds"]}}
