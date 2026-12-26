# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Per-cluster influence of a clustered fit's coefficients, for the covariance of estimates
from different fits (`Session.calibrate`).

A one-way CRV1 estimate is b - beta ~ sum over clusters g of psi_g, with psi_g = c^(1/2)
bread S_g, S_g the cluster's score sum X_g' e_g and c the small-sample factor
G/(G-1) (N-1)/(N-K): sum_g psi_g psi_g' is the fit's CRV1 vcov. For two fits on the same
clusters, sum_g psi_g(a) psi_g(b)' is the CRV1 covariance of their estimates (Stata's suest,
clustered). Session fits keep psi in `influence.npz` beside result.json when the fit is
one-way clustered and psi is small (MAX_ENTRIES), `dfeols.fit(scores=True)` always;
`Result.influence` reads it and `dfeols.suest` stacks several fits' into a joint covariance.

Fits on the same prepared data share its cluster codes. Fits on other prepared data (a subset
for borrowed dates, say) are matched by the cluster's values: `cluster_labels` reads them from
the prepared shards.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE = "influence.npz"
MAX_ENTRIES = 20_000_000  # clusters x coefficients x outcomes kept (8 bytes each)


@dataclass
class Influence:
    """One fit's per-cluster influence: `psi[y]` is clusters x coefficients (rows `codes`,
    columns `coefnames`), its cross product the CRV1 vcov."""

    codes: np.ndarray
    psi: dict
    coefnames: list
    cluster: str
    dataset: str  # the prepared data's dfeols_meta.json sha256
    root: str  # the prepared data's folder
    factor: float | None = None  # c, the CRV1 small-sample factor psi carries (None: not kept)
    N: int | None = None
    G: int | None = None

    def column(self, coef: str, y: str | None = None) -> np.ndarray:
        """psi of one coefficient, a vector over `codes`."""
        y = y or next(iter(self.psi))
        return self.psi[y][:, self.coefnames.index(coef)]


def crv1_factor(N: int, dfk: int, G: int) -> float:
    from .vcov import g_factor

    return g_factor(G) * ((N - 1) / (N - dfk))


def save(path, codes, psi: dict, coefnames, cluster: str, dataset: str, root: str,
         factor: float | None = None, N: int | None = None, G: int | None = None) -> Path:  # fmt: skip
    path = Path(path)
    ys = list(psi)
    extra = {} if factor is None else {"factor": np.array([factor, N or 0, G or 0], np.float64)}
    np.savez(
        path,
        codes=np.asarray(codes, np.int64),
        psi=np.stack([np.asarray(psi[y], np.float64) for y in ys]) if ys else np.zeros((0, 0, 0)),
        outcomes=np.array(ys, dtype=str),
        coefnames=np.array(list(coefnames), dtype=str),
        meta=np.array([cluster, dataset, str(root)], dtype=str),
        **extra,
    )
    return path


def load(path) -> Influence | None:
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as z:
        ys = [str(y) for y in z["outcomes"]]
        cl, ds, root = (str(x) for x in z["meta"])
        fac = z["factor"] if "factor" in z.files else None
        return Influence(
            codes=z["codes"],
            psi={y: z["psi"][i] for i, y in enumerate(ys)},
            coefnames=[str(c) for c in z["coefnames"]],
            cluster=cl,
            dataset=ds,
            root=root,
            factor=float(fac[0]) if fac is not None else None,
            N=int(fac[1]) if fac is not None else None,
            G=int(fac[2]) if fac is not None else None,
        )


def cluster_labels(root, cluster: str) -> dict:
    """{code: values} of a prepared dataset's cluster (its components, a tuple)."""
    import polars as pl

    from .prep import Dataset

    ds = Dataset.open(root)
    meta = ds.clusters.get(cluster)
    if meta is None:
        raise KeyError(f"{cluster!r} is not a cluster of the prepared data in {root}")
    col, comps = meta["column"], list(meta["components"])
    missing = [c for c in comps if c not in ds.columns]
    if missing:
        raise ValueError(
            f"the prepared data in {root} keeps {cluster!r}'s codes but not its values {missing}, "
            "and its parent is not the preparation it was derived from: refit on current data"
        )
    files = [str(Path(ds.root) / f) for s in ds.shards for f in s["files"]]
    df = pl.scan_parquet(files).select(col, *comps).unique().collect(engine="streaming")
    return {int(c): tuple(r) for c, *r in df.iter_rows()}


def code_source(root, dataset: str) -> tuple[str, str]:
    """(sha256, folder) of the prepared data whose cluster codes the data in `root` uses:
    its own, or for an `lpm_dthazard` derived sample (which keeps its parent's FE and cluster
    code columns) the parent's, when the parent is still the preparation it was built from."""
    import json

    from .prep import META

    try:
        meta = json.loads((Path(root) / META).read_text())
    except (OSError, ValueError):
        return dataset, str(root)
    dh = meta.get("dthazard") or {}
    parent = dh.get("parent")
    if not parent or not (Path(parent) / META).exists():
        return dataset, str(root)
    pbytes = (Path(parent) / META).read_bytes()
    psha = hashlib.sha256(pbytes).hexdigest()
    if "parent_meta_sha256" in dh:
        ok = dh["parent_meta_sha256"] == psha
    else:  # built before the sha was recorded: its folder name is keyed by the parent's preparation
        from .dthazard import _sample_key

        ok = Path(root).name == _sample_key(parent, json.loads(pbytes), dh.get("spec") or {})
    return code_source(parent, psha) if ok else (dataset, str(root))


def align_blocks(items: list[Influence], mats: list[np.ndarray]) -> np.ndarray:
    """Stack each item's psi columns `mats[i]` (rows over its `codes`) on the union of their
    clusters: clusters x (sum of columns), zero where an item lacks a cluster. Items whose
    data share one coding (the same prepared data, or a derived sample and its parent:
    `code_source`) are matched by code, others by the cluster's values; all must share the
    cluster name."""
    names = {it.cluster for it in items}
    if len(names) > 1:
        raise ValueError(f"the estimates are clustered on different variables: {sorted(names)}")
    srcs = [code_source(it.root, it.dataset) for it in items]
    same = len({sha for sha, _ in srcs}) <= 1
    lab_cache: dict = {}

    def keys(it: Influence, src):
        if same:
            return [int(c) for c in it.codes]
        sha, root = src
        if sha not in lab_cache:
            lab_cache[sha] = cluster_labels(root, it.cluster)
        lab = lab_cache[sha]
        return [lab[int(c)] for c in it.codes]

    index: dict = {}
    rows = [np.array([index.setdefault(k, len(index)) for k in keys(it, src)], np.int64)
            for it, src in zip(items, srcs)]  # fmt: skip
    widths = [np.asarray(M).reshape(len(r), -1).shape[1] for r, M in zip(rows, mats)]
    P = np.zeros((len(index), sum(widths)))
    o = 0
    for r, M, w in zip(rows, mats, widths):
        np.add.at(P[:, o : o + w], r, np.asarray(M, np.float64).reshape(len(r), w))
        o += w
    return P


def align(items: list[Influence | None], vecs: list[np.ndarray | None]) -> tuple[np.ndarray, list[bool]]:
    """Stack the psi vectors `vecs` (each over its item's codes) on common clusters: a
    clusters x len(vecs) matrix, and which columns have one (`align_blocks`, a column each)."""
    have = [it is not None and v is not None for it, v in zip(items, vecs)]
    if not any(have):
        return np.zeros((0, len(vecs))), have
    idx = [j for j, h in enumerate(have) if h]
    Pb = align_blocks([items[j] for j in idx], [np.asarray(vecs[j], np.float64)[:, None] for j in idx])
    P = np.zeros((Pb.shape[0], len(vecs)))
    P[:, idx] = Pb
    return P, have
