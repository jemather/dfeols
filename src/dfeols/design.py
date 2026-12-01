# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Design-based variances of Abadie, Athey, Imbens and Wooldridge (2020), "Sampling-Based
versus Design-Based Uncertainty in Regression Analysis", Econometrica 88(1): 265-296.

The regressors split into causes (`treatments=`, their U) and attributes (every other
regressor and the FEs, their Z). With the treatments' scores s_i = X^_i e^_i (X^ the treatment
residualized on the attributes, e^ the residual), Theorem 3 and Section 4 give

    V^causal,sample = G^-1 D^Z G^-1      (the causal effect for the units in the sample)
    V^causal        = rho V^causal,sample + (1 - rho) V^ehw
    V^descr         = (1 - rho) V^ehw

with rho = N / n the sample's share of the population (`sample_share=`), G = X^'X^ / N, and
D^Z the second moment of the scores after a least-squares projection on attributes Z
(Lemma 3: 0 <= D^Z <= D^ehw, conservative for D^cond). Constant effects make D^Z = D^ehw
(Theorem 4). For Z a set of stratum dummies, the projection is demeaning the scores within
strata (Comment 17): `attributes=` names them (a column, or a^b for their cells), and the
estimate takes one pass, each shard's score sums per stratum. No `attributes=` projects on the
intercept alone, which gives EHW.

dfeols computes the full sandwich H^-1 D^Z H^-1 over all regressors: by Frisch-Waugh-Lovell
its treatment block is AAIW's (the treatment rows of H^-1 s_i are the AAIW influence, and the
projection commutes with that linear map). Only the treatments' entries have the design-based
meaning; the rest are reported as computed. The same small-sample factor as `hetero`
(N / (N - k)) is applied, so no attributes reproduces `hetero` exactly.

`vcov="CCV"` is the other paper's: Abadie, Athey, Imbens and Wooldridge (2023), "When Should You
Adjust Standard Errors for Clustering?", QJE 138(1): 1-35, Section V, eq. (20), the causal
cluster variance of the fixed-effects estimator with a binary treatment W:

    V^CCV = lambda V^cluster + (1 - lambda) V^robust,
    lambda = 1 - q (mean_m g_m)^2 / mean_m g_m^2,   g_m = W_m (1 - W_m),

W_m the treated share of sampled cluster m, the means over the sampled clusters (M_k, those
in the estimation sample), q the sampled clusters' share of the population's
(`cluster_share=`, from outside the data). q -> 0 gives the cluster variance; q = 1 with the
same treated share in every cluster gives the robust one. The paper's text after eq. (20)
approximates lambda as 1 - q V(A(1-A)) / E[(A(1-A))^2]; that is not eq. (20) (it gives the
cluster variance in the q = 1, completely randomized case), and the n_m^2 terms of the
paper's f_k, f_k^cluster and f_k^robust give eq. (20): dfeols follows eq. (20). V^cluster
and V^robust are dfeols' CRV1 and hetero, with their small-sample factors. Undefined when no
cluster has both treated and control rows (refused). The paper's case is one cluster FE,
the treatment the only regressor, unweighted; anything else is outside it (warned).

Limits of the 2020 variances, from the paper: assignment independent across rows
(Assumption 3; with assignment clustered use cluster SEs, or AAIW 2023's CCV); Lemma 3 is
for a fixed number of attributes, so strata with few rows each soak up the scores'
variance and the estimate is anti-conservative (a stratum of one row has a zero score
after demeaning): use a coarse `attributes=` (region^year, not unit). Projecting on strata
that are not among the model's attributes (not spanned by its FEs) is outside the paper;
dfeols warns. Unweighted only.
"""

from __future__ import annotations

import numpy as np
import polars as pl

DESIGN_VCOVS = ("causal_sample", "causal", "descriptive")
CCV_CITATION = "Abadie, Athey, Imbens and Wooldridge (2023), QJE 138(1), Section V, eq. (20)"
CITATION = "Abadie, Athey, Imbens and Wooldridge (2020), Econometrica 88(1), Theorem 3 and Section 4"
SHARE_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


# ------------------------------------------------------------------ the estimator, in memory


def delta_z(s: np.ndarray, Z: np.ndarray | None) -> np.ndarray:
    """D^Z * N: the scores `s` (N x k) after least-squares projection on `Z` (N x p, None:
    the intercept), their sum of outer products. AAIW (2020) Section 4, the reference for the
    sharded version and for tests."""
    s = np.asarray(s, np.float64)
    Z = np.ones((len(s), 1)) if Z is None else np.asarray(Z, np.float64)
    G, *_ = np.linalg.lstsq(Z, s, rcond=None)
    r = s - Z @ G
    return r.T @ r


def blend(V_cs: np.ndarray, V_ehw: np.ndarray, kind: str, rho: float | None) -> np.ndarray:
    """Theorem 3's variance `kind` from its endpoints."""
    if kind == "causal_sample":
        return V_cs
    if rho is None or not 0 < rho <= 1:
        raise ValueError(
            f"vcov={kind!r} needs sample_share= in (0, 1] (the sample's share of the population)"
        )
    if kind == "causal":
        return rho * V_cs + (1 - rho) * V_ehw
    if kind == "descriptive":
        return (1 - rho) * V_ehw
    raise ValueError(f"not a design-based vcov: {kind!r} ({', '.join(DESIGN_VCOVS)})")


def share_table(V_cs: np.ndarray, V_ehw: np.ndarray, j: int, shares=SHARE_GRID) -> dict:
    """SE of coefficient j under causal and descriptive at each sample share: the sensitivity
    table (both are linear in the share)."""
    return {
        "share": list(shares),
        "causal": [float(np.sqrt(max(r * V_cs[j, j] + (1 - r) * V_ehw[j, j], 0.0))) for r in shares],
        "descriptive": [float(np.sqrt(max((1 - r) * V_ehw[j, j], 0.0))) for r in shares],
    }


# ------------------------------------------------------------------ the shards


def design_task(plan, sid: int, files, parts, T: list[str], A, H, zcols: list[str], fes: list[list[str]]):
    """Per shard: for each outcome j, the scores' sum of outer products and their sums per
    stratum (the `zcols` cells); and per FE, its (FE level, stratum) pairs, to check the
    strata are spanned by that FE. Rows: the session's sample, read from the raw shards for
    the strata and from the demeaned parts for the model's columns, in the same order."""
    from .session import WEIGHT_COL
    from .worker import _prepare

    extra = tuple(dict.fromkeys([*zcols, *(c for f in fes for c in f)]))
    raw, _, _, _ = _prepare(plan, sid, files, {}, extra=extra)
    path, own = parts[0]
    df = pl.read_parquet(path, columns=list(dict.fromkeys([*(c for c, _ in own), WEIGHT_COL])))
    df = df.rename({c: nm for c, nm in own if c != nm})
    for p_, cols in parts[1:]:
        o = pl.read_parquet(p_, columns=[c for c, _ in cols])
        df = df.hstack(o.rename({c: nm for c, nm in cols}))
    if df.height != raw.height:
        raise RuntimeError(
            f"shard {sid}: {raw.height:,} rows in the session's sample but {df.height:,} demeaned"
        )
    w = df[WEIGHT_COL].to_numpy()
    if df.height and not np.all(w == 1.0):
        raise NotImplementedError("design-based variances are unweighted (AAIW 2020)")
    Tm = df.select(T).to_numpy().astype(np.float64) if df.height else np.zeros((0, len(T)))
    E, X = Tm @ A, Tm @ H
    ny, k = E.shape[1], X.shape[1]
    ss = np.zeros((ny, k, k))
    cols = {}
    for j in range(ny):
        S = X * E[:, j : j + 1]
        ss[j] = S.T @ S
        for c in range(k):
            cols[f"s{j}_{c}"] = S[:, c]
    key = raw.select(zcols) if zcols else pl.DataFrame({"__all": np.zeros(raw.height, np.int8)})
    cells = (
        key.with_columns(pl.Series(n, v) for n, v in cols.items())
        .group_by(key.columns)
        .agg([pl.len().alias("n"), *(pl.col(n).sum() for n in cols)])
    )
    pairs = [raw.select(list(dict.fromkeys([*f, *zcols]))).unique() for f in fes] if zcols else []
    return {"n": df.height, "ss": ss, "cells": cells, "pairs": pairs}


def combine(results: list[dict], zcols: list[str], fes: list[list[str]], ny: int, k: int) -> dict:
    """The coordinator's sums: per outcome, the EHW meat (sum s s') and the D^Z meat
    (sum s s' - sum over strata S_c S_c' / n_c); the strata count and their smallest size;
    which FEs span the strata (each FE level in one stratum)."""
    rs = [r for r in results if r["n"]]
    ss = sum(r["ss"] for r in rs)
    key = zcols or ["__all"]
    sums = [f"s{j}_{c}" for j in range(ny) for c in range(k)]
    cells = (
        pl.concat([r["cells"] for r in rs])
        .group_by(key)
        .agg(pl.col("n").sum(), *(pl.col(s).sum() for s in sums))
    )
    n = cells["n"].to_numpy().astype(np.float64)
    mz = np.empty_like(ss)
    for j in range(ny):
        S = cells.select([f"s{j}_{c}" for c in range(k)]).to_numpy()
        mz[j] = ss[j] - (S / n[:, None]).T @ S
    spanned = []
    for i, f in enumerate(fes):
        if not zcols:
            spanned.append(True)
            continue
        pr = pl.concat([r["pairs"][i] for r in rs]).unique()
        spanned.append(bool(pr.group_by(f).len()["len"].max() == 1))
    return {
        "ehw": ss,
        "z": mz,
        "strata": int(cells.height),
        "smallest": int(n.min()),
        "singletons": int((n == 1).sum()),
        "spanned": spanned,
    }


# ------------------------------------------------------------------ AAIW (2023), FE-CCV


def ccv_factor(n, s) -> float:
    """c = (mean g)^2 / mean g^2 over the sampled clusters, g_m = W_m (1 - W_m), W_m = s_m / n_m
    (rows and treated rows per cluster), so that lambda(q) = 1 - q c. NaN when no cluster has
    both treated and control rows."""
    n = np.asarray(n, np.float64)
    w = np.asarray(s, np.float64) / n
    g = w * (1 - w)
    m2 = float(np.mean(g * g))
    return float(np.mean(g) ** 2 / m2) if m2 > 0 else float("nan")


def ccv_lambda(c: float, q: float | None) -> float:
    """eq. (20)'s weight on the cluster variance."""
    if q is None or not 0 < q <= 1:
        raise ValueError(
            "vcov='CCV' needs cluster_share= in (0, 1] (the sampled clusters' share of the "
            "population's clusters; the data cannot reveal it)"
        )
    return 1.0 - q * c


def ccv(V_cluster: np.ndarray, V_robust: np.ndarray, lam: float) -> np.ndarray:
    return lam * V_cluster + (1 - lam) * V_robust


def ccv_table(V_cluster: np.ndarray, V_robust: np.ndarray, c: float, j: int, shares=SHARE_GRID) -> dict:
    """SE of coefficient j under CCV at each cluster share (lambda = 1 - q c)."""
    out = {"share": list(shares), "lambda": [], "CCV": []}
    for q in shares:
        lam = 1.0 - q * c
        out["lambda"].append(float(lam))
        out["CCV"].append(float(np.sqrt(max(lam * V_cluster[j, j] + (1 - lam) * V_robust[j, j], 0.0))))
    return out
