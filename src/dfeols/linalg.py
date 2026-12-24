# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
from __future__ import annotations

import logging

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigvalsh, solve_triangular

log = logging.getLogger(__name__)
MAX_COLLIN_TOL = 1e-4  # collinear_keep tightens up to this before giving up


def collinear_keep(
    ZtZ: np.ndarray, tol: float = 1e-9, block: int = 256, ref_diag: np.ndarray | None = None
) -> np.ndarray:
    """Columns to keep (see _collinear_keep), such that the kept Gram is positive definite.

    The pivot test is relative to each column's own scale, so in an ill-conditioned Gram (a
    weighted IRLS step with near-zero weights, dense crossing dummies) a nearly dependent set
    can pass it and still not factor in floating point. Then the test is redone with tol x10,
    up to MAX_COLLIN_TOL, dropping the later columns of the near-dependent set (callers order
    crossing dummies before regressors, so dummies go first), with a warning; beyond that, a
    LinAlgError that says so."""
    t = tol
    while True:
        keep = _collinear_keep(ZtZ, t, block, ref_diag)
        if not keep.any():
            return keep
        try:
            K = np.asarray(ZtZ, np.float64)[np.ix_(keep, keep)]
            cho_factor(K, lower=True)
            _check_conditioned(K)
        except (LinAlgError, ValueError):
            if t * 10 > MAX_COLLIN_TOL * (1 + 1e-12):
                raise LinAlgError(
                    f"the cross-product matrix of the regressors and dummy-absorbed FEs is "
                    f"numerically singular even with collinearity tolerance {t:g} "
                    f"({int(keep.sum())} columns); the sample is too thin for these FEs"
                ) from None
            t *= 10
            continue
        if t != tol:
            log.warning(
                "collinearity: the kept columns were numerically singular at tol %g; tightened to "
                "%g, dropping %d more (%d of %d kept)",
                tol, t, int(_collinear_keep(ZtZ, tol, block, ref_diag).sum() - keep.sum()),
                int(keep.sum()), len(keep),
            )  # fmt: skip
        return keep


COND_EIG_MAX = 4000  # kept sets up to this size also get the eigenvalue test


def _check_conditioned(K: np.ndarray) -> None:
    """LinAlgError if K, scaled to unit diagonal, is numerically singular (smallest eigenvalue
    at most 1000 n eps of the largest). A Cholesky factorization succeeding is not enough: it
    depends on the column order, and a dependency spread over many columns (exporter-year and
    importer-year dummies under Poisson weights spanning many orders of magnitude, W&Z isic 7)
    can factor in the order tested and fail in the order solved."""
    n = K.shape[0]
    if n < 2 or n > COND_EIG_MAX:
        return
    s = 1.0 / np.sqrt(np.diag(K))
    ev = eigvalsh(K * s[:, None] * s[None, :])
    if not ev[0] > 1e3 * n * np.finfo(float).eps * ev[-1]:
        raise LinAlgError(f"kept columns numerically singular (scaled eigenvalue ratio {ev[0] / ev[-1]:.1e})")


def _collinear_keep(
    ZtZ: np.ndarray, tol: float = 1e-9, block: int = 256, ref_diag: np.ndarray | None = None
) -> np.ndarray:
    """Detect collinear columns from the Gram matrix with an incremental
    Cholesky factorization (columns are tested in order, like fixest).
    Returns a boolean mask of columns to keep.

    Column j is dropped when its squared Cholesky pivot, given the columns kept
    before it, is <= tol * ZtZ[j, j]. Right-looking and blocked: columns are
    tested one at a time within a panel of `block` columns, against the Schur
    complement S of the columns kept so far; then the rest of S is updated with
    one matrix product. One triangular solve per column against all kept
    columns took minutes with thousands of crossing-FE dummies.

    `ref_diag` replaces ZtZ's diagonal as the scale of each test. ZtZ is the Gram of columns
    net of FEs, so a column an FE absorbs has a diagonal of rounding noise (~1e-29) and, tested
    against itself, would look independent and be kept; the callers pass each column's
    centered sum of squares before the FEs (`reference_ss`), against which it is dropped."""
    k = ZtZ.shape[0]
    keep = np.zeros(k, dtype=bool)
    d = np.diag(ZtZ).copy() if ref_diag is None else np.asarray(ref_diag, np.float64).copy()
    S = np.array(ZtZ, dtype=np.float64)  # trailing part: Schur complement given the kept columns
    for p in range(0, k, block):
        q = min(p + block, k)
        P = S[p:q, p:q]
        L = np.zeros((q - p, q - p))  # factor of this panel's kept columns
        m = 0
        kept: list[int] = []
        for j in range(q - p):
            djj = d[p + j]
            if not djj > 0:
                continue
            if m:
                l = solve_triangular(L[:m, :m], P[kept, j], lower=True)
                r = P[j, j] - l @ l
            else:
                l, r = np.zeros(0), P[j, j]
            if r <= tol * djj:
                continue
            L[m, :m] = l
            L[m, m] = np.sqrt(r)
            m += 1
            kept.append(j)
            keep[p + j] = True
        if m and q < k:
            W = solve_triangular(L[:m, :m], S[p + np.array(kept), q:], lower=True)
            S[q:, q:] -= W.T @ W
    return keep


def reference_ss(s1: np.ndarray, s2: np.ndarray, sumw: float) -> np.ndarray:
    """Each column's weighted sum of squares about its weighted mean, from its weighted sum
    s1 and sum of squares s2 before any FE: the scale against which collinear_keep tests a
    column net of the FEs. Every FE absorbs the constant, so centering is the least any FE
    removes; a constant column gets 0 and is dropped."""
    s1, s2 = np.asarray(s1, np.float64), np.asarray(s2, np.float64)
    if not sumw > 0:
        return np.zeros_like(s2)
    return np.maximum(s2 - s1 * s1 / sumw, 0.0)


def shard_centered_ss(w: np.ndarray, X: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """Each column of X's weighted sum of squares about its weighted mean on this shard (two
    passes: the mean first), for merge_centered. s1 = w @ X."""
    sw = float(w.sum())
    if not sw > 0 or X.shape[1] == 0:
        return np.zeros(X.shape[1])
    from .demean import col_blocks

    mean = np.asarray(s1, np.float64) / sw
    out = np.empty(X.shape[1])
    for J in col_blocks(len(X), X.shape[1]):  # no temporary the size of X
        out[J] = w @ ((X[:, J] - mean[J]) ** 2)
    return out


def weighted_cross(Z: np.ndarray, w: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z'WZ and Z'WY by row blocks, so the weighted copy of Z is never whole."""
    from .demean import BLOCK_BYTES

    n, k = Z.shape
    ZtZ, ZtY = np.zeros((k, k)), np.zeros((k, Y.shape[1]))
    step = max(1, int(BLOCK_BYTES // (8 * max(k, 1))))
    for i in range(0, n, step):
        A = np.ascontiguousarray(Z[i : i + step])
        Aw = A * w[i : i + step, None]
        ZtZ += Aw.T @ A
        ZtY += Aw.T @ Y[i : i + step]
    return ZtZ, ZtY


def merge_centered(state: dict | None, sumw: float, s1: np.ndarray, m2: np.ndarray) -> dict | None:
    """Merge one shard's weight, weighted sums s1 and centered sums of squares m2 (as
    shard_centered_ss) into `state` ({"w", "mean", "m2"}; None to start), by the pairwise
    update of Chan, Golub and LeVeque: the shard's mean's distance from the running mean
    enters as a difference of means, so no large raw moments are subtracted. reference_ss
    from raw sums loses every digit of a column whose mean is large next to its spread
    (x + 1e9 with x 0/1 came out constant and was dropped as collinear)."""
    if not sumw > 0:
        return state
    s1 = np.asarray(s1, np.float64)
    mean_b = s1 / sumw
    m2 = np.asarray(m2, np.float64)
    if state is None:
        return {"w": float(sumw), "mean": mean_b.copy(), "m2": m2.copy()}
    wa = state["w"]
    tot = wa + sumw
    d = mean_b - state["mean"]
    return {"w": tot, "mean": state["mean"] + d * (sumw / tot), "m2": state["m2"] + m2 + d * d * (wa * sumw / tot)}


def centered_ss(state: dict | None, k: int) -> np.ndarray:
    """The merged centered sums of squares (merge_centered) as reference_ss returns them."""
    return np.zeros(k) if state is None else np.maximum(state["m2"], 0.0)


def centered_y(acc: dict, cols) -> np.ndarray:
    """A fit accumulator's outcome-block columns' weighted sums of squares about their means,
    before any FE: the merged centered sums (acc["ss_y"], merge_centered), else (a round-1
    checkpoint from before them) from the raw sums."""
    if "ss_y" in acc:
        return centered_ss(acc["ss_y"], len(acc["sum_wy"]))[cols]
    return acc["sum_wy2"][cols] - acc["sum_wy"][cols] ** 2 / acc["sumw"]


def absorbed(net_ss: np.ndarray, ref: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Columns whose sum of squares net of the FEs (net_ss) is at most tol of their centered
    sum of squares before them (ref): absorbed by the FEs, as collinear_keep tests them."""
    return ~(np.asarray(net_ss) > tol * np.asarray(ref))


def solve_spd(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (A^-1 B, A^-1) for symmetric positive definite A."""
    c = cho_factor(A, lower=True)
    inv = cho_solve(c, np.eye(A.shape[0]))
    return cho_solve(c, B), (inv + inv.T) / 2
