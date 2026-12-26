# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Within-shard demeaning for fixed effects nested in the partition key."""

from __future__ import annotations

import os

import numpy as np
from numba import njit

# pyfixest's compiled (Rust) alternating-projections demeaner. This is a private
# pyfixest API, so it is imported defensively: if it moves or its signature
# changes, dfeols falls back to the NumPy implementation below (slower, same
# result). tests/test_demean.py checks that the compiled path is found and agrees.
try:
    from pyfixest.core.demean import demean as _pf_demean
except Exception:  # pragma: no cover - depends on the installed pyfixest
    try:
        from pyfixest.core import demean as _pf_demean
    except Exception:
        _pf_demean = None


def densify(codes: np.ndarray) -> tuple[np.ndarray, int]:
    uniq, inv = np.unique(codes, return_inverse=True)
    return inv.astype(np.int64), len(uniq)


def drop_singletons(fe_codes: list[np.ndarray]) -> np.ndarray:
    """Iteratively drop observations that are alone in any FE group."""
    n = len(fe_codes[0]) if fe_codes else 0
    keep = np.ones(n, dtype=bool)
    changed = True
    while changed and fe_codes:
        changed = False
        for c in fe_codes:
            if not keep.any():  # every row was a singleton
                return keep
            cnt = np.bincount(c[keep])
            bad = keep & (cnt[np.minimum(c, len(cnt) - 1)] <= 1)
            if bad.any():
                keep &= ~bad
                changed = True
    return keep


# The kernels below work on this many bytes of columns at a time, so their temporaries stay
# small next to x: whole-matrix temporaries made round 1 peak at 9 copies of a 360-column
# design (x:i(c) with 30 levels) where the memory estimate counts 4, and 48 GB workers died on
# a 2.6M-row shard (2026-12-24)
BLOCK_BYTES = 256e6


def col_blocks(n: int, k: int, block_bytes: float | None = None):
    """Slices over k columns of n rows, each of at most block_bytes (BLOCK_BYTES) of doubles."""
    step = max(1, int((BLOCK_BYTES if block_bytes is None else block_bytes) // (8 * max(n, 1))))
    for j in range(0, k, step):
        yield slice(j, min(j + step, k))


def weighted_ss(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """w @ (x * x) per column, without a temporary the size of x."""
    out = np.empty(x.shape[1])
    for J in col_blocks(len(x), x.shape[1]):
        a = x[:, J]
        out[J] = w @ (a * a)
    return out


def _one_way(x: np.ndarray, g: np.ndarray, ng: int, w: np.ndarray) -> np.ndarray:
    """Exact one-way demeaning, vectorized across columns (sort once, then
    segment sums with reduceat)."""
    if len(g) == 0:
        return x
    order = np.argsort(g, kind="stable")
    gs = g[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    ws = w[order]
    sw = np.add.reduceat(ws, starts)
    if x.ndim == 1:
        full = np.zeros(ng)
        full[gs[starts]] = np.add.reduceat(x[order] * ws, starts) / sw
        return x - full[g]
    # by column blocks: the sorted copy, its weighted copy and full[g] were whole-matrix
    # temporaries (3 copies of x at the peak, where the two-way kernels hold 2 and blocks)
    out = np.empty(x.shape)
    lev = gs[starts]
    for J in col_blocks(len(x), x.shape[1]):
        xs = x[order, J]
        xs *= ws[:, None]
        full = np.zeros((ng, xs.shape[1]))
        full[lev] = np.add.reduceat(xs, starts, axis=0) / sw[:, None]
        del xs
        out[:, J] = x[:, J] - full[g]
    return out


def exact_two_way(
    x: np.ndarray, a: np.ndarray, b: np.ndarray, w: np.ndarray, max_block: int = 20_000
) -> np.ndarray:
    """Exact residuals of x on two FEs (codes a, b; weights w), no iteration.

    Eliminates FE `a` (diagonal) and solves the Schur complement for FE `b`
    within each connected component of the a-b bipartite graph, pinning one
    b level per component (the FE normalization):
        M_c gamma_c = D_b' W (I - P_a) x,   M_c = D_b'W D_b - D_b'W D_a (D_a'W D_a)^-1 D_a'W D_b
        x~ = (I - P_a) x - (I - P_a) D_b gamma
    Each M_c is a small dense SPD matrix factored with LAPACK (Cholesky). The
    FE with fewer levels per component goes on the Schur side (chosen here).
    Raises ValueError if a component exceeds max_block levels on that side
    (the caller falls back to iteration).
    """
    import scipy.sparse as sp
    from scipy.linalg import cho_factor, cho_solve
    from scipy.sparse.csgraph import connected_components

    n, k = x.shape
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    nA, nB = int(a.max()) + 1, int(b.max()) + 1
    G = sp.coo_matrix((np.ones(n), (a, nA + b)), shape=(nA + nB, nA + nB)).tocsr()
    ncomp, lab = connected_components(G, directed=False)
    compA, compB = lab[:nA], lab[nA:]
    sizesA = np.bincount(compA, minlength=ncomp)
    sizesB = np.bincount(compB, minlength=ncomp)
    # the dense solves cost ~ sum of (levels per component)^3: put the FE with
    # fewer levels per component on the Schur side
    if (sizesA.astype(float) ** 3).sum() < (sizesB.astype(float) ** 3).sum():
        a, b, nA, nB = b, a, nB, nA
        compA, compB, sizesA, sizesB = compB, compA, sizesB, sizesA
    if sizesB.max() > max_block:
        raise ValueError(f"component with {int(sizesB.max())} levels exceeds max_block={max_block}")

    # by column blocks: (I - P_a) x enters only through the small rhs, and the result is
    # (I - P_a)(x - D_b gamma), so nothing the size of x is held besides x and the result
    Pa = _MeanProjector(a, w)
    DbTw = sp.csr_matrix((w, (b, np.arange(n))), shape=(nB, n))
    rhs = np.empty((nB, k))
    for J in col_blocks(n, k):
        rhs[:, J] = DbTw @ Pa(np.ascontiguousarray(x[:, J]))
    WA = np.bincount(a, weights=w, minlength=nA)
    WB = np.bincount(b, weights=w, minlength=nB)
    cell = sp.coo_matrix((w, (a, b)), shape=(nA, nB)).tocsr()
    cell.sum_duplicates()
    cellT = cell.T.tocsr()

    orderB = np.argsort(compB, kind="stable")
    bstart = np.searchsorted(compB[orderB], np.arange(ncomp + 1))
    orderA = np.argsort(compA, kind="stable")
    astart = np.searchsorted(compA[orderA], np.arange(ncomp + 1))
    gamma = np.zeros((nB, k))
    for c in np.flatnonzero(sizesB > 1):
        bl = orderB[bstart[c] : bstart[c + 1]]
        al = orderA[astart[c] : astart[c + 1]]
        S = cellT[bl][:, al].toarray().T  # (nA_c x nB_c) weight sums
        M = np.diag(WB[bl]) - S.T @ (S / WA[al, None])
        f = cho_factor(M[1:, 1:], lower=True, check_finite=False)
        gamma[bl[1:]] = cho_solve(f, rhs[bl[1:]], check_finite=False)
    out = np.empty((n, k))
    for J in col_blocks(n, k):
        out[:, J] = Pa(x[:, J] - gamma[:, J][b])
    return out


class _MeanProjector:
    """z less its weighted group means (one plain FE), all columns at once."""

    def __init__(self, f: np.ndarray, w: np.ndarray):
        import scipy.sparse as sp

        n = len(f)
        ng = int(f.max()) + 1 if n else 0
        self.f = f
        self.Dt = sp.csr_matrix((w, (f, np.arange(n))), shape=(ng, n))
        sw = np.bincount(f, weights=w, minlength=ng)
        self.isw = np.divide(1.0, sw, out=np.zeros(ng), where=sw > 0)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return z - ((self.Dt @ z) * self.isw[:, None])[self.f]


class SlopeProjector:
    """Residuals of z on an FE with varying slopes (fe[x], fe[[x]]): per group g, the weighted
    least-squares residual of every column on [1, S_g] (with the FE's intercept) or [S_g]
    (slopes only). Exact, no iteration.

    With an intercept, z and S are first centered within groups, so each group's s x s Gram
    is of centered slopes. A singular Gram (x constant in a group, or one row) takes the
    pseudo-inverse, which leaves the residuals of dropping the unidentified slope."""

    def __init__(self, f: np.ndarray, S: np.ndarray, w: np.ndarray, intercept: bool, rtol: float = 1e-12):
        import scipy.sparse as sp

        n, s = S.shape
        ng = int(f.max()) + 1 if n else 0
        self.f, self.intercept = f, intercept
        self.mean = _MeanProjector(f, w) if intercept else None
        raw = np.zeros((ng, s))
        for a in range(s):
            raw[:, a] = np.bincount(f, weights=w * S[:, a] * S[:, a], minlength=ng)
        if intercept:
            S = self.mean(S)
        self.S = S
        Sw = S * w[:, None]
        G = np.zeros((ng, s, s))
        for a in range(s):
            for b in range(a, s):
                G[:, a, b] = G[:, b, a] = np.bincount(f, weights=Sw[:, a] * S[:, b], minlength=ng)
        self.M = [sp.csr_matrix((Sw[:, a], (f, np.arange(n))), shape=(ng, n)) for a in range(s)]
        # pseudo-inverse per group: eigenvalues at most rtol of the group's raw (uncentered)
        # sum of squares are rounding noise
        ev, V = np.linalg.eigh(G)
        cut = rtol * np.maximum(raw.max(1), ev.max(1, initial=0.0))[:, None]
        inv = np.divide(1.0, ev, out=np.zeros_like(ev), where=ev > cut)
        self.Ginv = np.einsum("gij,gj,gkj->gik", V, inv, V)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        if self.intercept:
            z = self.mean(z)
        else:
            z = np.array(z, dtype=np.float64)
        if not len(z):
            return z
        R = np.stack([M @ z for M in self.M], axis=1)  # ng x s x k: S'W z per group
        C = np.einsum("gab,gbk->gak", self.Ginv, R)
        for a in range(self.S.shape[1]):
            z = z - self.S[:, a : a + 1] * C[self.f, a, :]
        return z


# _iterate holds about 10 arrays the size of its input (x0..x3, the two differences, the
# extrapolated point and the sweeps' temporaries), so slopes work on blocks of columns a
# quarter of BLOCK_BYTES: whole, fe[x] + a second FE peaked at 10 copies of [Y Z] (2026-12-25)
SLOPE_BLOCK_SHARE = 0.25


def _by_blocks(fn, x):
    """fn (columns -> (residuals, converged)) on blocks of x's columns: (result, all converged)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return fn(x)
    out = np.empty(x.shape)
    ok = True
    for J in col_blocks(len(x), x.shape[1], BLOCK_BYTES * SLOPE_BLOCK_SHARE):
        out[:, J], c = fn(x[:, J])
        ok = ok and c
    return out, ok


def _iterate(x, ops, tol, maxiter):
    """Alternating projections over the projectors `ops` (callables z -> residual), accelerated
    as fixest does (Irons-Tuck): every iteration takes two sweeps, extrapolates along the last
    step per column, and sweeps once more; it stops when that last sweep moves no entry by
    more than tol. Callers pass blocks of columns (_by_blocks): columns are independent, and
    each block stops on its own."""

    def sweep(z):
        for op in ops:
            z = op(z)
        return z

    x0 = np.array(x, dtype=np.float64)
    for _ in range(maxiter):
        x1 = sweep(x0)
        x2 = sweep(x1)
        d1 = x2 - x1
        d2 = d1 - (x1 - x0)
        den = (d2 * d2).sum(0)
        c = np.divide((d1 * d2).sum(0), den, out=np.zeros_like(den), where=den > 0)
        x3 = sweep(x2 - c * d1)
        if np.max(np.abs(x3 - x2), initial=0.0) < tol:
            return x3, True
        x0 = x3
    return x0, False


def demean_slopes(x, dense, slopes, intercept, w, tol, maxiter):
    """Demeaning with varying slopes: one FE exactly (SlopeProjector), several by alternating
    projections, each plain FE's projection a group-mean sweep (pyfixest's compiled core has
    no slopes)."""
    ops = [
        SlopeProjector(g, S, w, ic) if S is not None else _MeanProjector(g, w)
        for (g, _), S, ic in zip(dense, slopes, intercept)
    ]
    if len(ops) == 1:
        return _by_blocks(lambda z: (ops[0](z), True), x)
    return _by_blocks(lambda z: _iterate(z, ops, tol, maxiter), x)


def _map_numpy(x, flist, w, tol, maxiter):
    """Alternating projections in NumPy/SciPy (fallback when pyfixest's compiled demeaner is
    unavailable), accelerated as fixest does (Irons-Tuck).

    Each sweep projects out every FE in turn, all columns at once (one sparse D'Wx per FE).
    Every iteration takes two sweeps, extrapolates along the last step per column, and sweeps
    once more; it stops when that last sweep moves no entry by more than tol. On a 500k-row
    worker-firm-year panel with 1% movers, 97 s against 419 s for plain sweeps and 45 s for
    pyfixest at equal accuracy (2026-11-02).
    """
    import scipy.sparse as sp

    n = len(x)
    ops = []
    for f in flist.T:
        ng = int(f.max()) + 1
        Dt = sp.csr_matrix((w, (f, np.arange(n))), shape=(ng, n))
        sw = np.bincount(f, weights=w, minlength=ng)
        ops.append((f, Dt, np.divide(1.0, sw, out=np.zeros(ng), where=sw > 0)))

    def sweep(z):
        z = z.copy()
        for f, Dt, isw in ops:
            z -= ((Dt @ z) * isw[:, None])[f]
        return z

    x0 = np.array(x, dtype=np.float64)
    for _ in range(maxiter):
        x1 = sweep(x0)
        x2 = sweep(x1)
        d1 = x2 - x1
        d2 = d1 - (x1 - x0)
        den = (d2 * d2).sum(0)
        c = np.divide((d1 * d2).sum(0), den, out=np.zeros_like(den), where=den > 0)
        x3 = sweep(x2 - c * d1)
        if np.max(np.abs(x3 - x2), initial=0.0) < tol:
            return x3, True
        x0 = x3
    return x0, False


# The accuracy check (fereg, Schmieder 2026, eq. 6): every FE level's weighted residual sum,
# sqrt(n_g) |mean_g r| / s with s the larger weighted norm of the column before and after, at most
# CHECK_TOL (or the demeaning's own tol, if looser). A failing column is demeaned again at
# tol * RETRY_FACTOR (not below RETRY_FLOOR) once.
CHECK_TOL = 1e-8
RETRY_FACTOR = 1e-3
RETRY_FLOOR = 1e-15


CHECK_BLOCK = 1 << 22  # most level sums (levels x columns) accuracy_check holds at once


@njit(cache=True, nogil=True)
def _level_abs_max(g, ng, r, wz, den):
    """For each column of r: the largest over the levels of g of |sum_g wz r| / den."""
    n, k = r.shape
    S = np.zeros((ng, k))
    for i in range(n):
        gi = g[i]
        wi = wz[i]
        for j in range(k):
            S[gi, j] += wi * r[i, j]
    out = np.zeros(k)
    for a in range(ng):
        for j in range(k):
            v = abs(S[a, j]) / den[a]
            if v > out[j]:
                out[j] = v
    return out


def accuracy_check(r, v, dense, w, slopes=None, intercept=None, vnorm=None) -> np.ndarray:
    """fereg's check for each column of r (the demeaned v): the largest, over every level of
    every FE, of |sum_g w r| / sqrt(sum_g w) / s, s = max(||v||_W, ||r||_W) per column. For a
    FE with slopes, also the slope moments sum_g w r S_j, scaled by sqrt(sum_g w S_j^2). Returns
    an (n_fe, k) array; 0 for an all-zero column. v enters only through ||v||_W: `vnorm` gives
    it instead (v may then be None), so a caller need not keep v."""
    r = r[:, None] if r.ndim == 1 else r
    k = r.shape[1]
    out = np.zeros((len(dense), k))
    if not len(r) or not k:
        return out
    if vnorm is None:
        v = v[:, None] if v.ndim == 1 else v
        vnorm = np.sqrt(weighted_ss(v, w))
    s = np.maximum(np.asarray(vnorm, dtype=np.float64), np.sqrt(weighted_ss(r, w)))
    s = np.where(s > 0, s, 1.0)
    for q, (g, ng) in enumerate(dense):
        g = g.astype(np.int64)
        terms = []
        if intercept is None or intercept[q]:
            terms.append(np.ones(len(g)))
        S = slopes[q] if slopes is not None else None
        if S is not None:
            S = S[:, None] if S.ndim == 1 else S
            terms.extend(S.T)
        for z in terms:
            nz = np.bincount(g, weights=w * z * z, minlength=ng)
            den = np.sqrt(np.where(nz > 0, nz, 1.0))
            wz = np.ascontiguousarray(w * z, dtype=np.float64)
            # the level sums of a block of columns in one pass over the rows: a bincount per
            # column took longer than the exact two-way solve it checks on a wide design
            # (888,836 rows x 171 columns, two FEs: 3.5 s, against 0.5 s)
            kb = max(1, CHECK_BLOCK // max(ng, 1))
            for j0 in range(0, k, kb):
                m = _level_abs_max(g, ng, np.asarray(r[:, j0 : j0 + kb], dtype=np.float64), wz, den)
                out[q, j0 : j0 + kb] = np.maximum(out[q, j0 : j0 + kb], m / s[j0 : j0 + kb])
    return out


# Two FEs, method "auto": the dense exact Schur solve while every component has at most this
# many levels on the Schur side. Its Cholesky is cubic: 10,000 firms in one component took 88 s
# on 1M rows and 20,000 took 675 s on 2M, against seconds by schur_pcg (docs/fereg_review.md in
# the data project, proposal 2)
EXACT_TWO_WAY_MAX = 2_000
PCG_MAXITER = 10_000
PCG_STALL = 300  # stop when the worst column's residual has not reached a new low in this many steps
# schur_pcg iterates to PCG_MARGIN x tol on fereg's statistic and reports converged at tol:
# stopping right at tol (2378380) gave BACI R0 PPML at fe_tol 1e-6 b 3e-6 and SE 1.4e-5 off
# fixest (P2 rta b 2.5e-5), where demean_fx at the same fe_tol lands at 1e-8 to 1e-10
PCG_MARGIN = 1e-2


def schur_pcg(
    x, dense, w, tol: float = 1e-10, maxiter: int = PCG_MAXITER, info: dict | None = None, ref=None,
    ref_norm=None,
):
    """Residuals of the columns of x on two or more FEs (dense: (codes, levels) pairs) by the
    fereg paper's route (Schmieder 2026, section 5.4): eliminate the FE with the most levels
    (a) exactly, and solve for the others stacked (Dr) by preconditioned CG,

        S g = Dr' W (I - P_a) x,   S = Dr' W (I - P_a) Dr,   x~ = (I - P_a)(x - Dr g),

    S applied by sparse products, never formed. Preconditioner: block-Jacobi over the remaining
    FEs, each FE's own block S_qq = N_q - C_q' N_a^-1 C_q (C_q the cross-tab of a and q, a
    graph Laplacian) solved by crossing.BlockSolve: per connected component, pinned, exactly
    when small or dense, else one AMG V-cycle (pyamg), else its diagonal. All columns move
    together (crossing.pcg), each stopping at a relative residual of tol.

    On 1M-row synthetic panels against demean_fx: worker x firm x year with 1% movers 6 s vs
    222 s, with 10% movers 3 s vs 4 s; driver x car x zone pair x date-hour 55 s vs 2,001 s.
    Stopping rule: fereg's accuracy statistic itself. The PCG residual r = R - S g is, per level
    of each non-eliminated FE, that level's weighted residual sum (the eliminated FE's are 0
    exactly), so the solve stops when max_l |r_l| / sqrt(N_l) <= PCG_MARGIN x tol ||v||_W
    per column, and counts as converged at tol, the check demean applies after. A relative
    residual ||r|| / ||R|| did not carry over: R of a warm-started column (IRLS) is only the
    correction left and the same tol asked far more (BACI R0 PPML: 323 steps against 164 cold,
    2026-12-17), while ||r|| <= tol ||R_ref|| let results through that failed the check. A column the FEs nearly absorb (R at rounding level)
    is converged at once under it, as with the earlier rounding scale.

    `ref` (same shape as x): the columns x stands in for when x is a warm start (ref minus a
    previous FE part, so x~ = ref~): ||v||_W is taken on ref. `ref_norm` gives those norms
    (one per column) instead, so the caller need not keep ref.

    Returns (x~, converged); `info` receives steps, the final relative residual and setup time.
    """
    import time

    import scipy.sparse as sp

    from .crossing import BlockSolve, pcg

    X = np.asarray(x, dtype=np.float64)
    one = X.ndim == 1
    X = X[:, None] if one else X
    n, k = X.shape
    t0 = time.perf_counter()
    order = sorted(range(len(dense)), key=lambda q: -dense[q][1])
    ga, La = dense[order[0]]
    ga = ga.astype(np.int64)
    rest = [(dense[q][0].astype(np.int64), dense[q][1]) for q in order[1:]]
    rows = np.arange(n)
    w = np.asarray(w, dtype=np.float64)
    Da = sp.csr_matrix((np.ones(n), (rows, ga)), shape=(n, La))
    DaTw = sp.csr_matrix((w, (ga, rows)), shape=(La, n))
    Na = np.bincount(ga, weights=w, minlength=La)
    iNa = np.divide(1.0, Na, out=np.zeros(La), where=Na > 0)
    offs = np.cumsum([0] + [L for _, L in rest])
    P = int(offs[-1])
    rc = np.concatenate([g + o for (g, _), o in zip(rest, offs[:-1])])
    rr = np.tile(rows, len(rest))
    Dr = sp.csr_matrix((np.ones(len(rc)), (rr, rc)), shape=(n, P))
    DrTw = sp.csr_matrix((np.tile(w, len(rest)), (rc, rr)), shape=(P, n))

    def Qa(U):  # (I - P_a) U
        return U - Da @ ((DaTw @ U) * iNa[:, None])

    def matvec(V):  # by column blocks: Dr @ V is the size of x
        out = np.empty((P, V.shape[1]))
        for J in col_blocks(n, V.shape[1]):
            out[:, J] = DrTw @ Qa(Dr @ np.ascontiguousarray(V[:, J]))
        return out

    blocks, Ns = [], []
    for g, L in rest:
        C = sp.csr_matrix((w, (ga, g)), shape=(La, L))
        Nq = np.bincount(g, weights=w, minlength=L)
        Ns.append(Nq)
        Sq = (sp.diags(Nq) - C.T @ sp.diags(iNa) @ C).tocsr()
        blocks.append(BlockSolve(Sq, singular=True, quiet=True))
    Nr = np.concatenate(Ns)

    def precond(R):
        out = np.empty_like(R)
        for o0, o1, b in zip(offs[:-1], offs[1:], blocks):
            out[o0:o1] = b.solve(np.ascontiguousarray(R[o0:o1]))
        return out

    # by column blocks (as exact_two_way): (I - P_a) X enters only through R
    R = np.empty((P, k))
    for J in col_blocks(n, k):
        R[:, J] = DrTw @ Qa(np.ascontiguousarray(X[:, J]))
    if ref_norm is not None:
        vnorm = np.asarray(ref_norm, dtype=np.float64).reshape(-1)
    else:
        Ref = X if ref is None else np.asarray(ref, dtype=np.float64)
        Ref = Ref[:, None] if Ref.ndim == 1 else Ref
        vnorm = np.sqrt(np.clip(weighted_ss(Ref, w), 0.0, None))
    vnorm = np.where(vnorm > 0, vnorm, 1.0)
    isq = 1.0 / np.sqrt(np.where(Nr > 0, Nr, 1.0))

    def measure(r):  # fereg's statistic per column (accuracy_check's, with s = ||v||_W)
        return np.abs(r * isq[:, None]).max(0) / vnorm

    setup = time.perf_counter() - t0
    # keep_best: a column that met tol but not tol x PCG_MARGIN (rounding) comes back at its
    # best iterate, not at where CG drifted to by the stall (BACI chain 4's rectifier columns)
    G, steps, rel = pcg(matvec, R, precond, np.ones(P), tol * PCG_MARGIN, maxiter, stall_steps=PCG_STALL,
                        measure=measure, keep_best=True)
    out = np.empty((n, k))
    for J in col_blocks(n, k):
        out[:, J] = Qa(X[:, J] - Dr @ G[:, J])
    if info is not None:
        info.update(steps=int(steps), rel=float(rel), setup=setup)
    return (out[:, 0] if one else out), bool(rel <= tol)


def demean(
    x: np.ndarray,
    fe_codes: list[np.ndarray],
    w: np.ndarray,
    tol: float = 1e-10,
    maxiter: int = 100_000,
    method: str = "auto",
    slopes: list | None = None,
    intercept: list[bool] | None = None,
    info: dict | None = None,
    x_ref: np.ndarray | None = None,
    overwrite_x: bool = False,
) -> tuple[np.ndarray, bool]:
    """Demean the columns of x by the given FEs, checked: see _demean_core for the methods.

    The iterative methods stop on absolute changes (fixest's rule), so a column with a tiny
    scale stopped far too early (x * 1e-9 with three FEs: b off by 0.6%, reported converged;
    the example of the fereg paper, Schmieder 2026, footnote 1). Each column is therefore
    scaled to unit weighted RMS first and back after, which is exact (demeaning is linear).
    Then every result with two or more FEs or a slope must pass accuracy_check at
    max(CHECK_TOL, tol); failing columns are demeaned once more at a tighter tol. The check
    decides convergence: the result reports not converged only if a column still fails.

    `info`, if given, receives "check" (the (n_fe, k) statistics of the result), "check_tol"
    and "retried" (columns demeaned again).

    `x_ref` (same shape as x): when x is a warm start (x_ref minus a previous FE part, as
    fit_glm's IRLS passes, worker._warm_start), the columns it stands in for. Scaling, the
    accuracy check's s and the PCG's stopping rule then use x_ref, so a warm start makes the
    solve cheaper, not stricter: measured against the small remaining correction, the check
    failed and retried late in IRLS and the PCG needed twice the steps of a cold start
    (BACI R0 PPML, 2026-12-17).

    `overwrite_x`: x may be used as working space (it is left scaled), which saves a copy of
    it; the result is always a new array.
    """
    if x_ref is x:
        x_ref = None
    x = np.asarray(x, dtype=np.float64)
    one = x.ndim == 1
    X = x[:, None] if one else x
    if not fe_codes or not len(X) or not X.shape[1]:
        if info is not None:
            info.update(check=np.zeros((len(fe_codes), X.shape[1])), check_tol=CHECK_TOL, retried=0)
        return x, True
    ww = np.asarray(w, dtype=np.float64)
    sw = ww.sum()
    R = X
    if x_ref is not None:
        R = np.asarray(x_ref, dtype=np.float64)
        R = R[:, None] if R.ndim == 1 else R
        if R.shape != X.shape:
            raise ValueError(f"x_ref has shape {R.shape}, x {X.shape}")
    rn = np.sqrt(np.clip(weighted_ss(R, ww), 0.0, None))  # ||x_ref||_W: all the reference adds
    del R
    scale = rn / np.sqrt(sw) if sw > 0 else np.ones(X.shape[1])
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    if overwrite_x and X.flags.writeable:
        X /= scale
        Xs = X
    else:
        Xs = X / scale
    vn = rn / scale  # the scaled reference's norms (sqrt(sum w) for a nonzero column); no copy of it
    ref = None if x_ref is None else vn
    out, ok = _demean_core(Xs, fe_codes, ww, tol, maxiter, method, slopes, intercept, ref_norm=ref)
    out = np.asarray(out, dtype=np.float64)
    out = out[:, None] if out.ndim == 1 else out
    has_slopes = slopes is not None and any(S is not None for S in slopes)
    retried = 0
    lim = max(CHECK_TOL, tol)
    if len(fe_codes) >= 2 or has_slopes:
        dense = [densify(c) for c in fe_codes]
        chk = accuracy_check(out, None, dense, ww, slopes, intercept, vnorm=vn)
        bad = np.flatnonzero(chk.max(0) > lim)
        if len(bad):
            retried = len(bad)
            t2 = max(tol * RETRY_FACTOR, RETRY_FLOOR)
            m2 = method
            if method in ("auto", "exact"):  # the retry follows DFEOLS_DEMEAN, as "auto" does
                m2 = "pcg" if os.environ.get("DFEOLS_DEMEAN", "pcg") == "pcg" else "iterate"
            o2, _ = _demean_core(Xs[:, bad], fe_codes, ww, t2, maxiter, m2, slopes, intercept,
                                 ref_norm=None if ref is None else ref[bad])
            o2 = np.asarray(o2, dtype=np.float64).reshape(len(Xs), len(bad))
            c2 = accuracy_check(o2, None, dense, ww, slopes, intercept, vnorm=vn[bad])
            better = c2.max(0) < chk[:, bad].max(0)
            out[:, bad[better]] = o2[:, better]
            chk[:, bad[better]] = c2[:, better]
        # the check decides (as in fereg): a column that hit maxiter but passes it is accepted
        ok = not (chk.max(0) > lim).any()
    else:
        chk = np.zeros((len(fe_codes), X.shape[1]))
    if info is not None:
        info.update(check=chk, check_tol=lim, retried=retried)
    if out.flags.writeable and not np.may_share_memory(out, Xs):
        out *= scale  # the kernels' own array: no further copy
    else:
        out = out * scale
    return (out[:, 0] if one else out), bool(ok)


def _demean_core(
    x: np.ndarray,
    fe_codes: list[np.ndarray],
    w: np.ndarray,
    tol: float = 1e-10,
    maxiter: int = 100_000,
    method: str = "auto",
    slopes: list | None = None,
    intercept: list[bool] | None = None,
    ref_norm: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Demean the columns of x by the given FEs (unchecked; demean wraps it).

    One FE: exact one pass. Two FEs, method "auto": exact Schur-complement solve when every
    connected component has at most EXACT_TWO_WAY_MAX levels on the Schur side ("exact": up to
    20,000, else an error). Otherwise, and for three or more FEs ("auto" or "pcg"): schur_pcg,
    the FE with the most levels eliminated and the rest by preconditioned CG; if that does not
    converge, and for method="iterate", fixest's algorithm in coefficient space (demean_fx).
    The environment variable DFEOLS_DEMEAN=fixest makes "auto" skip the PCG (for comparison);
    DFEOLS_DEMEAN=pyfixest uses the earlier row-space alternating projections (pyfixest's
    compiled core, or the NumPy fallback) instead of demean_fx: on Poisson working weights they
    can stop at maxiter far from the solution (D13 BYZ, 2026-11-23).

    `slopes` (one entry per FE: None, or an (n, s) array of its slope variables) and
    `intercept` (per FE; False for fe[[x]]) give FEs with varying slopes: demean_slopes.
    `ref_norm`: the un-warm columns' weighted norms, for schur_pcg's stopping rule (see
    demean's x_ref).
    """
    if not fe_codes:
        return x, True
    dense = [densify(c) for c in fe_codes]
    if slopes is not None and any(S is not None for S in slopes):
        ic = list(intercept) if intercept is not None else [True] * len(dense)
        return demean_slopes(x, dense, slopes, ic, w, tol, maxiter)
    if len(dense) == 1:
        g, ng = dense[0]
        return _one_way(x, g.astype(np.int64), ng, w), True
    if len(dense) == 2 and method in ("auto", "exact"):
        try:
            mb = EXACT_TWO_WAY_MAX if method == "auto" else 20_000
            return exact_two_way(x, dense[0][0], dense[1][0], w, max_block=mb), True
        except (ValueError, np.linalg.LinAlgError) as e:
            if method == "exact":
                raise
            import logging

            logging.getLogger("dfeols").debug("exact two-way demeaning: %s; using Schur PCG", e)
    env = os.environ.get("DFEOLS_DEMEAN", "pcg")
    if method == "pcg" or (method == "auto" and env == "pcg"):
        out, ok = schur_pcg(x, dense, w, tol, min(maxiter, PCG_MAXITER), ref_norm=ref_norm)
        if ok:
            return out, True
        import logging

        logging.getLogger("dfeols").debug("Schur PCG did not converge; using alternating projections")
    if env != "pyfixest":
        from .demean_fx import demean_fx

        return demean_fx(x, [d[0] for d in dense], w, tol, maxiter)
    flist = np.column_stack([d[0] for d in dense]).astype(np.uint64)
    if _pf_demean is not None:
        try:
            res, ok = _pf_demean(
                np.ascontiguousarray(x, dtype=np.float64),
                flist,
                np.ascontiguousarray(w, dtype=np.float64),
                tol,
                maxiter,
            )
            return np.asarray(res), bool(ok)
        except TypeError as e:  # pragma: no cover - private pyfixest API changed
            import logging

            logging.getLogger("dfeols").warning(
                "pyfixest's compiled demeaner rejected the call (%s); using the NumPy fallback", e
            )
    return _map_numpy(x, flist.astype(np.int64), w, tol, maxiter)
