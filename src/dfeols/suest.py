# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Joint covariance of separately fitted models (Stata's `suest`, clustered).

Each fit kept its per-cluster influence psi_g = c^(1/2) S_g B (`fit(scores=True)`,
`dfeols.influence`): S_g the cluster's score sum, B the bread (OLS (X~'X~)^-1, IV the 2SLS
bread in the fitted-regressor basis) and c the fit's CRV1 small-sample factor
G/(G-1) (N-1)/(N-K). The joint covariance of the stacked coefficients is

    V[m, n] = sum_g psi_m,g psi_n,g'

over the union of the fits' clusters (a cluster missing from a fit's sample has psi = 0
there). Each diagonal block is that fit's own CRV1 vcov exactly; an off-diagonal block
carries (c_m c_n)^(1/2). Stata's suest instead applies one G/(G-1) to every block, with no
N-K factor, so its diagonal blocks differ from the fits' own; with many observations per
coefficient the two agree to the factor (N-1)/(N-K).

Tests use t with min over fits of G_m - 1 degrees of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import influence as _influence
from .results import _t_p


@dataclass
class Suest:
    """Coefficients of several fits with their joint CRV1 covariance (`dfeols.suest`).

    `coefnames` are `"<label>:<coef>"` (`"<label>:<y>:<coef>"` for a fit with several
    outcomes); `fits` lists each fit's label, outcome, coefficient names and position.
    """

    coefnames: list[str]
    coef: np.ndarray
    vcov: np.ndarray
    cluster: str
    G: int  # clusters in the union of the fits' samples
    df: int  # t degrees of freedom: min over fits of G_m - 1
    fits: list[dict] = field(default_factory=list)

    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.vcov))

    def _index(self, name: str) -> int:
        try:
            return self.coefnames.index(name)
        except ValueError:
            raise KeyError(f"{name!r} is not a coefficient of this suest; see .coefnames") from None

    def block(self, a: str, b: str | None = None) -> np.ndarray:
        """The covariance block of fits `a` and `b` (labels; b defaults to a)."""
        sa, sb = self._fit(a)["slice"], self._fit(b or a)["slice"]
        return self.vcov[sa, sb]

    def _fit(self, label: str) -> dict:
        for f in self.fits:
            if f["label"] == label or f["name"] == label:
                return f
        raise KeyError(f"no fit {label!r}; fits: {[f['name'] for f in self.fits]}")

    def _weights(self, w) -> np.ndarray:
        """A weight vector over the coefficients from a {name: weight} dict or an array."""
        if isinstance(w, dict):
            out = np.zeros(len(self.coefnames))
            for k, v in w.items():
                out[self._index(k)] += float(v)
            return out
        out = np.asarray(w, np.float64)
        if out.shape != (len(self.coefnames),):
            raise ValueError(f"weights: {len(self.coefnames)} values, one per coefficient, or a dict")
        return out

    def _test(self, est, se, alpha: float, value=0.0) -> dict:
        from scipy import stats

        est, se = np.asarray(est, np.float64), np.asarray(se, np.float64)
        t = (est - value) / se
        q = stats.t.ppf(1 - alpha / 2, self.df)
        out = {"estimate": est, "se": se, "t": t, "p": _t_p(t, self.df), "ci_low": est - q * se,
               "ci_high": est + q * se, "df": self.df}  # fmt: skip
        if est.ndim == 0:
            out = {k: (float(v) if k != "df" else v) for k, v in out.items()}
        return out

    def tidy(self, alpha: float = 0.05):
        """Coefficient table (pandas), as `Result.tidy`."""
        import pandas as pd

        t = self._test(self.coef, self.se(), alpha)
        lo, hi = f"{100 * alpha / 2:g}%", f"{100 * (1 - alpha / 2):g}%"
        return pd.DataFrame(
            {
                "Estimate": t["estimate"],
                "Std. Error": t["se"],
                "t value": t["t"],
                "Pr(>|t|)": t["p"],
                lo: t["ci_low"],
                hi: t["ci_high"],
            },  # fmt: skip
            index=pd.Index(self.coefnames, name="Coefficient"),
        )

    def lincom(self, weights, value: float = 0.0, alpha: float = 0.05) -> dict:
        """w'b with its standard error and a t test of w'b = value: `weights` a
        {coefficient: weight} dict (e.g. {"a:x": 1, "b:x": -1}) or a vector."""
        w = self._weights(weights)
        return self._test(w @ self.coef, np.sqrt(w @ self.vcov @ w), alpha, value)

    def nlcom(self, fun, alpha: float = 0.05, step: float = 1e-6) -> dict:
        """f(b) by the delta method: `fun` takes the coefficients as a {name: value} dict
        and returns a number or a vector, e.g. `lambda b: b["a:x"] * b["b:d"]`. Its gradient
        is by central differences (step `step` times max(|b_i|, 1))."""
        b = np.asarray(self.coef, np.float64)

        def f(v):
            return np.atleast_1d(np.asarray(fun(dict(zip(self.coefnames, v))), np.float64))

        f0 = f(b)
        J = np.zeros((len(f0), len(b)))
        for i in range(len(b)):
            h = step * max(abs(b[i]), 1.0)
            up, dn = b.copy(), b.copy()
            up[i] += h
            dn[i] -= h
            J[:, i] = (f(up) - f(dn)) / (2 * h)
        V = J @ self.vcov @ J.T
        out = self._test(f0, np.sqrt(np.diag(V)), alpha)
        if len(f0) == 1:
            out = {k: (float(np.asarray(v).ravel()[0]) if k != "df" else v) for k, v in out.items()}
        else:
            out["vcov"] = V
        return out

    def wald(self, R, r=None) -> dict:
        """Joint test of R b = r: `R` a list of coefficient names (each = 0, or = r), a list of
        {coefficient: weight} rows, or a q x K matrix. F = W/q against F(q, df), and the
        chi-squared p-value of W."""
        from scipy import stats

        if isinstance(R, (list, tuple)) and R and isinstance(R[0], str):
            R = [{n: 1.0} for n in R]
        if isinstance(R, (list, tuple)):
            R = np.vstack([self._weights(row) for row in R])
        R = np.atleast_2d(np.asarray(R, np.float64))
        q = R.shape[0]
        r = np.zeros(q) if r is None else np.broadcast_to(np.asarray(r, np.float64), (q,))
        d = R @ self.coef - r
        W = float(d @ np.linalg.solve(R @ self.vcov @ R.T, d))
        return {"wald": W, "F": W / q, "q": q, "df": self.df, "p": float(stats.f.sf(W / q, q, self.df)),
                "p_chi2": float(stats.chi2.sf(W, q))}  # fmt: skip

    def summary(self, alpha: float = 0.05) -> str:
        lines = [f"suest: {len(self.fits)} equations, {len(self.coefnames)} coefficients, "
                 f"CRV1 by {self.cluster} ({self.G:,} clusters; t df {self.df})"]  # fmt: skip
        for f in self.fits:
            lines.append(f"  {f['name']}: N {f['N']:,}, G {f['G']:,}" if f.get("N") else f"  {f['name']}")
        lines.append(self.tidy(alpha).to_string())
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()


def _as_result(r):
    from .dthazard import HazardResult

    return r.iv if isinstance(r, HazardResult) else r


def suest(fits, labels: list[str] | None = None, cluster: str | None = None, y=None) -> Suest:
    """Joint CRV1 covariance of separately fitted models, from their per-cluster influence.

    Parameters
    ----------
    fits : list of Result
        Fits made with `scores=True` (or session fits that kept their influence), one-way
        clustered on the same variable. A `lpm_dthazard` result stands for its IV fit;
        pass `.ols` or `.fd` for the others. Fits on different prepared data (a derived
        sample, say) are matched by the cluster's values.
    labels : list of str, optional
        Prefixes for the coefficient names; default each fit's label when they are distinct,
        else m1, m2, ...
    cluster : str, optional
        Check that every fit is clustered on it.
    y : str or list, optional
        The outcome of each fit to take (one for all, or one per fit); default every outcome.

    Returns
    -------
    Suest
        Stacked coefficients and their joint covariance: `tidy`, `lincom`, `nlcom` (delta
        method) and `wald`. Its diagonal blocks are the fits' own CRV1 vcovs.
    """
    rs = [_as_result(r) for r in fits]
    if not rs:
        raise ValueError("suest: no fits")
    if labels is None:
        labs = [r.label for r in rs]
        labels = labs if all(labs) and len(set(labs)) == len(labs) else [f"m{i + 1}" for i in range(len(rs))]
    if len(labels) != len(rs) or len(set(labels)) != len(labels):
        raise ValueError("suest: one distinct label per fit")
    ys = [y] * len(rs) if y is None or isinstance(y, str) else list(y)
    if len(ys) != len(rs):
        raise ValueError("suest: y= one outcome for all fits or one per fit")

    infs, mats, names, coefs, meta = [], [], [], [], []
    for r, lab, yy in zip(rs, labels, ys):
        inf = r.influence()
        if inf is None:
            raise ValueError(f"suest: fit {lab!r} has no per-cluster scores; refit it with scores=True")
        if cluster is not None and inf.cluster != cluster:
            raise ValueError(f"suest: fit {lab!r} is clustered on {inf.cluster!r}, not {cluster!r}")
        if list(inf.coefnames) != list(r.coefnames):
            raise ValueError(
                f"suest: fit {lab!r}: its influence file is not this fit's (coefficients differ)"
            )
        outs = [yy] if yy is not None else list(inf.psi)
        for o in outs:
            if o not in inf.psi:
                raise KeyError(f"suest: fit {lab!r} has no outcome {o!r}; it has {list(inf.psi)}")
            name = lab if len(inf.psi) == 1 else f"{lab}:{o}"
            infs.append(inf)
            mats.append(inf.psi[o])
            names += [f"{name}:{c}" for c in r.coefnames]
            coefs.append(np.asarray(r.coef(o), np.float64))
            k = len(r.coefnames)
            meta.append({"name": name, "label": lab, "outcome": o, "coefnames": list(r.coefnames),
                         "N": r.N, "G": inf.G or r.G, "factor": inf.factor, "k": k})  # fmt: skip
    P = _influence.align_blocks(infs, mats)
    o = 0
    for m_ in meta:
        m_["slice"] = slice(o, o + m_["k"])
        o += m_["k"]
    Gs = [int(m_["G"]) for m_ in meta if m_["G"]]
    return Suest(
        coefnames=names,
        coef=np.concatenate(coefs),
        vcov=P.T @ P,
        cluster=infs[0].cluster,
        G=int(np.any(P != 0, axis=1).sum()),
        df=(min(Gs) - 1) if Gs else P.shape[0] - 1,
        fits=meta,
    )
