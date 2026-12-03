# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Negative-control calibration as a sensitivity analysis: `Session.calibrate`.

Negative controls are estimates whose true effect is zero (outcomes the treatment cannot
move, exposures that cannot move the outcome, event-study leads from `Session.placebo`,
placebo dates). Following Schuemie et al. (2014, Stat. Med. 33(2)) their bias is modelled as
N(mu, tau^2): control i's estimate b_i ~ N(mu, tau^2 + se_i^2).

The result is a sensitivity analysis, not a corrected estimate. It reports the estimate as
fitted, what the controls show (mu, tau), and two "what if" versions: the estimate if it
carries the controls' average bias, b - mu with variance se^2 + tau^2 + se(mu)^2 -
2 cov(b, mu), and the estimate if the bias only adds spread, b +/- z sqrt(tau^2 + se^2).
Both assume the treatment's bias is the controls' bias, which the data can't check: controls
built without the treated units' selection show none; controls built from the treated units'
own past assume their trend continues (stops at entry, in effect).

Controls are often draws on the same data: placebo dates, borrowed dates and leads on the
same units, control outcomes on the same rows. Their errors then move together and many of
them know little more than one. `Session.calibrate` takes this from the fits themselves: a
one-way clustered session fit keeps each coefficient's per-cluster influence
(`dfeols.influence`), and their cross products are the covariance of any two estimates on the
same clusters, also across prepared datasets (matched by the cluster's values). With it, mu
is the inverse-variance weighted mean, se(mu) the sandwich w'(tau^2 I + cov)w, tau the moment
estimate allowing for the covariance (`joint_null`), and cov(b, mu) enters the shifted
version. Controls given as plain numbers are taken as independent (`empirical_null`, maximum
likelihood); when such controls vary less than their own SEs (sd below half their median SE,
10 or more controls) the summary and a warning say they look like near-copies.

The uncertainty of tau-hat is not propagated; fewer than MIN_CONTROLS draw a warning. On
the Medicare Part D example (docs guide, "Inference at large N") two reasonable sets of
controls give -0.80 and -1.09 for the same estimate of -0.79: the answer is the
choice of controls.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import optimize, stats

MIN_CONTROLS = 20  # below this, mu and tau are poorly determined (warned, not refused)
COPIES_MIN_N = 10  # the near-copies check needs this many controls
COPIES_RATIO = 0.5  # controls' sd below this share of their median SE: near-copies


def _negll(tau: float, b: np.ndarray, s2: np.ndarray) -> tuple[float, float]:
    """Negative log-likelihood (up to a constant) at tau, profiled over mu; and mu."""
    v = tau**2 + s2
    w = 1.0 / v
    mu = float((w * b).sum() / w.sum())
    return 0.5 * float(np.log(v).sum() + (w * (b - mu) ** 2).sum()), mu


def empirical_null(b, se) -> dict:
    """ML fit of b_i ~ N(mu, tau^2 + se_i^2): mu, its SE given tau, tau, and the likelihood
    ratio test of tau = 0 (p from the 50:50 mixture of chi2(0) and chi2(1), tau on the
    boundary)."""
    b = np.asarray(b, np.float64)
    se = np.asarray(se, np.float64)
    if len(b) != len(se) or not len(b):
        raise ValueError("need at least one control, each with a coefficient and an SE")
    if not (np.isfinite(b).all() and np.isfinite(se).all() and (se >= 0).all()):
        raise ValueError("controls need finite coefficients and nonnegative SEs")
    s2 = se**2
    f0, mu0 = _negll(0.0, b, s2)
    if len(b) == 1 or s2.min() == 0 and np.ptp(b) == 0:
        tau, f, mu = 0.0, f0, mu0
    else:
        hi = float(np.ptp(b) + np.sqrt(s2.max()) + abs(b).max()) * 10 + 1e-300
        r = optimize.minimize_scalar(
            lambda t: _negll(t, b, s2)[0], bounds=(0.0, hi), method="bounded", options={"xatol": hi * 1e-12}
        )
        tau = float(r.x)
        f, mu = _negll(tau, b, s2)
        if f0 <= f:
            tau, f, mu = 0.0, f0, mu0
    lr = max(0.0, 2 * (f0 - f))
    return {
        "mu": mu,
        "mu_se": float(np.sqrt(1.0 / (1.0 / (tau**2 + s2)).sum())) if (tau > 0 or s2.min() > 0) else 0.0,
        "tau": tau,
        "lr": lr,
        "lr_p": float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0,
        "n": int(len(b)),
    }


def joint_null(b, cov, maxiter: int = 200) -> dict:
    """Bias ~ N(mu, tau^2) with controls that share noise: b ~ N(mu 1, tau^2 I + cov), `cov`
    the controls' covariance (from their per-cluster influence, `dfeols.influence`). mu is the
    inverse-variance weighted mean (weights 1 / (tau^2 + se_i^2), as when independent) and its
    variance the sandwich w'(tau^2 I + cov)w, so near-copies count about once; tau^2 is the
    moment estimate E r'r = tau^2 tr(MM') + tr(M cov M'), r = M b the residuals from mu
    (DerSimonian-Laird with correlated controls), iterated with the weights. No inverse of cov
    is taken: estimated from G clusters it is singular when there are more controls than
    clusters, and GLS weights from it would be overconfident."""
    b = np.asarray(b, np.float64)
    C = np.asarray(cov, np.float64)
    n = len(b)
    if C.shape != (n, n) or not n:
        raise ValueError("cov must be n x n for n controls")
    s2 = np.clip(np.diag(C), 0.0, None)
    I = np.eye(n)
    t2 = 0.0
    for _ in range(maxiter):
        v = t2 + s2
        w = 1.0 / v if (v > 0).all() else np.ones(n)
        w = w / w.sum()
        M = I - np.outer(np.ones(n), w)
        r = M @ b
        mm = float(np.trace(M @ M.T))
        new = max(0.0, (float(r @ r) - float(np.trace(M @ C @ M.T))) / mm) if mm > 0 else 0.0
        if abs(new - t2) <= 1e-12 * max(new, float(s2.mean()) if n else 0.0, 1e-300):
            t2 = new
            break
        t2 = new
    v = t2 + s2
    w = 1.0 / v if (v > 0).all() else np.ones(n)
    w = w / w.sum()
    mu = float(w @ b)
    var_mu = float(w @ (t2 * I + C) @ w)
    se_mu = float(np.sqrt(max(var_mu, 0.0)))
    return {"mu": mu, "mu_se": se_mu, "tau": float(np.sqrt(t2)), "w": w, "n": n}


@dataclass
class Calibration:
    """The treatment's estimate against negative controls (`Session.calibrate`): a sensitivity
    analysis. `shifted` is the estimate if it carries the controls' average bias (its SE adds
    tau, mu's SE and the covariance of the estimate with mu), `widened` if
    the bias only adds spread; neither is a corrected estimate (see the module docstring)."""

    model: str
    treatment: str
    coef: float
    se: float
    controls: list  # [name, coef, se]
    n: int
    mu: float
    mu_se: float
    tau: float
    lr_p: float  # test of tau = 0 (no systematic error beyond the controls' SEs)
    level: float = 0.95
    uncalibrated: dict = field(default_factory=dict)  # p, ci
    shifted: dict = field(default_factory=dict)  # coef - mu; se sqrt(se^2+tau^2+se(mu)^2-2cov); p, ci
    widened: dict = field(default_factory=dict)  # coef; se sqrt(se^2 + tau^2); p, ci
    headline: str = "shifted"  # or "widened" (calibrate(..., shift=False))
    mu_z: float = 0.0  # mu / se(mu): the controls' average bias, studentized
    joint: int = 0  # controls whose covariance came from their per-cluster influence
    cov_treatment: float = 0.0  # cov(estimate, mu), in the shifted version's variance
    path: str = ""

    @property
    def mu_biased(self) -> bool:
        """mu is clearly nonzero (|mu| / se(mu) above the level's z): widening alone misses it."""
        return abs(self.mu_z) > float(stats.norm.ppf(0.5 + self.level / 2))

    @property
    def calibrated(self) -> dict:
        """The version listed first (`shift=`, default the shifted one): coef, se, p, ci. A
        sensitivity result under the controls' assumptions, not a corrected estimate."""
        return self.shifted if self.headline == "shifted" else self.widened

    @property
    def spread(self) -> tuple[float, float]:
        """(sd of the controls' estimates, median of their SEs)."""
        b = np.array([c[1] for c in self.controls], float)
        se = np.array([c[2] for c in self.controls], float)
        return (float(b.std(ddof=1)) if len(b) > 1 else float("nan")), float(np.median(se))

    @property
    def near_copies(self) -> bool:
        """The controls vary less than their own SEs (sd < COPIES_RATIO x median SE, with
        COPIES_MIN_N or more): likely draws on the same data, worth about one control."""
        if self.joint == self.n and self.n:  # their covariance is in mu's se already
            return False
        sd, mse = self.spread
        return self.n >= COPIES_MIN_N and mse > 0 and sd < COPIES_RATIO * mse

    def summary(self) -> str:
        z = f"{self.level:.0%}"
        u, s, w = self.uncalibrated, self.shifted, self.widened
        t = self.treatment
        rows = {
            "shifted": f"if {t} carries the controls' bias (minus mu; se adds tau and mu's se): "
            f"{s['coef']:.6g} "
            f"(se {s['se']:.4g}), p = {s['p']:.3g}, {z} CI [{s['ci'][0]:.4g}, {s['ci'][1]:.4g}]",
            "widened": f"if the bias only adds spread (widened by tau): {w['coef']:.6g} "
            f"(se {w['se']:.4g}), p = {w['p']:.3g}, {z} CI [{w['ci'][0]:.4g}, {w['ci'][1]:.4g}]",
        }
        other = "shifted" if self.headline == "widened" else "widened"
        lines = [
            f"negative controls, a sensitivity analysis (Schuemie et al. 2014): {self.model}, {t}; "
            f"{self.n} controls",
            f"  as fitted: {self.coef:.6g} (se {self.se:.4g}), p = {u['p']:.3g}, "
            f"{z} CI [{u['ci'][0]:.4g}, {u['ci'][1]:.4g}]",
            f"  the controls' bias: mu {self.mu:.4g} (se {self.mu_se:.3g}), tau {self.tau:.4g}; "
            + (
                f"test of tau = 0: p = {self.lr_p:.3g}"
                if np.isfinite(self.lr_p)
                else f"covariance of {self.joint} of the {self.n} controls from their clusters' scores"
            ),
            f"  {rows[self.headline]}",
            f"  {rows[other]}",
            "  caveat: these assume the controls share the estimate's bias, which the data can't test"
            + (
                ""
                if self.joint == self.n
                else ", and that controls without per-cluster scores are independent"
                " (mu's se and tau rely on it)"
            ),
        ]
        if self.mu_biased:
            lines.append(
                f"  note: the controls are biased on average (mu / se = {self.mu_z:.3g}); the widened "
                "version ignores that bias"
            )
        if self.near_copies:
            sd, mse = self.spread
            lines.append(
                f"  note: the controls vary less than their SEs (sd {sd:.3g}, median se {mse:.3g}): "
                "likely draws on the same data, worth about one control; mu's se and tau are too small"
            )
        if self.n < MIN_CONTROLS:
            lines.append(f"  note: {self.n} controls (< {MIN_CONTROLS}); mu and tau are poorly determined")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def save(self, path) -> Path:
        path = Path(path)
        doc = {"format": "dfeols-calibration/1"} | {k: v for k, v in asdict(self).items() if k != "path"}
        path.write_text(json.dumps(doc, indent=1))
        return path

    @classmethod
    def load(cls, path) -> Calibration:
        doc = json.loads(Path(path).read_text())
        doc["path"] = str(path)
        return cls(**{k: doc[k] for k in cls.__dataclass_fields__ if k in doc})


def _row(coef: float, se: float, z: float) -> dict:
    p = float(2 * stats.norm.sf(abs(coef) / se)) if se > 0 else float(coef == 0)
    return {"coef": coef, "se": se, "p": p, "ci": [coef - z * se, coef + z * se]}


def calibrate(
    coef: float,
    se: float,
    controls,
    *,
    model: str = "",
    treatment: str = "",
    level: float = 0.95,
    shift: bool = True,
    cov=None,
    cov_treatment=None,
    joint: int | None = None,
) -> Calibration:
    """`coef` (`se`) against `controls`, a list of (name, coef, se): a sensitivity analysis.
    The shifted version (minus mu, SE sqrt(se^2 + tau^2 + se(mu)^2 - 2 cov(estimate, mu))) is
    listed first; `shift=False` lists the widened-only version first.

    `cov`, the controls' covariance (n x n), and `cov_treatment`, each control's covariance
    with the estimate (n), come from the fits' per-cluster influence (`Session.calibrate`
    builds them); without them the controls are taken as independent of each other and of the
    estimate. `joint`: how many controls the covariance covers (default all when given)."""
    controls = [(str(n), float(b), float(s)) for n, b, s in controls]
    if not controls:
        raise ValueError("no negative controls: pass outcomes=, placebos= or controls=")
    if cov is not None:
        fit = joint_null([c[1] for c in controls], cov)
        fit["lr"], fit["lr_p"] = float("nan"), float("nan")
        joint = len(controls) if joint is None else int(joint)
    else:
        fit = empirical_null([c[1] for c in controls], [c[2] for c in controls])
        joint = 0
    if fit["n"] < MIN_CONTROLS:
        warnings.warn(
            f"{fit['n']} negative controls (< {MIN_CONTROLS}): the systematic-error estimate is "
            "poorly determined",
            stacklevel=3,
        )
    bs = np.array([c[1] for c in controls])
    ses = np.array([c[2] for c in controls])
    if (
        joint < fit["n"]
        and fit["n"] >= COPIES_MIN_N
        and np.median(ses) > 0
        and bs.std(ddof=1) < COPIES_RATIO * np.median(ses)
    ):
        warnings.warn(
            f"the {fit['n']} negative controls vary less than their own SEs (sd {bs.std(ddof=1):.3g}, "
            f"median se {np.median(ses):.3g}): they look like draws on the same data, worth about one "
            "control; mu's se and tau are too small",
            stacklevel=3,
        )
    z = float(stats.norm.ppf(0.5 + level / 2))
    sc = float(np.sqrt(se**2 + fit["tau"] ** 2))
    cbt = 0.0
    if cov is not None and cov_treatment is not None:
        cbt = float(fit["w"] @ np.asarray(cov_treatment, np.float64))
    # the shifted version also carries mu's own uncertainty and its covariance with the estimate
    ss = float(np.sqrt(max(se**2 + fit["tau"] ** 2 + fit["mu_se"] ** 2 - 2 * cbt, 0.0)))
    mu_z = fit["mu"] / fit["mu_se"] if fit["mu_se"] > 0 else (0.0 if fit["mu"] == 0 else float("inf"))
    if not shift and abs(mu_z) > z:
        warnings.warn(
            f"the negative controls are biased on average (mu {fit['mu']:.4g}, mu / se = {mu_z:.3g}): "
            "the widened version (shift=False) ignores that bias",
            stacklevel=3,
        )
    return Calibration(
        model=model,
        treatment=treatment,
        coef=float(coef),
        se=float(se),
        controls=[list(c) for c in controls],
        n=fit["n"],
        mu=fit["mu"],
        mu_se=fit["mu_se"],
        tau=fit["tau"],
        lr_p=fit["lr_p"],
        level=level,
        uncalibrated=_row(float(coef), float(se), z),
        shifted=_row(float(coef) - fit["mu"], ss, z),
        widened=_row(float(coef), sc, z),
        headline="shifted" if shift else "widened",
        mu_z=float(mu_z),
        joint=joint,
        cov_treatment=cbt,
    )
