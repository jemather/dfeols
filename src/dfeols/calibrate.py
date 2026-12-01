# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Negative-control calibration: `Session.calibrate`.

Negative controls are estimates whose true effect is zero (outcomes the treatment cannot
move, exposures that cannot move the outcome, event-study leads from `Session.placebo`).
When N is huge their SEs are tiny, and how far they sit from zero beyond those SEs is the
systematic error of the design. Following Schuemie et al. (2014, Stat. Med. 33(2)) the
controls' bias is modelled as N(mu, tau^2): control i's estimate b_i ~ N(mu, tau^2 + se_i^2),
fitted by maximum likelihood. The treatment's estimate b (se) is then reported against
N(mu, tau^2 + se^2): calibrated p = 2 Phi(-|b - mu| / sqrt(tau^2 + se^2)), and the interval
(b - mu) +/- z sqrt(tau^2 + se^2). That is the headline (Schuemie et al.'s calibration); it
assumes the treatment carries the controls' average bias. `shift=False` makes the headline
only widen, b +/- z sqrt(tau^2 + se^2), p = 2 Phi(-|b| / sqrt(tau^2 + se^2)), which is right
only when the controls' biases centre on zero: when mu is clearly nonzero (|mu| / se(mu) above
the level's z) the widened interval ignores that bias, which the summary notes and, with the
widened headline, warns. Both are always reported. The uncertainty of mu-hat and tau-hat
themselves is not propagated; with few controls it is large, so fewer than MIN_CONTROLS draws a
warning.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import optimize, stats

MIN_CONTROLS = 20  # below this, mu and tau are poorly determined (warned, not refused)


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


@dataclass
class Calibration:
    """The treatment's estimate calibrated on negative controls (`Session.calibrate`)."""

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
    shifted: dict = field(default_factory=dict)  # coef - mu; se sqrt(se^2 + tau^2); p, ci
    widened: dict = field(default_factory=dict)  # coef; se sqrt(se^2 + tau^2); p, ci
    headline: str = "shifted"  # or "widened" (calibrate(..., shift=False))
    mu_z: float = 0.0  # mu / se(mu): the controls' average bias, studentized
    path: str = ""

    @property
    def mu_biased(self) -> bool:
        """mu is clearly nonzero (|mu| / se(mu) above the level's z): widening alone misses it."""
        return abs(self.mu_z) > float(stats.norm.ppf(0.5 + self.level / 2))

    @property
    def calibrated(self) -> dict:
        """The headline calibrated estimate: coef, se, p, ci."""
        return self.shifted if self.headline == "shifted" else self.widened

    def summary(self) -> str:
        z = f"{self.level:.0%}"
        u, s, w = self.uncalibrated, self.shifted, self.widened
        lines = [
            f"negative-control calibration (Schuemie et al. 2014): {self.model}, {self.treatment}; "
            f"{self.n} controls",
            f"  systematic error: mu {self.mu:.4g} (se {self.mu_se:.3g}), tau {self.tau:.4g}; "
            f"test of tau = 0: p = {self.lr_p:.3g}",
            f"  as fitted:         {self.coef:.6g} (se {self.se:.4g}), p = {u['p']:.3g}, "
            f"{z} CI [{u['ci'][0]:.4g}, {u['ci'][1]:.4g}]",
        ]
        rows = {
            "widened": f"widened by tau:      {w['coef']:.6g} (se {w['se']:.4g}), p = {w['p']:.3g}, "
            f"{z} CI [{w['ci'][0]:.4g}, {w['ci'][1]:.4g}]",
            "shifted": f"shifted by mu, widened: {s['coef']:.6g} (se {s['se']:.4g}), p = {s['p']:.3g}, "
            f"{z} CI [{s['ci'][0]:.4g}, {s['ci'][1]:.4g}]",
        }
        other = "shifted" if self.headline == "widened" else "widened"
        lines += [f"  calibrated, {rows[self.headline]}", f"  (alternative) {rows[other]}"]
        if self.mu_biased:
            lines.append(
                f"  note: the controls are biased on average (mu / se = {self.mu_z:.3g}); the widened "
                "interval ignores that bias"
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
) -> Calibration:
    """Calibrate `coef` (`se`) on `controls`, a list of (name, coef, se). The headline
    subtracts mu and widens the SE by tau; `shift=False` only widens."""
    controls = [(str(n), float(b), float(s)) for n, b, s in controls]
    if not controls:
        raise ValueError("no negative controls: pass outcomes=, placebos= or controls=")
    fit = empirical_null([c[1] for c in controls], [c[2] for c in controls])
    if fit["n"] < MIN_CONTROLS:
        warnings.warn(
            f"{fit['n']} negative controls (< {MIN_CONTROLS}): the systematic-error estimate is "
            "poorly determined",
            stacklevel=3,
        )
    z = float(stats.norm.ppf(0.5 + level / 2))
    sc = float(np.sqrt(se**2 + fit["tau"] ** 2))
    mu_z = fit["mu"] / fit["mu_se"] if fit["mu_se"] > 0 else (0.0 if fit["mu"] == 0 else float("inf"))
    if not shift and abs(mu_z) > z:
        warnings.warn(
            f"the negative controls are biased on average (mu {fit['mu']:.4g}, mu / se = {mu_z:.3g}): "
            "the widened interval (shift=False) ignores that bias; the shifted one accounts for it",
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
        shifted=_row(float(coef) - fit["mu"], sc, z),
        widened=_row(float(coef), sc, z),
        headline="shifted" if shift else "widened",
        mu_z=float(mu_z),
    )
