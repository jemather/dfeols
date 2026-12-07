# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl


def _t_p(t, df):
    from scipy import stats

    return 2 * stats.t.sf(np.abs(t), df)


@dataclass
class Result:
    """The result of `fit` (also `Session.fit`, `fit_glm`): estimates for each outcome.

    Printing a Result shows `summary()`. Results are saved with `save` and read back with
    `Result.load`; `write_estimation` writes them as estimation records.

    Attributes
    ----------
    formula : str
        The formula as given.
    label : str
        The fit's name (default its spec id).
    coefnames : list of str
        Names of the reported coefficients, in order.
    outcomes : dict
        Per outcome: `"coef"` (array), `"vcov"` ({type: (matrix, t degrees of freedom)}),
        `"rss"`, `"tss"`, and `"r2_within"` (with FEs) or `"r2"`; IV fits add `"kappa"`
        and `"overid"`.
    N : int
        Observations used.
    N_dropped : int
        Observations dropped (missing values, singletons, `subset`).
    G : int or None
        Number of clusters (the smaller count with two-way clustering).
    cluster : str or None
        The cluster variable.
    fe : list of str
        The absorbed FEs; `fe_levels` gives each one's number of levels.
    collinear : list of str
        Regressors dropped as collinear.
    vcov_default : str
        The vcov type used when none is asked for.
    seconds : float
        Wall time of the fit.
    workdir : str
        The fit's working folder.
    options, timing, run, iv : dict
        The resolved `fit` arguments; timings by stage; sample counts and provenance; and,
        for IV fits, the estimator, instruments and first-stage statistics.
    fixef : dict
        With `fit(fixef=...)`: each crossing FE's values, `{fe: {y: array by level code}}`
        (slopes as `fe[[x]]`, NaN for a level with no rows).
    fixef_dir : str
        With `fit(fixef=...)`: the folder of every FE's values, one `<fe>.parquet` each
        (`fixef_table`).
    """

    formula: str
    label: str
    coefnames: list[str]
    outcomes: dict  # y -> {"coef", "vcov": {type: (V, df_t)}, "rss", "r2..."}
    N: int
    N_dropped: int
    G: int | None
    cluster: str | None
    fe: list[str]
    fe_levels: list[int]
    collinear: list[str]
    vcov_default: str
    seconds: float
    workdir: str = ""
    timing: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)  # fit() arguments, resolved
    terms: list = field(default_factory=list)  # every regressor, collinear ones too: {term, canonical}
    run: dict = field(default_factory=dict)  # sample counts, provenance, dfeols facts (record.run_info)
    iv: dict = field(default_factory=dict)  # IV: estimator, endogenous, instruments, first_stage
    fixef: dict = field(default_factory=dict)  # fit(fixef=True): {crossing fe: {y: values by level code}}
    fixef_dir: str = ""  # fit(fixef=...): <fe>.parquet per FE, every level (dfeols.fixef)

    def fixef_table(self, fe: str) -> pl.DataFrame:
        """One FE's estimated values from `fit(fixef=...)`: a row per level in the sample, with
        its code (`__fe__<fe>`), raw columns, connected `component`, `value` and `slope_<x>`
        (`value_<y>`, `slope_<x>_<y>` with several outcomes). See `dfeols.fixef`."""
        if not self.fixef_dir:
            raise ValueError("this fit kept no FE values: fit(..., fixef=True)")
        p = Path(self.fixef_dir) / f"{fe}.parquet"
        if not p.exists():
            have = sorted(q.stem for q in Path(self.fixef_dir).glob("*.parquet"))
            raise KeyError(f"no FE {fe!r} in {self.fixef_dir}; have {have}")
        return pl.read_parquet(p)

    def coef(self, y: str | None = None) -> np.ndarray:
        """Coefficients for outcome `y` (default the first), in `coefnames` order."""
        return self.outcomes[y or next(iter(self.outcomes))]["coef"]

    def vcov(self, y: str | None = None, type: str | None = None) -> np.ndarray:
        """Variance matrix for outcome `y` (default the first).

        `type` is one of the vcov types the fit computed (`"iid"`, `"hetero"`, `"CRV1"`);
        default `vcov_default`.
        """
        return self.outcomes[y or next(iter(self.outcomes))]["vcov"][type or self.vcov_default][0]

    def influence(self):
        """The fit's per-cluster influence (`dfeols.influence.Influence`), kept by
        `fit(scores=True)` and by session fits that are one-way clustered; None otherwise. Its
        cross product is the CRV1 vcov; `dfeols.suest` and `Session.calibrate` use it for the
        covariance of estimates from different fits."""
        from . import influence as _influence

        return _influence.load(Path(self.workdir) / _influence.FILE) if self.workdir else None

    def tidy(self, y: str | None = None, type: str | None = None, alpha: float = 0.05):
        """Coefficient table as a pandas DataFrame, like fixest's `coeftable`.

        Parameters
        ----------
        y : str, optional
            Outcome; default the first.
        type : str, optional
            Vcov type; default `vcov_default`.
        alpha : float, default 0.05
            For the confidence interval columns.

        Returns
        -------
        pandas.DataFrame
            Estimate, standard error, t value, p-value and confidence interval, indexed by
            coefficient.
        """
        import pandas as pd
        from scipy import stats

        y = y or next(iter(self.outcomes))
        type = type or self.vcov_default
        b = self.outcomes[y]["coef"]
        V, df = self.outcomes[y]["vcov"][type]
        se = np.sqrt(np.diag(V))
        t = b / se
        q = stats.t.ppf(1 - alpha / 2, df)
        return pd.DataFrame(
            {
                "Estimate": b,
                "Std. Error": se,
                "t value": t,
                "Pr(>|t|)": _t_p(t, df),
                "2.5%": b - q * se,
                "97.5%": b + q * se,
            },
            index=pd.Index(self.coefnames, name="Coefficient"),
        )

    def wald(self, R, r=None, y: str | None = None, type: str | None = None) -> dict:
        """Joint test of R b = r: `R` a list of coefficient names (each = 0, or = r), a list of
        {coefficient: weight} rows, or a q x K matrix. F = W/q against F(q, df) with the vcov's
        t degrees of freedom, and the chi-squared p-value of W (as `Suest.wald`)."""
        from scipy import stats

        y = y or next(iter(self.outcomes))
        b = np.asarray(self.outcomes[y]["coef"], np.float64)
        V, df = self.outcomes[y]["vcov"][type or self.vcov_default]
        pos = {n: i for i, n in enumerate(self.coefnames)}

        def row(w):
            if not isinstance(w, dict):
                return np.asarray(w, np.float64)
            miss = [n for n in w if n not in pos]
            if miss:
                raise KeyError(f"no coefficient {miss}; have {self.coefnames}")
            out = np.zeros(len(b))
            for n, v in w.items():
                out[pos[n]] = v
            return out

        if isinstance(R, (list, tuple)) and R and isinstance(R[0], str):
            R = [{n: 1.0} for n in R]
        if isinstance(R, (list, tuple)):
            R = np.vstack([row(w) for w in R])
        R = np.atleast_2d(np.asarray(R, np.float64))
        q = R.shape[0]
        r = np.zeros(q) if r is None else np.broadcast_to(np.asarray(r, np.float64), (q,))
        d = R @ b - r
        W = float(d @ np.linalg.solve(R @ np.asarray(V) @ R.T, d))
        return {"wald": W, "F": W / q, "q": q, "df": df, "p": float(stats.f.sf(W / q, q, df)),
                "p_chi2": float(stats.chi2.sf(W, q))}  # fmt: skip

    def summary(self, type: str | None = None) -> str:
        """Printable summary: formula, FEs, sample, and the coefficient table per outcome."""
        lines = []
        ncl = (getattr(self, "run", None) or {}).get("n_clusters")
        if ncl and len(ncl) > 1:  # two-way: each count (G, the smaller, sets the adjustment)
            cl_text = "   Clusters: " + ", ".join(f"{c} {g:,}" for c, g in ncl.items())
        else:
            cl_text = f"   Clusters ({self.cluster}): {self.G:,}" if self.G else ""
        for y in self.outcomes:
            # set off from the log lines above it (Ted 2026-12-01)
            lines += [
                "",
                "=" * 78,
                f"Formula: {self.formula}",
                f"Outcome: {y}",
                f"Fixed effects: {', '.join(self.fe) or 'none'}  levels: {self.fe_levels}",
                f"Obs: {self.N:,} (dropped {self.N_dropped:,})" + cl_text,
                f"Vcov: {type or self.vcov_default}   Time: {self.seconds:.1f}s",
                "",
            ]
            lines.append(self.tidy(y, type).to_string(float_format=lambda v: f"{v:.6g}"))
            r2 = {k: v for k, v in self.outcomes[y].items() if k.startswith("r2")}
            lines += ["", "  ".join(f"{k}: {v:.4f}" for k, v in r2.items()), ""]
        if self.collinear:
            lines.append(f"Dropped (collinear): {', '.join(self.collinear)}")
        dz = (getattr(self, "options", None) or {}).get("design")
        if dz:
            lines += _design_lines(dz)
        cv = (getattr(self, "options", None) or {}).get("ccv")
        if cv:
            lines += _ccv_lines(cv)
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()

    # ---- estimation records ---------------------------------------------------
    def to_estimation(self, y: str | None = None, **kwargs) -> dict:
        """Outcome `y` as an `estimation` record (a dict); see `dfeols.record.to_estimation`.

        `y` may be left out when the fit has one outcome. Keyword arguments (`redact`,
        `publication`, `level`, ...) are `to_estimation`'s.
        """
        from .record import to_estimation

        return to_estimation(self, y, **kwargs)

    def write_estimation(self, path, **kwargs) -> dict:
        """Write one estimation record per outcome.

        With one outcome the record goes to `path` (`<name>.estrec.json`); with several, to
        `<name>.<outcome>.estrec.json`. `redact=True` leaves out identifying fields and
        `publication={...}` adds a publication block.

        Returns
        -------
        dict
            The records as written, by outcome.
        """
        from .record import write_estimations

        return write_estimations(self, path, **kwargs)

    # ---- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        """The result as plain JSON-serialisable types (arrays as lists)."""
        outs = {}
        for y, o in self.outcomes.items():
            outs[y] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in o.items() if k != "vcov"
            }
            outs[y]["vcov"] = {t: {"V": V.tolist(), "df_t": float(df)} for t, (V, df) in o["vcov"].items()}
        d = {k: v for k, v in self.__dict__.items() if k not in ("outcomes", "fixef")}
        d["outcomes"] = outs
        d["fixef"] = {  # NaN (a level with no rows) as null: strict JSON
            fe: {y: [None if np.isnan(x) else float(x) for x in np.asarray(v)] for y, v in ys.items()}
            for fe, ys in (getattr(self, "fixef", None) or {}).items()
        }
        return d

    def save(self, path) -> None:
        """Save the result as JSON; read it back with `Result.load`."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, default=float))

    @classmethod
    def load(cls, path) -> Result:
        """Read a result written by `save`."""
        d = json.loads(Path(path).read_text())
        for o in d["outcomes"].values():
            o["coef"] = np.array(o["coef"])
            o["vcov"] = {t: (np.array(v["V"]), v["df_t"]) for t, v in o["vcov"].items()}
        d["fixef"] = {
            fe: {y: np.array(v, dtype=np.float64) for y, v in ys.items()}
            for fe, ys in d.get("fixef", {}).items()
        }
        return cls(**d)


def _design_lines(dz: dict) -> list[str]:
    """The design-based vcovs' note and share sensitivity table (dfeols.design)."""
    out = [
        f"Design-based (AAIW 2020): treatments {', '.join(dz['treatments'])}; attributes "
        f"{dz.get('attributes') or 'intercept only (= hetero)'}"
        + (f", {dz['strata']:,} strata" if dz.get("strata") else "")
        + (f"; sample share {dz['sample_share']:g}" if dz.get("sample_share") else ""),
        "  only the treatments' entries are design-based; the others are as computed",
    ]
    for n in dz.get("notes") or []:
        out.append(f"  note: {n}")
    for y, tabs in (dz.get("share_table") or {}).items():
        for t, tab in tabs.items():
            out.append(f"  SE of {t} ({y}) by sample share:")
            out.append("    share        " + "".join(f"{r:>10g}" for r in tab["share"]))
            out.append("    causal       " + "".join(f"{v:>10.4g}" for v in tab["causal"]))
            out.append("    descriptive  " + "".join(f"{v:>10.4g}" for v in tab["descriptive"]))
    return out


def _ccv_lines(cv: dict) -> list[str]:
    """CCV's note and cluster-share sensitivity table (AAIW 2023, eq. 20)."""
    out = [
        f"CCV (AAIW 2023, eq. 20): treatment {cv['treatment']}, cluster {cv['cluster']}; "
        f"{cv.get('varying', 0):,} of {cv.get('clusters', 0):,} clusters have treated and control rows"
        + (f"; cluster share {cv['cluster_share']:g}" if cv.get("cluster_share") else "")
        + (f", lambda {cv['lambda']:.4g} on CRV1" if cv.get("lambda") is not None else ""),
        f"  only {cv['treatment']}'s entries have the paper's meaning; the others blend CRV1 and "
        "hetero alike",
    ]
    for n in cv.get("notes") or []:
        out.append(f"  note: {n}")
    for y, tabs in (cv.get("share_table") or {}).items():
        for t, tab in tabs.items():
            out.append(f"  SE of {t} ({y}) by cluster share:")
            out.append("    share   " + "".join(f"{r:>10g}" for r in tab["share"]))
            out.append("    lambda  " + "".join(f"{v:>10.3g}" for v in tab["lambda"]))
            out.append("    CCV     " + "".join(f"{v:>10.4g}" for v in tab["CCV"]))
    return out
