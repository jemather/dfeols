# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Formula parsing.

Syntax (a fixest-like subset):

    y1 + y2 ~ x1 + x1:x2 + i(week) + feat:i(tbin) + feat:i(tbin, ref=0) | spell + id_a^week

LHS   one or more outcomes, estimated together (shared demeaning).
RHS   terms separated by '+':
        x            continuous variable
        a:b          product of continuous variables
        i(c)         dummies for categorical c, first level dropped (or ref=...)
        x:i(c)       x times a full set of dummies for c (like Stata c.x#ibn.c);
                     add ref=... to drop one level
        0            suppress the intercept (only matters without fixed effects)
      With fixed effects the RHS can be `1` or `0` alone, e.g. `y ~ 1 | unit + time`:
      the FEs only, no reported coefficients (fixest's spelling; did2s's first stage).
FE    absorbed fixed effects separated by '+'; a^b is the interaction of a and b.
      Every FE must have been encoded by prep().
IV    a last part `endog ~ instruments` (docs/design/iv.md), with or without FEs:
        y ~ x | fe1 + fe2 | d1 + d2 ~ z1 + z2 + z3      y ~ x | d ~ z      y ~ 1 | d ~ z
      Endogenous regressors and instruments are terms like the others.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_I_RE = re.compile(r"^i\(\s*([A-Za-z_][\w]*)\s*(?:,\s*ref\s*=\s*([^)]+?)\s*)?\)$")
_NAME_RE = re.compile(r"^[A-Za-z_][\w]*$")
# an FE term: fe, a^b, fe[x], fe[[x]] (slope only), fe[x, z]
_FE_RE = re.compile(r"^([^\[\]]+?)\s*(?:\[\[([^\[\]]*)\]\]|\[([^\[\]]*)\])?$")


@dataclass(frozen=True)
class FETerm:
    """One FE term of the formula: the FE (`base`, as prep() encoded it, e.g. "unit" or
    "a^b") and its varying slopes. `intercept` is False for fe[[x]] (slopes only)."""

    base: str
    slopes: tuple[str, ...] = ()
    intercept: bool = True

    @property
    def label(self) -> str:
        if not self.slopes:
            return self.base
        inner = ", ".join(self.slopes)
        return f"{self.base}[{inner}]" if self.intercept else f"{self.base}[[{inner}]]"


def split_fe(term: str) -> FETerm:
    """Parse an FE term (fixest syntax): fe, a^b, fe[x], fe[[x]], fe[x, z], a^b[x]."""
    m = _FE_RE.match(term.strip())
    if not m:
        raise ValueError(f"Bad fixed-effect term {term!r}")
    base = "^".join(fe_components(m.group(1)))
    inner = m.group(2) if m.group(2) is not None else m.group(3)
    if inner is None:
        return FETerm(base)
    slopes = tuple(v.strip() for v in inner.split(","))
    if not slopes or not all(_NAME_RE.match(v) for v in slopes):
        raise ValueError(f"Bad slope variables in fixed-effect term {term!r}")
    if len(set(slopes)) < len(slopes):
        raise ValueError(f"A slope variable appears twice in {term!r}")
    return FETerm(base, slopes, intercept=m.group(2) is None)


@dataclass(frozen=True)
class Term:
    conts: tuple[str, ...]  # continuous factors multiplied together
    cat: str | None = None  # categorical variable, if any
    ref: object = None  # level to drop (None = keep all for x:i(c))
    drop_first: bool = False  # i(c) with no ref: drop the first level

    @property
    def label(self) -> str:
        base = ":".join(self.conts)
        if self.cat is None:
            return base
        return f"i({self.cat}){':' + base if base else ''}"


@dataclass(frozen=True)
class Formula:
    text: str
    depvars: tuple[str, ...]
    terms: tuple[Term, ...]
    fes: tuple[str, ...]  # FE terms, e.g. "spell", "id_a^week", "unit[t]" (split_fe)
    intercept: bool = True
    endog: tuple[Term, ...] = ()  # IV: endogenous regressors
    instruments: tuple[Term, ...] = ()  # IV: excluded instruments

    @property
    def iv(self) -> bool:
        return bool(self.endog)

    @property
    def fe_terms(self) -> tuple[FETerm, ...]:
        return tuple(split_fe(x) for x in self.fes)

    @property
    def slope_vars(self) -> set[str]:
        return {v for t in self.fe_terms for v in t.slopes}

    @property
    def variables(self) -> set[str]:
        out = set(self.depvars)
        for t in (*self.terms, *self.endog, *self.instruments):
            out.update(t.conts)
            if t.cat:
                out.add(t.cat)
        return out | self.slope_vars

    def fingerprint(self, **extra) -> str:
        s = repr((self.text, sorted(extra.items())))
        return hashlib.sha1(s.encode()).hexdigest()[:12]


def fe_components(name: str) -> list[str]:
    parts = [p.strip() for p in name.split("^")]
    for p in parts:
        if not _NAME_RE.match(p):
            raise ValueError(f"Bad fixed-effect name {name!r}")
    return parts


def fe_column(name: str) -> str:
    """Column that holds the integer codes for an FE (or cluster) spec."""
    return "__fe__" + "__X__".join(fe_components(name))


def _parse_ref(s: str):
    s = s.strip()
    if (s[0] == s[-1]) and s[0] in "'\"":
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def _split_top(s: str, sep: str) -> list[str]:
    """Split on sep, ignoring separators inside parentheses."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [p.strip() for p in out if p.strip()]


def _term(raw: str) -> Term:
    conts, cat, ref, drop_first = [], None, None, False
    for piece in _split_top(raw, ":"):
        m = _I_RE.match(piece)
        if m:
            if cat is not None:
                raise ValueError(f"Only one i() per term: {raw!r}")
            cat = m.group(1)
            ref = _parse_ref(m.group(2)) if m.group(2) else None
        elif _NAME_RE.match(piece):
            conts.append(piece)
        else:
            raise ValueError(f"Cannot parse term piece {piece!r} in {raw!r}")
    if cat is not None and not conts and ref is None:
        drop_first = True
    return Term(tuple(conts), cat, ref, drop_first)


def intercept_written(rhs: str) -> bool:
    """The RHS is written as just `1`, `0` or `-1` (an FE-only model)."""
    return rhs.strip() in ("1", "0", "-1")


def parse(text: str) -> Formula:
    if "~" not in text:
        raise ValueError("Formula needs '~'")
    lhs, rhs = text.split("~", 1)
    depvars = tuple(_split_top(lhs, "+"))
    for d in depvars:
        if not _NAME_RE.match(d):
            raise ValueError(f"Bad outcome name {d!r}")

    parts = [p.strip() for p in rhs.split("|")]
    endog: tuple[Term, ...] = ()
    instruments: tuple[Term, ...] = ()
    if len(parts) > 1 and "~" in parts[-1]:
        en, inst = parts.pop().split("~", 1)
        if "~" in inst:
            raise ValueError("The IV part takes one '~': endogenous ~ instruments")
        endog = tuple(_term(t) for t in _split_top(en, "+"))
        instruments = tuple(_term(t) for t in _split_top(inst, "+"))
        if not endog or not instruments:
            raise ValueError("The IV part needs endogenous regressors and instruments: d ~ z")
    if any("~" in p for p in parts) or len(parts) > 2:
        raise ValueError("Formula is y ~ x | fe, with an optional last part endog ~ instruments")
    rhs = parts[0]
    fe_part = parts[1] if len(parts) == 2 else ""
    fes = tuple(_split_top(fe_part, "+")) if fe_part.strip() else ()
    bases = [split_fe(x).base for x in fes]
    twice = sorted({b for b in bases if bases.count(b) > 1})
    if twice:
        raise ValueError(
            f"Fixed effect {twice[0]!r} appears in more than one term; write it once "
            "(fe[x] is the FE with a slope on x)"
        )

    intercept = True
    terms: list[Term] = []
    for raw in _split_top(rhs, "+"):
        if raw in ("0", "-1"):
            intercept = False
            continue
        if raw == "1":
            continue
        terms.append(_term(raw))

    if not terms and not endog and not (fes and intercept_written(rhs)):
        raise ValueError(
            "No regressors (with fixed effects, `y ~ 1 | fe` or `y ~ 0 | fe` fits the FEs alone)"
        )
    labels = [t.label for t in (*terms, *endog, *instruments)]
    dup = sorted({x for x in labels if labels.count(x) > 1})
    if dup:
        raise ValueError(f"Terms appear more than once among regressors and instruments: {dup}")
    return Formula(text.strip(), depvars, tuple(terms), fes, intercept, endog, instruments)


def pyfixest_tol_kwargs(tol: float, maxiter: int = 1_000_000) -> dict:
    """Keyword arguments that set pyfixest's demeaning tolerance, for any pyfixest version.

    pyfixest >= 0.60 takes a typed ``demeaner=MapDemeaner(...)`` and deprecates
    ``fixef_tol``/``fixef_maxiter``; older releases only know the latter.
    """
    import pyfixest as pf

    if hasattr(pf, "MapDemeaner"):
        return {"demeaner": pf.MapDemeaner(fixef_tol=tol, fixef_maxiter=maxiter)}
    return {"fixef_tol": tol, "fixef_maxiter": maxiter}


def to_pyfixest(text: str) -> str:
    """Translate a dfeols formula to pyfixest syntax (for validation).
    x:i(c) -> i(c, x); x:i(c, ref=r) -> i(c, x, ref=r); i(c) -> C(c)."""
    f = parse(text)
    if f.slope_vars:
        raise ValueError("pyfixest has no varying slopes (fe[x]); compare with fixest instead")

    def term(t: Term) -> str:
        base = ":".join(t.conts)
        if t.cat is None:
            return base
        if not t.conts:
            return f"i({t.cat}, ref={t.ref!r})" if t.ref is not None else f"C({t.cat})"
        if len(t.conts) > 1:
            raise ValueError("pyfixest i() takes one continuous variable")
        ref = f", ref={t.ref!r}" if t.ref is not None else ""
        return f"i({t.cat}, {base}{ref})"

    rhs = [term(t) for t in f.terms] or ["1"]
    if not f.intercept:
        rhs.append("0")
    out = f"{' + '.join(f.depvars)} ~ {' + '.join(rhs)}"
    out += f" | {' + '.join(f.fes)}" if f.fes else ""
    if f.iv:
        out += f" | {' + '.join(map(term, f.endog))} ~ {' + '.join(map(term, f.instruments))}"
    return out
