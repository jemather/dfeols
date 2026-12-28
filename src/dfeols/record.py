# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""dfeols results as `estimation` records (docs/design/estimation-format.md, Next step 5).

    run_info(ds, executor, ...)   what fit() knows about the run: provenance and the
                                  dfeols-only facts, stored on Result.run
    term_rows(formula, levels)    every reported term with its canonical name
    to_estimation(result, y, ...) the record (a dict) of one response of a Result
    write_estimation(result, path, y, ...), write_estimations(result, path, ...)

A record claims inference/0.1, linear-fe/0.1 and dfeols/0.1 (a fit without FEs claims
inference/0.1 only and keeps the dfeols block); an IV fit also claims iv/0.1. A fit
with several responses gives one record per response (Ted, 2026-10-24), as fixest and
pyfixest return one model per response; the records share `extensions.dfeols.fit` (id and all responses).

Provenance is captured on the coordinator when the fit finishes. SLURM fields come
from the job's environment variables (no sacct call), so End, Elapsed, MaxRSS and
State, which only exist after the job, are absent.
"""

from __future__ import annotations

import datetime as _dt
import functools
import getpass
import hashlib
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import estrec as ef
import numpy as np

from .formula import fe_components, split_fe
from .vcov import g_factor as _g_factor
from .vcov import df_k as _df_k

PROFILES = ["inference/0.1", "linear-fe/0.1", "dfeols/0.1"]
# The fields the dfeols/0.1 profile marks identifying (tests/test_record.py keeps the two
# equal). Redaction always takes them, so a record that doesn't claim dfeols/0.1 (a fit
# without FEs) loses them too, and so does one redacted without the schemas.
IDENTIFYING = (
    "extensions.dfeols.shards.folder",
    "extensions.dfeols.dask.scheduler_address",
    "extensions.dfeols.dask.profile.account",
    "extensions.dfeols.dask.profile.project",
    "extensions.dfeols.dask.profile.scratch",
    "extensions.dfeols.dask.profile.source",
    "extensions.dfeols.dask.profile.prologue",
    "extensions.dfeols.dask.profile.env",
)
REPOSITORY = "https://github.com/jemather/dfeols"
# dfeols vcov names -> the format's vocabulary (hetero is N/(N-K) * sandwich: HC1)
VCOV_TYPES = {"iid": "iid", "hetero": "HC1", "CRV1": "CRV1"}  # the rest keep their names
# Environment variables that change results or speed; never a full dump
ENV_ALLOWLIST = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "PYTHONHASHSEED",
    "TZ",
)
# Python packages listed when imported (role "dependency")
PACKAGES = ("numpy", "scipy", "polars", "pyarrow", "pandas", "pyfixest", "dask", "distributed", "jsonschema")
# SLURM job environment -> sacct field names
SLURM_ENV = {
    "SLURM_JOB_ID": "JobID",
    "SLURM_JOB_NAME": "JobName",
    "SLURM_JOB_PARTITION": "Partition",
    "SLURM_JOB_ACCOUNT": "Account",
    "SLURM_JOB_QOS": "QOS",
    "SLURM_JOB_NODELIST": "NodeList",
    "SLURM_JOB_USER": "User",
    "SLURM_SUBMIT_DIR": "WorkDir",
}
CPU_FLAGS = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512dq", "avx512bw", "avx512vl")


def record_level(level: int | None = None, executor: Any = None) -> int | None:
    """The disclosure level to write records at (estimation spec 4.9): `level` if given,
    else the executor's site profile's `record_level`, else $DFEOLS_RECORD_LEVEL, else None
    (the format's default, 4, or what a purpose needs). An HPC profile can set
    `record_level = 5` so its runs keep the scheduler, timing and hosts."""
    if level is None:
        prof = getattr(executor, "profile", None)
        level = getattr(prof, "record_level", None)
    if level is None and os.environ.get("DFEOLS_RECORD_LEVEL"):
        level = os.environ["DFEOLS_RECORD_LEVEL"]
    if level is None:
        return None
    try:
        level = int(level)
    except (TypeError, ValueError):
        raise ValueError(f"record level must be 1 to 5, got {level!r}") from None
    if level not in ef.LEVELS:
        raise ValueError(f"record level must be 1 to 5, got {level}")
    return level


def _utc(t: float) -> str:
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def identifying_paths(record: dict) -> list[str]:
    """The fields `redact=True` removes: those marked identifying in the core and each
    profile the record claims (the format's DEFAULT_IDENTIFYING without the schemas), plus
    the dfeols block's."""
    schemas = ef.load_schemas()
    base = ef.record_identifying_paths(record, schemas) if schemas else ef.DEFAULT_IDENTIFYING
    return sorted({*base, *IDENTIFYING})


def check_profile(record: dict) -> list[ef.Issue]:
    """Built-in check of dfeols/0.1 (linear-fe's plus the dfeols block), for
    `estrec.validate(..., profiles={"dfeols/0.1": check_profile})` when
    jsonschema is missing; with it, the profile's schema is the check."""
    issues = ef.records.PROFILES["linear-fe/0.1"](record)
    if "dfeols" not in (record.get("extensions") or {}):
        issues.append(ef.Issue("error", "extensions.dfeols", "required"))
    return issues


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


# ---------------------------------------------------------------- term names


def _level(v: Any) -> str:
    return str(v.item() if isinstance(v, np.generic) else v)


def term_rows(formula, cat_levels: dict[str, list], has_fe: bool) -> list[dict]:
    """Every reported regressor in model order (as worker.plan_columns names them, then
    IV's endogenous regressors), with its canonical form: R rendering, except factor x
    continuous in Stata form."""
    rows: list[dict] = []
    if formula.intercept and not has_fe:
        rows.append({"term": "Intercept", "canonical": {"name": "(Intercept)", "factors": []}})
    return rows + _term_rows((*formula.terms, *formula.endog), cat_levels)


def _term_rows(terms, cat_levels: dict[str, list]) -> list[dict]:
    rows: list[dict] = []
    for t in terms:
        conts = [{"variable": v} for v in t.conts]
        if t.cat is None:
            name = ":".join(t.conts)
            rows.append({"term": name, "canonical": {"name": name, "factors": conts}})
            continue
        levels = list(cat_levels[t.cat])
        ref = t.ref if t.ref is not None else (levels[0] if t.drop_first and levels else None)
        if t.ref is not None:
            levels = [lv for lv in levels if lv != t.ref]
        elif t.drop_first:
            levels = levels[1:]
        for lv in levels:
            fac = {"variable": t.cat, "level": _level(lv)}
            if ref is not None:
                fac["reference"] = _level(ref)
            term = f"{t.cat}::{lv}" + (":" + ":".join(t.conts) if t.conts else "")
            if t.conts:
                name = f"{_level(lv)}.{t.cat}" + "".join(f"#c.{v}" for v in t.conts)
            else:
                name = f"{t.cat}{_level(lv)}"
            rows.append({"term": term, "canonical": {"name": name, "factors": [fac, *conts]}})
    return rows


def factor_terms(formula, cat_levels: dict[str, list], max_levels: int = 1000) -> list[dict]:
    """specification.factor_terms: each i() term's variable, levels (when at most
    `max_levels`) and reference level."""
    out, seen = [], set()
    for t in (*formula.terms, *formula.endog, *formula.instruments):
        if t.cat is None:
            continue
        levels = list(cat_levels[t.cat])
        ref = t.ref if t.ref is not None else (levels[0] if t.drop_first and levels else None)
        key = (t.cat, repr(ref))
        if key in seen:
            continue
        seen.add(key)
        d: dict[str, Any] = {"variable": t.cat, "n_levels": len(levels)}
        if len(levels) <= max_levels:
            d["levels"] = [_level(v) for v in levels]
        d["reference"] = None if ref is None else _level(ref)
        out.append(d)
    return out


# ---------------------------------------------------------------- provenance


@functools.lru_cache(maxsize=1)
def dfeols_source() -> dict:
    """dfeols's git commit and dirty flag: from the checkout it runs from, else from
    pip's direct_url.json (an install from git records the commit)."""
    here = Path(__file__).resolve().parent
    try:
        run = functools.partial(subprocess.run, capture_output=True, text=True, timeout=10, check=True)
        top = run(["git", "-C", str(here), "rev-parse", "--show-toplevel"]).stdout.strip()
        if (Path(top) / "src" / "dfeols" / "__init__.py").exists():
            commit = run(["git", "-C", top, "rev-parse", "HEAD"]).stdout.strip()
            dirty = bool(
                run(["git", "-C", top, "status", "--porcelain", "--untracked-files=no"]).stdout.strip()
            )
            return {"repository": REPOSITORY, "commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        from importlib.metadata import distribution

        d = json.loads(distribution("dfeols").read_text("direct_url.json") or "{}")
        vcs = d.get("vcs_info") or {}
        if vcs.get("commit_id"):
            return {"repository": d.get("url", REPOSITORY), "commit": vcs["commit_id"]}
    except Exception:
        pass
    return {}


def _software() -> list[dict]:
    from importlib.metadata import PackageNotFoundError, version

    from . import __version__

    src = dfeols_source()
    me: dict[str, Any] = {"name": "dfeols", "version": __version__, "role": "estimator"}
    if src.get("commit"):
        me["purl"] = f"pkg:github/jemather/dfeols@{src['commit']}"
        me["source"] = src
    out = [
        me,
        {
            "name": "python",
            "version": platform.python_version(),
            "role": "language",
            "attributes": {"implementation": platform.python_implementation()},
        },
    ]
    for name in PACKAGES:
        if name not in sys.modules:
            continue
        try:
            v = version(name)
        except PackageNotFoundError:
            continue
        out.append({"name": name, "version": v, "purl": f"pkg:pypi/{name}@{v}", "role": "dependency"})
    return out


def _cpu() -> dict:
    hw: dict[str, Any] = {}
    try:
        info = Path("/proc/cpuinfo").read_text()
        for line in info.splitlines():
            if line.startswith("model name") and "cpu_model" not in hw:
                hw["cpu_model"] = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and "cpu_flags" not in hw:
                have = set(line.split(":", 1)[1].split())
                hw["cpu_flags"] = [f for f in CPU_FLAGS if f in have]
        hw["sockets"] = len({ln for ln in info.splitlines() if ln.startswith("physical id")}) or None
    except OSError:
        hw["cpu_model"] = platform.processor() or platform.machine()
    hw["threads"] = os.cpu_count()
    try:
        hw["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    return {k: v for k, v in hw.items() if v is not None}


def _blas() -> dict | None:
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg["Build Dependencies"]["blas"]
        return {k: b[k] for k in ("name", "version") if k in b}
    except Exception:
        return None


def _environment() -> dict:
    env: dict[str, Any] = {"os": platform.system(), "kernel": platform.release()}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                env["os"] = line.split("=", 1)[1].strip('"')
    except OSError:
        pass
    env["machine"] = platform.machine()
    env["hostname"] = socket.gethostname()
    env["timezone"] = time.strftime("%Z")
    env["hardware"] = _cpu()
    blas = _blas()
    if blas:
        env["blas"] = blas
    try:
        from threadpoolctl import threadpool_info

        env["threadpools"] = threadpool_info()
    except ImportError:
        pass
    env["variables"] = {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}
    return env


def _invocation() -> dict:
    argv = list(sys.argv)
    inv: dict[str, Any] = {
        "command_line": shlex.join([Path(sys.executable).name, *argv]),
        "argv": argv,
        "working_directory": os.getcwd(),
        "mode": "interactive" if hasattr(sys, "ps1") or "ipykernel" in sys.modules else "batch",
    }
    script = Path(argv[0]) if argv and argv[0] not in ("", "-c", "-m") else None
    if script is not None and script.is_file():
        inv["script_path"] = str(script.resolve())
        digest = _sha256(script)
        if digest:
            inv["script_sha256"] = digest
    return inv


def _scheduler() -> dict | None:
    if "SLURM_JOB_ID" not in os.environ:
        return None
    s: dict[str, Any] = {"type": "slurm", "source": "environment"}
    s.update({f: os.environ[e] for e, f in SLURM_ENV.items() if e in os.environ})
    if "SLURM_CPUS_ON_NODE" in os.environ:
        s["AllocCPUS"] = os.environ["SLURM_CPUS_ON_NODE"]
    return s


def _dask(executor) -> tuple[dict | None, list[dict]]:
    """The extension's dask block (scheduler address, resolved profile) and the workers
    (host, threads, memory) for provenance.execution.workers."""
    client = getattr(executor, "client", None)
    if client is None:
        return None, []
    out: dict[str, Any] = {}
    workers: list[dict] = []
    try:
        info = client.scheduler_info()
        out["scheduler_address"] = info.get("address") or client.scheduler.address
        for w in (info.get("workers") or {}).values():
            workers.append(
                {
                    k: v
                    for k, v in {
                        "host": w.get("host"),
                        "cores": w.get("nthreads"),
                        "memory_bytes": w.get("memory_limit"),
                    }.items()
                    if v is not None
                }
            )
    except Exception:  # a closed client still leaves a result
        pass
    prof = getattr(executor, "profile", None)
    if prof is not None:
        out["profile"] = {
            k: v
            for k, v in vars(prof).items()
            if isinstance(v, (str, int, float, bool, dict, list, type(None)))
        }
    return out, workers


def _source_input(src: dict | None) -> list[dict]:
    """provenance.data entry for what prep read (dfeols_meta.json `source`): name, location
    (identifying), checksum, rows; per-file names, sizes and sha256 without their paths."""
    if not src or src.get("kind") == "lazyframe":
        return []
    entry: dict[str, Any] = {"role": "source"}
    files = src.get("files") or []
    if src.get("kind") == "frame":
        entry["name"] = "in-memory frame"
    elif len(files) == 1:
        entry.update(name=files[0]["name"], location=files[0]["path"])
    elif files:
        parent = os.path.commonpath([str(Path(f["path"]).parent) for f in files])
        entry.update(name=Path(parent).name, location=parent)
        entry["files"] = [{k: f[k] for k in ("name", "bytes", "sha256", "rows") if k in f} for f in files]
    if "checksum" in src:
        entry["checksum"] = src["checksum"]
    if "rows" in src:
        entry["rows"] = src["rows"]
    if "columns" in src:
        entry["columns"] = src["columns"]
    return [entry]


def run_info(ds, executor, *, started: float, finished: float, cpu_seconds: float | None) -> dict:
    """What fit() records about where and how it ran: `provenance` (core sections) and
    `dfeols` (dataset and executor facts for the extension). JSON-ready."""
    meta_sha = _sha256(Path(ds.root) / "dfeols_meta.json")
    dask, workers = _dask(executor)
    execution: dict[str, Any] = {
        "started": _utc(started),
        "finished": _utc(finished),
        "timezone": time.strftime("%Z"),
        "elapsed_seconds": finished - started,
        "invocation": _invocation(),
    }
    if cpu_seconds is not None:
        execution["processor_seconds"] = cpu_seconds
    sched = _scheduler()
    if sched:
        execution["scheduler"] = sched
    if workers:
        execution["workers"] = workers
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = None
    prov = {
        "software": _software(),
        "environment": _environment(),
        "execution": execution,
        "agent": {k: v for k, v in {"user": user, "host": socket.gethostname()}.items() if v},
        "data": [
            *_source_input(ds.meta.get("source")),
            {
                "role": "estimation",
                "name": Path(ds.root).name,
                "location": str(Path(ds.root).resolve()),
                "rows": int(ds.n_rows),
                "columns": list(ds.columns),
            },
        ],
    }
    shards: dict[str, Any] = {
        "folder": str(Path(ds.root).resolve()),
        "prep_version": str(ds.meta.get("prep_version", "")),
        "partition_key": ds.partition,
        "n_shards": len(ds.shards),
    }
    if ds.meta.get("target_rows") is not None:
        shards["target_rows"] = int(ds.meta["target_rows"])
    if meta_sha:
        shards["meta_sha256"] = meta_sha
    dfe: dict[str, Any] = {"shards": shards, "executor": type(executor).__name__}
    if dask:
        dfe["dask"] = dask
    return ef.to_json({"provenance": prov, "dfeols": dfe})


# ---------------------------------------------------------------- the record


def _t_stats(b, se, df):
    from scipy import stats

    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
    return t, 2 * stats.t.sf(np.abs(t), df), stats.t.ppf(0.975, df)


def _call(result) -> str:
    if (result.run or {}).get("call"):  # a wrapper such as lpm_dthazard records its own call
        return result.run["call"]
    o = result.options
    args = [repr(result.formula)]
    for k in (
        "cluster",
        "vcov",
        "weights",
        "subset",
        "drop_singletons",
        "fe_tol",
        "fe_maxiter",
        "fe_method",
        "crossing_fe",
        "max_dummy_levels",
        "collin_tol",
        "iter_tol",
        "iter_maxiter",
        "estimator",
        "fuller",
    ):
        if k in o and not (k == "fuller" and o[k] is None):
            args.append(f"{k}={o[k]!r}")
    return f"dfeols.fit(ds, {', '.join(args)})"


def _first_stage_params(r, opts: dict) -> list[dict]:
    """First-stage coefficients on the excluded instruments, one row per (endogenous,
    instrument), under the default vcov (iv/0.1: component "first_stage", response = the
    endogenous regressor)."""
    vt = r.vcov_default
    rows = []
    for e in r.iv["first_stage"]["per_endogenous"]:
        b = np.asarray(e["coef"], float)
        if e.get("exact_fit"):  # instruments span the regressor: no inference to report; the
            continue  # coefficients stay in extensions.dfeols.first_stage
        se = np.sqrt(np.diag(np.asarray(e["vcov"][vt], float)))
        test = next(t for t in e["f_stat"] if t["name"] == ("f_iid" if vt == "iid" else f"wald_{vt}"))
        t, p, q = _t_stats(b, se, test["df2"])
        for i, name in enumerate(e["instruments"]):
            rows.append(
                {
                    "term": name,
                    "component": "first_stage",
                    "response": e["endogenous"],
                    "estimate": b[i],
                    "std_error": se[i],
                    "statistic": t[i],
                    "p_value": p[i],
                    "conf_low": b[i] - q * se[i],
                    "conf_high": b[i] + q * se[i],
                }
            )
    return rows


def _first_stage(iv: dict, default_vcov: str, overid: list | None) -> tuple[dict, list[dict]]:
    """structures.first_stage (per endogenous regressor: R², partial R²) and the IV tests
    (iv/0.1): per endogenous regressor the first-stage F under the default vcov (the iid
    partial F for iid) and the effective F; the overidentification tests. Every F version
    dfeols computed is kept in extensions.dfeols.first_stage."""
    want = "f_iid" if default_vcov == "iid" else f"wald_{default_vcov}"
    vtype = VCOV_TYPES.get(default_vcov, default_vcov)
    per, tests = [], []
    for e in iv["first_stage"]["per_endogenous"]:
        per.append({"endogenous": e["endogenous"], "r2": e["r2"], "partial_r2": e["partial_r2"]})
        if e.get("exact_fit"):  # no F test: the instruments fit the regressor exactly
            continue
        f = next(t for t in e["f_stat"] if t["name"] == want)
        where = {
            "category": "first_stage",
            "component": "first_stage",
            "response": e["endogenous"],
            "origin": "estimation",
            "vcov": vtype,
        }
        tests.append({**where, **f, "name": "f" if default_vcov == "iid" else "wald"})
        for eff in e.get("effective_f", []):
            if eff["vcov"] == default_vcov:
                tests.append({**where, "name": "effective_f", "statistic": eff["statistic"]})
    for t in overid or []:
        tests.append({"category": "overidentification", **t, "origin": "estimation"})
    return {"kind": "object", "per_endogenous": per}, tests


def _first_stage_ext(iv: dict, vcov_at: str) -> dict:
    """extensions.dfeols.first_stage: every first-stage statistic dfeols computed, with each
    vcov's standard errors in place of the full k x k matrix. Those matrices are k per IV
    fit, so k**3 numbers (12 MB of JSON at k = 74); they go to structures.first_stage_vcov
    (`vcov_at`), which the writer can spill to a side file, or are left out."""
    per = []
    for e in iv["first_stage"]["per_endogenous"]:
        out = {k: v for k, v in e.items() if k != "vcov"}
        out["std_error"] = {
            t: np.sqrt(np.diag(np.asarray(V, float))).tolist() for t, V in (e.get("vcov") or {}).items()
        }
        per.append(out)
    rest = {k: v for k, v in iv["first_stage"].items() if k != "per_endogenous"}
    return {**rest, "per_endogenous": per, "vcov": vcov_at}


def _first_stage_vcov_tables(iv: dict) -> list[dict]:
    """structures.first_stage_vcov: per vcov type one table, a row per (endogenous
    regressor, instrument) and a column per instrument, stacking each first stage's
    coefficient vcov. Exact first stages (no vcov) have no rows."""
    per = iv["first_stage"]["per_endogenous"]
    types = list(dict.fromkeys(t for e in per for t in (e.get("vcov") or {})))
    out = []
    for t in types:
        insts = next(e["instruments"] for e in per if t in (e.get("vcov") or {}))
        rows = [
            [e["endogenous"], inst, *map(float, row)]
            for e in per
            if t in (e.get("vcov") or {})
            for inst, row in zip(e["instruments"], e["vcov"][t])
        ]
        cols = ["endogenous", "instrument", *insts]
        out.append({"kind": "table", "type": VCOV_TYPES.get(t, t), "columns": cols, "rows": rows})
    return out


def _clusters(r) -> list[str]:
    """The cluster variables: one, or two for two-way clustering ("a+b")."""
    return [c.strip() for c in r.cluster.split("+")] if r.cluster else []


def _ssc(
    vtype: str,
    N: int,
    k: int,
    dfk: int,
    G: int | None,
    nested: list[bool],
    multiway: bool = False,
    design: dict | None = None,
) -> dict:
    K_counts = {
        "K": dfk,
        "regressors": k,
        "absorbed": dfk - k,
        "rule": "fixest k_fixef='nonnested': FE levels nested in the cluster are not counted "
        "(each such FE counts 1); one level per additional FE is redundant",
    }
    settings = {"k_adj": True, "k_fixef": "nonnested", "G_adj": True, "G_df": "min"}
    if vtype == "CRV1":
        return {
            "convention": "fixest",
            "formula": (
                "V_a + V_b - V_ab (Cameron, Gelbach and Miller), each G/(G-1) * (N-1)/(N-K) "
                "with G the smaller cluster count"
                if multiway
                else "G/(G-1) * (N-1)/(N-K)"
            ),
            "factors": {"G/(G-1)": _g_factor(G), "(N-1)/(N-K)": (N - 1) / (N - dfk), "settings": settings},
            "K_counts": {**K_counts, "fe_nested_in_cluster": nested},
        }
    if vtype == "CCV":
        return {
            "convention": "Abadie, Athey, Imbens and Wooldridge (2023), QJE 138(1), eq. (20)",
            "formula": "lambda * CRV1 + (1 - lambda) * HC1, each with its own factor (fixest's), "
            "lambda = 1 - q (mean g)^2 / mean g^2, g = each cluster's treated share times its "
            "control share; the CRV1 factor below",
            "factors": {
                "G/(G-1)": _g_factor(G),
                "(N-1)/(N-K)": (N - 1) / (N - dfk),
                "settings": settings,
                **(design or {}),
            },
            "K_counts": {**K_counts, "fe_nested_in_cluster": nested},
        }
    if vtype in ("causal_sample", "causal", "descriptive"):
        return {
            "convention": "Abadie, Athey, Imbens and Wooldridge (2020), Econometrica 88(1), Theorem 3",
            "formula": {
                "causal_sample": "N/(N-K) H^-1 D^Z H^-1, D^Z the scores' outer products after "
                "demeaning within the attributes' strata",
                "causal": "rho * causal_sample + (1 - rho) * HC1",
                "descriptive": "(1 - rho) * HC1",
            }[vtype],
            "factors": {"N/(N-K)": N / (N - dfk), "settings": settings, **(design or {})},
            "K_counts": K_counts,
        }
    if vtype == "hetero":
        return {
            "convention": "fixest",
            "formula": "N/(N-K)",
            "factors": {"N/(N-K)": N / (N - dfk), "settings": settings},
            "K_counts": K_counts,
        }
    return {"convention": "fixest", "formula": "RSS/(N-K)", "factors": {"N-K": N - dfk}, "K_counts": K_counts}


def _response(result, y: str | None) -> str:
    ys = list(result.outcomes)
    if y is None:
        if len(ys) > 1:
            raise ValueError(f"this fit has {len(ys)} responses ({', '.join(ys)}): pass y=, one record each")
        return ys[0]
    if y not in result.outcomes:
        raise KeyError(f"no response {y!r}; the fit has {', '.join(ys)}")
    return y


def to_estimation(
    result,
    y: str | None = None,
    *,
    publication: dict | None = None,
    title: str | None = None,
    tags: list[str] | None = None,
    notes: str | None = None,
    provenance: bool = True,
    first_stage_vcov: bool = True,
    first_stage_params: bool = True,
) -> dict:
    """The `estimation` record of response `y` of `result` (optional when the fit has
    one response), unencoded (numpy arrays allowed).

    publication  a `publication` block: citation (CSL-JSON), locator, links
    provenance   False leaves out provenance (software, environment, execution, ...)
    first_stage_vcov    IV: the first stages' full covariance matrices, as
                 `structures.first_stage_vcov` (one table per vcov type, which the writer
                 spills to a Parquet file beside the record when large); False leaves them
                 out. The standard errors are in `extensions.dfeols.first_stage` either way
    first_stage_params  IV: the first-stage coefficients as `parameters` rows (component
                 "first_stage"); False keeps them only in `extensions.dfeols.first_stage`

    Write it with `estrec.write` (or `Result.write_estimation`), which encodes it,
    adds history and the core digest, spills large structures and can redact."""
    from . import __version__

    if (result.options or {}).get("estimator") in ("did2s", "did_imputation"):
        return _did2s_estimation(result, y, publication=publication, title=title, tags=tags, notes=notes,
                                 provenance=provenance)  # fmt: skip
    r = result
    y = _response(r, y)
    o = r.outcomes[y]
    opts = r.options or {}
    run = r.run or {}
    # the regression's coefficients: more than the reported rows after an aggregation (sunab)
    k = int(run.get("n_regressors") or len(r.coefnames))
    nested_cl = list(run.get("fe_nested_in_cluster") or [])
    fe_terms = [split_fe(n) for n in r.fe]
    fe_shape = (
        ([len(t.slopes) for t in fe_terms], [t.intercept for t in fe_terms])
        if any(t.slopes for t in fe_terms)
        else ()
    )
    dfk_plain = _df_k(k, r.fe_levels, None, *fe_shape)
    dfk_cl = _df_k(k, r.fe_levels, nested_cl, *fe_shape) if r.cluster else None
    df_resid = r.N - dfk_plain
    n_sing = int(r.N_dropped) if opts.get("drop_singletons", True) else 0
    has_fe = bool(r.fe)
    terms = r.terms or [{"term": t} for t in r.coefnames]

    messages = []
    status = "ok"
    if n_sing:
        messages.append(
            {
                "level": "info",
                "code": "singletons",
                "message": f"{n_sing:,} singleton rows dropped",
                "source": "dfeols",
            }
        )
    if r.collinear:
        messages.append(
            {
                "level": "info",
                "code": "collinear",
                "message": f"dropped as collinear: {', '.join(r.collinear)}",
                "source": "dfeols",
            }
        )
    if run.get("converged") is False:
        status = "warning"
        messages.append(
            {
                "level": "warning",
                "code": "not_converged",
                "message": "FE demeaning did not converge in some shards",
                "source": "dfeols",
            }
        )

    iv = r.iv or {}
    # linear-fe needs at least one FE; a fit without any is plain inference
    profiles = list(PROFILES) if has_fe else ["inference/0.1"]
    if iv:
        profiles.insert(profiles.index("inference/0.1") + 1 + has_fe, "iv/0.1")
        method = iv["estimator"]
    else:
        method = "wls" if opts.get("weights") else "ols"
    meta: dict[str, Any] = {
        "status": status,
        "estimator": {"family": "linear", "method": method},
        "responses": [y],
        "profiles": profiles,
        "title": title or (r.label if len(r.outcomes) == 1 else f"{r.label} ({y})"),
    }
    if messages:
        meta["messages"] = messages
    if tags:
        meta["tags"] = list(tags)
    if notes:
        meta["notes"] = notes

    # ---- parameters and vcov
    b = np.asarray(o["coef"], float)
    V, df_t = o["vcov"][r.vcov_default]
    se = np.sqrt(np.diag(V))
    t, p, q = _t_stats(b, se, df_t)
    pos = {name: i for i, name in enumerate(r.coefnames)}
    params = []
    for row in terms:
        out = dict(row)
        if row["term"] in pos:
            i = pos[row["term"]]
            out.update(
                estimate=b[i],
                std_error=se[i],
                statistic=t[i],
                p_value=p[i],
                conf_low=b[i] - q * se[i],
                conf_high=b[i] + q * se[i],
            )
        elif row["term"] in r.collinear:
            out.update(estimate=None, std_error=None, statistic=None, p_value=None, dropped="collinear")
        else:
            continue
        params.append(out)
    params += _first_stage_params(r, opts) if iv and first_stage_params else []
    vcovs = []
    for vt in [v for v in opts.get("vcov", []) if v in o["vcov"]] or list(o["vcov"]):
        Vt, dft = o["vcov"][vt]
        entry: dict[str, Any] = {
            "kind": "matrix",
            "labels": list(r.coefnames),
            "data": Vt,
            "type": VCOV_TYPES.get(vt, vt),
        }
        if vt == "CRV1":
            entry.update(
                cluster=_clusters(r), n_clusters=run.get("n_clusters") or {r.cluster: r.G}, n_clusters_min=r.G
            )
        dsg = (r.options or {}).get("design") or {}
        cv = (r.options or {}).get("ccv") or {}
        if vt == "CCV":
            entry.update(cluster=_clusters(r), n_clusters={r.cluster: r.G}, n_clusters_min=r.G)
            dsg = {}
        entry["ssc"] = _ssc(
            vt,
            r.N,
            k,
            dfk_plain if vt != "CRV1" and vt != "CCV" else dfk_cl,
            r.G,
            nested_cl,
            multiway=len(_clusters(r)) > 1,
            design={
                "sample_share": dsg.get("sample_share"),
                "treatments": dsg.get("treatments"),
                "attributes": dsg.get("attributes"),
                "strata": dsg.get("strata"),
            }
            if dsg
            else (
                {
                    "cluster_share": cv.get("cluster_share"),
                    "lambda": cv.get("lambda"),
                    "factor_c": cv.get("factor"),
                    "treatment": cv.get("treatment"),
                }
                if vt == "CCV"
                else None
            ),
        )
        entry.update(df_t=dft, default=vt == r.vcov_default)
        vcovs.append(entry)

    # ---- metrics
    metrics: dict[str, Any] = {
        "nobs": r.N,
        "nobs_full": r.N + n_sing,
        "n_singletons": n_sing,
        "df_residual": df_resid,
        "df_model": k,
        "df_absorbed": dfk_plain - k,
    }
    if r.cluster and dfk_cl is not None and dfk_cl != dfk_plain:
        metrics["df_absorbed_nested"] = dfk_plain - dfk_cl
    if run.get("sum_weights") is not None:
        metrics["sum_weights"] = run["sum_weights"]
    if "rss" in o:  # not for a GLM (fit_glm)
        metrics["rss"] = o["rss"]
    if "tss" in o:
        metrics["tss_within" if run.get("n_local_fes", 1) and has_fe else "tss"] = o["tss"]
    if "r2" in o:
        metrics["r2"] = o["r2"]
    if "r2_within" in o:
        metrics["r2_within"] = {
            "value": o["r2_within"],
            "definition": "1 - RSS / TSS of the response demeaned by the absorbed FEs "
            "(dummy FEs are regressors in RSS, not in TSS)",
        }
    if "rss" in o:
        metrics["sigma"] = float(np.sqrt(o["rss"] / df_resid)) if df_resid > 0 else None
    if iv:
        metrics["kappa"] = o.get("kappa")
        if iv.get("fuller") is not None:
            metrics["fuller"] = iv["fuller"]
    metrics["conf_level"] = 0.95

    structures: dict[str, Any] = {"vcov": vcovs}
    absorption = run.get("absorption") or {}
    structures["fixed_effects"] = [
        {
            "kind": "object",
            "name": name,
            "levels": int(L),
            # varying slopes: the FE's components, then its slope variables (fe[x])
            **(
                {"components": [*fe_components(fe_terms[i].base), *fe_terms[i].slopes]}
                if fe_terms[i].slopes
                else {}
            ),
            **(
                {"nested_in": (run.get("fe_nested_in") or {}).get(name) or _clusters(r)}
                if r.cluster and i < len(nested_cl) and nested_cl[i]
                else {}
            ),
            **(
                {"redundant": 0 if i == 0 else 1, "redundant_method": "one_per_additional_fe"}
                if len(r.fe) > 1
                else {}
            ),
        }
        for i, (name, L) in enumerate(zip(r.fe, r.fe_levels))
    ]
    n_local = sum(1 for a in absorption.values() if a.get("method") == "local")
    local_slopes = any(split_fe(n).slopes for n, a in absorption.items() if a.get("method") == "local")
    numerics: dict[str, Any] = {
        "kind": "object",
        "algorithm": (
            "one-pass group projection on each group's varying slopes"
            if n_local == 1
            else "alternating projections (NumPy, Irons-Tuck), varying slopes projected per group"
        )
        if local_slopes
        else {0: "none", 1: "one-pass group demeaning"}.get(
            n_local,
            {
                "iterate": "alternating projections (fixest's algorithm, Irons-Tuck)",
                "exact": "exact two-way (Schur complement)",
                "pcg": "largest FE eliminated, the others by block-preconditioned conjugate gradient; "
                "alternating projections as fallback",
            }.get(
                opts.get("fe_method", "auto"),
                ("exact two-way (Schur complement) up to 2,000 levels a component; else " if n_local == 2 else "")
                + "largest FE eliminated, the others by block-preconditioned conjugate gradient; "
                "alternating projections as fallback",
            ),
        ),
        "solver": "Cholesky on the reduced normal equations",
        "tolerance": opts.get("fe_tol"),
        "max_iterations": opts.get("fe_maxiter"),
        "converged": run.get("converged"),
        "collinearity_tolerance": opts.get("collin_tol"),
        "collinear_terms": list(r.collinear),
    }
    # two FEs with fe_method auto/exact may fall back to iterating, so leave it unsaid
    if n_local != 2 or opts.get("fe_method") == "iterate":
        numerics["iterative"] = n_local >= 2
    cs = opts.get("cells_solve")
    if cs:  # fit(cells=True): exact, from per-cell sums
        pre = {
            "jacobi": "Jacobi",
            "bjacobi": "block-Jacobi",
            "sgs": "AP-sweep (symmetric block Gauss-Seidel)",
        }
        alg = f"fit from {cs['cells']:,} cells (per-cell sums); {cs['absorbed']} absorbed by group means"
        if cs.get("crossing"):
            alg += (
                f"; {', '.join(cs['crossing'])} by "
                f"{pre.get(cs.get('preconditioner'), cs.get('preconditioner'))}-preconditioned conjugate "
                "gradient " + ("in level space" if cs["mode"] == "level" else "with products on the cells")
            )
        numerics.update(
            algorithm=alg,
            solver="Cholesky on the normal equations net of the FEs (Frisch-Waugh-Lovell)",
            iterative=bool(cs.get("crossing")),
            tolerance=opts.get("iter_tol") if cs.get("crossing") else None,
            max_iterations=opts.get("iter_maxiter") if cs.get("crossing") else None,
            iterations=cs.get("steps"),
            converged=True,
        )
        numerics = {k_: v for k_, v in numerics.items() if v is not None}
    cg = opts.get("crossing_cg")
    if cg:  # plan C: the crossing FEs by conjugate gradient, the regressors by FWL on its solution
        pre = {
            "jacobi": "Jacobi",
            "bjacobi": "block-Jacobi",
            "sgs": "AP-sweep (symmetric block Gauss-Seidel)",
            "xtab": "cross-tab (exact solve of the crossing FEs' D'WD)",
        }
        numerics.update(
            algorithm=f"{numerics['algorithm']} within shards (local FEs); crossing FEs by "
            f"{pre.get(cg.get('preconditioner', 'jacobi'), cg.get('preconditioner'))}-preconditioned "
            "conjugate gradient "
            + (
                "on the coordinator (level space)"
                if cg.get("mode", "pass") == "level"
                else "with a pass per step"
            ),
            solver="Cholesky on the normal equations net of the crossing FEs (Frisch-Waugh-Lovell)",
            iterative=True,
            tolerance=opts.get("iter_tol"),
            max_iterations=opts.get("iter_maxiter"),
            iterations=cg.get("steps"),
            converged=bool(run.get("converged", True))
            and cg.get("max_relative_residual", 0) <= opts.get("iter_tol", np.inf),
        )
    structures["numerics"] = {k_: v for k_, v in numerics.items() if v is not None}
    tests: list[dict] = []
    if iv:
        structures["first_stage"], tests = _first_stage(iv, r.vcov_default, o.get("overid"))
        if first_stage_vcov and (fsv := _first_stage_vcov_tables(iv)):
            structures["first_stage_vcov"] = fsv

    # ---- specification
    sample = run.get("sample") or {}
    dropped = {k_: v for k_, v in (sample.get("dropped") or {}).items() if v or k_ == "missing"}
    spec: dict[str, Any] = {
        "call": _call(r),
        "formula": {"text": r.formula, "syntax": "fixest"},
        "terms": [row["term"] for row in terms],
        "weights": {"variable": opts["weights"], "type": "analytic"} if opts.get("weights") else None,
        "fixed_effects": list(r.fe),
        "clusters": _clusters(r),
        "sample": {
            "restriction": run.get("restriction"),
            **({"rows_input": sample["rows_input"]} if "rows_input" in sample else {}),
            "dropped": {**dropped, "singletons": n_sing},
        },
        "options": {
            "drop_singletons": bool(opts.get("drop_singletons", True)),
            **{k_: v for k_, v in opts.items() if k_ not in ("cluster", "weights", "drop_singletons")},
        },
    }
    if run.get("factor_terms"):
        spec["factor_terms"] = run["factor_terms"]
    if iv:
        spec["endogenous"] = list(iv["endogenous"])
        spec["instruments"] = list(iv["instruments"])

    record = ef.new_record(params, meta=meta, specification=spec, metrics=metrics, structures=structures)
    if tests:
        record["tests"] = [{"id": f"t{i + 1}", **t} for i, t in enumerate(tests)]
    if provenance and run.get("provenance"):
        record["provenance"] = run["provenance"]
    if publication:
        record["publication"] = publication

    ext: dict[str, Any] = {
        "schema": "dfeols/0.1",
        "by": {"name": "dfeols", "version": __version__},
        "added": _utc(time.time()),
        # the fit this record came from; a fit with several responses writes one record each
        "fit": {"id": run.get("fit_id", r.label), "label": r.label, "responses": list(r.outcomes)},
    }
    dfe = run.get("dfeols") or {}
    ext.update({k_: v for k_, v in dfe.items() if k_ in ("shards", "dask", "executor")})
    if run.get("row_key"):
        ext["row_key"] = run["row_key"]
    if absorption:
        ext["absorption"] = absorption
    if run.get("fe_check"):  # fereg's accuracy check of the local demeaning (demean.accuracy_check)
        ext["fe_check"] = run["fe_check"]
    if iv:
        at = "structures.first_stage_vcov" if first_stage_vcov else "omitted"
        ext["first_stage"] = _first_stage_ext(iv, at)
    if run.get("dthazard"):
        ext["dthazard"] = run["dthazard"]
    if r.timing:
        ext["timing"] = r.timing
    src = dfeols_source() if provenance else {}
    ext["replay"] = {"call": spec["call"], **({"commit": src["commit"]} if src.get("commit") else {})}
    if run.get("sunab"):
        _sunab_overlay(record, r, ext)
    elif run.get("etwfe"):
        _etwfe_overlay(record, r, ext)
    elif run.get("eventstudy"):
        ext["eventstudy"] = run["eventstudy"]
    if opts.get("glm"):
        _glm_overlay(record, r, ext)
    record["extensions"] = {"dfeols": ext}
    return record


GLM_DISTRIBUTION = {"poisson": ("poisson", "log"), "cloglog": ("binomial", "cloglog")}
# fit_glm(separation=) as glm/0.1's list of methods: "fe" all-zero (or all-one) FE groups;
# "fe_lp" the exact LP over FE combinations (Correia, Guimaraes & Zylkin 2019), not in
# estrec's vocabulary (ppmlhdfe's "simplex" is its LP over the regressors)
_SEPARATION = {True: ["fe"], False: [], "lp": ["fe", "fe_lp"]}


def _glm_overlay(record: dict, r, ext: dict) -> None:
    """A `fit_glm` record (glm/0.1): the converged IRLS step's weighted fit, relabelled. The
    estimator is the GLM's; the linear fit's RSS and R² don't apply; deviance, log-likelihood
    and the rows dropped as separated join the metrics; numerics describe the IRLS loop (the
    weighted fits' FE solve is its inner solver); the loop's history goes to the extension."""
    g = dict(r.options["glm"])
    dist, link = GLM_DISTRIBUTION[g["family"]]
    meta = record["meta"]
    est = meta.get("estimator") or {}
    if est.get("family") == "did":  # etwfe(family="poisson"): a DiD estimator fitted as a GLM
        meta["estimator"] = {**est, "distribution": dist, "link": link}
    else:
        meta["estimator"] = {"family": "glm", "distribution": dist, "link": link, "method": "irls"}
    meta["profiles"] = ["inference/0.1", "glm/0.1"] + [
        p for p in meta["profiles"] if p not in ("inference/0.1", "linear-fe/0.1")
    ]
    msgs = meta.setdefault("messages", [])
    if not g.get("converged"):
        meta["status"] = "warning"
        msgs.append({"level": "warning", "code": "not_converged", "source": "dfeols",
                     "message": f"IRLS did not converge in {g['iterations']} iterations"})  # fmt: skip
    elif g.get("stopped_by") == "coefficients":
        msgs.append({"level": "warning", "code": "stopped_by_coefficients", "source": "dfeols",
                     "message": "IRLS stopped by the coefficient rule (beta_tol): the coefficients "
                                "settled while the deviance still fell, usually rows separated by a "
                                "combination of FEs"})  # fmt: skip
    n_sep = int(g.get("separated_rows") or 0)
    if n_sep:
        msgs.append({"level": "info", "code": "separated", "source": "dfeols",
                     "message": f"{n_sep:,} rows dropped as separated (FE groups whose outcome never varies, "
                                "and singleton groups, removed together until none is left"
                                + (f"; {g['lp_separated_rows']:,} of them by the FE-combination LP"
                                   if g.get("lp_separated_rows") else "") + ")"})  # fmt: skip
    if not msgs:
        del meta["messages"]

    m = record["metrics"]
    for k_ in ("rss", "tss", "tss_within", "r2", "r2_within", "sigma"):
        m.pop(k_, None)
    m.pop("sum_weights", None)  # the IRLS working weights' sum: not the GLM's
    m["deviance"] = g["deviance"]
    if g.get("log_lik") is not None:
        m["log_lik"] = g["log_lik"]
    m["n_separated"] = n_sep
    m["nobs_full"] = m.get("nobs_full", m["nobs"]) + n_sep

    for v in record["structures"].get("vcov") or []:
        if v.get("type") == "iid":  # dispersion 1, fixest's (N-1)/(N-K) (glm._iid_to_glm)
            K = r.N - (v["ssc"].get("factors") or {}).get("N-K", r.N)
            v["ssc"] = {**v["ssc"], "formula": "(N-1)/(N-K), dispersion 1",
                        "factors": {"(N-1)/(N-K)": (r.N - 1) / (r.N - K) if r.N > K else None,
                                    "dispersion": 1.0}}  # fmt: skip
    num = record["structures"]["numerics"]
    inner = {k_: num.pop(k_) for k_ in ("algorithm", "tolerance", "max_iterations", "iterations", "iterative")
             if k_ in num}  # fmt: skip
    num.update(
        algorithm="IRLS (iteratively reweighted least squares), each step a weighted fit with the FEs "
        f"absorbed: {inner.get('algorithm', 'none')}; step halving when the deviance rises "
        f"({g.get('halving', 'global')})"
        + (f"; fit from {g['cells']['cells']:,} cells of {g['cells']['rows']:,} rows (one row a distinct value of "
           "the FEs, cluster and regressors, with its rows' prior weight and mean outcome)" if g.get("cells") else ""),
        iterative=True,
        tolerance=g["tol"],
        max_iterations=g.get("maxiter"),
        iterations=g["iterations"],
        converged=bool(g.get("converged")) and num.get("converged", True) is not False,
        stopped_by=g.get("stopped_by"),
        fixef_tolerance=inner.get("tolerance"),
        fixef_max_iterations=inner.get("max_iterations"),
    )
    if inner.get("iterations") is not None:
        num["fixef_iterations_last_step"] = inner["iterations"]
    record["structures"]["numerics"] = {k_: v for k_, v in num.items() if v is not None}

    sp = record["specification"]
    # fit_glm(weights=): prior weights (fixest's weights =); else the IRLS working weights, not the GLM's
    pw = (r.options or {}).get("weights")
    sp["weights"] = {"variable": pw, "type": "analytic"} if pw else None
    sp["offset"] = None
    dropped = sp["sample"].setdefault("dropped", {})
    if n_sep:  # the weighted fits see separated rows as missing (their working columns are null)
        dropped["missing"] = max(int(dropped.get("missing", 0)) - n_sep, 0)
        dropped["separated"] = n_sep
    opts = {k_: v for k_, v in sp["options"].items() if k_ not in ("glm", "weights")}
    opts.update(family=g["family"], tolerance=g["tol"], max_iterations=g.get("maxiter"),
                beta_tol=g.get("beta_tol"), separation=_SEPARATION.get(g.get("separation"), []),
                halving=g.get("halving"),
                fixef_tolerance=opts.get("fe_tol"))  # fmt: skip
    sp["options"] = {k_: v for k_, v in opts.items() if v is not None}
    ext["glm"] = {k_: v for k_, v in g.items() if k_ not in ("log_lik",)}


def _etwfe_overlay(record: dict, r, ext: dict) -> None:
    """A `dfeols.etwfe` record: the regression's record as inference/0.1 and did/0.1, method
    extended_twfe; each reported row says which average it is."""
    info = r.run["etwfe"]
    record["meta"]["estimator"] = {"family": "did", "method": "extended_twfe"}
    record["meta"]["profiles"] = ["inference/0.1", "did/0.1"] + [
        p for p in record["meta"]["profiles"] if p not in ("inference/0.1", "linear-fe/0.1")
    ]
    others = [f for f in r.fe if f not in (info["period"], info["cohort"])]
    design = {
        "time": info["period"],
        "unit": others[0] if len(others) == 1 and len(r.fe) == 2 else None,
        "cohort": info["cohort"],
        "never_treated_code": info["gref"],
        "panel": True,
        "comparison": "not_yet_treated" if info["cgroup"] == "notyet" else "never_treated",
        "covariates": list(info["covariates"]) or None,
    }
    record["specification"]["did"] = {k_: v for k_, v in design.items() if v is not None}
    cells = {c["term"]: c for c in info["cells"]}
    rows = info.get("did_rows") or {}
    for row in record["parameters"]:
        t = row["term"]
        if t in rows:
            row["did"] = rows[t]
        elif t in cells:
            c = cells[t]
            row["did"] = {"type": "att_gt", "cohort": c["cohort"], "period": c["period"],
                          "event_time": c["event_time"]}  # fmt: skip
    record["metrics"]["n_cohorts"] = len({c["cohort"] for c in info["cells"]})
    record["metrics"]["n_periods"] = len(info["periods"])
    record["structures"]["did"] = {
        "kind": "object", "cohorts": info["cohorts"], "periods": info["periods"],
        "cells": [{"cohort": t["cohort"], "period": t["period"], "n": t["n"]} for t in info["table"]
                  if [t["cohort"], t["period"]] in info["treated"]],
    }  # fmt: skip
    ext["etwfe"] = {k_: v for k_, v in info.items() if k_ not in ("table", "treated", "others")}


def _sunab_overlay(record: dict, r, ext: dict) -> None:
    """A `dfeols.sunab` record: the regression's record (its vcov, FEs, sample and numerics)
    as inference/0.1 and did/0.1, method sun_abraham. Each aggregated row says which effect
    it is; the cells and their shares go in extensions.dfeols.sunab."""
    info = r.run["sunab"]
    agg = info.get("agg")
    record["meta"]["estimator"] = {"family": "did", "method": "sun_abraham"}
    record["meta"]["profiles"] = ["inference/0.1", "did/0.1"] + [
        p for p in record["meta"]["profiles"] if p not in ("inference/0.1", "linear-fe/0.1")
    ]
    others = [f for f in r.fe if f != info["period"]]
    design = {
        "time": info["period"],
        "unit": others[0] if len(others) == 1 and len(r.fe) == 2 else None,
        "cohort": info["cohort"],
        "panel": True,
        "comparison": "never_treated",
    }
    record["specification"]["did"] = {k_: v for k_, v in design.items() if v is not None}
    cells = {c["term"]: c for c in info["cells"]}
    rel = {f"{info['period']}::{e}": e for e in {c["event_time"] for c in info["cells"]}}
    for row in record["parameters"]:
        t = row["term"]
        if agg is None and t in cells:
            c = cells[t]
            row["did"] = {"type": "att_gt", "cohort": c["cohort"], "period": c["cohort"] + c["event_time"],
                          "event_time": c["event_time"]}  # fmt: skip
        elif agg == "period" and t in rel:
            row["did"] = {"type": "event", "event_time": rel[t]}
        elif agg == "att" and t == "ATT":
            row["did"] = {"type": "simple"}
        elif agg == "cohort" and t.startswith("cohort::"):
            row["did"] = {"type": "group", "cohort": int(t.split("::")[1])}
    record["metrics"]["n_cohorts"] = len({c["cohort"] for c in info["cells"]})
    record["metrics"]["n_periods"] = len(info["periods"])
    record["structures"]["did"] = {"kind": "object", "cohorts": info["cohorts"], "periods": info["periods"]}
    if info.get("share_variance"):
        record["meta"].setdefault("messages", []).append({
            "level": "info", "code": "share_variance", "source": "dfeols",
            "message": "the aggregates' variance adds the cohort shares' sampling variance (heteroskedasticity-"
                       "robust, as eventstudyinteract); the regression's vcov is as stated",
        })  # fmt: skip
    ext["sunab"] = info


DID2S_PROFILES = ["inference/0.1", "did/0.1", "did2s/0.1"]


def _did_row(row: dict, treatment: str) -> dict | None:
    """A second-stage row's `did` object: the treatment dummy is the overall effect, a
    relative-time factor level an event-time effect; other terms (covariates) none."""
    facs = (row.get("canonical") or {}).get("factors") or []
    if row["term"] == treatment:
        return {"type": "simple"}
    if len(facs) == 1 and "level" in facs[0]:
        try:
            e = float(facs[0]["level"])
        except ValueError:
            return None
        return {"type": "event", "event_time": int(e) if e.is_integer() else e}
    return None


def _did2s_estimation(r, y, *, publication=None, title=None, tags=None, notes=None, provenance=True) -> dict:
    """The record of a `dfeols.did2s` result: inference/0.1, did/0.1 and did2s/0.1 (the
    second stage's rows, the two-stage GMM vcov with no small-sample factor, the design),
    with stage 1's facts in extensions.dfeols.did2s."""
    from . import __version__

    y = _response(r, y)
    o = r.outcomes[y]
    opts = r.options or {}
    run = r.run or {}
    d2 = run.get("did2s") or {}
    k = len(r.coefnames)
    b = np.asarray(o["coef"], float)
    V, df_t = o["vcov"][r.vcov_default]
    se = np.sqrt(np.diag(V))
    t, p, q = _t_stats(b, se, df_t)
    pos = {name: i for i, name in enumerate(r.coefnames)}
    params = []
    for row in r.terms or [{"term": c} for c in r.coefnames]:
        out = dict(row)
        if row["term"] in pos:
            i = pos[row["term"]]
            out.update(estimate=b[i], std_error=se[i], statistic=t[i], p_value=p[i],
                       conf_low=b[i] - q * se[i], conf_high=b[i] + q * se[i])  # fmt: skip
        elif row["term"] in r.collinear:
            out.update(estimate=None, std_error=None, statistic=None, p_value=None, dropped="collinear")
        else:
            continue
        did = _did_row(row, opts["treatment"])
        if did:
            out["did"] = did
        params.append(out)
    n_noid = int(run.get("n_not_identified", 0))
    messages = []
    if n_noid:
        messages.append({"level": "info", "code": "not_identified", "source": "dfeols",
                         "message": f"{n_noid:,} rows dropped: their unit or period has no untreated "
                                    "stage-1 row, so their FEs can't be imputed"})  # fmt: skip
    if r.collinear:
        messages.append({"level": "info", "code": "collinear", "source": "dfeols",
                         "message": f"dropped as collinear: {', '.join(r.collinear)}"})  # fmt: skip
    meta: dict[str, Any] = {
        "status": "ok",
        "estimator": {"family": "did", "method": "did2s"},
        "responses": [y],
        "profiles": list(DID2S_PROFILES),
        "title": title or r.label,
    }
    if messages:
        meta["messages"] = messages
    if tags:
        meta["tags"] = list(tags)
    if notes:
        meta["notes"] = notes
    vcov = {
        "kind": "matrix",
        "labels": list(r.coefnames),
        "data": V,
        "type": "two_stage_gmm",
        "cluster": _clusters(r),
        "n_clusters": (r.run or {}).get("n_clusters") or {r.cluster: r.G},
        "n_clusters_min": r.G,
        "ssc": {
            "convention": "dfeols",
            "formula": "none",
            "K_counts": "none applied, as did2s (R, Stata) and pyfixest; t on N - K of the second stage",
        },
        "df_t": df_t,
        "default": True,
    }
    metrics: dict[str, Any] = {
        "nobs": r.N,
        "df_residual": r.N - k,
        "df_model": k,
        "n_not_identified": n_noid,
        "rss": o["rss"],
        "conf_level": 0.95,
    }
    for m in ("n_units", "n_periods", "sum_weights"):
        if run.get(m) is not None:
            metrics[m] = run[m]
    st1 = d2.get("stage1") or {}
    cg = st1.get("cg")
    numerics: dict[str, Any] = {
        "kind": "object",
        "algorithm": "stage 1 by dfeols.fit on the untreated rows (local FE demeaned within shards; "
        + {
            "iterate": "crossing FEs by preconditioned conjugate gradient, Gamma's columns in the same run",
            "sparse": "crossing FEs by per-level sums and a direct solve",
            "dense": "crossing FEs as dummy columns",
        }.get(st1.get("crossing_path"), "crossing FEs")
        + "); stage 2 and Gamma = (X10'W X10)^-1 X1'W X2 from per-shard sums",
        "solver": "Cholesky on the second stage's normal equations",
        "iterative": bool(cg),
        "converged": True,
        "collinearity_tolerance": opts.get("collin_tol"),
        "collinear_terms": list(r.collinear),
    }
    if cg:
        numerics.update(tolerance=opts.get("iter_tol"), max_iterations=opts.get("iter_maxiter"),
                        iterations=cg.get("steps"))  # fmt: skip
    design = {
        "time": d2.get("time"),
        "unit": d2.get("unit"),
        "treatment": opts["treatment"],
        "panel": True,
        "comparison": "untreated",
    }
    if d2.get("covariates"):
        design["covariates"] = list(d2["covariates"])
    design = {k_: v for k_, v in design.items() if v is not None}
    sample = run.get("sample") or {}
    call_args = [repr(y), f"first_stage={opts['first_stage']!r}", f"second_stage={opts['second_stage']!r}",
                 f"treatment={opts['treatment']!r}", f"cluster={opts['cluster']!r}"]  # fmt: skip
    if opts.get("weights"):
        call_args.append(f"weights={opts['weights']!r}")
    call = f"dfeols.did2s(ds, {', '.join(call_args)})"
    spec: dict[str, Any] = {
        "call": call,
        "formula": {"text": r.formula, "syntax": "fixest"},
        "terms": [row["term"] for row in (r.terms or [])],
        "weights": {"variable": opts["weights"], "type": "analytic"} if opts.get("weights") else None,
        "fixed_effects": [],
        "clusters": [r.cluster],
        "did": design,
        "sample": {
            "restriction": f"stage 1 on rows where {opts['treatment']} == 0",
            **({"rows_input": sample["rows_input"]} if "rows_input" in sample else {}),
            "dropped": {
                "not_identified": n_noid,
                "missing": int(run.get("rows_read", r.N + n_noid)) - r.N - n_noid,
            },
        },
        "options": {
            "first_stage": opts["first_stage"],
            "second_stage": opts["second_stage"],
            "absorbed": list(d2.get("first_stage_fe") or []),
            **({"tolerance": opts["iter_tol"], "max_iterations": opts["iter_maxiter"]} if cg else {}),
            **{k_: v for k_, v in opts.items()
               if k_ not in ("first_stage", "second_stage", "treatment", "cluster", "weights", "vcov",
                             "iter_tol", "iter_maxiter")},  # fmt: skip
        },
    }
    structures: dict[str, Any] = {"vcov": [vcov], "numerics": numerics}
    if d2.get("cohorts"):  # units and rows by first treated period (did/0.1 structures.did)
        structures["did"] = {"kind": "object", "cohorts": [
            {**c, "never_treated": True} if c["cohort"] is None else c for c in d2["cohorts"]]}  # fmt: skip
    record = ef.new_record(params, meta=meta, specification=spec, metrics=metrics, structures=structures)
    if provenance and run.get("provenance"):
        record["provenance"] = run["provenance"]
    if publication:
        record["publication"] = publication
    ext: dict[str, Any] = {
        "schema": "dfeols/0.1",
        "by": {"name": "dfeols", "version": __version__},
        "added": _utc(time.time()),
        "fit": {"id": run.get("fit_id", r.label), "label": r.label, "responses": list(r.outcomes)},
        "did2s": d2,
    }
    dfe = run.get("dfeols") or {}
    ext.update({k_: v for k_, v in dfe.items() if k_ in ("shards", "dask", "executor")})
    if r.timing:
        ext["timing"] = r.timing
    src = dfeols_source() if provenance else {}
    ext["replay"] = {"call": call, **({"commit": src["commit"]} if src.get("commit") else {})}
    if run.get("did_imputation"):
        _imputation_overlay(record, r, ext)
    record["extensions"] = {"dfeols": ef.to_json(ext)}
    return record


def _imputation_overlay(record: dict, r, ext: dict) -> None:
    """A `dfeols.did_imputation` record (Borusyak, Jaravel and Spiess): the two-stage
    record with method imputation, the design by cohort and period, each row's effect, and
    the variance named for what it is."""
    info = r.run["did_imputation"]
    record["meta"]["estimator"] = {"family": "did", "method": "imputation"}
    record["meta"]["profiles"] = ["inference/0.1", "did/0.1"]
    design = dict(record["specification"]["did"])
    design.pop("treatment", None)
    design.update(time=info["period"], cohort=info["cohort"], never_treated_code=0)
    record["specification"]["did"] = design
    record["specification"]["call"] = ext["replay"]["call"] = info["call"]
    record["specification"]["sample"]["restriction"] = (
        f"stage 1 on untreated rows: {info['period']} before {info['cohort']}, or {info['cohort']} 0 or less"
    )
    opts = record["specification"]["options"]
    opts.pop("second_stage", None)
    opts.update(horizon=info["horizons"], pretrends=info.get("leads"))
    for row in record["parameters"]:
        h = info["terms"].get(row["term"])
        row["did"] = {"type": "simple"} if h is None else {"type": "event", "event_time": h}
    v = record["structures"]["vcov"][0]
    v["type"] = "influence_function"
    v["ssc"]["K_counts"] = (
        "none applied, as did_imputation (Stata) and didimputation (R); each cluster's sum of "
        "v * residual, squared, with treated rows' residuals taken from their cohort x horizon's "
        "average effect (Borusyak, Jaravel and Spiess 2024, Theorem 3); t on N - K"
    )
    if info.get("pretrends"):
        record["tests"] = [*record.get("tests", []), *info["pretrends"]["tests"]]
    ext.pop("did2s", None)
    ext["did_imputation"] = {**info, "stages": r.run.get("did2s")}


def record_paths(result, path: str | os.PathLike) -> dict[str, Path]:
    """Where each response's record goes: `path` itself for a one-response fit, else
    `<name>.<response>.estrec.json` next to it."""
    path = Path(path)
    ys = list(result.outcomes)
    if len(ys) == 1:
        return {ys[0]: path}
    stem = path.name.removesuffix(".json").removesuffix(".estrec")
    return {y: path.with_name(f"{stem}.{re.sub(r'[^A-Za-z0-9._-]', '_', y)}.estrec.json") for y in ys}


def write_estimation(
    result,
    path: str | os.PathLike,
    y: str | None = None,
    *,
    redact: bool = False,
    digest: bool = True,
    spill_large: bool = True,
    level: int | None = None,
    purpose: str | list[str] | None = None,
    **kwargs: Any,
) -> dict:
    """Write the record of response `y` to `path` (`<name>.estrec.json`); returns it
    as written. `level` is the disclosure level (1-5, default 4 or what `purpose` needs;
    see `record_level`); `purpose` names purpose profiles such as "dcas/0.1". `redact=True`
    removes the identifying fields; other keywords go to `to_estimation`. For every response
    of a fit, see `write_estimations`.

    A record over estrec's size limit (`estrec.FAIL_BYTES`) is written trimmed rather than
    not at all: optional sections are left out one at a time, first-stage parameter rows
    first (`_TRIM_STEPS`), until it fits; `meta.messages` (code "record_trimmed") and
    `extensions.dfeols.trimmed` name what was left out."""
    from . import __version__

    rec = to_estimation(result, y, **kwargs)
    trimmed: list[str] = []
    first_error = None
    while True:
        try:
            # estrec's write returns None from 0.2 (0.1 returned the record): read the file
            # back, so this returns the record as written with either
            ef.write(
                rec,
                path,
                digest=digest,
                spill_large=spill_large,
                redact_identifying=identifying_paths(rec) if redact else False,
                by={"name": "dfeols", "version": __version__},
                level=record_level(level),
                purpose=purpose,
            )
            return ef.read(path, nonfinite="string")
        except ef.EstimationError as e:
            if "byte limit" not in str(e) or (step := _trim_record(rec, spill_large)) is None:
                raise
            first_error = first_error or str(e)
            trimmed.append(step)
            _note_trimmed(rec, trimmed, first_error)


# Optional parts of a record, in the order write_estimation leaves them out of one that is
# over the size limit: (what, where it is, remover). Each remover returns True if it removed
# something. First-stage rows of `parameters` go first: their estimates and standard errors
# are still in extensions.dfeols.first_stage.
def _drop_fs_params(rec: dict) -> bool:
    n = len(rec.get("parameters") or [])
    rec["parameters"] = [p for p in rec.get("parameters") or [] if p.get("component") != "first_stage"]
    return len(rec["parameters"]) < n


def _drop_fs_ext_arrays(rec: dict) -> bool:
    fs = ((rec.get("extensions") or {}).get("dfeols") or {}).get("first_stage") or {}
    hit = False
    for e in fs.get("per_endogenous") or []:
        for k in ("coef", "std_error", "instruments"):
            hit |= e.pop(k, None) is not None
    return hit


def _drop_path(*keys: str):
    def drop(rec: dict) -> bool:
        d = rec
        for k in keys[:-1]:
            d = d.get(k) if isinstance(d, dict) else None
        return isinstance(d, dict) and d.pop(keys[-1], None) is not None

    return drop


_TRIM_STEPS = (
    ("parameters: first-stage rows (estimates and standard errors still in extensions.dfeols.first_stage)",
     _drop_fs_params),
    ("structures.first_stage_vcov", _drop_path("structures", "first_stage_vcov")),
    ("extensions.dfeols.first_stage: per-endogenous coef, std_error and instruments", _drop_fs_ext_arrays),
    ("extensions.dfeols.dthazard.G (also in first_stage_G.csv)",
     _drop_path("extensions", "dfeols", "dthazard", "G")),
    ("extensions.dfeols.timing", _drop_path("extensions", "dfeols", "timing")),
    ("extensions.dfeols.absorption", _drop_path("extensions", "dfeols", "absorption")),
)  # fmt: skip


def _trim_record(rec: dict, spilled: bool) -> str | None:
    """Apply the next trim step that removes something; then, the largest remaining entry
    of extensions.dfeols other than the fit's identity. None when nothing is left to drop.
    When the writer spills, structures are links to side files already: dropping one would
    only orphan its file."""
    for what, step in _TRIM_STEPS:
        if spilled and what.startswith("structures."):
            continue
        if step(rec):
            return what
    ext = (rec.get("extensions") or {}).get("dfeols") or {}
    keep = {"by", "added", "fit", "trimmed", "replay"}
    rest = [k for k in ext if k not in keep]
    if not rest:
        return None
    big = max(rest, key=lambda k: len(json.dumps(ef.to_json(ext[k]))))
    del ext[big]
    return f"extensions.dfeols.{big}"


def _note_trimmed(rec: dict, trimmed: list[str], first_error: str) -> None:
    m = re.search(r"record is ([\d,]+) bytes, above the ([\d,]+) byte limit", first_error)
    size = f"{m.group(1)} bytes, over estrec's {m.group(2)}-byte limit" if m else "over estrec's size limit"
    msgs = [x for x in rec.setdefault("meta", {}).get("messages") or [] if x.get("code") != "record_trimmed"]
    msgs.append({"level": "warning", "code": "record_trimmed", "source": "dfeols",
                 "message": f"the full record was {size}; left out: {'; '.join(trimmed)}"})  # fmt: skip
    rec["meta"]["messages"] = msgs
    rec.setdefault("extensions", {}).setdefault("dfeols", {})["trimmed"] = list(trimmed)


def trimmed_sections(rec: dict) -> list[str]:
    """What write_estimation left out of a record to fit the size limit ([] when nothing)."""
    return list(((rec.get("extensions") or {}).get("dfeols") or {}).get("trimmed") or [])


def write_estimations(result, path: str | os.PathLike, **kwargs: Any) -> dict[str, dict]:
    """One record per response, at `record_paths(result, path)`; returns them by response."""
    return {y: write_estimation(result, p, y, **kwargs) for y, p in record_paths(result, path).items()}


# ---------------------------------------------------------------- collections


def prepare_estimation(
    result,
    y: str | None = None,
    *,
    redact: bool = False,
    digest: bool = True,
    level: int | None = None,
    purpose: str | list[str] | None = None,
    **kwargs,
) -> dict:
    """The record of response `y` as `write_estimation` would write it (encoded, `meta.id`,
    history, digest, at its disclosure level; optionally redacted), in memory and without
    spilling. Other keywords go to `to_estimation`."""
    from . import __version__

    rec = to_estimation(result, y, **kwargs)
    return ef.prepare(
        rec,
        digest=digest,
        redact_identifying=identifying_paths(rec) if redact else False,
        by={"name": "dfeols", "version": __version__},
        level=record_level(level),
        purpose=purpose,
    )


def _collection_items(fits, labels) -> list[tuple[str | None, Any, str | None]]:
    """(label, fit or record, response) per member. A fit with several responses gives one
    member per response, labelled `<label>.<response>`."""
    from .results import Result

    if isinstance(fits, Result) or (isinstance(fits, dict) and "schema" in fits):
        fits = [fits]
    if isinstance(fits, dict):
        names, fits = list(fits.keys()), list(fits.values())
    else:
        fits = list(fits)
        names = [None] * len(fits)
    out: list[tuple[str | None, Any, str | None]] = []
    for name, f in zip(names, fits):
        if isinstance(f, Result):
            base = name if name is not None else f.label
            ys = list(f.outcomes)
            for y in ys:
                out.append((base if len(ys) == 1 else f"{base}.{y}", f, y))
        elif isinstance(f, dict):
            out.append((name, f, None))
        else:
            raise TypeError(
                f"write_collection takes dfeols Results or estimation records, not {type(f).__name__}"
            )
    if labels is not None:
        labels = list(labels)
        if len(labels) != len(out):
            raise ValueError(f"labels has {len(labels)} entries for {len(out)} members (one per response)")
        out = [(lab, f, y) for lab, (_, f, y) in zip(labels, out)]
    return out


def write_collection(
    fits,
    path: str | os.PathLike,
    *,
    kind: str = "batch",
    labels=None,
    locators=None,
    publication: dict | None = None,
    session: dict | None = None,
    events: list[dict] | None = None,
    provenance: dict | None = None,
    redact: bool = False,
    members: str = "auto",
    sha256: bool = True,
    title: str | None = None,
    tags: list[str] | None = None,
    notes: str | None = None,
    level: int | None = None,
    purpose: str | list[str] | None = None,
    **kwargs: Any,
) -> dict:
    """Write several fits as one `estrec-collection/0.1` file (estimation spec section 11).

    Large structures of a member (a vcov above 10,000 elements) go to side files next to
    the collection, as `Result.write_estimation` does for a record. Records passed in are
    kept as they are (one without `meta.id` is prepared first).

    Parameters
    ----------
    fits : Result, dict, list or mapping
        dfeols Results and/or estimation records (dicts, e.g. from `estrec.read`): a list,
        a mapping label -> fit, or one fit. A fit with several responses gives one member
        per response (`<label>.<response>`).
    path : str or path
        Where to write, conventionally `<name>.estrec-collection.json`.
    kind : {"batch", "paper", "session", "replication", "other"}, default "batch"
        What the collection is; `"batch"` is a set of runs.
    labels : list of str, optional
        The members' labels, one per member. Default the mapping's keys, else each fit's
        label.
    locators : list, optional
        Where each member appears in `publication`: a label string, a locator dict or a list
        of them, one entry per member (None where there is none).
    publication : dict, optional
        The collection's `publication` (the paper); members carry the locators.
    session : dict, optional
        The `session` block of a session collection.
    events : list of dict, optional
        The collection's event log (for sessions: models fitted, variables added).
    provenance : dict, optional
        The collection's `provenance` block.
    redact : bool, default False
        Leave identifying details out of the members and the collection.
    members : {"auto", "embed", "jsonl"}, default "auto"
        Embed the members in the file, or write them to a JSON Lines members file;
        `"auto"` embeds unless they come to more than 16 MB.
    sha256 : bool, default True
        Record each member's digest in the collection.
    title, tags, notes : optional
        The collection's `meta` title, tags and notes.
    level : int, optional
        Disclosure level of the collection and its members (estimation spec 4.9, 11.7). Fits
        are written at it (default 4, see `fit`'s `record_level`); records above it are
        lowered (new records with `meta.parent`). With only records and no `level`, no level
        is declared and the records stay as they are.
    purpose : str or list of str, optional
        Purpose profiles for the fits' records, e.g. `"dcas/0.1"`.
    **kwargs
        Passed to `Result.to_estimation` for each fit.

    Returns
    -------
    dict
        The collection as written.
    """
    from . import __version__

    path = Path(path)
    stem = path.name.removesuffix(".json").removesuffix(".estrec-collection")
    by = {"name": "dfeols", "version": __version__}
    items = _collection_items(fits, labels)
    level = record_level(level)
    if level is None and any(not isinstance(f, dict) for _, f, _ in items):
        purposes = [purpose] if isinstance(purpose, str) else list(purpose or [])
        sc = ef.load_schemas()
        level = max(ef.min_level(p, sc) for p in purposes) if purposes else ef.DEFAULT_LEVEL
    recs = []
    for i, (lab, f, y) in enumerate(items):
        if isinstance(f, dict):
            rec = ef.to_json(f)
            if not (rec.get("meta") or {}).get("id"):
                rec = ef.prepare(rec, redact_identifying=identifying_paths(rec) if redact else False, by=by)
            elif redact:
                rec = ef.redact(rec, paths=identifying_paths(rec), by=by)
                ef.add_digest(rec)
        else:
            rec = prepare_estimation(
                f, y, redact=redact, digest=False, level=level, purpose=purpose, **kwargs
            )
            tag = re.sub(r"[^A-Za-z0-9._-]", "_", lab) if lab else f"m{i + 1}"
            ef.spill(rec, path.parent, f"{stem}.{tag}")
            ef.add_digest(rec)
        recs.append(rec)
    meta = {k: v for k, v in (("title", title), ("tags", tags), ("notes", notes)) if v is not None}
    coll = ef.new_collection(
        recs,
        kind=kind,
        labels=[lab for lab, _, _ in items],
        locators=list(locators) if locators is not None else None,
        publication=publication,
        session=session,
        events=events,
        provenance=provenance,
        sha256=sha256,
        producer=by,
        level=level,
        **meta,
    )
    if redact and (session is not None or provenance is not None):
        shell = ef.redact_collection({**coll, "members": []}, by=by)
        coll = {**shell, "members": coll["members"]}
    ef.write_collection(coll, path, members=members, by=by)
    return ef.read_collection(path, nonfinite="string")  # estrec 0.2's write returns None
