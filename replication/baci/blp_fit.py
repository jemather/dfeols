# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 stage 6: BLP's horizon-h trade elasticities on the stage 5a sample (blp.py), with dfeols.

Baseline (BLP eq. 2.4 with the instrument 2.5 and the sample rule 2.6; Figure 2 blue, Table 3
col 1): for h = 0..10

    y<h> ~ dlv_l | i^hs4^t + j^hs4^t + i^j^hs4 | x<h> + dlt_l ~ z + z_l,   major == 0

2SLS, CRV1 by pair x product (ijc). "alltar" (Figure 2 red, all data / all tariffs 2SLS): every
row, x<h> instrumented by the impulse x0, the lagged tariff change exogenous:

    y<h> ~ dlv_l + dlt_l | FE | x<h> ~ x0

Checks on the baseline (agreed rules flagged in stage 4 and 5a): drop cells with lines left out
of the TRAINS average (na_lines, the strict analogue of BLP's no-specific-duty rule), drop
filled pair-years, drop BLP's missing-rate cells (blp_drop, Appendix A), drop within-HS6
variation (within, BLP's T7 robustness check), drop rows where the importer's TRAINS
nomenclature changes between t-2 and t (nom_switch: the HS6 average then comes from other
national lines), and both of the last two; keep importer-years with a
TRAINS preferential file in every year t-2..t+h (pref_cov: without one, FTA partners count as
MFN), drop MFN-terms rows of pairs in an agreement (no_rta_mfn, Larch), and both.

Window: t+h <= --last (2018 for BLP's 1995-2018). Partition hs4: every FE and the cluster are
nested in it, so each shard is solved on its own.

--fe-level chain (D13 B1(a), Ted 2026-12-04): the FEs at HS6 (the product chain) instead of BLP's
HS4, i^chain^t + j^chain^t + i^j^chain, partition chain (27 chains change HS4 across editions, so
i^j^chain is not nested in hs4). The cluster ijc (pair x chain) is nested in either.

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/blp_fit.py \
        --data 'build/baci/tariff/blp/*.parquet' --work build/baci/tariff/blp_fit \
        --out build/baci/tariff/blp_fit.json --workers 6 [--h 1 10] [--specs base alltar]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import dfeols


def fes(level: str = "hs4") -> list[str]:
    return [f"i^{level}^t", f"j^{level}^t", f"i^j^{level}"]


FES = fes()
FE = " + ".join(FES)
# BLP Figure 2 (and Table 3 col 1 for h = 0, 1, 3, 5, 7, 10)
BLP = {"base": [-0.26, -0.76, -0.85, -1.02, -1.02, -1.24, -1.30, -2.06, -1.90, -1.93, -2.12],
       "alltar": [-0.20, -0.46, -0.48, -0.51, -0.68, -0.67, -0.75, -0.77, -0.63, -0.69, -0.62]}  # fmt: skip
BLP_SE = {0: 0.07, 1: 0.11, 3: 0.15, 5: 0.19, 7: 0.23, 10: 0.32}
BLP_N = {0: 31.7, 1: 26.2, 3: 20.8, 5: 16.7, 7: 13.2, 10: 8.3}  # millions
CHECKS = {"no_na_lines": "na_lines == 0", "no_filled": "filled == 0", "no_blp_drop": "blp_drop == 0",
          "no_within": "within == 0", "no_switch": "nom_switch == 0",
          "no_switch_within": "nom_switch == 0 & within == 0",
          "pref_cov": "pcov_h >= {h}", "no_rta_mfn": "!(mfn_tt == 1 & rta_both == 1)",
          "pref_cov_no_rta_mfn": "pcov_h >= {h} & !(mfn_tt == 1 & rta_both == 1)"}  # fmt: skip


def _js(o):
    try:
        return o.tolist()
    except AttributeError:
        return str(o)


def spec(name: str, h: int, last: int, extra: str | None = None, level: str = "hs4") -> tuple[str, str]:
    f, sub = _spec(name, h, last, " + ".join(fes(level)))
    return f, (f"{sub} & ({extra})" if extra else sub)


def _spec(name: str, h: int, last: int, fe: str = FE) -> tuple[str, str]:
    win = f"t <= {last - h}"
    if name == "alltar":
        # at h = 0 the impulse instruments itself: OLS
        f0 = f"y0 ~ x0 + dlv_l + dlt_l | {fe}"
        return (f0 if h == 0 else f"y{h} ~ dlv_l + dlt_l | {fe} | x{h} ~ x0"), win
    sub = f"major == 0 & {win}"
    if name in CHECKS:
        sub += " & " + CHECKS[name].format(h=h)
    return f"y{h} ~ dlv_l | {fe} | x{h} + dlt_l ~ z + z_l", sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--last", type=int, default=2018)
    ap.add_argument("--h", type=int, nargs="*", default=list(range(11)))
    ap.add_argument("--specs", nargs="*", default=["base", "alltar"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--memory", default="12GB")
    ap.add_argument("--reprep", action="store_true")
    ap.add_argument("--subset", help="an extra row condition, ANDed to every spec's")
    ap.add_argument("--tag", default="", help="suffix for the fit names (with --subset)")
    ap.add_argument("--fe-level", default="hs4", choices=["hs4", "chain"], help="FE product level")
    a = ap.parse_args()
    level = a.fe_level
    out = json.loads(a.out.read_text()) if a.out.exists() else {"fits": {}}
    fe = " + ".join(fes(level))
    out.update(dfeols_version=dfeols.__version__, data=a.data, last=a.last, fe=fe, cluster="ijc")
    out["partition"] = level
    ex = dfeols.executor("local", cores=a.cores, max_workers=a.workers, min_workers=a.workers, memory=a.memory)
    shards = a.work / "shards"
    t0 = time.time()
    if a.reprep or not (shards / "dfeols_meta.json").exists():
        ds = dfeols.prep(a.data, shard_dir=shards, partition=level, fixed_effects=fes(level), clusters=["ijc"],
                         target_rows=2_000_000, overwrite=True)  # fmt: skip
        print(f"prep {time.time() - t0:.0f} s", flush=True)
    else:
        ds = dfeols.Dataset.open(str(shards))
    for name in a.specs:
        for h in a.h:
            f, sub = spec(name, h, a.last, a.subset, level)
            t1 = time.time()
            r = dfeols.fit(ds, f, cluster="ijc", subset=sub, executor=ex, workdir=str(a.work / "runs" / f"{name}{a.tag}_h{h}"),
                           label=f"blp {name}{a.tag} h={h}")  # fmt: skip
            tb = r.tidy()
            b, se = float(tb.loc[f"x{h}", "Estimate"]), float(tb.loc[f"x{h}", "Std. Error"])
            rec = {"formula": f, "subset": sub, "b": b, "se": se, "n": int(r.N), "n_dropped": int(r.N_dropped),
                   "clusters": r.G, "fe_levels": dict(zip(r.fe, map(int, r.fe_levels))),
                   "coef": {k: float(v) for k, v in tb["Estimate"].items()},
                   "se_all": {k: float(v) for k, v in tb["Std. Error"].items()},
                   "blp_b": BLP["alltar" if name == "alltar" else "base"][h],
                   "blp_se": BLP_SE.get(h) if name == "base" else None,
                   "blp_n_m": BLP_N.get(h) if name == "base" else None,
                   "first_stage": json.loads(json.dumps(r.iv.get("first_stage"), default=_js)),
                   "fit_sec": round(r.seconds, 1), "sec": round(time.time() - t1, 1)}  # fmt: skip
            out["fits"][f"{name}{a.tag}_h{h}"] = rec
            a.out.write_text(json.dumps(out, indent=1))
            print(time.strftime("%H:%M:%S"), f"{name} h={h}: b {b:.4f} ({se:.4f}) N {rec['n']:,} "
                  f"[BLP {rec['blp_b']}] {rec['sec']} s", flush=True)  # fmt: skip
    ex.close() if hasattr(ex, "close") else None


if __name__ == "__main__":
    main()
