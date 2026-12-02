# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 5a: the BLP local-projection sample (docs/tariff_panel_plan.md §3.5a).

Boehm, Levchenko & Pandalai-Nayar (NBER w27064, raw/papers/w27064.pdf), eq. (2.4)-(2.6), with
one lag of tariff and trade changes as pre-trend controls (their baseline, Figure 2 and Table 3
col 1). Notation: BACI i = exporter, j = importer (BLP write X_ijp for exports of p from j to
i; here the importer is j). Product = chain (tariff_chains.py): an HS6 code tracked across
editions through one-to-one links. lτ = ln(1 + applied/100), lm = ln(1 + MFN/100).

One row per (i, j, chain, t), t = 1997..2023, with positive trade in t-2 and t-1 and an
applied rate in t-2, t-1 and t:
  y<h>   lv[t+h] - lv[t-1], h = 0..10 (null without trade in t+h)
  x<h>   lτ[t+h] - lτ[t-1] (null without a rate in t+h); x0 is the impulse Δ0 ln τ
  dlv_l  lv[t-1] - lv[t-2], dlt_l lτ[t-1] - lτ[t-2]   pre-trend controls
  z      (2.5): mfnt[t] & mfnt[t-1] ? lm[t] - lm[t-1] : 0   (mfnt = applied equals MFN, outside
         the EU's internal trade)
  z_l    the same one year earlier (instrument for dlt_l)
  mfn_tt mfnt[t] & mfnt[t-1]: the MFN (treatment) side; else the control side
  major  (2.6): mfnt[t] & mfnt[t-1] and j's top-10 exporter in t-1 or t, in aggregate or in the
         HS4 (BLP's baseline drops these rows; "all data/all tariffs" keeps them)
  hs4    HS4 of the chain's code in t (the FE product level), ijc the cluster (pair x chain)
  nom_switch  the importer's TRAINS nomenclature differs between t-2, t-1 and t
  pcov_h the largest h with a TRAINS preferential file for the importer in every year t-2..t+h
         (-1 if not through t); without one every partner, FTA partners too, gets MFN
  rta_both  the pair is in an agreement (Larch's RTA database, tariff_ppml.py's rta.parquet) in
         t-1 and t
  flags  any over t-2..t: filled, within, na_lines, unknown_group, blp_drop (BLP's missing-rate
         rule, Appendix A), spec_drop (tariff_wits.py; False without it), intra_eu (t-1 or t)
Replication options (Ted 2026-12-01; docs/tariff_panel_plan.md 'The rest of the gap'):
  --rules blp  BLP's code (openICPSR 182781, d07/r01), which the default skips: mfn_b = applied
         equals MFN for every row, intra-EU rows included (d07 mfn_binding; AHS 0 there, so on MFN
         terms when the EU MFN is 0); major_b = mfn_b in t and t-1 and a major partner in t or t-1;
         major_bl = the same one year earlier (r01 instruments L.D0 ln tariff with L.iv, missing
         then); trade_t = trade in t (d07 drops cells without it, at every horizon). major is then
         major_b | major_bl | ~trade_t (blp.py's own flag kept as major_ours).
         With tariff_wits.py's panel (--tariff build/baci/tariff_w), rows with spec_drop in t-2, t-1 or t
         (non-ad-valorem duties: WITS rows with specific-duty imports, bulk-file na_lines cells)
         are dropped too ("rebuild, BLP rules", Ted 2026-12-01).
  --floor F    drop flows under F (thousand USD) everywhere, majors included: BACI V202001, BLP's
         release, lists flows of USD 1,000 and up (F = 1); V202601 keeps flows from USD 1.
  --out-name   the output directory under --tariff (default blp).
Positive trade in t is not required (only y0 needs it). A rate in t for a row with no trade in
t comes from panel/mfn and panel/pref as stage 4 builds it; where both exist, the two must agree
(checked, counted in the summary).

Writes build/baci/tariff/blp/y<t>.parquet and blp_summary.json.

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/blp.py \
        --tariff build/baci/tariff --workers 4 [--years 2005]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tariff_stage import EDITIONS, LAST_YEAR, in_force  # noqa: E402

H = range(11)
TOP = 10  # "a partner is major when it is a top-10 exporter to market i" (BLP §2.3)
FIRST = EDITIONS[0][1] + 2  # t-2 must be in the data
LAST_TARIFF = 2023  # TRAINS ends 2023
KEY = ["i", "j", "chain"]
FLAGS = ["filled", "within", "na_lines", "unknown_group", "blp_drop", "spec_drop"]


def _year(tariff: Path, s: int, floor: float = 0.0):
    """Flows of year s (v >= floor) with logs, MFN-terms indicators and flags, keyed (i, j, chain)."""
    import polars as pl

    p = pl.scan_parquet(tariff / "panel" / f"y{s}.parquet")
    if "spec_drop" not in p.collect_schema().names():  # stage 4 without tariff_wits.py
        p = p.with_columns(spec_drop=pl.lit(False))
    if floor:
        p = p.filter(pl.col("v") >= floor)
    lt = (1 + pl.col("applied") / 100).log()
    lm = (1 + pl.col("mfn") / 100).log()
    mfnt = ~pl.col("intra_eu") & ((pl.col("applied") - pl.col("mfn")).abs() < 1e-9)
    mfnb = ((pl.col("applied") - pl.col("mfn")).abs() < 1e-9).fill_null(False)  # --rules blp (intra-EU included)
    return p.select(
        "i", "j", "chain", "k", hs4=pl.col("k") // 100, lv=pl.col("v").log(), lt=lt, lm=lm,
        mfnt=mfnt, mfnb=mfnb, intra_eu="intra_eu", **{f: pl.col(f).fill_null(False) for f in FLAGS},
    )  # fmt: skip


def _majors(tariff: Path, s: int, floor: float = 0.0):
    """(i, j) and (i, j, hs4) pairs where i is one of j's top-10 exporters in s (flows v >= floor)."""
    import polars as pl

    p = pl.scan_parquet(tariff / "panel" / f"y{s}.parquet").select("i", "j", "v", hs4=pl.col("k") // 100)
    if floor:
        p = p.filter(pl.col("v") >= floor)
    # ties broken by the lower exporter code, so the top 10 is deterministic
    top = lambda by: pl.int_range(pl.len()).over(by) < TOP  # noqa: E731
    agg = (p.group_by("j", "i").agg(pl.col("v").sum()).sort(["j", "v", "i"], descending=[False, True, False])
           .filter(top("j")).select("i", "j"))  # fmt: skip
    h4 = (p.filter(pl.col("hs4").is_not_null()).group_by("j", "hs4", "i").agg(pl.col("v").sum())
          .sort(["j", "hs4", "v", "i"], descending=[False, False, True, False])
          .filter(top(["j", "hs4"])).select("i", "j", "hs4"))  # fmt: skip
    return agg.collect(), h4.collect()


def _rate_t(tariff: Path, t: int, keys, levels: bool = False):
    """Applied and MFN rate in t for (i, j, chain) keys, from panel/mfn and panel/pref (stage 4's
    rule: 0 inside the EU, else the preferential rate, else MFN). levels=True: the rates in
    percent and stage 4's flags (for tariff_ppml.py) instead of logs and the MFN-terms flag."""
    import polars as pl

    e = in_force(t)
    ch = pl.read_parquet(tariff / "chains.parquet").filter((pl.col("edition") == e) & pl.col("k").is_not_null())
    xw = pl.read_parquet(tariff / "countries.parquet")
    eu = xw.filter((pl.col("t") == t) & (pl.col("kind") == "iso") & (pl.col("code") == "EUN"))["baci"].to_list()
    m = pl.read_parquet(tariff / "panel" / "mfn" / f"y{t}.parquet")
    pr = pl.read_parquet(tariff / "panel" / "pref" / f"y{t}.parquet")
    unk = (pl.scan_parquet(tariff / "panel" / f"y{t}.parquet").filter("unknown_group")
           .select("j", "k").unique().with_columns(unk=pl.lit(True)).collect())  # fmt: skip
    x = (keys.join(ch.select("chain", "k"), on="chain")
         .join(m.select("j", "k", "mfn", mn="min_rate", mx="max_rate", n_na="n_na"), on=["j", "k"], how="left")
         .join(pr.select("j", "i", "k", "pref", pmn="min_rate", pmx="max_rate"), on=["j", "i", "k"], how="left")
         .join(unk, on=["j", "k"], how="left"))  # fmt: skip
    intra = pl.col("i").is_in(eu) & pl.col("j").is_in(eu)
    x = x.with_columns(intra_eu=intra, has_pref=pl.col("pref").is_not_null())
    x = x.with_columns(applied=pl.when("intra_eu").then(0.0).otherwise(pl.coalesce("pref", "mfn")))
    flags = dict(
        within=pl.when("intra_eu").then(False).when("has_pref").then(pl.col("pmn") != pl.col("pmx"))
        .otherwise(pl.col("mn") != pl.col("mx")).fill_null(False),
        na_lines=(pl.col("n_na") > 0).fill_null(False),
        unknown_group=(pl.col("unk").fill_null(False) & ~pl.col("has_pref")),
        blp_drop=(~pl.col("intra_eu") & ~pl.col("has_pref") & (pl.col("mfn") > 0)).fill_null(False),
    )  # fmt: skip
    x = x.with_columns(**flags)
    wf = tariff / "wits" / f"y{t}.parquet"
    if wf.exists():  # tariff_wits.py: WITS's AHS where WITS has the cell
        from tariff_wits import overlay

        x = overlay(x, pl.read_parquet(wf))
    else:
        x = x.with_columns(src_wits=pl.lit(False), spec_drop=pl.lit(False))
    flags = {f: pl.col(f) for f in [*flags, "spec_drop"]}
    if levels:
        return x.select("i", "j", "chain", "applied", "mfn", "intra_eu", "has_pref", "src_wits", hs4=pl.col("k") // 100, **flags)
    return x.select(
        "i", "j", "chain", hs4=pl.col("k") // 100,
        lt=(1 + pl.col("applied") / 100).log(), lm=(1 + pl.col("mfn") / 100).log(),
        mfnt=~pl.col("intra_eu") & ((pl.col("applied") - pl.col("mfn")).abs() < 1e-9),
        mfnb=((pl.col("applied") - pl.col("mfn")).abs() < 1e-9).fill_null(False),
        intra_eu="intra_eu", **flags,
    )  # fmt: skip


def _nomen(tariff: Path, s: int):
    """Each importer's TRAINS nomenclature (0-6) in s: the edition in force less its MFN lag."""
    import polars as pl

    m = pl.scan_parquet(tariff / "panel" / "mfn" / f"y{s}.parquet").group_by("j").agg(pl.col("lag").max())
    return m.select("j", nom=(in_force(s) - pl.col("lag")).cast(pl.Int8)).collect()


def year(t: int, tariff: str, out: str, threads: int, rules: str = "ours", floor: float = 0.0) -> dict:
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    import polars as pl

    t0 = time.time()
    tariff, out = Path(tariff), Path(out)
    s: dict = {"t": t}
    p2 = _year(tariff, t - 2, floor).filter(pl.col("chain").is_not_null() & pl.col("lt").is_not_null()).collect()
    p1 = _year(tariff, t - 1, floor).filter(pl.col("chain").is_not_null() & pl.col("lt").is_not_null()).collect()
    b = p1.join(p2.select(*KEY, "hs4", "lv", "lt", "lm", "mfnt", "mfnb", *FLAGS), on=KEY, suffix="_2")
    s["rows_t1_t2"] = b.height
    # rate in t: from the tariff files for every key, checked against the flow panel where t has trade
    r = _rate_t(tariff, t, b.select(KEY))
    p0 = _year(tariff, t, floor).filter(pl.col("chain").is_not_null()).collect()
    chk = r.join(p0.select(*KEY, lt0="lt", mfnt0="mfnt"), on=KEY)
    s["rate_t_checked"] = chk.height
    bad = (((pl.col("lt") - pl.col("lt0")).abs() > 1e-12).fill_null(False)
           | (pl.col("lt").is_null() != pl.col("lt0").is_null()) | (pl.col("mfnt") != pl.col("mfnt0")).fill_null(False))  # fmt: skip
    s["rate_t_mismatch"] = chk.filter(bad).height
    r = r.filter(pl.col("lt").is_not_null())
    b = b.join(r.rename({c: f"{c}_0" for c in r.columns if c not in KEY}), on=KEY)
    s["rows_rate_t"] = b.height

    # (2.6) major partners in t-1 and t
    keep = []
    lags = ((2, "hs4_2"), (1, "hs4"), (0, "hs4_0")) if rules == "blp" else ((1, "hs4"), (0, "hs4_0"))
    for lag, hs in lags:
        agg, h4 = _majors(tariff, t - lag, floor)
        b = (b.join(agg.with_columns(**{f"ma{lag}": pl.lit(True)}), on=["i", "j"], how="left")
             .join(h4.rename({"hs4": hs}).with_columns(**{f"mh{lag}": pl.lit(True)}), on=["i", "j", hs], how="left"))  # fmt: skip
        if lag < 2:
            keep += [f"ma{lag}", f"mh{lag}"]
    mfn2 = pl.col("mfnt_0") & pl.col("mfnt")
    b = b.with_columns(
        z=pl.when(mfn2).then(pl.col("lm_0") - pl.col("lm")).otherwise(0.0),
        z_l=pl.when(pl.col("mfnt") & pl.col("mfnt_2")).then(pl.col("lm") - pl.col("lm_2")).otherwise(0.0),
        mfn_tt=mfn2,
        major=mfn2 & pl.any_horizontal(pl.col(c).fill_null(False) for c in keep),
        dlv_l=pl.col("lv") - pl.col("lv_2"),
        dlt_l=pl.col("lt") - pl.col("lt_2"),
        x0=pl.col("lt_0") - pl.col("lt"),
        **{f: pl.col(f) | pl.col(f"{f}_2") | pl.col(f"{f}_0").fill_null(False) for f in FLAGS if f != "filled"},
        filled=pl.col("filled") | pl.col("filled_2"),
        intra_eu=pl.col("intra_eu") | pl.col("intra_eu_0"),
    )  # fmt: skip
    # the importer's TRAINS nomenclature changes between t-2 and t: rates of one HS6 then come
    # from a different set of national lines (composition, not policy)
    nm = [_nomen(tariff, u).rename({"nom": f"nom{t - u}"}) for u in (t - 2, t - 1, t)]
    for x in nm:
        b = b.join(x, on="j", how="left")
    b = b.with_columns(nom_switch=((pl.col("nom0") != pl.col("nom1")) | (pl.col("nom1") != pl.col("nom2"))).fill_null(True))
    # preferential coverage: importers with a TRAINS preferential file in a year (EUN as its members).
    # Without one, every partner (FTA partners too) gets MFN. pcov_h = the largest h such that every
    # year t-2..t+h is covered (-1: not covered through t)
    cov = {u: set(pl.scan_parquet(tariff / "panel" / "pref" / f"y{u}.parquet").select("j").unique().collect()["j"].to_list())
           if (tariff / "panel" / "pref" / f"y{u}.parquet").exists() else set() for u in range(t - 2, t + 11)}  # fmt: skip
    run = pl.lit(-3, pl.Int8)
    alive = pl.lit(True)
    for u in range(t - 2, t + 11):
        alive = alive & pl.col("j").is_in(list(cov[u]))
        run = run + alive.cast(pl.Int8)
    b = b.with_columns(pcov_h=run)
    if (tariff / "ppml" / "rta.parquet").exists():
        rt = pl.read_parquet(tariff / "ppml" / "rta.parquet").select("t", "i", "j", "rta")
        b = (b.join(rt.filter(pl.col("t") == t - 1).select("i", "j", r1="rta"), on=["i", "j"], how="left")
             .join(rt.filter(pl.col("t") == t).select("i", "j", r0="rta"), on=["i", "j"], how="left")
             .with_columns(rta_both=(pl.col("r1") == 1) & (pl.col("r0") == 1)))  # fmt: skip
    else:
        b = b.with_columns(rta_both=pl.lit(None, pl.Boolean))
    for h in H:
        th = t + h
        if th > LAST_YEAR:
            b = b.with_columns(**{f"y{h}": pl.lit(None, pl.Float64), **({} if h == 0 else {f"x{h}": pl.lit(None, pl.Float64)})})
            continue
        ph = _year(tariff, th, floor).filter(pl.col("chain").is_not_null()).select(*KEY, lvh="lv", lth="lt").collect()
        b = b.join(ph, on=KEY, how="left").with_columns(
            **{f"y{h}": pl.col("lvh") - pl.col("lv")},
            **({} if h == 0 else {f"x{h}": pl.col("lth") - pl.col("lt")}),
        ).drop("lvh", "lth")  # fmt: skip
    rule_cols = []
    if rules == "blp":
        mj = lambda lag: pl.col(f"ma{lag}").fill_null(False) | pl.col(f"mh{lag}").fill_null(False)  # noqa: E731
        b = b.with_columns(
            major_b=pl.col("mfnb_0").fill_null(False) & pl.col("mfnb") & (mj(0) | mj(1)),
            major_bl=pl.col("mfnb") & pl.col("mfnb_2") & (mj(1) | mj(2)),
            trade_t=pl.col("y0").is_not_null(),
            major_ours=pl.col("major"),
        ).with_columns(major=pl.col("major_b") | pl.col("major_bl") | ~pl.col("trade_t"))
        rule_cols = ["major_ours", "major_b", "major_bl", "trade_t"]
        # non-ad-valorem duties in t-2, t-1 or t (tariff_wits.py's spec_drop; Ted 2026-12-01)
        s["spec_drop"] = int(b["spec_drop"].sum())
        b = b.filter(~pl.col("spec_drop"))
    b = b.with_columns(
        t=pl.lit(t, pl.Int16), hs4=pl.col("hs4_0").cast(pl.Int32),
        ijc=(pl.col("i").cast(pl.Int64) * 1000 + pl.col("j")) * 100_000 + pl.col("chain"),
    )  # fmt: skip
    cols = ["t", "i", "j", "chain", "hs4", "ijc", *[f"y{h}" for h in H], "x0", *[f"x{h}" for h in H if h],
            "dlv_l", "dlt_l", "z", "z_l", "mfn_tt", "major", "intra_eu", "nom_switch", "pcov_h", "rta_both", *FLAGS, *rule_cols]  # fmt: skip
    b = b.select(cols).sort("hs4", "i", "j", "chain")
    b.write_parquet(out / f"y{t}.parquet", compression="zstd", statistics=True)
    s.update(
        rows=b.height,
        instrumented=int((b["z"] != 0).sum()),
        mfn_tt=int(b["mfn_tt"].sum()),
        major=int(b["major"].sum()),
        nom_switch_instrumented=int(b.filter(pl.col("z") != 0)["nom_switch"].sum()),
        pcov_t=int((b["pcov_h"] >= 0).sum()),
        **{f"n_y{h}": int(b[f"y{h}"].is_not_null().sum()) for h in (0, 1, 5, 10)},
        sec=round(time.time() - t0, 1),
    )  # fmt: skip
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tariff", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--rules", choices=["ours", "blp"], default="ours")
    ap.add_argument("--floor", type=float, default=0.0, help="drop flows under this (thousand USD); BLP's BACI: 1")
    ap.add_argument("--out-name", default="blp")
    a = ap.parse_args()
    out = a.tariff / a.out_name
    out.mkdir(exist_ok=True)
    summf = a.tariff / f"{a.out_name}_summary.json"
    summ = json.loads(summf.read_text()) if summf.exists() else {"years": {}}
    t0 = time.time()
    years = a.years or list(range(FIRST, LAST_TARIFF + 1))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(year, t, str(a.tariff), str(out), a.threads, a.rules, a.floor) for t in years]
        for f in as_completed(futs):
            s = f.result()
            summ["years"][str(s["t"])] = s
            summf.write_text(json.dumps(summ, indent=1))
            print(time.strftime("%H:%M:%S"), json.dumps(s), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
