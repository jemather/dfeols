# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 4w: stage 4's panel with WITS's effectively applied rate where WITS has
the cell (docs/tariff_panel_plan.md; Ted 2026-12-01: "sure, why not refresh it").

The TRAINS bulk files lack the preferential file for many importer-years (2,391 in 1995-2023), and
there every partner, FTA partners too, falls back to MFN. WITS's Tariff and Trade Analysis AHS
(docs/sources/baci.md item 28; Parquet from scripts/wits_ahs_parquet.py) has the preferences: one
row per (reporter, partner, HS6 in the reporter's nomenclature, tariff year), only where the trade
year has imports. Its rate replaces stage 4's applied rate on those cells; elsewhere stage 4's stays.
MFN is stage 4's throughout.

WITS cells, as scripts/blp_trains_compare.py reads BLP's 2020 extract of the same query (their
d02): partners World (000), NA and 490 (Other Asia, nes) dropped; reporter = importer j, partner =
exporter i, through countries.parquet (kind num; EUN 918 expanded to the members of its year);
(NativeNomen, Product) to a chain through chains.parquet. Where an EU member's own report and EUN's
give the same (i, j, chain), EUN wins (d02). Intra-EU rows keep stage 4's applied 0.

Columns added to the panel:
  src_wits   the cell is in WITS (not intra-EU); applied is WITS's AHS where that is not null
  spec_drop  BLP's rule for non-ad-valorem duties (Ted 2026-12-01): a WITS cell with specific-duty
             imports or non-ad-valorem lines (the same cells in WITS but for ~40 a year), or WITS's
             AHS null; a bulk-file cell with na_lines. blp.py --rules blp drops rows with it in
             t-2, t-1 or t ("rebuild, BLP rules"); the default rules keep them ("relaxed")
On WITS cells unknown_group and blp_drop are cleared (WITS gives the rate).

Writes <out>/wits/y<t>.parquet (the cells), <out>/panel/y<t>.parquet and <out>/wits_summary.json; every
other stage 4 input (chains, countries, panel/mfn, panel/pref, ppml/rta.parquet) is linked.
blp._rate_t reads <out>/wits too, so rows without trade in t get the same rate.

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/tariff_wits.py \\
        --tariff build/baci/tariff --ahs build/wits_trains/ahs --out build/baci/tariff_w
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import polars as pl

NOMEN = {"H0": 0, "HS": 0, "H1": 1, "H2": 2, "H3": 3, "H4": 4, "H5": 5, "H6": 6}
EU_NUM = 918
KEY = ["i", "j", "chain"]
LINKS = ("chains.parquet", "countries.parquet", "panel/mfn", "panel/pref", "ppml/rta.parquet")


def cells(ahs: Path, tariff: Path, t: int) -> pl.DataFrame:
    """WITS's AHS cells of tariff year t keyed (i, j, chain): ahs (null where WITS has none), spec_drop."""
    key = ["Reporter", "Partner", "Product", "NativeNomen"]
    d = (pl.scan_parquet(ahs / f"y{t}.parquet")
         .filter(pl.col("DutyType") == "AHS", ~pl.col("Reporter").is_in(["NA"]), ~pl.col("Partner").is_in(["000", "NA", "490"]))
         .select(*key, ahs="SimpleAverage", spec="SpecificDutyImportsin1000USD", n_na="NbrofNALines")
         .unique(key, keep="first").collect(engine="streaming"))  # fmt: skip
    cmap = pl.read_parquet(tariff / "countries.parquet").filter((pl.col("t") == t) & (pl.col("kind") == "num"))
    chains = pl.read_parquet(tariff / "chains.parquet").filter(pl.col("k").is_not_null())
    d = d.with_columns(rep=pl.col("Reporter").cast(pl.Int32, strict=False), par=pl.col("Partner").cast(pl.Int32, strict=False),
                       edition=pl.col("NativeNomen").replace_strict(NOMEN, default=None, return_dtype=pl.Int8),
                       k=pl.col("Product").cast(pl.Int32, strict=False))  # fmt: skip
    cj = cmap.select(rep=pl.col("code").cast(pl.Int32, strict=False), j="baci").drop_nulls()
    ci = cmap.select(par=pl.col("code").cast(pl.Int32, strict=False), i="baci").drop_nulls()
    d = (d.join(cj, on="rep").join(ci, on="par").filter(pl.col("i") != pl.col("j"))
         .join(chains.select("edition", "k", "chain"), on=["edition", "k"]))  # fmt: skip
    d = d.with_columns(eun=pl.col("rep") == EU_NUM).sort("eun", descending=True).unique(KEY, keep="first")
    spec_drop = (pl.col("spec").fill_null(0) > 0) | (pl.col("n_na").fill_null(0) > 0) | pl.col("ahs").is_null()
    return d.select(*KEY, "ahs", spec_drop=spec_drop, eun="eun").sort(KEY)


def overlay(x: pl.DataFrame, w: pl.DataFrame) -> pl.DataFrame:
    """Stage 4 rows (applied, intra_eu, na_lines, unknown_group, blp_drop) with WITS cells w applied."""
    x = x.join(w.select(*KEY, w_ahs="ahs", w_drop="spec_drop"), on=KEY, how="left")
    src = ~pl.col("intra_eu").fill_null(False) & pl.col("w_drop").is_not_null()
    rate = src & pl.col("w_ahs").is_not_null()
    return x.with_columns(src_wits=src).with_columns(
        applied=pl.when(rate).then(pl.col("w_ahs")).otherwise(pl.col("applied")),
        spec_drop=pl.when(src).then(pl.col("w_drop")).otherwise(~pl.col("intra_eu").fill_null(False) & pl.col("na_lines").fill_null(False)),
        unknown_group=pl.col("unknown_group") & ~rate,
        blp_drop=pl.col("blp_drop") & ~rate,
    ).drop("w_ahs", "w_drop")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tariff", type=Path, default=Path("build/baci/tariff"))
    ap.add_argument("--ahs", type=Path, default=Path("build/wits_trains/ahs"))
    ap.add_argument("--out", type=Path, default=Path("build/baci/tariff_w"))
    ap.add_argument("--years", type=int, nargs="*")
    a = ap.parse_args()
    for sub in ("wits", "panel", "ppml"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    for src in LINKS:
        if (a.tariff / src).exists() and not (a.out / src).exists():
            os.symlink((a.tariff / src).resolve(), a.out / src)
    sf = a.out / "wits_summary.json"
    summ = json.loads(sf.read_text()) if sf.exists() else {}
    years = a.years or sorted(int(f.stem[1:]) for f in (a.tariff / "panel").glob("y*.parquet"))
    for t in years:
        p = pl.read_parquet(a.tariff / "panel" / f"y{t}.parquet")
        w = cells(a.ahs, a.tariff, t) if (a.ahs / f"y{t}.parquet").exists() else pl.DataFrame(
            schema={"i": pl.Int16, "j": pl.Int16, "chain": pl.Int32, "ahs": pl.Float64, "spec_drop": pl.Boolean, "eun": pl.Boolean})
        w = w.with_columns(pl.col("i").cast(pl.Int16), pl.col("j").cast(pl.Int16), pl.col("chain").cast(pl.Int32))
        w.write_parquet(a.out / "wits" / f"y{t}.parquet", compression="zstd", statistics=True)
        q = overlay(p, w)
        q.write_parquet(a.out / "panel" / f"y{t}.parquet", compression="zstd", statistics=True)
        old, new = p["applied"], q["applied"]
        ne = ~q["intra_eu"].fill_null(False)
        summ[str(t)] = s = {
            "rows": q.height, "wits_cells": w.height, "src_wits": int(q["src_wits"].sum()),
            "src_wits_v": round(float(q.filter("src_wits")["v"].sum() / q.filter(ne)["v"].sum()), 4),
            "rate_changed": int(((old - new).abs() > 1e-9).fill_null(False).sum()),
            "mfn_to_pref": int((((old - q["mfn"]).abs() < 1e-9) & (new < q["mfn"] - 1e-9)).fill_null(False).sum()),
            "pref_to_mfn": int((((new - q["mfn"]).abs() < 1e-9) & (old < q["mfn"] - 1e-9)).fill_null(False).sum()),
            "rate_gained": int((old.is_null() & new.is_not_null()).sum()),
            "spec_drop": int(q["spec_drop"].sum()),
        }  # fmt: skip
        print(t, json.dumps(s), flush=True)
        sf.write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
