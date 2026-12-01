# SPDX-License-Identifier: GPL-3.0-or-later
"""D9 for the did2s scale test: prescriber x molecule x year, with each molecule's first generic.

Design (Ted 2026-12-01, STATE.md Decisions; docs/did2s_test.md): the unit is NPI x molecule
(`generic`, the Gnrc_Name code), the treatment the year the molecule's first generic version
(a row with Brnd_Name == Gnrc_Name) appears anywhere in the full panel. A tool test of
dfeols.did2s, not a study of generic entry.

    cd /srv/dfeols && .venv/bin/python -I repo/replication/cms_partd/did2s_panel.py \\
        --panel build/cms_partd --out build/cms_partd/did2s

Reads the D9 build (build.py): panel/dy<YYYY>.parquet and R0/. Writes to --out:
  molecules.parquet       generic, first_year (any row), gen_entry (first generic-version row;
                          null if never), cohort: "staggered" (gen_entry > first_year),
                          "always" (generic from the molecule's first year), "never"
  panel/dy<YYYY>.parquet  one row per NPI x molecule x year, sorted by npi
  R0/data/part-0000.parquet  the same for the reference tier (R0 NPIs), entry years from the
                          full panel
  build.json              rows in and out per year, cohort counts

Columns: npi, year, generic, spec, state (the NPI-year's, as in the D9 panel), claims, cost,
brand_claims (claims of the molecule's brand versions, Brnd_Name != Gnrc_Name),
log_cost_per_claim, brand_share, gen_entry, D (1 from gen_entry on), rel (year - gen_entry,
binned to [-5, 5]; -1 for never-generic molecules, the reference bin).

Aggregation is per year, so no step holds more than a year's groups.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import polars as pl

c = pl.col
REL_MIN, REL_MAX = -5, 5


def molecules(panel: pl.LazyFrame) -> pl.DataFrame:
    """Each molecule's first year and first generic-version year over the full panel."""
    m = (
        panel.group_by("generic")
        .agg(
            c("year").min().alias("first_year"),
            c("year").filter(c("brand_eq_generic") == 1).min().alias("gen_entry"),
        )
        .collect(engine="streaming")
        .with_columns(
            pl.when(c("gen_entry").is_null())
            .then(pl.lit("never"))
            .when(c("gen_entry") > c("first_year"))
            .then(pl.lit("staggered"))
            .otherwise(pl.lit("always"))
            .alias("cohort")
        )
        .sort("generic")
    )
    return m


def to_molecule(lf: pl.LazyFrame, mol: pl.DataFrame) -> pl.LazyFrame:
    """NPI x drug x year rows summed to NPI x molecule x year, with the treatment."""
    out = (
        lf.group_by("npi", "generic", "year")
        .agg(
            c("spec").first(),
            c("state").first(),
            c("claims").sum(),
            c("cost").sum(),
            c("claims").filter(c("brand_eq_generic") == 0).sum().alias("brand_claims"),
        )
        .join(mol.lazy().select("generic", "gen_entry"), on="generic", how="left")
        .with_columns(
            (c("cost") / c("claims")).log().alias("log_cost_per_claim"),
            (c("brand_claims") / c("claims")).alias("brand_share"),
            (c("gen_entry").is_not_null() & (c("year") >= c("gen_entry"))).cast(pl.Int8).alias("D"),
            pl.when(c("gen_entry").is_null())
            .then(-1)
            .otherwise((c("year").cast(pl.Int32) - c("gen_entry").cast(pl.Int32)).clip(REL_MIN, REL_MAX))
            .cast(pl.Int16)
            .alias("rel"),
        )
    )
    return out.select(
        "npi", "year", "generic", "spec", "state", "claims", "cost", "brand_claims",
        "log_cost_per_claim", "brand_share", "gen_entry", "D", "rel",
    )  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("build/cms_partd"), help="the D9 build")
    ap.add_argument("--out", type=Path, default=Path("build/cms_partd/did2s"))
    ap.add_argument("--r0-only", action="store_true", help="only molecules.parquet and R0")
    a = ap.parse_args(argv)
    t0 = time.time()
    years = sorted(glob.glob(str(a.panel / "panel" / "dy*.parquet")))
    if not years:
        raise SystemExit(f"no panel/dy*.parquet under {a.panel}")
    a.out.mkdir(parents=True, exist_ok=True)
    mol = molecules(pl.scan_parquet(years))
    mol.write_parquet(a.out / "molecules.parquet")
    stats = {
        "cohorts": dict(mol.group_by("cohort").len().iter_rows()),
        "entry_years": {str(y): n for y, n in mol.filter(c("cohort") == "staggered")
                        .group_by("gen_entry").len().sort("gen_entry").iter_rows()},  # fmt: skip
        "years": {},
    }
    print(f"molecules: {stats['cohorts']} ({time.time() - t0:.0f}s)", flush=True)

    r0_files = glob.glob(str(a.panel / "R0" / "data" / "*.parquet"))
    r0_out = a.out / "R0" / "data"
    r0_out.mkdir(parents=True, exist_ok=True)
    r0 = to_molecule(pl.scan_parquet(r0_files), mol).sort("npi", "generic", "year")
    r0 = r0.collect(engine="streaming")
    r0.write_parquet(r0_out / "part-0000.parquet")
    stats["R0"] = {"rows_in": pl.scan_parquet(r0_files).select(pl.len()).collect().item(), "rows": r0.height,
                   "units": r0.select(pl.struct("npi", "generic").n_unique()).item()}  # fmt: skip
    print(f"R0: {stats['R0']} ({time.time() - t0:.0f}s)", flush=True)

    if not a.r0_only:
        pdir = a.out / "panel"
        pdir.mkdir(parents=True, exist_ok=True)
        for f in years:
            y = Path(f).stem
            lf = pl.scan_parquet(f)
            n_in = lf.select(pl.len()).collect().item()
            df = to_molecule(lf, mol).sort("npi").collect(engine="streaming")
            df.write_parquet(pdir / f"{y}.parquet")
            stats["years"][y] = {"rows_in": n_in, "rows": df.height, "treated": int(df["D"].sum())}
            print(f"{y}: {n_in:,} -> {df.height:,} ({time.time() - t0:.0f}s)", flush=True)
            del df
    stats["seconds"] = time.time() - t0
    (a.out / "build.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
