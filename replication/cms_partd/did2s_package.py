# SPDX-License-Identifier: GPL-3.0-or-later
"""Package the did2s panel (did2s_panel.py output) as outbox/cms_partd_did2s_v1 (CLAUDE.md layout).

    cd /srv/dfeols && .venv/bin/python -I repo/replication/cms_partd/did2s_package.py \\
        --build build/cms_partd/did2s --reference tmp/did2s_partd_local/r0/reference.json \\
        --out outbox/cms_partd_did2s_v1 --commit <sha>

Writes data/part-NNNN.parquet (contiguous NPI ranges, sorted by npi), ref/data/ (the R0 tier),
ref/reference.json (the local dfeols did2s fits, scripts/did2s_partd_local.py r0), molecules.parquet
and README.md. The manifest is written afterwards by the shell command in CLAUDE.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outbox_tools as ot

FES = {
    "npi^generic": ["npi", "generic"],
    "npi": ["npi"],
    "generic": ["generic"],
    "year": ["year"],
    "spec^state^year": ["spec", "state", "year"],
}
NOTES = {
    "npi": "Prscrbr_NPI; partition key",
    "year": "data year 2013-2024",
    "generic": "molecule: code of Gnrc_Name (cms_partd_v1 lookups/drugs.parquet); cluster",
    "spec": "the NPI-year's specialty code (cms_partd_v1 lookups/specialties.parquet)",
    "state": "the NPI-year's state code (cms_partd_v1 lookups/states.parquet)",
    "claims": "Tot_Clms summed over the molecule's drugs (each drug >= 11)",
    "cost": "Tot_Drug_Cst summed, $",
    "brand_claims": "claims of the molecule's brand versions (Brnd_Name != Gnrc_Name)",
    "log_cost_per_claim": "ln(cost / claims): the outcome",
    "brand_share": "brand_claims / claims: second outcome",
    "gen_entry": "year the molecule's first generic version appears in the full panel; null if never",
    "D": "1 from gen_entry on (treatment)",
    "rel": "year - gen_entry binned to [-5, 5]; -1 for never-generic molecules (reference bin)",
}
SPECS = {
    "S1": ("~ 0 | npi^generic + year", "~ D"),
    "S2": ("~ 0 | npi^generic + year", "~ i(rel, ref=-1)"),
    "S3": ("~ 0 | npi^generic + spec^state^year", "~ D"),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, default=Path("build/cms_partd/did2s"))
    ap.add_argument("--reference", type=Path, required=True, help="scripts/did2s_partd_local.py r0 output")
    ap.add_argument("--out", type=Path, default=Path("outbox/cms_partd_did2s_v1"))
    ap.add_argument("--commit", required=True, help="dfeols repo commit of the build code")
    ap.add_argument("--parts", type=int, default=6)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; packages are never changed after creation (build _v2)")
    info = json.loads((a.build / "build.json").read_text())
    ref = json.loads(a.reference.read_text())
    if ref.get("tier") != "r0" or ref.get("rows") != info["R0"]["rows"]:
        raise SystemExit(f"{a.reference}: not the r0 reference of this build")

    panel = sorted((a.build / "panel").glob("dy*.parquet"))
    lf = pl.scan_parquet(panel)
    tmp = a.out.with_name(a.out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    parts = ot.write_parts(lf, "npi", tmp, a.parts)
    files = [tmp / p["file"] for p in parts]
    levels = ot.level_counts_parts(files, FES, within={"npi", "npi^generic"})
    total = sum(p["rows"] for p in parts)
    want = sum(v["rows"] for v in info["years"].values())
    if total != want:
        raise SystemExit(f"parts hold {total} rows, build {want}")
    treated = sum(v["treated"] for v in info["years"].values())

    (tmp / "ref" / "data").mkdir(parents=True)
    shutil.copy2(a.build / "R0" / "data" / "part-0000.parquet", tmp / "ref" / "data" / "part-0000.parquet")
    ot.dump_json(tmp / "ref" / "reference.json", {**ref, "build": info["R0"]})
    ref_levels = ot.level_counts(pl.scan_parquet(tmp / "ref" / "data" / "*.parquet"), FES)
    shutil.copy2(a.build / "molecules.parquet", tmp / "molecules.parquet")

    pt = "\n".join(
        f"| {p['file']} | {p['rows']:,} | {p['npi_min']}..{p['npi_max']} | {p['bytes'] / 1e9:.2f} GB |"
        for p in parts
    )
    lv = "\n".join(f"| {k} | {levels[k]:,} | {ref_levels[k]:,} |" for k in FES)
    co = info["cohorts"]
    ey = ", ".join(f"{y} {n}" for y, n in info["entry_years"].items())
    rr = ref["runs"]
    rf = "\n".join(
        f"| {k} | `{y}` | {SPECS[k.split('_')[0]][1]} | {v['path']} | {v['N']:,} | {v['n_not_identified']:,} | "
        f"{v['G']:,} | {v['b'][0]:.10f} | {v['se'][0]:.10f} |"
        for k, v in rr.items()
        for y in [k.split("_", 1)[1]]
    )
    readme = f"""# cms_partd_did2s_v1

CMS Part D (cms_partd_v1) summed to prescriber (NPI) x molecule x year, with each molecule's
first generic version as a staggered treatment. {total:,} rows in {len(parts)} parts. A test of
`dfeols.did2s` (Gardner two-stage DiD) at scale, not a study of generic entry
(docs/did2s_test.md on valiant; Ted 2026-12-01).

- **Source:** cms_partd_v1 (data.cms.gov "Medicare Part D Prescribers - by Provider and Drug",
  2013-2024; US government works). Its sample rules apply
- **Build:** `repo/replication/cms_partd/did2s_panel.py` and `did2s_package.py`
  (jemather/dfeols `{a.commit}`)
- **Unit:** NPI x molecule (`npi^generic`); claims, cost and brand claims summed over the
  molecule's drugs. spec and state are the NPI-year's
- **Treatment:** `D = 1` from `gen_entry`, the first year any NPI in the full panel has a row
  for the molecule's generic version (`Brnd_Name == Gnrc_Name`). Molecules
  (`molecules.parquet`): {co['staggered']:,} staggered ({ey}), {co['never']:,} never,
  {co['always']:,} always (generic from the molecule's first year)
- **Treated rows:** {treated:,} of {total:,}. Always-treated molecules are kept on purpose
  (Ted 2026-12-01): their units have no untreated year, so did2s drops and counts them as not
  identified, the path this test exercises
- **Caveats:** a brand sold under its generic name looks like a generic; a drug appears only
  when an NPI has 11+ claims, so "first appears" mixes entry with uptake. Fine for a tool test

## Specs (Ted 2026-12-01)

`dfeols.did2s(ds, y, first_stage, second_stage, "D", "generic", unit="npi^generic")`, partition
`npi`, cluster `generic` (molecule, crosses the partition), y = `log_cost_per_claim` (and
`brand_share` on S1).

| Spec | First stage | Second stage | Path | Tests |
|---|---|---|---|---|
| S1 | `~ 0 \\| npi^generic + year` | `~ D` | sparse | unit local, year crossing |
| S2 | `~ 0 \\| npi^generic + year` | `~ i(rel, ref=-1)` | sparse | event study, 10 terms |
| S3 | `~ 0 \\| npi^generic + spec^state^year` | `~ D` | CG | 57,713 crossing levels; disconnected stage-1 FE components (rows across them are dropped and counted) |

## Parts

Contiguous NPI ranges, sorted by npi within a part.

| File | Rows | NPI range | Size |
|---|---:|---|---:|
{pt}

## Reference tier (`ref/`)

`ref/data/part-0000.parquet`: the cms_partd_v1 ref NPIs (2%), {info['R0']['rows']:,} rows,
same columns, entry years from the full panel. `ref/reference.json`: local dfeols did2s fits
(dfeols {ref['dfeols']} at `{a.commit}`, did2s defaults: stage-1 singletons kept, as R's did2s;
equal to R did2s 1.2.1 on the 0.004% tier; checked on subsets against the exact dense
two-stage computation at
1e-8 and sparse vs CG at 1e-8, scripts/did2s_partd_local.py on valiant). First coefficient,
GMM SE:

| Run | y | Second stage | Path | N | Not identified | G | b | SE |
|---|---|---|---|---:|---:|---:|---:|---:|
{rf}

## Schema

{ot.schema_table(pl.scan_parquet(files[0]), NOTES)}

## FE / cluster levels

| FE | Full | ref |
|---|---:|---:|
{lv}
"""
    (tmp / "README.md").write_text(readme)
    tmp.rename(a.out)
    print(readme)


if __name__ == "__main__":
    main()
