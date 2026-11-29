# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 3a: UNCTAD TRAINS (via WITS bulk download) -> Parquet, as reported.

Reads the nested zips in raw/wits_trains/ (docs/sources/baci.md item 10):
  3214160_*.zip  MFN/MFN_H<v>_<ISO3>_<year>.zip           (4,091 reporter-years)
  3214158_*.zip  AVEPref/AVEPref_H<v>_<ISO3>_<year>_U2.zip (1,576; preferential)
each holding one CSV of HS6 x (partner) rows in the reporter's own HS revision.

Writes to --out (build/baci/tariff/trains):
  mfn.parquet   nomen (Int8, 0-6 for H0-H6), reporter_iso3, reporter_n (Int16, TRAINS numeric),
                t (Int16), hs6, sum_rates, min_rate, max_rate, avg (Float64, percent), and the
                line counts n_na, n_free, n_ave, n_dutiable, n_valid, n_lines (Int32)
  pref.parquet  nomen, reporter_iso3, reporter_n, t, hs6, partner (TRAINS code: numeric country
                or group, e.g. N80), excluded (the ExcludedFrom code, null if blank), sum_rates,
                min_rate, max_rate, avg, n_lines, n_pref, n_mfn, n_na, est_code
  trains_summary.json  files, rows, reporter-years per nomenclature, rows with a null rate

Only exact duplicates are dropped here (41 MFN reporter-years come as two identical files);
groups (T5), the EU (T6) and AVE lines (T2) come in stage 4. A null avg is a line set with no
valid rate (all lines NA, e.g. specific duties without an AVE).

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/tariff_trains.py \
        --raw raw/wits_trains --out build/baci/tariff/trains --workers 6
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

KINDS = {"mfn": ("3214160_*.zip", re.compile(r"MFN/MFN_H(\d)_([A-Z0-9]{3})_(\d{4})\.zip")),
         "pref": ("3214158_*.zip", re.compile(r"AVEPref/AVEPref_H(\d)_([A-Z0-9]{3})_(\d{4})_U2\.zip"))}  # fmt: skip
MFN_COLS = {"NomenCode": "nomen", "Reporter_ISO_N": "reporter_n", "Year": "t", "ProductCode": "hs6",
            "Sum_Of_Rates": "sum_rates", "Min_Rate": "min_rate", "Max_Rate": "max_rate", "SimpleAverage": "avg",
            "Nbr_NA_Lines": "n_na", "Nbr_Free_Lines": "n_free", "Nbr_AVE_Lines": "n_ave",
            "Nbr_Dutiable_Lines": "n_dutiable", "TotalNoOfValidLines": "n_valid", "TotalNoOfLines": "n_lines"}
PREF_COLS = {"NomenCode": "nomen", "Reporter_ISO_N": "reporter_n", "Year": "t", "ProductCode": "hs6",
             "Partner": "partner", "ExcludedFrom": "excluded", "Sum_Of_Rates": "sum_rates", "Min_Rate": "min_rate",
             "Max_Rate": "max_rate", "SimpleAverage": "avg", "TotalNoOfLines": "n_lines",
             "Nbr_Pref_Lines": "n_pref", "Nbr_MFN_Lines": "n_mfn", "Nbr_NA_Lines": "n_na", "EstCode": "est_code"}
FLOATS = {"sum_rates", "min_rate", "max_rate", "avg"}
INTS = {"n_na", "n_free", "n_ave", "n_dutiable", "n_valid", "n_lines", "n_pref", "n_mfn"}


def read_one(outer: str, inner: str, kind: str, out_dir: str) -> dict:
    import polars as pl

    v, iso3, year = KINDS[kind][1].fullmatch(inner).groups()
    with zipfile.ZipFile(outer) as z:
        blob = z.read(inner)
    with zipfile.ZipFile(io.BytesIO(blob)) as zi:
        csvs = [n for n in zi.namelist() if n.upper().endswith(".CSV")]
        if len(csvs) != 1:
            raise RuntimeError(f"{inner}: {len(csvs)} CSVs")
        raw = zi.read(csvs[0])
    cols = MFN_COLS if kind == "mfn" else PREF_COLS
    df = pl.read_csv(io.BytesIO(raw), infer_schema_length=0, encoding="utf8-lossy")
    missing = set(cols) - set(df.columns)
    if missing:
        raise RuntimeError(f"{inner}: columns missing {sorted(missing)}")
    df = df.select([pl.col(c).str.strip_chars().alias(n) for c, n in cols.items()])
    df = df.with_columns(
        nomen=pl.col("nomen").str.strip_prefix("H").cast(pl.Int8),
        reporter_n=pl.col("reporter_n").cast(pl.Int16),
        t=pl.col("t").cast(pl.Int16),
        hs6=pl.col("hs6").str.zfill(6),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in FLOATS if c in df.columns],
        *[pl.col(c).cast(pl.Int32, strict=False) for c in INTS if c in df.columns],
        reporter_iso3=pl.lit(iso3),
    )
    if kind == "pref":
        df = df.with_columns(excluded=pl.when(pl.col("excluded") == "").then(None).otherwise(pl.col("excluded")))
    bad = {"nomen_mismatch": int((df["nomen"] != int(v)).sum()), "year_mismatch": int((df["t"] != int(year)).sum()),
           "avg_null": int(df["avg"].null_count())}  # fmt: skip
    p = Path(out_dir) / f"{kind}-H{v}-{iso3}-{year}.parquet"
    df.write_parquet(p)
    return {"kind": kind, "file": inner, "nomen": int(v), "iso3": iso3, "t": int(year), "rows": df.height, **bad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    import polars as pl

    t0 = time.time()
    summ = {}
    for kind, (pat, rx) in KINDS.items():
        (outer,) = sorted(a.raw.glob(pat))
        with zipfile.ZipFile(outer) as z:
            inner = sorted(n for n in z.namelist() if rx.fullmatch(n))
        parts = a.out / f"_{kind}"
        parts.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
            res = list(ex.map(read_one, [str(outer)] * len(inner), inner, [kind] * len(inner),
                              [str(parts)] * len(inner), chunksize=16))  # fmt: skip
        lf = pl.scan_parquet(str(parts / "*.parquet"))
        key = ["reporter_iso3", "t", "nomen", "hs6"] + (["partner", "excluded"] if kind == "pref" else [])
        rows_in = lf.select(pl.len()).collect().item()
        # 41 MFN reporter-years come as two files with different names and identical rows
        # (checked: no key with two different rates); keep one copy
        nrates = lf.group_by(key).agg(pl.col("avg").n_unique()).filter(pl.col("avg") > 1).select(pl.len()).collect().item()
        if nrates:
            raise RuntimeError(f"{kind}: {nrates} keys with two different rates")
        lf.unique(subset=key, keep="first", maintain_order=True).sink_parquet(a.out / f"{kind}.parquet")
        dup_rows = rows_in - pl.scan_parquet(a.out / f"{kind}.parquet").select(pl.len()).collect().item()
        for f in parts.glob("*.parquet"):
            f.unlink()
        parts.rmdir()
        r = pl.DataFrame(res)
        summ[kind] = {"files": len(res), "rows_read": int(r["rows"].sum()), "duplicate_rows_dropped": dup_rows,
                      "rows": int(r["rows"].sum()) - dup_rows, "reporters": r["iso3"].n_unique(),
                      "years": [int(r["t"].min()), int(r["t"].max())],
                      "files_per_nomen": {f"H{k}": n for k, n in r.group_by("nomen").len().sort("nomen").iter_rows()},
                      "nomen_mismatch_rows": int(r["nomen_mismatch"].sum()), "year_mismatch_rows": int(r["year_mismatch"].sum()),
                      "avg_null_rows": int(r["avg_null"].sum()),
                      "reporter_years_in_two_nomens": int(r.group_by("iso3", "t").agg(pl.col("nomen").n_unique())
                                                          .filter(pl.col("nomen") > 1).height)}  # fmt: skip
        print(kind, json.dumps(summ[kind]), f"{time.time() - t0:.0f} s", flush=True)
    (a.out / "trains_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
