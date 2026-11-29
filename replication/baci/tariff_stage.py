# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 1: BACI trade by the HS edition in force each year -> Parquet.

Ted 2026-11-28/29 (STATE.md Decisions; docs/tariff_panel_plan.md §1, Q1 option A): year t's
trade comes from the BACI file of the HS edition in force in t, so trade and tariffs meet in
the same revision, as Boehm, Levchenko & Pandalai-Nayar do:

    H0 (HS92) 1995 | H1 (HS96) 1996-2001 | H2 (HS02) 2002-2006 | H3 (HS07) 2007-2011
    H4 (HS12) 2012-2016 | H5 (HS17) 2017-2021 | H6 (HS22) 2022-2024

Writes to --out (build/baci/tariff):

  flows/y<year>.parquet   t, i, j (Int16), k (Int32, the 6-digit code of that year's edition
                          as a number), v (thousand USD), q (tons, null where BACI leaves it
                          empty), edition (Int8, 0-6 for H0-H6); sorted by i, j, k. As
                          stage.py's HS92 files plus `edition`.
  products/H<e>.parquet   each edition's product list (k, hs6, hs2, hs4, description).
  summary.json            per year: edition, rows, products, pairs, duplicate keys, v <= 0, ...

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/tariff_stage.py \
        --raw raw/baci --out build/baci/tariff --workers 6

The robustness check (Q1 option B, one edition's file for all its years) reads the edition's
zip directly and needs no staging here.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import RELEASE  # noqa: E402

# edition number -> (BACI file tag, first year in force); in force until the next one starts
EDITIONS = {0: ("HS92", 1995), 1: ("HS96", 1996), 2: ("HS02", 2002), 3: ("HS07", 2007),
            4: ("HS12", 2012), 5: ("HS17", 2017), 6: ("HS22", 2022)}  # fmt: skip
LAST_YEAR = 2024


def in_force(year: int) -> int:
    """The HS edition in force in `year` (the newest one whose first year is <= year)."""
    return max(e for e, (_, y0) in EDITIONS.items() if y0 <= year)


def plan(raw: Path) -> dict[int, tuple[int, str, str]]:
    """year -> (edition, zip path, CSV name in the zip), checking each file is there."""
    out = {}
    for t in range(EDITIONS[0][1], LAST_YEAR + 1):
        e = in_force(t)
        tag = EDITIONS[e][0]
        z = raw / f"BACI_{tag}_{RELEASE}.zip"
        name = f"BACI_{tag}_Y{t}_{RELEASE}.csv"
        with zipfile.ZipFile(z) as zf:
            if name not in zf.namelist():
                raise FileNotFoundError(f"{name} not in {z}")
        out[t] = (e, str(z), name)
    return out


def stage_year(zpath: str, name: str, year: int, edition: int, out: str, threads: int) -> dict:
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    import polars as pl

    t0 = time.time()
    with zipfile.ZipFile(zpath) as z:
        raw = z.read(name)
    df = pl.read_csv(io.BytesIO(raw), schema={"t": pl.Int16, "i": pl.Int16, "j": pl.Int16, "k": pl.Int32,
                                              "v": pl.Float64, "q": pl.Float64},
                     null_values=["", "NA"])  # fmt: skip
    del raw
    df = df.sort(["i", "j", "k"]).with_columns(edition=pl.lit(edition, dtype=pl.Int8))
    s = df.select(
        rows=pl.len(),
        exporters=pl.col("i").n_unique(),
        importers=pl.col("j").n_unique(),
        products=pl.col("k").n_unique(),
        pairs=pl.struct("i", "j").n_unique(),
        dup_keys=pl.len() - pl.struct("i", "j", "k").n_unique(),
        v_nonpos=(pl.col("v") <= 0).sum(),
        v_null=pl.col("v").null_count(),
        q_null=pl.col("q").null_count(),
        v_total_bn=(pl.col("v").sum() / 1e6),
    ).row(0, named=True)
    s["t_mismatch"] = df.filter(pl.col("t") != year).height
    path = Path(out) / "flows" / f"y{year}.parquet"
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd", statistics=True)
    tmp.rename(path)
    s.update(year=year, edition=edition, file=Path(zpath).name, sec=round(time.time() - t0, 1))
    return s


def products(raw: Path, out: Path) -> dict:
    import polars as pl

    (out / "products").mkdir(parents=True, exist_ok=True)
    n = {}
    for e, (tag, _) in EDITIONS.items():
        with zipfile.ZipFile(raw / f"BACI_{tag}_{RELEASE}.zip") as z:
            p = pl.read_csv(io.BytesIO(z.read(f"product_codes_{tag}_{RELEASE}.csv")), infer_schema_length=0)
        p = p.select(k=pl.col("code").cast(pl.Int32, strict=False), hs6=pl.col("code").str.zfill(6),
                     description=pl.col("description"))  # fmt: skip
        p = p.with_columns(hs2=pl.col("hs6").str.slice(0, 2), hs4=pl.col("hs6").str.slice(0, 4))
        p.write_parquet(out / "products" / f"H{e}.parquet")
        n[f"H{e}"] = {"codes": p.height, "non_numeric": int(p["k"].null_count())}
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="folder with BACI_HS<xx>_V202601.zip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    (a.out / "flows").mkdir(parents=True, exist_ok=True)
    summf = a.out / "summary.json"
    summ = json.loads(summf.read_text()) if summf.exists() else {"release": RELEASE, "years": {}}
    summ["editions"] = {f"H{e}": {"file": f"BACI_{tag}_{RELEASE}.zip", "first_year": y0}
                        for e, (tag, y0) in EDITIONS.items()}  # fmt: skip
    p = plan(a.raw)
    todo = {t: v for t, v in p.items() if a.force or not (a.out / "flows" / f"y{t}.parquet").exists()}
    print(f"{len(p)} years 1995-{LAST_YEAR}; {len(todo)} to stage", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(stage_year, z, name, t, e, str(a.out), a.threads) for t, (e, z, name) in todo.items()]
        for f in as_completed(futs):
            s = f.result()
            summ["years"][str(s["year"])] = s
            summf.write_text(json.dumps(summ, indent=1))
            print(f"{time.strftime('%H:%M:%S')} {s['year']} H{s['edition']}: {s['rows']:,} rows, {s['products']} products, "
                  f"{s['pairs']:,} pairs, dup {s['dup_keys']}, v<=0 {s['v_nonpos']}, {s['sec']} s", flush=True)  # fmt: skip
    summ["products"] = products(a.raw, a.out)
    ys = summ["years"]
    summ["total_rows"] = sum(v["rows"] for v in ys.values())
    keys = ("dup_keys", "v_nonpos", "v_null", "t_mismatch")
    summ["problems"] = {y: {k: v[k] for k in keys if v[k]} for y, v in ys.items() if any(v[k] for k in keys)}
    summf.write_text(json.dumps(summ, indent=1))
    print(f"done in {time.time() - t0:.0f} s: {summ['total_rows']:,} rows over {len(ys)} years; "
          f"problems: {summ['problems'] or 'none'}; products {summ['products']}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
