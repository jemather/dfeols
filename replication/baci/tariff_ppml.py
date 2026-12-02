# SPDX-License-Identifier: GPL-3.0-or-later
"""D13 tariff panel, stage 5b: the PPML panel with tariffs, keyed on product chains
(docs/tariff_panel_plan.md §3.5b; Ted 2026-11-29 Q6: a new dataset, baci_byz_v1 unchanged).

Rows exporter i x importer j x chain c x year t, 1995-2024, as byz.py but with product = chain
(tariff_chains.py) and trade from the edition in force (stage 4's flows, filled pair-years
included): every positive flow, plus the zero cells a PPML fit with i^c^t, j^c^t and i^j^c FEs
can use (the pair-chain trades in some year, i exports c in t, j imports c in t).

Tariffs on every cell, zeros included, by stage 4's rule (blp._rate_t: 0 inside the EU, else
the lowest preferential rate, else MFN); none in 2024 (TRAINS ends 2023). Agreement dummies
from Larch's RTA database as byz.py (null for BACI 697 and 711, which it lacks; byz.py drops
them, here they stay because 711 has South Africa's tariff).

Columns: t, i, j (Int16), chain (Int32), k (Int32, the chain's code in t's edition), hs4,
pair (i * 1000 + j), v (0 for a zero), lv, pos, applied, mfn (percent), lt = ln(1 + applied/100),
flags intra_eu, has_pref, within, na_lines, unknown_group, blp_drop, src_wits and spec_drop
(tariff_wits.py's panel, --tariff build/baci/tariff_w: the rate is WITS's AHS; non-ad-valorem
duties; both False on stage 4's), filled, pref_file (the
importer has a TRAINS preferential file in t; without one every partner, FTA partners too, gets
MFN), and RTA_COLS.

Parts: contiguous chain ranges, sorted chain, i, j, t; ref/data = chains with
(chain * 2654435761) mod 2^32 mod 50 == 0 (an exact sub-model: every FE contains the chain).

    cd /srv/dfeols && .venv/bin/python -I repo/replication/baci/tariff_ppml.py \
        --tariff build/baci/tariff --stage build/baci/hs92 \
        --rta raw/rta_larch/rta_20260111_csv.zip --out outbox/baci_tariff_v1 --workers 3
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
from blp import _rate_t  # noqa: E402
from byz import RTA_COLS, rta_table  # noqa: E402
from tariff_stage import EDITIONS, LAST_YEAR  # noqa: E402

YEARS = range(EDITIONS[0][1], LAST_YEAR + 1)
LAST_TARIFF = 2023
TARGET_PART_BYTES = 0.9e9
KEY = ["i", "j", "chain"]
FLAGS = ["intra_eu", "has_pref", "within", "na_lines", "unknown_group", "blp_drop", "src_wits", "spec_drop"]


def r0_expr():
    import polars as pl

    return ((pl.col("chain").cast(pl.UInt64) * 2654435761) % (1 << 32)) % 50 == 0


def year(t: int, tariff: str, rta_path: str, work: str, threads: int) -> dict:
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    import polars as pl

    t0 = time.time()
    tariff, work = Path(tariff), Path(work)
    ijc = pl.read_parquet(work / "ijc.parquet")
    fy = pl.scan_parquet(tariff / "panel" / f"y{t}.parquet").filter(pl.col("chain").is_not_null())
    have = fy.collect_schema().names()
    fy = fy.with_columns(**{f: pl.lit(False) for f in ("src_wits", "spec_drop") if f not in have})  # stage 4 without tariff_wits.py
    fy = fy.select(*KEY, "v", "q", "filled", "applied", "mfn", *FLAGS).collect()
    cells = (ijc.join(fy.select("i", "chain").unique(), on=["i", "chain"], how="semi")
             .join(fy.select("j", "chain").unique(), on=["j", "chain"], how="semi"))  # fmt: skip
    d = cells.join(fy, on=KEY, how="left")
    if t <= LAST_TARIFF:
        zero = d.filter(pl.col("v").is_null()).select(KEY)
        r = _rate_t(tariff, t, zero, levels=True)
        d = d.join(r, on=KEY, how="left", suffix="_z").with_columns(
            **{c: pl.coalesce(c, f"{c}_z") for c in ["applied", "mfn", *FLAGS]}
        ).drop([f"{c}_z" for c in ["applied", "mfn", *FLAGS]] + ["hs4"])  # fmt: skip
    ch = pl.read_parquet(tariff / "chains.parquet").filter(pl.col("k").is_not_null())
    from tariff_stage import in_force

    ch = ch.filter(pl.col("edition") == in_force(t)).select("chain", "k")
    rta = pl.read_parquet(work / "rta.parquet").filter(pl.col("t") == t).drop("t")
    d = d.join(ch, on="chain", how="left").join(rta, on=["i", "j"], how="left")
    pf = tariff / "panel" / "pref" / f"y{t}.parquet"
    cov = pl.read_parquet(pf, columns=["j"])["j"].unique().to_list() if t <= LAST_TARIFF and pf.exists() else []
    d = d.with_columns(
        t=pl.lit(t, pl.Int16), hs4=(pl.col("k") // 100).cast(pl.Int32),
        pair=pl.col("i").cast(pl.Int32) * 1000 + pl.col("j").cast(pl.Int32),
        v=pl.col("v").fill_null(0.0), pos=pl.col("v").is_not_null().cast(pl.Int8),
        filled=pl.col("filled").fill_null(False),
        lt=(1 + pl.col("applied") / 100).log(),
        pref_file=pl.col("j").is_in(cov),
    ).with_columns(lv=pl.when(pl.col("v") > 0).then(pl.col("v").log()))  # fmt: skip
    cols = ["t", "i", "j", "chain", "k", "hs4", "pair", "v", "lv", "q", "pos", "applied", "mfn", "lt",
            *FLAGS, "filled", "pref_file", *RTA_COLS]  # fmt: skip
    d = d.select(cols).sort("chain", "i", "j")
    assert d.height == cells.height and int(d["pos"].sum()) == fy.height, t
    d.write_parquet(work / "rect" / f"y{t}.parquet", compression="zstd", statistics=True)
    pos = d.filter(pl.col("pos") == 1)
    s = {"t": t, "rows": d.height, "positive": pos.height,
         "pct_rows_tariff": round(100 * d["lt"].is_not_null().mean(), 2),
         "pct_zero_rows_tariff": round(100 * d.filter(pl.col("pos") == 0)["lt"].is_not_null().mean(), 2),
         "pct_v_tariff": round(100 * pos.filter(pl.col("lt").is_not_null())["v"].sum() / pos["v"].sum(), 2),
         "rta_null_rows": int(d["rta"].null_count()),
         "pct_v_pref_file": round(100 * pos.filter("pref_file")["v"].sum() / pos["v"].sum(), 2), "sec": round(time.time() - t0, 1)}  # fmt: skip
    (work / "rect" / f"y{t}.json").write_text(json.dumps(s))
    return s


def package(work: Path, out: Path) -> list[dict]:
    import polars as pl

    rect = pl.scan_parquet(work / "rect" / "*.parquet")
    by_c = rect.group_by("chain").agg(rows=pl.len()).sort("chain").collect(engine="streaming")
    total = by_c["rows"].sum()
    probe = work / "rect" / "y2010.parquet"
    bpr = probe.stat().st_size / pl.scan_parquet(probe).select(pl.len()).collect().item()
    nparts = max(1, round(total * bpr / TARGET_PART_BYTES))
    target = total / nparts
    cum = by_c["rows"].cum_sum()
    bounds, lo = [], by_c["chain"][0]
    for n in range(1, nparts):
        idx = int((cum >= n * target).arg_max())
        bounds.append((lo, by_c["chain"][idx]))
        lo = by_c["chain"][idx + 1]
    bounds.append((lo, by_c["chain"][-1]))
    (out / "data").mkdir(parents=True, exist_ok=True)
    parts = []
    for n, (a, b) in enumerate(bounds):
        f = out / "data" / f"part-{n:04d}.parquet"
        t0 = time.time()
        d = rect.filter(pl.col("chain").is_between(a, b)).collect(engine="streaming").sort("chain", "i", "j", "t")
        d.write_parquet(f, compression="zstd", statistics=True, row_group_size=1 << 20)
        parts.append({"file": f"data/{f.name}", "rows": d.height, "positive": int(d["pos"].sum()),
                      "chain": [int(a), int(b)], "chains": d["chain"].n_unique(), "bytes": f.stat().st_size})  # fmt: skip
        print(f"{time.strftime('%H:%M:%S')} {f.name}: {d.height:,} rows, chains {a}-{b}, "
              f"{f.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        del d
    ref = out / "ref" / "data"
    ref.mkdir(parents=True, exist_ok=True)
    r0 = rect.filter(r0_expr()).collect(engine="streaming").sort("chain", "i", "j", "t")
    r0.write_parquet(ref / "part-0000.parquet", compression="zstd", statistics=True)
    print(f"R0: {r0.height:,} rows, {r0['chain'].n_unique()} chains, {int(r0['pos'].sum()):,} positive", flush=True)
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tariff", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True, help="build/baci/hs92 (countries.parquet for the RTA join)")
    ap.add_argument("--rta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--rect-only", action="store_true")
    a = ap.parse_args()
    import polars as pl

    work = a.tariff / "ppml"
    (work / "rect").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if (work / "rta.parquet").is_symlink():  # tariff_wits.py links stage 4's; write our own, not through it
        (work / "rta.parquet").unlink()
    rta_table(a.rta, pl.read_parquet(a.stage / "countries.parquet")).write_parquet(work / "rta.parquet")
    allf = pl.scan_parquet(str(a.tariff / "panel" / "y*.parquet")).filter(pl.col("chain").is_not_null())
    allf.select(KEY).unique().collect(engine="streaming").write_parquet(work / "ijc.parquet")
    print(f"pair-chains and RTA table {time.time() - t0:.0f} s", flush=True)
    years = a.years or list(YEARS)
    summ = {"years": {}}
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(year, t, str(a.tariff), str(a.rta), str(work), a.threads) for t in years]
        for f in as_completed(futs):
            s = f.result()
            summ["years"][str(s["t"])] = s
            print(time.strftime("%H:%M:%S"), json.dumps(s), flush=True)
    summ["rows"] = sum(v["rows"] for v in summ["years"].values())
    summ["positive"] = sum(v["positive"] for v in summ["years"].values())
    summ["pair_chains"] = pl.scan_parquet(work / "ijc.parquet").select(pl.len()).collect().item()
    print(f"rectangle: {summ['rows']:,} cells, {summ['positive']:,} positive, {time.time() - t0:.0f} s", flush=True)
    if not a.rect_only:
        summ["parts"] = package(work, a.out)
    (work / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
