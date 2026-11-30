# SPDX-License-Identifier: GPL-3.0-or-later
"""Why base pixel 6's headline IV (S8) is -0.85, not -1: diagnostic fits on a sample of fields.

    python -I repo/replication/ztf/diagnose.py --data 'build/ztf/base6/analysis/data/*.parquet' \
        --root build/ztf/base6/diag --fields 221,222,...  [--workers 8] [--only base,mobj,airmass,field]

The tool was checked first (pyfixest_check.py: dfeols = pyfixest to <= 7.9e-9 on three base6
fields, and pyfixest's own S8 there is -0.91), so these fits ask what in the data or the
specification moves S8. Every fit is S8's form (weighted IV, CRV objectid+visit) unless noted:

- base:    S8 and the unweighted S7 on the whole sample.
- mobj:    S8 within 1-mag bins of the object's median mag (mobj; <15, 15-16, ..., >=20).
           Noise in the star's colour gr enters cc_gr and the instrument z_gr alike, so the IV
           cannot remove it; if that is the cause, bright bins come out near -1 and faint ones
           further from it.
- airmass: S8 with airmass^2 * gr added, and S8 with gr by airmass quartile in place of
           airmass * gr. The instrument comes from the same visit, so it shares the visit's
           airmass; an airmass-colour effect the linear term misses would bias the IV.
- field:   S8 in each field, to see whether the gap is everywhere or in a few fields.
- expbin:  S8 with exposure x mobj-bin FEs (objectid + expid^mbin): only comparisons of stars of
           similar brightness within an exposure. Within mobj bins S8 is about -0.53 (2026-11-30)
           while the whole sample gives -0.90; if expbin is near -0.53, the cross-brightness
           comparisons are what bring the whole sample near -1.

Writes <root>/sample.parquet, <root>/shards_objectid, and <root>/diagnose.json (bin edges and
every fit's cc_gr estimate, SE and rows), after every fit.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import polars as pl

import dfeols

FE = "objectid + expid"
IV = "cc_gr ~ z_gr"
S8_KW = dict(cluster="objectid+visit", weights="w")
PARTS = ("base", "mobj", "airmass", "field", "expbin")
MOBJ_EDGES = (15.0, 16.0, 17.0, 18.0, 19.0, 20.0)  # mbin 0: mobj < 15, ..., 6: mobj >= 20


def build_sample(data: str, fields: list[int], out: Path) -> dict:
    """The fields' rows plus mobj bin (mbin, MOBJ_EDGES), airmass quartile (abin), gr by airmass
    quartile (ga1..ga4) and airmass^2 * gr (am2_gr). Returns the bin edges."""
    raw = out.with_name("sample_raw.parquet")
    pl.scan_parquet(data).filter(pl.col("fieldid").is_in(fields)).sink_parquet(raw)
    q = pl.scan_parquet(raw)
    ae = q.select(pl.col("airmass").quantile(p).alias(str(p)) for p in (0.25, 0.5, 0.75))
    ae = ae.collect(engine="streaming")
    medges, aedges = list(MOBJ_EDGES), [float(v) for v in ae.row(0)]

    def binned(col: str, edges: list[float]) -> pl.Expr:
        e = pl.lit(0, pl.Int8)
        for x in edges:
            e = e + (pl.col(col) >= x).cast(pl.Int8)
        return e

    q = q.with_columns(mbin=binned("mobj", medges), abin=binned("airmass", aedges))
    q = q.with_columns(
        *(
            pl.when(pl.col("abin") == k).then(pl.col("gr")).otherwise(0.0).alias(f"ga{k + 1}")
            for k in range(4)
        ),
        am2_gr=pl.col("airmass") ** 2 * pl.col("gr"),
    )
    q.sink_parquet(out)
    raw.unlink()
    return {"mobj_edges": medges, "airmass_edges": aedges}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--fields", required=True, help="comma-separated fieldids")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=",".join(PARTS), help="comma-separated parts: " + ",".join(PARTS))
    a = ap.parse_args()

    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    fields = [int(f) for f in a.fields.split(",")]
    sample = root / "sample.parquet"
    t = time.time()
    meta = build_sample(a.data, fields, sample)
    n = pl.scan_parquet(sample).select(pl.len()).collect().item()
    print(f"sample: {len(fields)} fields, {n:,} rows ({time.time() - t:.0f}s); {meta}", flush=True)

    ex = dfeols.executor("local", max_workers=a.workers)
    ds = dfeols.prep(
        str(sample),
        shard_dir=str(root / "shards_objectid"),
        partition="objectid",
        fixed_effects=["objectid", "expid", "expid^mbin"],
        clusters=["objectid", "visit"],
        keep=["mag", "cc_gr", "z_gr", "airmass", "gr", "w", "mobj", "mbin", "fieldid",
              "ga1", "ga2", "ga3", "ga4", "am2_gr"],
        overwrite=True,
        executor=ex,
    )  # fmt: skip

    specs: list[tuple[str, str, str, dict]] = []  # (part, id, formula, options)
    s8 = f"mag ~ airmass:gr | {FE} | {IV}"
    specs += [("base", "S8", s8, S8_KW), ("base", "S7", s8, dict(cluster="objectid+visit"))]
    nbin = len(MOBJ_EDGES) + 1
    specs += [("mobj", f"S8 mbin {k}", s8, {**S8_KW, "subset": f"mbin == {k}"}) for k in range(nbin)]
    specs += [
        ("airmass", "S8 + airmass^2:gr", f"mag ~ airmass:gr + am2_gr | {FE} | {IV}", S8_KW),
        ("airmass", "S8 gr by airmass quartile", f"mag ~ ga2 + ga3 + ga4 | {FE} | {IV}", S8_KW),
    ]
    specs += [("field", f"S8 field {f}", s8, {**S8_KW, "subset": f"fieldid == {f}"}) for f in fields]
    specs += [("expbin", "S8 expid^mbin FE", f"mag ~ airmass:gr | objectid + expid^mbin | {IV}", S8_KW)]

    only = set(a.only.split(","))
    out = {"fields": fields, "rows": n, **meta, "fits": {}}
    path = root / "diagnose.json"
    for part, sid, f, kw in specs:
        if part not in only:
            continue
        t = time.time()
        try:
            r = dfeols.fit(ds, f, executor=ex, workdir=str(root / "work"), log_every=120, **kw)
        except Exception as e:  # one field that cannot be fitted (e.g. too few rows) should not end the run
            print(f"\n== {sid}: failed: {type(e).__name__}: {e}", flush=True)
            out["fits"][sid] = {"part": part, "error": f"{type(e).__name__}: {e}"}
            continue
        td = r.tidy()
        secs = time.time() - t
        print(f"\n== {sid}  [{f}]  {kw}  {secs:.0f}s\n{td.iloc[:, :3].to_string()}", flush=True)
        out["fits"][sid] = {
            "part": part, "formula": f, "options": kw, "seconds": round(secs, 1), "nobs": int(r.N),
            "coef": td["Estimate"].to_dict(), "se": td["Std. Error"].to_dict(),
            "first_stage": r.iv.get("first_stage"),
        }  # fmt: skip
        with open(f"{path}.part", "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        os.replace(f"{path}.part", path)

    print("\nsummary: cc_gr (SE), rows")
    for sid, v in out["fits"].items():
        if "coef" in v:
            print(f"  {sid:28s} {v['coef']['cc_gr']: .4f} ({v['se']['cc_gr']:.4f})  {v['nobs']:,}")
        else:
            print(f"  {sid:28s} {v['error']}")


if __name__ == "__main__":
    main()
