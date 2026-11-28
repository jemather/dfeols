# SPDX-License-Identifier: GPL-3.0-or-later
"""ZTF stage 3a: merge the per-partition analysis files into outbox parts of ~1.5 GB.

    python -I repo/replication/ztf/package.py --data build/ztf/base6/analysis --out outbox/ztf_base6_v1/data

Each HATS partition file goes whole into one part (consecutive partitions in sorted order are
grouped until a part reaches --target-gb on disk, never past 2 GB), so every object (and every
g/r pair) sits in one part.
Writes ``<out>/../parts.json`` (each part's partitions and rows) and stops unless the parts'
rows add up to ``<data>/summary.json``. It never overwrites an existing part.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq


def plan(files: list[Path], target: float, cap: float = 2e9) -> list[list[Path]]:
    groups, cur, size = [], [], 0
    for f in files:
        if cur and size + f.stat().st_size > cap:  # keep every part under the 2 GB limit
            groups.append(cur)
            cur, size = [], 0
        cur.append(f)
        size += f.stat().st_size
        if size >= target:
            groups.append(cur)
            cur, size = [], 0
    if cur:  # a small tail joins the previous part
        if groups and size < target / 3 and sum(f.stat().st_size for f in groups[-1]) + size <= cap:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    return groups


def write_part(srcs: list[str], dst: str, threads: int) -> int:
    """Polars' streaming sink: the same writer as build.py, so the parts keep its encodings (a
    pyarrow ParquetWriter made them ~40% larger)."""
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    import polars as pl

    tmp = Path(dst).with_suffix(".part")
    pl.scan_parquet(srcs).sink_parquet(tmp)
    rows = pq.ParquetFile(tmp).metadata.num_rows
    assert rows == sum(pq.ParquetFile(s).metadata.num_rows for s in srcs), dst
    tmp.rename(dst)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="build.py --out directory (data/ and summary.json)")
    ap.add_argument("--out", required=True, help="outbox data directory to create")
    ap.add_argument("--target-gb", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4, help="POLARS_MAX_THREADS per worker")
    a = ap.parse_args()

    src = Path(a.data)
    files = sorted((src / "data").glob("Norder=*_Npix=*.parquet"))
    want = json.loads((src / "summary.json").read_text())["rows"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    groups = plan(files, a.target_gb * 1e9)
    print(f"{len(files)} partitions -> {len(groups)} parts", flush=True)
    names = [out / f"part-{i:04d}.parquet" for i in range(len(groups))]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        srcs = [[str(f) for f in g] for g in groups]
        rows = list(pool.map(write_part, srcs, [str(n) for n in names], [a.threads] * len(groups)))
    total = sum(rows)
    parts = [
        {"part": n.name, "rows": r, "bytes": n.stat().st_size, "partitions": [f.stem for f in g]}
        for n, r, g in zip(names, rows, groups)
    ]
    (out.parent / "parts.json").write_text(json.dumps(parts, indent=1))
    sz = [p["bytes"] / 1e9 for p in parts]
    print(f"rows {total:,} (summary.json {want:,}); part sizes {min(sz):.2f}..{max(sz):.2f} GB", flush=True)
    if total != want:
        raise SystemExit("row count differs from summary.json")


if __name__ == "__main__":
    main()
