# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Distributed prep: the same output as prep(), built by map/reduce rounds on
the workers, so the coordinator never holds or streams the full data.

  scan    (per input file)    row counts, distinct levels of every FE/cluster
                              spec, partition-group sizes, nesting pairs
  reduce  (coordinator)       global integer codes (sorted levels) or hash ids,
                              shard assignment, nesting flags -> small Parquet
                              tables; streaming passes over the scan's frames,
                              which the tasks leave in <shard_dir>/_scan
  encode  (per file batch)    join the code tables, bucket rows by shard
  merge   (per shard)         concatenate a shard's pieces into one file

The coordinator holds only the code tables (about 8 bytes per distinct level:
10M units is ~80 MB) and per-group row counts.
"""

from __future__ import annotations

import glob as _glob
import json
import logging
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from .formula import fe_column, fe_components

log = logging.getLogger("dfeols")

SEED_FE = 11  # hash seed for FE/cluster ids of very large nested specs
SEED_PART = 7  # hash seed for range-based shard assignment


def _files(source) -> list[str]:
    if isinstance(source, (list, tuple)):
        out = [str(s) for s in source]
    else:
        s = str(source)
        out = (
            sorted(set(_glob.glob(s)))  # set: a listing can repeat entries on parallel filesystems
            if any(ch in s for ch in "*?[")
            else (sorted({str(p) for p in Path(s).glob("*.parquet")}) if Path(s).is_dir() else [s])
        )
    if not out:
        raise FileNotFoundError(f"no input files match {source!r}")
    bad = [f for f in out if not f.endswith(".parquet")]
    if bad:
        raise ValueError(f"distributed prep reads Parquet; convert first: {bad[:3]}")
    return out


def _nrows(f: str) -> int:
    import pyarrow.parquet as pq

    return pq.read_metadata(f).num_rows


REDUCE_ROWS = 50_000_000  # scan-frame rows per streaming pass of the reduce


def _n_passes(rows: int) -> int:
    return max(1, -(-int(rows) // REDUCE_ROWS))


def _bucket(lf: pl.LazyFrame, h: pl.Expr, j: int, k: int) -> pl.LazyFrame:
    return lf if k == 1 else lf.filter(h % k == j)


def _count_levels(paths: list[str], comps: list[str], rows: int) -> tuple[int, int]:
    """Distinct levels of `comps` in the scan tasks' level frames, and distinct
    hash ids among them (equal iff the ids have no collision).

    Streaming passes over buckets of the id hash: a level and every level its id
    collides with share a bucket, so per-bucket counts add up exactly, and each
    pass holds one bucket's hash table. lt365 of D6 v2 (424M type x region x day
    levels): in memory, concat + unique() peaked at 71 GB and got the 61 GB
    coordinator killed (OSCER 35988182, 36008269); 9 passes of ~50M rows, ~7 GB."""
    h = pl.struct(comps).hash(seed=SEED_FE)
    lf = pl.scan_parquet(paths).select(comps).with_columns(h.alias("__id"))
    k, n, n_id = _n_passes(rows), 0, 0
    for j in range(k):
        b = _bucket(lf, pl.col("__id"), j, k)
        a, c = pl.collect_all(
            [b.select(comps).unique().select(pl.len()), b.select("__id").unique().select(pl.len())],
            engine="streaming",
        )
        n, n_id = n + int(a.item()), n_id + int(c.item())
    return n, n_id


def _nested(paths: list[str], inner: list[str], rows: int) -> bool:
    """Nesting check over the scan tasks' frames (per inner level, min and max of
    a hash of the outer key): nested iff min == max for every inner level.
    Streaming passes over buckets of the inner key, as _count_levels."""
    lf = pl.scan_parquet(paths)
    k = _n_passes(rows)
    for j in range(k):
        ok = (
            _bucket(lf, pl.struct(inner).hash(seed=SEED_FE), j, k)
            .group_by(inner)
            .agg((pl.col("lo").min() == pl.col("hi").max()).alias("ok"))
            .select(pl.col("ok").all())
            .collect(engine="streaming")
            .item()
        )
        if ok is False:
            return False
    return True


def _write_codes(paths: list[str], comps: list[str], col: str, out: Path) -> int:
    """Dense codes: the sorted distinct levels numbered from 0, streamed to
    `out`; returns the number of levels."""
    (
        pl.scan_parquet(paths)
        .select(comps)
        .unique()
        .sort(comps)
        .with_row_index(col)
        .with_columns(pl.col(col).cast(pl.UInt32))
        .sink_parquet(out)
    )
    return _nrows(str(out))


# ------------------------------------------------------------------ tasks
def _scan_task(files, cols, key_cols, specs, partition, checks, out_dir, hash_files=()):
    """Scan a batch of input files. Level sets and nesting checks are reduced
    over the whole batch here, on the worker: per file, each would repeat the
    same tables (at 1e10 rows, 5,000 copies of 500k group x time rows shipped
    to and merged on the coordinator made the scan coordinator-bound). Row
    counts and partition-group counts stay per file (`__path`).

    The level and nesting frames go to Parquet files in `out_dir` (L<spec>/,
    C<check>/, one file per task attempt); the result names them with their row
    counts. The coordinator reduces them in streaming passes and never holds
    them (D6 v2: 424M type x region x day levels, ~16 GB of frames).

    `hash_files` (those of `files` not in the sha256 cache) are hashed here, for the
    source's checksum: on the coordinator, one at a time, H's 901 files took 4.1 h."""
    from .prep import file_sha256

    t = time.perf_counter()
    sha = {str(Path(f).resolve()): file_sha256(f) for f in hash_files}
    t_hash = time.perf_counter() - t
    token = _attempt_token()
    lf = (
        pl.scan_parquet(files, include_file_paths="__path")
        .select([*cols, "__path"])
        .drop_nulls(subset=key_cols)
    )
    q = {}
    for name, comps in specs.items():
        q[f"L:{name}"] = lf.select(comps).unique()
    # Int64, not polars' UInt32 len(): row arithmetic on these counts (cumulative
    # sums, x n_bins) exceeds 2**32 at 1e9 rows and would wrap silently.
    q["P"] = lf.group_by([*partition, "__path"]).agg(pl.len().cast(pl.Int64).alias("_n"))
    # nesting: per inner level, the min and max of a hash of the outer key.
    # Inner is nested in outer iff min == max for every level across all
    # tasks. Size scales with inner levels per file, never with rows.
    for i, (inner, outer) in enumerate(checks):
        h = pl.struct(outer).hash(seed=0)
        q[f"C:{i}"] = lf.group_by(inner).agg(h.min().alias("lo"), h.max().alias("hi"))
    keys = list(q)
    frames = pl.collect_all([q[k] for k in keys], engine="streaming")
    out = dict(zip(keys, frames))
    per_file = out["P"].group_by("__path").agg(pl.col("_n").sum())
    n_by_file = dict(zip(per_file["__path"].to_list(), per_file["_n"].to_list()))
    written = {}
    for j, name in enumerate(specs):
        written[f"L:{name}"] = _write_frame(out.pop(f"L:{name}"), out_dir, f"L{j}", token)
    for i in range(len(checks)):
        written[f"C:{i}"] = _write_frame(out.pop(f"C:{i}"), out_dir, f"C{i}", token)
    return {
        "n_by_file": {f: int(n_by_file.get(f, 0)) for f in files},
        "frames": out,  # P (partition-group rows per file) only
        "written": written,  # key -> (path, rows)
        "sha256": sha,  # resolved path -> sha256 of hash_files
        "timing": {"total": time.perf_counter() - t, "sha256": t_hash},
    }


def _write_frame(df: pl.DataFrame, out_dir, sub: str, token: str) -> tuple[str, int]:
    d = Path(out_dir) / sub
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{token}.parquet"
    df.write_parquet(f)
    return str(f), df.height


def _range_bins(group_rows: np.ndarray, n_rows: int, n_bins: int) -> np.ndarray:
    """Bin of each partition group (in key order) for contiguous range shards:
    a group goes to the bin where its first row falls when rows are cut into
    n_bins equal parts. Computed in int64: at 1e9 rows, rows x n_bins
    overflows 32 bits."""
    sizes = np.asarray(group_rows, dtype=np.int64)
    before = np.cumsum(sizes) - sizes
    if int(sizes.sum()) * n_bins < 2**62:
        out = (before * n_bins) // max(int(n_rows), 1)
    else:  # beyond int64 range: exact Python integers
        out = np.array([b * n_bins // int(n_rows) for b in before.tolist()], dtype=np.int64)
    out = np.minimum(out, n_bins - 1)
    if np.any(np.diff(out) < 0):
        raise RuntimeError("prep: internal error, range shard bins are not monotone")
    return out


def _check_shard_sizes(shard_rows: np.ndarray, group_rows: np.ndarray, target_rows: float, n_bins: int):
    """Guard against a broken shard assignment before writing anything.

    Both assignments (LPT and contiguous ranges) keep every shard within
    target_rows plus one partition group of the target, so a shard far larger
    than that is a bug, not data skew."""
    biggest_group = int(group_rows.max()) if len(group_rows) else 0
    limit = 2 * target_rows + biggest_group
    if len(shard_rows) and shard_rows.max() > limit:
        raise RuntimeError(
            f"prep: shard assignment produced a shard of {int(shard_rows.max()):,} rows "
            f"({len(shard_rows)} shards for {n_bins} bins; target {int(target_rows):,}, largest "
            f"partition group {biggest_group:,}). This is a dfeols bug; please report it."
        )
    if biggest_group > 4 * target_rows:
        log.warning(
            "prep: the largest partition group has %s rows (%.0fx the shard target); it becomes one "
            "oversized shard, and its worker needs memory for all of it",
            f"{biggest_group:,}",
            biggest_group / target_rows,
        )


def _range_key(partition: list[str], schema) -> pl.Expr:
    """Ordering for range-based shard assignment: the partition column itself
    when it is a single numeric or string column (data sorted by that key then
    stays local: each input file touches few shards), else a hash."""
    if len(partition) == 1:
        dt = schema[partition[0]]
        if dt.is_numeric() or dt == pl.String:
            return pl.col(partition[0])
    return pl.struct(partition).hash(seed=SEED_PART)


def _count_written(paths, key_of) -> tuple[dict, dict]:
    """Rows and file names per key for the files a task wrote. The paths are
    the ones the task handed to Polars (recorded in its file_path_provider),
    never a directory listing: listing a folder that 40 workers are writing
    into can return an entry twice on Lustre, which counted one bucket file
    twice per duplicate entry ("encoded 10,002,000,000 rows, expected
    10,000,000,000" at 1e10, with every file on disk correct)."""
    rows, names = {}, {}
    for f in sorted({Path(q) for q in paths}):
        if not f.exists():
            continue
        k = key_of(f.name)
        rows[k] = rows.get(k, 0) + _nrows(str(f))
        names.setdefault(k, []).append(f.name)
    return rows, names


def _piece_name(sid: int, task_id: int, token: str, i: int) -> str:
    return f"s{sid:06d}_t{task_id:05d}_{token}_{i}.parquet"


def _attempt_token() -> str:
    """Unique per task *execution*. A task can run twice at once (a worker the
    scheduler gave up on keeps writing while the retry runs elsewhere), so
    file names must never collide between attempts. The coordinator keeps only
    the files listed by the attempt whose result it accepted."""
    return uuid.uuid4().hex[:10]


def _sweep(directory: Path, keep: set[str], what: str) -> int:
    """Delete files in `directory` that no accepted task attempt produced."""
    if not directory.exists():
        return 0
    stray = [directory / n for n in os.listdir(directory) if n not in keep]
    if stray:
        with ThreadPoolExecutor(32) as pool:
            list(pool.map(lambda q: q.unlink(missing_ok=True), stray))
        log.warning("prep: removed %d %s files from duplicate or failed task attempts", len(stray), what)
    return len(stray)


def _remove(paths) -> None:
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(lambda q: Path(q).unlink(missing_ok=True), paths))


def _encode_task(
    files,
    task_id,
    root,
    cols,
    key_cols,
    specs,
    partition,
    hashed=(),
    range_mode=False,
    n_buckets=0,
    schema_key=None,
):
    """Encode a batch of files and write one flat piece file per shard it
    touches: shards/s<shard>_t<task>_<attempt>_<i>.parquet (no per-task
    directories, so nothing slow to delete on a parallel filesystem).
    Returns rows and file names per shard, for this attempt only."""
    t = time.perf_counter()
    token = _attempt_token()
    # absolute: Polars 2 reads a relative path from file_path_provider as relative
    # to the PartitionBy base folder, so a relative shard_dir nests the pieces
    root = Path(root).absolute()
    out = root / "shards"
    out.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_parquet(files).select(cols).drop_nulls(subset=key_cols)
    for name, comps in specs.items():
        if name in hashed:  # millions of levels, nested in the partition: hash id, no join
            lf = lf.with_columns(pl.struct(comps).hash(seed=SEED_FE).alias(fe_column(name)))
        else:
            lf = lf.join(
                pl.scan_parquet(str(root / "_codes" / f"{fe_column(name)}.parquet")), on=comps, how="inner"
            )
    if range_mode:  # shards are contiguous ranges of the partition key (or its hash)
        bounds = pl.read_parquet(root / "_codes" / "__shard_bounds.parquet")["b"]
        key = (
            _range_key(partition, schema_key)
            if schema_key is not None
            else pl.struct(partition).hash(seed=SEED_PART)
        )
        lf = lf.with_columns(pl.lit(bounds).search_sorted(key, side="left").cast(pl.UInt32).alias("__shard"))
    else:
        lf = lf.join(pl.scan_parquet(str(root / "_codes" / "__shard_map.parquet")), on=partition, how="inner")

    if n_buckets:
        # two-level shuffle: one file per bucket (a set of shards) per task;
        # the split step later turns each bucket into its shards
        bdir = root / "_buckets"
        bdir.mkdir(exist_ok=True)
        lf = lf.with_columns((pl.col("__shard") % n_buckets).cast(pl.UInt32).alias("__bucket"))

        made: list[str] = []

        def bprov(a):
            b = int(a.partition_keys["__bucket"][0])
            made.append(str(bdir / f"b{b:05d}_t{task_id:05d}_{token}_{a.index_in_partition}.parquet"))
            return made[-1]

        lf.sink_parquet(
            pl.PartitionBy(str(bdir), key="__bucket", include_key=False, file_path_provider=bprov),
            mkdir=True,
            engine="streaming",
        )
        rows, names = _count_written(made, lambda n: -1 - int(n[1:6]))
        return {"rows": rows, "files": names, "timing": {"total": time.perf_counter() - t}}

    made = []

    def provider(a):
        sid = int(a.partition_keys["__shard"][0])
        made.append(str(out / _piece_name(sid, task_id, token, a.index_in_partition)))
        return made[-1]

    lf.sink_parquet(
        pl.PartitionBy(str(out), key="__shard", include_key=False, file_path_provider=provider),
        mkdir=True,
        engine="streaming",
    )
    rows, names = _count_written(made, lambda n: int(n[1:7]))
    return {"rows": rows, "files": names, "timing": {"total": time.perf_counter() - t}}


MAX_REJECTED = 5  # rejected attempts kept in <shard_dir>/_rejected/ for diagnosis


def _describe_mismatch(r: dict) -> str:
    """Which output keys (shards or buckets) carry the extra or missing rows.

    One key far off the others means a file was written twice or dropped
    (write side); every key off by a little means input rows were read twice
    or skipped (read side)."""
    rows = r["rows"]
    if not rows:
        return "no output"
    med = float(np.median(list(rows.values())))
    off = {k: n for k, n in rows.items() if n != med}
    files = {k: len(v) for k, v in r["files"].items()}
    parts = [
        f"{'bucket ' + str(-1 - k) if k < 0 else 'shard ' + str(k)}: {n:,} rows in {files.get(k, 0)} file(s)"
        for k, n in sorted(off.items(), key=lambda kv: -abs(kv[1] - med))[:8]
    ]
    if not off:
        return f"all {len(rows)} outputs have {med:,.0f} rows (difference spread evenly: read side)"
    return f"{len(off)} of {len(rows)} outputs differ from the median {med:,.0f}" + (
        f" ({'; '.join(parts)})" if parts else ""
    )


def _reject(root: Path, r: dict, what: str) -> str:
    """Move a mismatched attempt's files to _rejected/ (keep the first few)."""
    rej = root / "_rejected"
    rej.mkdir(exist_ok=True)
    keep = sum(1 for _ in rej.iterdir()) < MAX_REJECTED
    sub = rej / f"{what.split(' (')[0].replace(' ', '_')}_{uuid.uuid4().hex[:6]}"
    if keep:
        sub.mkdir()
    for k, v in r["files"].items():
        for n in v:
            src = root / ("_buckets" if k < 0 else "shards") / n
            try:
                os.replace(src, sub / n) if keep else src.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
    return str(sub) if keep else "deleted (enough examples kept already)"


def _run_checked(fn, expect: int, what: str, root: str, args: tuple, tries: int = 3) -> dict:
    """Run an encode or split task and check that it wrote exactly the rows
    it read (`expect`, from the scan). On a mismatch it logs where the rows
    differ, moves its files to <shard_dir>/_rejected/ and runs again; if it
    never matches, it fails and leaves the last attempt's files in place.

    At 1e10 rows on OSCER, 4 of 1,000 encode attempts wrote 200k-800k extra
    rows (whole multiples of one bucket's 200k) and were correct when rerun."""
    got = None
    for attempt in range(tries):
        r = fn(*args)
        got = sum(r["rows"].values())
        if got == expect:
            r["retries"] = attempt
            return r
        detail = _describe_mismatch(r)
        if attempt + 1 < tries:
            where = _reject(Path(root), r, what)
            log.warning(
                "prep: %s wrote %s rows, expected %s (attempt %d): %s; files: %s",
                what,
                f"{got:,}",
                f"{expect:,}",
                attempt + 1,
                detail,
                where,
            )
    raise RuntimeError(
        f"prep: {what} wrote {got:,} rows but its input has {expect:,}, in {tries} attempts ({detail}); "
        f"the last attempt's files are kept: {sorted(n for v in r['files'].values() for n in v)[:12]}"
    )


def _encode_checked(expect, *args):
    return _run_checked(_encode_task, expect, f"encode task {args[1]} ({len(args[0])} files)", args[2], args)


def _split_checked(expect, *args):
    return _run_checked(_split_task, expect, f"split of bucket {args[0]}", args[1], args)


def _split_task(bucket, root, inputs):
    """Second level of the shuffle: read one bucket's files (the accepted
    encode attempts' files, listed by the coordinator) and write each of its
    shards as a single piece (s<shard>_b<bucket>_<attempt>_<i>)."""
    t = time.perf_counter()
    token = _attempt_token()
    root = Path(root).absolute()  # see _encode_task
    out = root / "shards"
    out.mkdir(parents=True, exist_ok=True)
    files = [str(root / "_buckets" / n) for n in inputs]
    rows, names = {}, {}
    if files:
        made: list[str] = []

        def prov(a):
            sid = int(a.partition_keys["__shard"][0])
            made.append(str(out / f"s{sid:06d}_b{bucket:05d}_{token}_{a.index_in_partition}.parquet"))
            return made[-1]

        pl.scan_parquet(files).sink_parquet(
            pl.PartitionBy(str(out), key="__shard", include_key=False, file_path_provider=prov),
            mkdir=True,
            engine="streaming",
        )
        rows, names = _count_written(made, lambda n: int(n[1:7]))
    return {"rows": rows, "files": names, "timing": {"total": time.perf_counter() - t}}


def _merge_task(shard_id, root, pieces):
    """Concatenate a shard's pieces into one file. The pieces are left in
    place: the coordinator deletes them once it accepts this result, so a
    duplicate attempt of the same merge still finds its inputs."""
    t = time.perf_counter()
    token = _attempt_token()
    root = Path(root)
    out = root / "shards"
    paths = [str(out / p) for p in pieces]
    target = out / f"s{shard_id:06d}_merged_{token}.parquet"
    tmp = out / f"s{shard_id:06d}_merged_{token}.parquet.tmp"
    pl.scan_parquet(paths).sink_parquet(str(tmp), engine="streaming")
    n = _nrows(str(tmp))
    os.replace(tmp, target)
    return {"rows": n, "file": target.name, "timing": {"total": time.perf_counter() - t}}


# ----------------------------------------------------------------- driver
def prep_distributed(
    source,
    *,
    shard_dir,
    partition,
    fixed_effects,
    clusters,
    keep,
    target_rows,
    overwrite,
    executor,
    rows_per_task: float | None = None,
    max_pieces: int = 8,
    hash_levels: float = 2e6,
    range_groups: float = 5e6,
    max_files: float = 5e4,
    max_open: int = 128,
    checksum: bool = True,
):
    """rows_per_task  rows per encode task (default: ~4 tasks per worker, 1M-10M
                   rows each, so the last wave of tasks is short)
    max_pieces     shards made of more piece files than this are merged into one
                   file; shards with fewer keep their pieces (no copy needed)
    hash_levels    FE/cluster specs nested in the partition with more levels than
                   this get 64-bit hash ids instead of dense codes, so encode
                   tasks don't join against huge code tables (collisions are
                   checked exactly; codes are used if any occur)
    range_groups   with more partition groups than this, shards are contiguous
                   ranges of the partition-key hash (balanced by row counts)
                   instead of an LPT assignment table joined on every row
    max_files      if writing one piece per (encode task, shard) would create
                   more files than this (partition groups scattered across the
                   input files), use a two-level shuffle through buckets
    max_open       likewise when one encode task would write more shards than this:
                   Polars keeps a buffer per open output. Prep of one 69M-row DB1B
                   file into 3,434 shards peaked at 23.5 GB (OSCER workers with 24 GB
                   died on it, 2026-10-28); through 512 buckets 14.7 GB, 128 buckets
                   5.8 GB and 32 buckets 4.3 GB, and no slower"""
    from . import __version__
    from .executors import SerialExecutor
    from .prep import META, Dataset, _lpt_bins, cached_sha256, clear_incomplete, remove_dir, source_info
    from .progress import Progress, fmt_td, plural

    t_start = time.time()
    root = Path(shard_dir)
    if (root / META).exists() and not overwrite:
        raise FileExistsError(f"{root} already holds a prepared dataset (overwrite=True to replace)")
    if overwrite:
        remove_dir(root)
    clear_incomplete(root)
    root.mkdir(parents=True, exist_ok=True)
    executor = executor or SerialExecutor()

    files = _files(source)
    partition = [partition] if isinstance(partition, str) else list(partition)
    schema = pl.scan_parquet(files[0]).collect_schema()
    specs: dict[str, list[str]] = {}
    for spec in list(fixed_effects) + list(clusters):
        comps = fe_components(spec)
        specs["^".join(comps)] = comps
    key_cols = sorted(set(partition) | {c for comps in specs.values() for c in comps})
    missing = set(key_cols) - set(schema.names())
    if missing:
        raise KeyError(f"Columns not in data: {sorted(missing)}")
    cols = [c for c in schema.names() if keep is None or c in set(keep) | set(key_cols)]

    fe_names = ["^".join(fe_components(f)) for f in fixed_effects]
    cl_names = ["^".join(fe_components(c)) for c in clusters]
    # nesting checks: (inner FE comps, outer comps); trivially true when the
    # outer columns are part of the inner key
    checks, check_keys = [], []
    for name in specs:
        if not set(partition) <= set(specs[name]):
            checks.append((specs[name], partition))
            check_keys.append((name, "__partition__"))
    for f in fe_names:
        for c in cl_names:
            if not set(specs[c]) <= set(specs[f]):
                checks.append((specs[f], specs[c]))
                check_keys.append((f, c))

    rows_in = {i: _nrows(f) for i, f in enumerate(files)}
    prog = Progress(root / "_prep_status", label="prep", every=15)
    # scan in batches of files (~4 tasks per worker), contiguous in file order
    file_idx = {f: i for i, f in enumerate(files)}
    n_scan = max(1, min(len(files), 4 * max(int(getattr(executor, "max_workers", None) or 1), 1)))
    per = -(-len(files) // n_scan)
    scan_batches = [list(range(s, min(s + per, len(files)))) for s in range(0, len(files), per)]
    prog.add_stage("scan", {b: max(sum(rows_in[i] for i in idx), 1) for b, idx in enumerate(scan_batches)})

    # ---------------- scan ----------------
    scan_dir = (root / "_scan").absolute()  # the tasks' level and nesting frames
    acc = {"n": 0, "P": [], "paths": {}, "rows": {}, "sha256": {}, "hash_s": 0.0}
    # the source checksum: files not in the sha256 cache are hashed by the scan tasks
    to_hash = {f for f in files if cached_sha256(f) is None} if checksum else set()

    scanned: set = set()
    scan_n: dict[int, int] = {}  # rows per input file after dropping null keys

    def on_scan(tid, r):
        if tid in scanned:  # a second result for the same task: keep the first
            return
        scanned.add(tid)
        acc["sha256"].update(r.get("sha256", {}))
        acc["hash_s"] += r.get("timing", {}).get("sha256", 0.0)
        for f, n_f in r["n_by_file"].items():
            scan_n[file_idx[f]] = n_f
            acc["n"] += n_f
        for k, (path, rows) in r["written"].items():
            acc["paths"].setdefault(k, []).append(path)
            acc["rows"][k] = acc["rows"].get(k, 0) + rows
        acc["P"].append(
            r["frames"]["P"]
            .with_columns(pl.col("__path").replace_strict(file_idx, return_dtype=pl.UInt32).alias("__file"))
            .drop("__path")
        )

    # one design with the fits (Ted 2026-12-22): a banner, short lines, the progress table
    log.info("── prep: %s -> %s", source if isinstance(source, (str, os.PathLike)) else f"{len(files)} files", root)
    log.info("sources: %s, %s rows", plural(len(files), "file"), f"{sum(rows_in.values()):,}")
    prog.start("scan")
    scan_tasks = [
        (
            b,
            sum(rows_in[i] for i in idx),
            (
                [files[i] for i in idx],
                cols,
                key_cols,
                specs,
                partition,
                checks,
                str(scan_dir),
                [files[i] for i in idx if files[i] in to_hash],
            ),
        )
        for b, idx in enumerate(scan_batches)
    ]
    # the scan is read-only, so the coordinator helps while no workers are up yet
    executor.run(_scan_task, scan_tasks, on_scan, prog, "scan", local_help=True)
    prog.finish("scan")
    n_rows = acc["n"]
    if to_hash:
        log.debug(
            "prep: %d source file(s) hashed in the scan tasks (%.0f s of task time)",
            len(acc["sha256"]), acc["hash_s"],
        )  # fmt: skip
    source_meta = source_info(source, checksum, hashes=acc["sha256"])

    # ---------------- reduce ----------------
    # streaming passes over the frames the scan tasks wrote (only the accepted
    # attempts' files); the coordinator never holds a full level set
    t_reduce = time.time()
    codes_dir = root / "_codes"
    codes_dir.mkdir(exist_ok=True)
    fe_meta: dict[str, dict] = {}
    for name, comps in specs.items():
        fe_meta[name] = {
            "column": fe_column(name),
            "components": comps,
            "n_levels": None,
            "nested_in_partition": True,
        }
    for (name, outer), i in zip(check_keys, range(len(checks))):
        ok = _nested(acc["paths"][f"C:{i}"], checks[i][0], acc["rows"][f"C:{i}"])
        if outer == "__partition__":
            fe_meta[name]["nested_in_partition"] = ok
        else:
            fe_meta[name].setdefault("nested_in_cluster", {})[outer] = ok
    for f in fe_names:  # trivially nested pairs
        for c in cl_names:
            fe_meta[f].setdefault("nested_in_cluster", {}).setdefault(c, True)

    hashed = []
    for name, comps in specs.items():
        col = fe_column(name)
        paths, rows = acc["paths"][f"L:{name}"], acc["rows"][f"L:{name}"]
        # rows (the frames' total) bounds the level count from above
        if fe_meta[name]["nested_in_partition"] and rows > hash_levels:
            n, n_id = _count_levels(paths, comps, rows)
            if n > hash_levels:
                if n_id == n:
                    hashed.append(name)
                    fe_meta[name].update(n_levels=n, id="hash")
                    continue
                log.warning("prep: hash collision among %s levels of %s; using dense codes", f"{n:,}", name)
        fe_meta[name].update(
            n_levels=_write_codes(paths, comps, col, codes_dir / f"{col}.parquet"), id="code"
        )
    if hashed:
        log.info(
            "FEs: %s as hash ids (over %s levels, nested in the partition)",
            ", ".join(hashed),
            f"{int(hash_levels):,}",
        )
    remove_dir(scan_dir)
    log.debug(
        "prep: levels and nesting from %s scan-frame rows in %.0fs",
        f"{sum(acc['rows'].values()):,}",
        time.time() - t_reduce,
    )

    acc["P_files"] = acc.pop("P")
    counts = pl.concat(acc["P_files"]).group_by(partition).agg(pl.col("_n").cast(pl.Int64).sum())
    n_bins = max(1, int(np.ceil(n_rows / target_rows)))
    range_mode = counts.height > range_groups
    if range_mode:
        # contiguous ranges of the partition-key hash, cut by cumulative rows;
        # encode tasks only need the n_bins boundaries
        counts = counts.with_columns(_range_key(partition, schema).alias("__h")).sort("__h")
        raw_bin = _range_bins(counts["_n"].to_numpy(), n_rows, n_bins)
        counts = counts.with_columns(pl.Series("__b", raw_bin))
        bounds = counts.group_by("__b").agg(pl.col("__h").max().alias("b")).sort("__b")
        if bounds.height > 1 and not bool((bounds["b"].diff().drop_nulls() > 0).all()):
            raise RuntimeError("prep: internal error, range shard boundaries are not increasing")
        bounds.select("b").write_parquet(codes_dir / "__shard_bounds.parquet")
        # shard id = position of the group's hash among the boundaries
        counts = counts.with_columns(
            pl.lit(bounds["b"]).search_sorted(pl.col("__h"), side="left").cast(pl.UInt32).alias("__shard")
        )
        log.debug("prep: %s partition groups -> %d range shards", f"{counts.height:,}", bounds.height)
    else:
        bins = _lpt_bins(counts["_n"].to_numpy(), n_bins)
        counts = counts.with_columns(pl.Series("__shard", bins, dtype=pl.UInt32))
        counts.select(partition + ["__shard"]).write_parquet(codes_dir / "__shard_map.parquet")
    shard_rows = counts.group_by("__shard").agg(pl.col("_n").sum())
    _check_shard_sizes(shard_rows["_n"].to_numpy(), counts["_n"].to_numpy(), target_rows, n_bins)
    # which shards each input file touches (for the shuffle plan)
    p_all = pl.concat(acc.pop("P_files"))
    if range_mode:
        file_shards = (
            p_all.with_columns(
                pl.lit(bounds["b"]).search_sorted(_range_key(partition, schema), side="left").alias("__shard")
            )
            .select("__file", "__shard")
            .unique()
        )
    else:
        file_shards = (
            p_all.join(counts.select(partition + ["__shard"]), on=partition)
            .select("__file", "__shard")
            .unique()
        )
    del p_all
    rows_by = dict(zip(shard_rows["__shard"].to_list(), shard_rows["_n"].to_list()))
    big = int((counts["_n"] > target_rows).sum())
    if big:
        log.warning("prep: %d partition groups exceed target_rows on their own", big)
    del counts
    log.info(
        "shards: %s rows in %d, codes for %s (%s)",
        f"{n_rows:,}",
        len(rows_by),
        plural(len(specs), "spec"),
        fmt_td(time.time() - t_start),
    )

    # ---------------- encode ----------------
    if rows_per_task is None:
        n_workers = max(int(getattr(executor, "max_workers", None) or 1), 1)
        rows_per_task = min(max(n_rows / (4 * n_workers), 1e6), 1e7)
    batches, cur, cur_n = [], [], 0
    for i, f in enumerate(files):
        cur.append(f)
        cur_n += rows_in[i]
        if cur_n >= rows_per_task:
            batches.append((cur, cur_n))
            cur, cur_n = [], 0
    if cur:
        batches.append((cur, cur_n))
    batch_of = {i: b for b, (fs, _) in enumerate(batches) for i in [files.index(f) for f in fs]}
    pieces_est = (
        file_shards.with_columns(pl.col("__file").replace_strict(batch_of).alias("__b"))
        .select("__b", "__shard")
        .unique()
        .height
    )
    n_shards = len(rows_by)
    n_buckets = 0
    per_task = (
        file_shards.with_columns(pl.col("__file").replace_strict(batch_of).alias("__b"))
        .group_by("__b")
        .agg(pl.col("__shard").n_unique())
        .get_column("__shard")
        .max()
        or 0
    )
    if pieces_est > max_files or per_task > max_open:
        n_buckets = int(min(max(max_files // max(len(batches), 1), 2), n_shards, max_open))
        log.debug(
            "prep: one piece per task and shard would be %s files, up to %s shards open in one "
            "task; using a two-level shuffle through %d buckets (%s files)",
            f"{pieces_est:,}",
            f"{per_task:,}",
            n_buckets,
            f"{len(batches) * n_buckets + n_shards:,}",
        )
    # Rows and files come only from the result the executor accepted for each
    # task; files written by any other attempt of the task are swept away.
    written: dict[int, int] = {}
    accepted: dict[int, list[str]] = {}  # shard id (or -1 - bucket) -> file names
    seen: set = set()

    def on_encode(tid, r):
        if tid in seen:  # a second result for the same task: keep the first
            return
        seen.add(tid)
        if r.get("retries"):
            log.warning("prep: task %s needed %d retries to write the right row count", tid, r["retries"])
        for sid, n in r["rows"].items():
            written[sid] = written.get(sid, 0) + n
        for sid, names in r["files"].items():
            accepted.setdefault(sid, []).extend(names)

    prog.add_stage("encode", {b: max(n, 1) for b, (_, n) in enumerate(batches)})
    prog.start("encode")
    log.debug("prep: encoding in %d tasks of ~%s rows", len(batches), f"{int(rows_per_task):,}")
    executor.run(
        _encode_checked,
        [
            (
                b,
                n,
                (
                    sum(scan_n[file_idx[f]] for f in fs),
                    fs,
                    b,
                    str(root),
                    cols,
                    key_cols,
                    specs,
                    partition,
                    tuple(hashed),
                    range_mode,
                    n_buckets,
                    schema,
                ),
            )
            for b, (fs, n) in enumerate(batches)
        ],
        on_encode,
        prog,
        "encode",
    )
    prog.finish("encode")
    if sum(written.values()) != n_rows:
        raise RuntimeError(f"prep: encoded {sum(written.values()):,} rows, expected {n_rows:,}")
    if n_buckets:
        brows = {-1 - k: v for k, v in written.items()}
        binputs = {-1 - k: v for k, v in accepted.items()}
        _sweep(root / "_buckets", {n for v in binputs.values() for n in v}, "bucket")
        written, accepted, seen = {}, {}, set()
        prog.add_stage("split", {b: max(brows.get(b, 1), 1) for b in range(n_buckets)})
        prog.start("split")
        executor.run(
            _split_checked,
            [
                (b, brows.get(b, 1), (brows.get(b, 0), b, str(root), sorted(binputs.get(b, []))))
                for b in range(n_buckets)
            ],
            on_encode,
            prog,
            "split",
        )
        prog.finish("split")
        remove_dir(root / "_buckets")
        if sum(written.values()) != n_rows:
            raise RuntimeError(f"prep: split {sum(written.values()):,} rows, expected {n_rows:,}")
    _sweep(root / "shards", {n for v in accepted.values() for n in v}, "piece")

    # ---------------- merge (only shards split into many pieces) ----------------
    pieces: dict[int, list[str]] = {sid: sorted(v) for sid, v in accepted.items() if v}
    to_merge = [s_ for s_, v in pieces.items() if len(v) > max_pieces]
    if to_merge:
        prog.add_stage("merge", {s_: max(written.get(s_, 1), 1) for s_ in to_merge})
        prog.start("merge")
        log.debug(
            "prep: merging %d of %d shards (more than %d pieces each)", len(to_merge), len(pieces), max_pieces
        )

        merged_from: dict[int, list[str]] = {}

        def on_merge(tid, r):
            if tid in merged_from:  # a second result for the same task: keep the first
                return
            if r["rows"] != written.get(tid):
                raise RuntimeError(
                    f"prep: merged shard {tid} has {r['rows']:,} rows, expected {written.get(tid):,}"
                )
            merged_from[tid] = pieces[tid]
            pieces[tid] = [r["file"]]

        executor.run(
            _merge_task,
            [(s_, written.get(s_, 1), (s_, str(root), pieces[s_])) for s_ in to_merge],
            on_merge,
            prog,
            "merge",
        )
        prog.finish("merge")
        _remove([root / "shards" / n for v in merged_from.values() for n in v])
        _sweep(root / "shards", {n for v in pieces.values() for n in v}, "merged")
    else:
        log.debug("prep: no merge needed (at most %d pieces per shard)", max_pieces)

    shutil.rmtree(codes_dir, ignore_errors=True)
    shards = [
        {"id": int(s_), "files": [f"shards/{p}" for p in pieces[s_]], "rows": int(written[s_])}
        for s_ in sorted(pieces)
        if written.get(s_)
    ]
    columns = pl.scan_parquet(str(root / shards[0]["files"][0])).collect_schema().names()
    meta = {
        "version": 1,
        "partition": partition,
        "shards": shards,
        "fes": {k: v for k, v in fe_meta.items() if k in set(fe_names)},
        "clusters": {k: fe_meta[k] for k in cl_names},
        "columns": columns,
        "n_rows": int(n_rows),
        "target_rows": target_rows,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prep_seconds": round(time.time() - t_start, 1),
        "prep_mode": "distributed",
        "prep_version": __version__,
        "shard_assignment": "range" if range_mode else "lpt",
        "shuffle": f"two-level ({n_buckets} buckets)" if n_buckets else "direct",
        "source": source_meta if source_meta is not None else {"kind": "files"},
    }
    (root / META).write_text(json.dumps(meta, indent=1))
    log.info("done prep: %s; %s", plural(len(shards), "shard"), fmt_td(time.time() - t_start))
    return Dataset.open(root)
