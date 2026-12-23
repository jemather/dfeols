# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Ted Matherly
"""Out-of-core preparation: encode fixed effects and clusters, check nesting,
and write the data as Parquet shards partitioned by a key.

Everything runs on Polars LazyFrames with the streaming engine, so the full
data never has to fit in memory. Shards go to `shard_dir`, which should be on a
filesystem every worker can read (e.g. a shared scratch/temp filesystem).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from .executors import holds_pool
from .formula import fe_column, fe_components, parse
from .rowhash import ALGORITHM as ROWSET
from .rowhash import column_bits, hexdigest, rowset

log = logging.getLogger("dfeols")

META = "dfeols_meta.json"
WORK_DIRS = ("shards", "_staging", "_buckets", "_codes", "_scan")


def remove_dir(path: Path) -> None:
    """Delete a folder by renaming it out of the way first, so a new one can be
    created at once and a slow delete on a parallel filesystem cannot race
    with new writes ("Directory not empty" when a straggler still writes)."""
    if not path.exists():
        return
    trash = path.parent / f".{path.name}.deleting-{uuid.uuid4().hex[:8]}"
    os.replace(path, trash)
    shutil.rmtree(trash, ignore_errors=True)
    if trash.exists():
        log.warning("prep: could not fully delete %s; remove it by hand", trash)


def clear_incomplete(root: Path) -> None:
    """Remove what an interrupted prep left in `root` (shards, staging, code
    tables). Without the metadata file the directory is not a dataset, and
    stale piece files would otherwise be picked up as part of the new one."""
    if (root / META).exists():
        return
    stale = [root / d for d in WORK_DIRS if (root / d).exists()]
    if stale:
        log.warning("prep: %s has no %s (an earlier prep did not finish); clearing it", root, META)
        for d in stale:
            remove_dir(d)


@dataclass
class Dataset:
    """A prepared, sharded dataset, as written by `prep`.

    Open an existing one with `Dataset.open(shard_dir)`; `fit` also accepts the folder.

    Attributes
    ----------
    root : Path
        The shard directory.
    partition : list of str
        The partition key.
    shards : list of dict
        One entry per shard: `"id"`, `"files"` and `"rows"`.
    fes, clusters : dict
        The encoded FEs and cluster variables: name -> `{"column", "n_levels",
        "nested_in_partition"}`.
    columns : list of str
        The data columns.
    n_rows : int
        Rows in all shards.
    meta : dict
        The full `dfeols_meta.json`, including the source's checksum.
    """

    root: Path
    partition: list[str]
    shards: list[dict]  # {"id", "files", "rows"}
    fes: dict[str, dict]  # name -> {"column", "n_levels", "nested_in_partition"}
    clusters: dict[str, dict]  # name -> same, used for vcov
    columns: list[str]
    n_rows: int
    meta: dict = field(default_factory=dict)

    @classmethod
    def open(cls, root: str | os.PathLike) -> Dataset:
        """Open the prepared dataset in shard directory `root`."""
        root = Path(root)
        m = json.loads((root / META).read_text())
        return cls(
            root=root,
            partition=m["partition"],
            shards=m["shards"],
            fes=m["fes"],
            clusters=m["clusters"],
            columns=m["columns"],
            n_rows=m["n_rows"],
            meta=m,
        )

    def shard_paths(self, shard: dict) -> list[str]:
        """Full paths of one shard's Parquet files."""
        return [str(self.root / f) for f in shard["files"]]

    def scan(self, columns: list[str] | None = None) -> pl.LazyFrame:
        """All shards as one Polars LazyFrame, optionally only `columns`."""
        files = [str(self.root / f) for s in self.shards for f in s["files"]]
        lf = pl.scan_parquet(files)
        return lf.select(columns) if columns else lf

    def __repr__(self) -> str:
        return (
            f"Dataset({self.root}, rows={self.n_rows:,}, shards={len(self.shards)}, "
            f"partition={self.partition}, fes={list(self.fes)}, clusters={list(self.clusters)})"
        )


def _scan(source) -> pl.LazyFrame:
    if isinstance(source, pl.LazyFrame):
        return source
    if isinstance(source, pl.DataFrame):
        return source.lazy()
    try:
        import pandas as pd

        if isinstance(source, pd.DataFrame):
            return pl.from_pandas(source).lazy()
    except ImportError:
        pass
    s = str(source)
    if s.endswith(".csv") or s.endswith(".csv.gz"):
        return pl.scan_csv(s)
    return pl.scan_parquet(s)


def _lpt_bins(sizes: np.ndarray, n_bins: int) -> np.ndarray:
    """Longest-processing-time bin packing. Returns the bin of each item."""
    order = np.argsort(-sizes, kind="stable")
    heap = [(0, b) for b in range(n_bins)]
    heapq.heapify(heap)
    out = np.empty(len(sizes), dtype=np.int64)
    for i in order:
        load, b = heapq.heappop(heap)
        out[i] = b
        heapq.heappush(heap, (load + int(sizes[i]), b))
    return out


def _nested(lf: pl.LazyFrame, inner: str, outer: list[str]) -> bool:
    """True if every level of column `inner` maps to one combination of `outer`."""
    outer_key = pl.struct(outer) if len(outer) > 1 else pl.col(outer[0])
    k = (
        lf.group_by(inner)
        .agg(outer_key.n_unique().alias("_k"))
        .select(pl.col("_k").max())
        .collect(engine="streaming")
        .item()
    )
    return k is None or k <= 1


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def hash_cache_dir() -> Path | None:
    """Where source files' sha256 are kept between preps: DFEOLS_HASH_CACHE (a folder, or
    "off"), else $XDG_CACHE_HOME/dfeols/sha256, else ~/.cache/dfeols/sha256."""
    v = os.environ.get("DFEOLS_HASH_CACHE")
    if v:
        return None if v.strip().lower() in ("off", "0", "none", "false") else Path(v)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "dfeols" / "sha256"


def _hash_cache_entry(path: str) -> tuple[Path | None, dict]:
    """The cache file for `path` and the file's identity (resolved path, size, mtime_ns)."""
    p = Path(path).resolve()
    st = p.stat()
    ident = {"path": str(p), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    d = hash_cache_dir()
    if d is None:
        return None, ident
    return d / (hashlib.sha256(str(p).encode()).hexdigest()[:32] + ".json"), ident


def cached_sha256(path: str) -> str | None:
    """The file's sha256 from the cache if its path, size and modification time are those it
    was hashed at, else None."""
    f, ident = _hash_cache_entry(path)
    if f is None:
        return None
    try:
        e = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if all(e.get(k) == v for k, v in ident.items()) and isinstance(e.get("sha256"), str):
        return e["sha256"]
    return None


def file_sha256(path: str) -> str:
    """The file's sha256, from the cache (cached_sha256) or read whole and then cached. A
    cache that can't be written is skipped: the hash is still returned."""
    h = cached_sha256(path)
    if h is not None:
        return h
    f, before = _hash_cache_entry(path)
    h = _sha256_file(path)
    if f is None:
        return h
    _, after = _hash_cache_entry(path)
    if after != before:  # changed while it was read: don't cache that hash
        return h
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps({**before, "sha256": h}))
        os.replace(tmp, f)
    except OSError as e:
        log.debug("prep: sha256 cache not written for %s: %s", path, e)
    return h


def source_info(source, checksum: bool = True, hashes: dict | None = None) -> dict:
    """What prep read, for dfeols_meta.json and the records' provenance.data: the files
    (name, path, bytes, sha256, Parquet row count) and one checksum: the file's sha256,
    for several files the sha256 of their `sha256sum` lines (sorted by name), or, for an
    in-memory frame, a dfeols-rowset-v1 content hash. A LazyFrame gets no checksum.

    Each file's sha256 comes from `hashes` (resolved path -> sha256: the distributed prep's
    scan tasks hash the files on the workers), else from file_sha256 here, one file at a
    time (cached between preps: H's 901 files took 4.1 h on the coordinator)."""
    if isinstance(source, pl.LazyFrame):
        return {"kind": "lazyframe"}
    if isinstance(source, pl.DataFrame) or hasattr(source, "to_numpy"):
        df = source if isinstance(source, pl.DataFrame) else pl.from_pandas(source)
        info: dict = {"kind": "frame", "rows": df.height, "columns": len(df.columns)}
        if checksum:
            cols = []
            for c in df.columns:
                try:
                    column_bits(df[c].head(1))
                    cols.append(c)
                except TypeError:
                    pass
            info["checksum"] = {
                "algorithm": ROWSET,
                "value": hexdigest(rowset(df, cols)),
                "of": "in-memory",
                "method": ROWSET,
            }
            if len(cols) < len(df.columns):
                info["checksum"]["columns"] = cols
        return info
    from .prep_dist import _files

    try:
        files = _files(source)
    except ValueError:  # not Parquet: a single CSV file
        files = [str(source)]
    t0 = time.time()
    entries = []
    hashes = hashes or {}
    n_cached = n_given = 0
    for f in files:
        p = Path(f).resolve()
        e: dict = {"name": p.name, "path": str(p), "bytes": p.stat().st_size}
        if checksum:
            if str(p) in hashes:
                e["sha256"] = hashes[str(p)]
                n_given += 1
            else:
                h = cached_sha256(str(p))
                n_cached += h is not None
                e["sha256"] = h if h is not None else file_sha256(str(p))
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            e["rows"] = pq.read_metadata(str(p)).num_rows
        entries.append(e)
    info = {"kind": "files", "files": entries}
    if all("rows" in e for e in entries):
        info["rows"] = sum(e["rows"] for e in entries)
    if checksum:
        if len(entries) == 1:
            info["checksum"] = {"algorithm": "sha256", "value": entries[0]["sha256"], "of": "file"}
        else:
            lines = "".join(f"{e['sha256']}  {e['name']}\n" for e in sorted(entries, key=lambda e: e["name"]))
            info["checksum"] = {
                "algorithm": "sha256",
                "value": hashlib.sha256(lines.encode()).hexdigest(),
                "of": "manifest",
                "method": "sha256 of the files' sha256sum lines (hash, two spaces, base name), "
                "sorted by name",
            }
        src = [f"{n_cached} from the cache"] if n_cached else []
        if n_given:
            src.append(f"{n_given} hashed on the workers")
        # all hashed in prep's scan tasks: prep_dist has said so (BYZ 37164698 had both lines)
        (log.debug if n_given == len(entries) else log.info)(
            "prep: sha256 of %d source file(s) in %.0fs%s",
            len(entries), time.time() - t0, f" ({', '.join(src)})" if src else "",
        )  # fmt: skip
    return info


@holds_pool(open_ended=False)
def prep(
    source,
    *,
    shard_dir: str | os.PathLike,
    partition: str | list[str],
    formula: str | None = None,
    fixed_effects: list[str] = (),
    clusters: list[str] = (),
    keep: list[str] | None = None,
    target_rows: int = 1_000_000,
    overwrite: bool = False,
    keep_staging: bool = False,
    executor=None,
    checksum: bool = True,
    **dist_options,
) -> Dataset:
    """Encode FEs and clusters and write the data as sharded Parquet.

    Parameters
    ----------
    source : str, path or frame
        Parquet path or glob, CSV path, or a Polars or pandas frame.
    shard_dir : str or path
        Output directory. Put it on the shared scratch or temp filesystem.
    partition : str or list of str
        Key whose groups never split across shards (e.g. `"id_a"`). FEs and clusters
        nested in this key are handled locally. `"auto"`: `dfeols plan` picks it for
        `formula` (the smallest crossing system among balanced keys that fit); the report
        is logged and kept in `dfeols_meta.json` under `"partition_plan"`.
    formula : str, optional
        With `partition="auto"`: the specification the shards are for. Its FEs must be among
        `fixed_effects`; its cluster, if any, is the only entry of `clusters`.
    fixed_effects : list of str
        FE specs to encode, e.g. `["spell", "week", "id_a^week"]`. Any FE used later in
        `fit` must be listed here.
    clusters : list of str
        Cluster variables to encode, e.g. `["id_a"]`.
    keep : list of str, optional
        Data columns to keep. Default all.
    target_rows : int, default 1_000_000
        Approximate rows per shard. Peak worker memory is about
        rows x (outcomes + regressors + dummies) x 8 bytes x 3.
    overwrite : bool, default False
        Replace a prepared dataset already in `shard_dir` (otherwise `FileExistsError`).
    keep_staging : bool, default False
        Keep the intermediate `_staging` folder after the shards are written, for debugging.
    executor : DaskExecutor, optional
        Run prep as map/reduce rounds on this executor's workers (Parquet input). Use it for
        data too large to stream on the coordinator; the output has the same structure.
    checksum : bool, default True
        Record the source's sha256 (files) or content hash (frames) in `dfeols_meta.json`;
        estimation records carry it. With an executor, the scan tasks hash the files on the
        workers. Each file's sha256 is kept by path, size and modification time in
        `$DFEOLS_HASH_CACHE` (default `~/.cache/dfeols/sha256`; `off` to disable), so a
        prep of an unchanged source doesn't read it again.
    **dist_options
        Tuning for the distributed path (`executor`): `rows_per_task`, `max_pieces`.

    Returns
    -------
    Dataset
        The prepared dataset, ready for `fit`.
    """
    from .lock import DirLock

    report = None
    if isinstance(partition, str) and partition == "auto":
        partition, report = _auto_partition(source, formula, fixed_effects, clusters, target_rows, executor)
    with DirLock(Path(shard_dir), what="shard folder"):
        ds = _prep(
            source,
            shard_dir=shard_dir,
            partition=partition,
            fixed_effects=fixed_effects,
            clusters=clusters,
            keep=keep,
            target_rows=target_rows,
            overwrite=overwrite,
            keep_staging=keep_staging,
            executor=executor,
            checksum=checksum,
            **dist_options,
        )
        if report is not None:  # dfeols_meta.json marks a finished prep: replace it whole
            m = dict(ds.meta, partition_plan=report)
            tmp = Path(shard_dir) / (META + ".tmp")
            tmp.write_text(json.dumps(m, indent=1))
            os.replace(tmp, Path(shard_dir) / META)
            ds = Dataset.open(shard_dir)
    return ds


def _auto_partition(source, formula, fixed_effects, clusters, target_rows, executor):
    """partition="auto": the key `dfeols plan` recommends for `formula` (planner.md,
    Interfaces; Ted 2026-10-28), with the report."""
    from .planner import format_report, plan

    if not formula:
        raise ValueError('partition="auto" needs formula=, the specification the shards are for')
    f = parse(formula)
    have = {"^".join(fe_components(x)) for x in fixed_effects}
    missing = [t.base for t in f.fe_terms if t.base not in have]
    if missing:
        raise ValueError(f"the formula's FEs {missing} are not in fixed_effects")
    if len(clusters) > 1:
        raise ValueError('partition="auto" plans for one cluster; give at most one in clusters')
    r = plan(
        source,
        formula,
        cluster=clusters[0] if clusters else None,
        target_rows=target_rows,
        profile=getattr(executor, "profile", None),
        workers=getattr(executor, "max_workers", None),
    )
    if not r["recommended"]:
        raise ValueError("dfeols plan recommends no partition key for this formula:\n" + format_report(r))
    log.info('prep: partition="auto" chose %s\n%s', r["recommended"], format_report(r))
    best = r["options"][0]
    for w in best["warnings"]:
        log.warning("prep: partition %s: %s", best["key"], w)
    return list(fe_components(r["recommended"])), r


def _prep(
    source,
    *,
    shard_dir,
    partition,
    fixed_effects,
    clusters,
    keep,
    target_rows,
    overwrite,
    keep_staging,
    executor,
    checksum=True,
    **dist_options,
) -> Dataset:
    if (
        executor is not None
        and not isinstance(source, (pl.DataFrame, pl.LazyFrame))
        and not hasattr(source, "to_numpy")
    ):
        from .prep_dist import prep_distributed

        return prep_distributed(
            source,
            shard_dir=shard_dir,
            partition=partition,
            fixed_effects=list(fixed_effects),
            clusters=list(clusters),
            keep=keep,
            target_rows=target_rows,
            overwrite=overwrite,
            executor=executor,
            checksum=checksum,
            **dist_options,
        )
    t_start = time.time()
    source_meta = source_info(source, checksum)
    root = Path(shard_dir)
    if (root / META).exists() and not overwrite:
        raise FileExistsError(f"{root} already holds a prepared dataset (overwrite=True to replace)")
    if overwrite:
        remove_dir(root)
    clear_incomplete(root)
    root.mkdir(parents=True, exist_ok=True)

    partition = [partition] if isinstance(partition, str) else list(partition)
    lf = _scan(source)
    schema = lf.collect_schema()
    if keep is not None:
        need = set(keep) | set(partition)
        for spec in list(fixed_effects) + list(clusters):
            need.update(fe_components(spec))
        lf = lf.select([c for c in schema.names() if c in need])
        schema = lf.collect_schema()

    key_cols = set(partition)
    specs: dict[str, list[str]] = {}
    for spec in list(fixed_effects) + list(clusters):
        comps = fe_components(spec)
        key_cols.update(comps)
        specs["^".join(comps)] = comps
    missing = key_cols - set(schema.names())
    if missing:
        raise KeyError(f"Columns not in data: {sorted(missing)}")

    lf = lf.drop_nulls(subset=sorted(key_cols))

    # Global integer codes for each FE / cluster spec (exact; no hashing).
    for name, comps in specs.items():
        col = fe_column(name)
        codes = lf.select(comps).unique().with_row_index(col).with_columns(pl.col(col).cast(pl.UInt32))
        lf = lf.join(codes, on=comps, how="inner")

    staging = root / "_staging"
    staging.mkdir(exist_ok=True)
    stage_file = staging / "encoded.parquet"
    log.info("── prep: %s -> %s", source if isinstance(source, (str, os.PathLike)) else "frame", root)
    log.debug("prep: encoding %d FE/cluster specs and staging data", len(specs))
    lf.sink_parquet(str(stage_file), engine="streaming")
    st = pl.scan_parquet(str(stage_file))
    n_rows = st.select(pl.len()).collect().item()
    log.info("sources: %s rows staged (%.0fs)", f"{n_rows:,}", time.time() - t_start)

    # Nesting checks and level counts.
    fe_meta: dict[str, dict] = {}
    for name in specs:
        col = fe_column(name)
        n_levels = int(st.select(pl.col(col).max()).collect().item()) + 1
        fe_meta[name] = {
            "column": col,
            "components": specs[name],
            "n_levels": n_levels,
            "nested_in_partition": _nested(st, col, partition),
        }
    cl_names = ["^".join(fe_components(c)) for c in clusters]
    for cname in cl_names:
        for fname in ["^".join(fe_components(f)) for f in fixed_effects]:
            fe_meta[fname].setdefault("nested_in_cluster", {})[cname] = _nested(
                st, fe_meta[fname]["column"], [fe_meta[cname]["column"]]
            )
    log.debug("prep: nesting checks done (%.0fs)", time.time() - t_start)

    # Assign partition groups to shards (LPT bin packing on row counts).
    counts = st.group_by(partition).agg(pl.len().cast(pl.Int64).alias("_n")).collect(engine="streaming")
    n_bins = max(1, int(np.ceil(n_rows / target_rows)))
    bins = _lpt_bins(counts["_n"].to_numpy(), n_bins)
    shard_map = counts.select(partition).with_columns(pl.Series("__shard", bins, dtype=pl.UInt32))
    big = int((counts["_n"] > target_rows).sum())
    if big:
        log.warning("prep: %d partition groups exceed target_rows on their own", big)

    out = root / "shards"
    (
        st.join(shard_map.lazy(), on=partition, how="inner").sink_parquet(
            pl.PartitionBy(str(out), key="__shard", include_key=False), mkdir=True, engine="streaming"
        )
    )

    # Collect shard files and row counts.
    shard_rows = (
        st.join(shard_map.lazy(), on=partition)
        .group_by("__shard")
        .agg(pl.len().alias("rows"))
        .collect(engine="streaming")
    )
    rows_by = dict(zip(shard_rows["__shard"].to_list(), shard_rows["rows"].to_list()))
    shards = []
    for d in sorted(out.iterdir()):
        if not d.is_dir():
            continue
        sid = int(d.name.split("=")[-1])
        files = sorted(str(p.relative_to(root)) for p in d.glob("*.parquet"))
        shards.append({"id": sid, "files": files, "rows": int(rows_by.get(sid, 0))})
    shards.sort(key=lambda s: s["id"])

    if not keep_staging:
        shutil.rmtree(staging, ignore_errors=True)

    columns = [c for c in st.collect_schema().names()]
    from . import __version__

    meta = {
        "version": 1,
        "prep_version": __version__,
        "partition": partition,
        "shards": shards,
        "fes": {k: v for k, v in fe_meta.items() if k in {"^".join(fe_components(f)) for f in fixed_effects}},
        "clusters": {k: fe_meta[k] for k in cl_names},
        "columns": columns,
        "n_rows": int(n_rows),
        "target_rows": target_rows,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prep_seconds": round(time.time() - t_start, 1),
        "source": source_meta,
    }
    (root / META).write_text(json.dumps(meta, indent=1))
    from .progress import fmt_td, plural

    log.info("done prep: %s; %s", plural(len(shards), "shard"), fmt_td(time.time() - t_start))
    return Dataset.open(root)
