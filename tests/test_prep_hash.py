"""prep's source checksum: the distributed prep hashes the source files in its scan tasks, on
the workers, not one at a time on the coordinator (H's 901 files took 4.1 h there), and every
prep keeps each file's sha256 by path, size and modification time, so preps of an unchanged
source don't read it again."""

import hashlib
import logging
import os

import pytest

import dfeols
import importlib

prep_mod = importlib.import_module("dfeols.prep")
from dfeols.synth import InfluencerDGP, generate, load_truth


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv("DFEOLS_HASH_CACHE", str(d))
    return d


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    r = tmp_path_factory.mktemp("raw")
    generate(r, InfluencerDGP(n_accounts=60, accounts_per_chunk=15, spells_logmean=2.0, weeks=20), verbose=False)
    return r, load_truth(r)


def _manifest(raw):
    shas = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.glob("*.parquet"))}
    lines = "".join(f"{shas[n]}  {n}\n" for n in sorted(shas))
    return shas, hashlib.sha256(lines.encode()).hexdigest()


def _no_hashing(*a, **k):
    raise AssertionError("a file was read for its sha256")


def test_file_sha256_cache(tmp_path, cache, monkeypatch):
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 1000)
    want = hashlib.sha256(f.read_bytes()).hexdigest()
    assert prep_mod.cached_sha256(str(f)) is None
    assert prep_mod.file_sha256(str(f)) == want
    assert len(list(cache.iterdir())) == 1
    with monkeypatch.context() as m:
        m.setattr(prep_mod, "_sha256_file", _no_hashing)
        assert prep_mod.file_sha256(str(f)) == want  # from the cache
    f.write_bytes(b"y" * 1000)  # same size; a new mtime
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert prep_mod.cached_sha256(str(f)) is None
    assert prep_mod.file_sha256(str(f)) == hashlib.sha256(b"y" * 1000).hexdigest()
    f.write_bytes(b"y" * 999)  # a new size
    assert prep_mod.cached_sha256(str(f)) is None


def test_cache_off(tmp_path, monkeypatch):
    monkeypatch.setenv("DFEOLS_HASH_CACHE", "off")
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert prep_mod.hash_cache_dir() is None
    assert prep_mod.file_sha256(str(f)) == hashlib.sha256(b"abc").hexdigest()
    assert prep_mod.cached_sha256(str(f)) is None


def test_unwritable_cache_still_hashes(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("DFEOLS_HASH_CACHE", str(blocker / "sub"))  # a folder under a file
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert prep_mod.file_sha256(str(f)) == hashlib.sha256(b"abc").hexdigest()


@pytest.mark.parametrize("execname", ["serial", "dask"])
def test_distributed_prep_hashes_in_scan_tasks(raw, tmp_path, cache, monkeypatch, caplog, execname):
    r, truth = raw
    shas, value = _manifest(r)
    src = str(r / "*.parquet")
    if execname == "dask":
        distributed = pytest.importorskip("distributed")
        lc = distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None)
        client = distributed.Client(lc)
        ex = dfeols.DaskExecutor(client, max_workers=2, tick=0.5)
    else:
        ex = dfeols.SerialExecutor()
    kw = dict(partition="id_a", target_rows=5000, executor=ex, **truth["prep"])
    try:
        # the coordinator reads no file whole: they are hashed in the scan tasks
        real = prep_mod._sha256_file
        calls = []
        if execname == "dask":
            monkeypatch.setattr(prep_mod, "_sha256_file", _no_hashing)  # workers keep theirs
        else:
            monkeypatch.setattr(prep_mod, "_sha256_file", lambda p: calls.append(p) or real(p))
        with caplog.at_level(logging.DEBUG, logger="dfeols"):
            a = dfeols.prep(src, shard_dir=tmp_path / "a", **kw)
        src_meta = a.meta["source"]
        assert {f["name"]: f["sha256"] for f in src_meta["files"]} == shas
        assert src_meta["checksum"]["value"] == value and src_meta["checksum"]["of"] == "manifest"
        assert f"{len(shas)} source file(s) hashed in the scan tasks" in caplog.text  # at debug
        # nothing about hashing at INFO (log_output.md: routine mechanics are debug)
        assert not [r for r in caplog.records if r.levelno >= logging.INFO and "sha256" in r.getMessage()]
        if execname == "serial":
            assert len(calls) == len(shas)  # each once, in its scan task
        assert len(list(cache.iterdir())) == len(shas)  # the tasks filled the cache
        # a second prep of the unchanged source reads none of them again
        monkeypatch.setattr(prep_mod, "_sha256_file", _no_hashing)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="dfeols"):
            b = dfeols.prep(src, shard_dir=tmp_path / "b", **kw)
        assert b.meta["source"]["checksum"] == src_meta["checksum"]
        assert f"({len(shas)} from the cache)" in caplog.text
        assert "hashed in the scan tasks" not in caplog.text
    finally:
        if execname == "dask":
            client.close()
            lc.close()


def test_checksum_false_hashes_nothing(raw, tmp_path, cache, monkeypatch):
    r, truth = raw
    monkeypatch.setattr(prep_mod, "_sha256_file", _no_hashing)
    ds = dfeols.prep(
        str(r / "*.parquet"), shard_dir=tmp_path / "s", partition="id_a", target_rows=5000,
        executor=dfeols.SerialExecutor(), checksum=False, **truth["prep"],
    )  # fmt: skip
    assert "checksum" not in ds.meta["source"] and not cache.exists()
