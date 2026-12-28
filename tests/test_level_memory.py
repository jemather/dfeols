"""Plan C's parts of A within a worker's memory (taxi2009, OSCER 2026-11-09: the full-year fit
died in round 1, four 24 GB workers killed summing shards' parts whose limit came from the
coordinator's memory, and its rerun died in round 2, which rebuilt each shard's part of A when
it recomputed round 1). Shards cap their part by the worker's memory, combines add their
inputs one at a time and fall back to the diagonal blocks, then to nothing, before passing
it, and round 2 builds no part of A. Plus: round 2's linear maps go to the workers once."""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

import dfeols
from dfeols import crossing as cx
from dfeols import worker as wk
from dfeols.executors import DaskExecutor

sys.path.insert(0, str(Path(__file__).parent))
from simdata import sim_panel

OFFS = np.array([0, 30, 50])


def _parts(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        r, c = rng.integers(0, 50, 80), rng.integers(0, 50, 80)
        S = sp.csr_matrix((rng.random(80), (r, c)), shape=(50, 50))
        S = (S + S.T).tocoo()
        out.append(
            {
                "full": True,
                "blocks": True,
                "nnz": S.nnz,
                "r": S.row.astype(np.int32),
                "c": S.col.astype(np.int32),
                "v": S.data,
            }
        )
    return out


def _peak(parts, blocks: bool) -> int:
    """Largest (sum so far + next part) nonzeros while combine_parts adds the parts."""
    fe_of = np.repeat(np.arange(2), np.diff(OFFS))
    S, peak = None, 0
    for p in parts:
        M = cx.part_matrix(p, 50)
        if blocks:
            M = cx._blocks_only(M, fe_of)
        peak = max(peak, (S.nnz if S is not None else 0) + M.nnz)
        S = M if S is None else S + M
    return peak


@pytest.mark.parametrize("room", ["all", "blocks", "none"])
def test_combine_within_worker_memory(room, monkeypatch):
    # the combine's own room only: no cap on its sum, no shard cache beside it
    monkeypatch.setattr(cx, "SUM_INPUT_SHARE", 1e6)
    monkeypatch.setattr(cx, "_cache_in_use", lambda: 0)
    parts = _parts()
    inputs = sum(cx._part_bytes(p) for p in parts)
    full, blocks = _peak(parts, False), _peak(parts, True)
    assert blocks < full
    n = {"all": full, "blocks": (full + blocks) // 2, "none": blocks - 1}[room]
    wb = (inputs + cx.MERGE_BYTES * n) / cx.WORKER_SHARE
    out = cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9, worker_bytes=wb)
    ref = cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9)  # no worker limit: all of A
    if room == "all":
        assert out["full"] and out["nnz"] == ref["nnz"]
        np.testing.assert_array_equal(out["data"], ref["data"])
    elif room == "blocks":
        assert not out["full"] and out["blocks"] and "worker" in out["reason"]
        fe_of = np.repeat(np.arange(2), np.diff(OFFS))
        want = cx._blocks_only(cx.part_matrix(ref, 50), fe_of)
        got = cx.part_matrix(out, 50)
        assert abs(got - want).max() < 1e-12 and got.nnz == want.nnz
    else:
        assert not out["blocks"] and "worker" in out["reason"]
        # the coordinator then has no blocks either (LevelGram's rule for such a sum)
        g = cx.LevelGram(OFFS, ["a", "b"], 10**9)
        g.add(out, None)
        A, B = g.finish()
        assert A is None and B is None


def test_part_budget_from_worker_memory():
    assert cx.part_budget(24 * 10**9) == int(0.6 * 24e9 / (cx.NNZ_BYTES * 4))
    assert cx.worker_bytes(DaskExecutor(None, worker_memory=7 * 10**9)) == 7 * 10**9


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    return dfeols.prep(
        d,
        shard_dir=tmp_path_factory.mktemp("s"),
        partition="id_a",
        fixed_effects=["spell", "cw", "week"],
        target_rows=3000,
    )


F = "eng ~ feat + posts | spell + cw + week"


def _fit(ds, path, **kw):
    return dfeols.fit(ds, F, workdir=str(path), crossing_fe="iterate", log_every=1e9, iter_tol=1e-12, **kw)


def test_shard_parts_capped_by_worker_memory(ds, tmp_path, monkeypatch):
    """Parts over the worker's cap leave level space (the pass-per-step fallback), same answer."""
    a = _fit(ds, tmp_path / "a")
    assert a.options["crossing_cg"]["mode"] == "level"
    monkeypatch.setattr(cx, "WORKER_SHARE", 1e-12)  # every part over the cap, blocks too
    with pytest.warns(cx.SlowConvergenceWarning, match="worker"):
        b = _fit(ds, tmp_path / "b")
    assert b.options["crossing_cg"]["mode"] == "pass"
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-9)
    np.testing.assert_allclose(a.vcov(), b.vcov(), rtol=1e-8)


def test_round2_builds_no_part_of_A(ds, tmp_path, monkeypatch):
    calls = []
    orig = wk._dummy_gram

    def spy(plan, *a, **kw):
        calls.append(plan.level_nnz)
        return orig(plan, *a, **kw)

    monkeypatch.setattr(wk, "_dummy_gram", spy)
    r = _fit(ds, tmp_path, cache=False)
    assert r.options["crossing_cg"]["mode"] == "level"
    assert len(calls) == len(ds.shards) and all(calls)  # round 1 only


class _Client:
    def __init__(self):
        self.sent = []

    def submit(self, fn, *args, key=None, **kw):
        self.sent.append((fn, args, key))
        return f"future-{len(self.sent)}"


def test_shared_dict_of_arrays_sent_once_as_a_task():
    """A task, not scatter(broadcast=True): see DaskExecutor._scatter_shared."""
    from dfeols.executors import _unbox

    lin = {"A": np.zeros((10, 2)), "G": np.zeros((200_000, 3)), "fs": {"G": np.zeros(10)}}
    small = {"A": np.zeros(3)}
    ex = DaskExecutor(_Client())
    tasks = [(i, 1, ("plan", i, [f"f{i}"], lin, small)) for i in range(5)]
    shared = ex._scatter_shared(tasks, "r1")
    assert list(shared) == [id(lin)] and len(ex.client.sent) == 1 and shared[id(lin)][1] == {}
    fn, args, key = ex.client.sent[0]
    assert fn(*args) is lin and key == "dfeols-shared-r1-0" and fn is _unbox


def _shard(n_local: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    n = 3000
    local = [rng.integers(0, 600, n)] + [rng.integers(0, 900, n) for _ in range(n_local - 1)]
    local = [wk.densify(c)[0] for c in local]
    L = [1500, 900]
    offs = np.r_[0, np.cumsum(L)]
    gcodes = np.vstack([rng.integers(0, L[0], n) + offs[0], rng.integers(0, L[1], n) + offs[1]])
    w = rng.random(n) + 0.5
    Dm = sp.csr_matrix((np.ones(2 * n), (np.tile(np.arange(n), 2), gcodes.ravel())), shape=(n, int(offs[-1])))
    return local, gcodes, w, Dm, int(offs[-1]), offs


@pytest.mark.parametrize("n_local", [1, 2])
def test_part_size_counts_the_part_before_building_it(n_local):
    from types import SimpleNamespace

    local, gcodes, w, Dm, P, offs = _shard(n_local)
    plan = SimpleNamespace(global_fes=[("a", "a", 1500), ("b", "b", 900)])
    DD = wk._dummy_gram(plan, local, w, Dm, gcodes, P, sparse_out=True).tocoo()
    DD.sum_duplicates()
    fe_of = np.repeat([0, 1], [1500, 900])
    blocks = int((fe_of[DD.row] == fe_of[DD.col]).sum())
    # the count is the pattern (crossing levels sharing a local group or component): at least
    # what the part stores (entries that cancel exactly, and a Schur block's structural zeros,
    # are counted), and close to it
    g = wk._local_groups(local)
    pat = wk._pattern_nnz(np.tile(g, 2), gcodes.ravel(), P, 10**12, exact=True)
    bpat = sum(wk._pattern_nnz(g, gcodes[i], P, 10**12, exact=True) for i in range(2))
    assert DD.nnz <= pat <= 1.05 * DD.nnz and blocks <= bpat <= 1.05 * blocks
    assert wk._part_size(local, gcodes, P, 10**9)["full"]
    at = wk._part_size(local, gcodes, P, pat)
    assert at["full"] and at["nnz"] == pat
    below = wk._part_size(local, gcodes, P, pat - 1)
    assert not below["full"] and below["blocks"]
    at = wk._part_size(local, gcodes, P, bpat)
    assert not at["full"] and at["blocks"] and at["block_nnz"] == bpat
    assert not wk._part_size(local, gcodes, P, bpat - 1)["blocks"]
    # the blocks built one crossing FE at a time are the full part's diagonal blocks
    B = sum(
        wk._dummy_gram(plan, local, w, wk._fe_matrix(gcodes[i], P), gcodes[i : i + 1], P, True)
        for i in range(2)
    ).tocsr()
    full = DD.tocsr()
    keep = sp.csr_matrix((np.ones(DD.nnz), (DD.row, DD.col)), shape=(P, P)).multiply(
        sp.csr_matrix(fe_of[:, None] == fe_of[None, :])
    )
    assert abs(B - full.multiply(keep != 0)).max() < 1e-10


def test_part_over_the_cap_is_never_built(ds, tmp_path, monkeypatch):
    calls = []
    orig = wk._dummy_gram

    def spy(*a, **kw):
        calls.append(1)
        return orig(*a, **kw)

    monkeypatch.setattr(wk, "_dummy_gram", spy)
    a = _fit(ds, tmp_path / "a")
    assert calls and a.options["crossing_cg"]["mode"] == "level"
    calls.clear()
    monkeypatch.setattr(cx, "part_budget", lambda wb, fan_in=4: 1)
    with pytest.warns(cx.SlowConvergenceWarning):
        b = _fit(ds, tmp_path / "b")
    assert not calls and b.options["crossing_cg"]["mode"] == "pass"
    np.testing.assert_allclose(a.coef(), b.coef(), rtol=1e-9)


def test_the_shard_cache_counts_against_a_combine(monkeypatch):
    # plan C's shard state shares the worker with the combines (ZTF base6 S3, OSCER 36494466)
    monkeypatch.setattr(cx, "SUM_INPUT_SHARE", 1e6)
    parts = _parts()
    inputs = sum(cx._part_bytes(p) for p in parts)
    wb = (inputs + cx.MERGE_BYTES * _peak(parts, False)) / cx.WORKER_SHARE
    monkeypatch.setattr(cx, "_cache_in_use", lambda: 0)
    assert cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9, worker_bytes=wb)["full"]
    monkeypatch.setattr(cx, "_cache_in_use", lambda: int(cx.MERGE_BYTES * _peak(parts, False)))
    out = cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9, worker_bytes=wb)
    assert not out["blocks"] and "worker" in out["reason"]


def test_a_sum_too_large_for_the_next_combine_gives_up_a(monkeypatch):
    """Dask gathers a combine's inputs before it runs: four sums past a worker killed every worker
    the combine was retried on (ZTF base6 S3, OSCER 36494466, 21 of them). A sum fan_in of which
    would not fit in SUM_INPUT_SHARE of a worker gives up A instead, for the shards still to run too."""
    monkeypatch.setattr(cx, "_cache_in_use", lambda: 0)
    parts = _parts()
    ref = cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9)
    n = ref["nnz"]
    P = int(OFFS[-1])
    # a worker whose combine room fits the sum, but four such sums not
    wb_fit = cx.FAN_IN * (cx.SUM_BYTES * n + 8 * (P + 1)) / cx.SUM_INPUT_SHARE
    room = sum(cx._part_bytes(p) for p in parts) + cx.MERGE_BYTES * _peak(parts, False)
    wb = max(wb_fit, room / cx.WORKER_SHARE)
    assert cx.sum_budget(int(wb) + 1, P) >= n
    out = cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9, worker_bytes=int(wb) + 1)
    assert out["full"] and out["nnz"] == n
    small = wb_fit / 4  # four of its sums would not fit; its own room still does
    monkeypatch.setattr(cx, "WORKER_SHARE", 1e6)
    out = cx.combine_parts(*parts, offs=OFFS, max_nnz=10**9, worker_bytes=small, token="sumcap")
    assert not out["blocks"] and out["nnz"] == 0 and "in one combine" in out["reason"]
    assert cx.over_flag("sumcap", "blocks")


def test_sum_budget_at_oscer_scale():
    # 24 GB workers, ZTF base6's 3,476,028 exposure levels: ~197M nonzeros a sum (2.4 GB)
    n = cx.sum_budget(24 * 10**9, 3_476_028)
    assert 190e6 < n < 200e6
    assert cx.FAN_IN * (cx.SUM_BYTES * n + 8 * 3_476_029) <= cx.SUM_INPUT_SHARE * 24e9


def test_iterate_worker_estimate_holds_the_regressor_block_once(ds):
    """Plan C's tasks hold no more of [Y X] than the sparse crossing-FE path's (measured
    2026-12-25, both in blocks: round 1 at 2.1 copies + 0.5 GB, round 2 at 3.1 + 0.5, a CG
    step less), so its estimate counts the block as that path does (worker_gb, WORKER_COPIES),
    plus the level arrays. Two more copies once refused fpp cbin's 259-regressor fit (26.6 GB
    vs 19.9 on the default path)."""
    from dfeols.estimate import estimate_worker_gb, iterate_level_gb, worker_gb

    it = dfeols.build_plan(ds, F, crossing_fe="iterate")
    assert it.crossing_iterate
    rows, n_cols = 2_000_000, len(ds.columns)
    m = len(it.formula.depvars)
    got = estimate_worker_gb(it, rows, n_cols)
    assert got == pytest.approx(worker_gb(rows, n_cols, m, it.k_x, 0, path="sparse") + iterate_level_gb(it, rows))


def _store_shard(stores, bms, weeks, seed=0, dens=0.6):
    """A shard shaped as Kilts': bm^store and store^wk local, bm^wk crossing (synthetic)."""
    rng = np.random.default_rng(seed)
    st, bm, wkk = [], [], []
    for s in range(stores):
        b, t = np.nonzero(rng.random((bms, weeks)) < dens)
        st.append(np.full(len(b), s))
        bm.append(b)
        wkk.append(t)
    st, bm, wkk = map(np.concatenate, (st, bm, wkk))
    n = len(st)

    def codes(*a):
        k = np.zeros(n, np.int64)
        for x in a:
            k = k * (int(x.max()) + 1) + x
        return np.unique(k, return_inverse=True)[1]

    g = codes(bm, wkk)
    P = int(g.max()) + 1
    Dm = sp.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, P))
    return [codes(bm, st), codes(st, wkk)], g, P, Dm, rng.random(n) + 0.5


@pytest.mark.parametrize("third", [False, True])
def test_part_built_a_component_at_a_time_is_the_same(third):
    """_projected_part (Kilts 37306740) gives D'W D - D'W P_L D as the one product of sparse
    matrices did, folded in chunks that share crossing levels, rows of no weight left out."""
    loc, g, P, Dm, w = _store_shard(5, 25, 15, seed=3)
    if third:
        loc.append(np.unique(loc[1] % 7, return_inverse=True)[1])  # a third local FE
    w[:4] = 0.0
    old = (Dm.T @ sp.diags(w) @ Dm - wk._projected_dummy_gram(loc, w, Dm)).toarray()
    new = wk._projected_part(loc, w, Dm, chunk=40, small=0)
    np.testing.assert_allclose(new.toarray(), old, atol=1e-12)
    assert new.has_canonical_format


def test_part_build_peak_within_what_the_estimate_counts():
    """Kilts 37306740: 48 GB workers killed building parts of A that the estimate counted at
    NNZ_BYTES a nonzero; as one product of sparse matrices they took ~140 at the peak. Built a
    component at a time, the peak (numpy's allocations) stays under NNZ_BYTES."""
    import tracemalloc

    loc, g, P, Dm, w = _store_shard(3, 70, 40)
    tracemalloc.start()
    DD = wk._projected_part(loc, w, Dm, chunk=1 << 20, small=0)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert DD.nnz > 4_000_000
    assert peak / DD.nnz < cx.NNZ_BYTES


def test_a_large_part_is_said_in_the_worker_log_first(capsys, monkeypatch):
    """The worker's stderr (its .err file) has the shard's sizes before a large part is built,
    so a worker killed while building it leaves them."""
    monkeypatch.setattr(wk, "PART_NOTE_GB", 0.0)
    loc, g, P, Dm, w = _store_shard(2, 10, 6)
    wk._part_note(3237, len(w), loc, P, {"full": True, "blocks": True, "nnz": 1_234_567}, False)
    err = capsys.readouterr().err
    assert "shard 3237: building its part of A" in err and "1,234,567 nonzeros" in err
    monkeypatch.setattr(wk, "PART_NOTE_GB", 1.0)
    wk._part_note(3237, len(w), loc, P, {"full": True, "blocks": True, "nnz": 1000}, False)
    assert capsys.readouterr().err == ""
