"""Plan C's crossing-FE solve (dfeols.crossing): block pseudo-inverses, the bounded sum of the
shards' parts of A, the preconditioner choice and CG."""

import numpy as np
import pytest
import scipy.sparse as sp

from dfeols import crossing as cx


def _gram(levels: int, groups: int, rows: int, n_local: int, seed: int):
    """A_kk = D'W Q D for one crossing FE of `levels` levels, Q demeaning by `n_local` FEs."""
    rng = np.random.default_rng(seed)
    f = rng.integers(0, levels, rows)
    D = sp.csr_matrix((np.ones(rows), (np.arange(rows), f)), shape=(rows, levels)).toarray()
    L = np.hstack([np.eye(groups)[rng.integers(0, groups, rows)] for _ in range(n_local)])  # local FE dummies
    Q = np.eye(rows) - L @ np.linalg.pinv(L)
    return D.T @ Q @ D


@pytest.mark.parametrize("n_local", [1, 2])
def test_block_solve_is_the_pseudo_inverse(n_local):
    # with two local FEs the block has more null directions than one constant per component:
    # pinning alone leaves it singular, so the solve must not be a plain inverse
    B = _gram(levels=60, groups=25, rows=300, n_local=n_local, seed=n_local)
    s = cx.BlockSolve(sp.csr_matrix(B), singular=True, name="f")
    r = B @ np.random.default_rng(0).standard_normal((60, 3))  # in B's range, as CG's residuals are
    np.testing.assert_allclose(s.solve(r), np.linalg.pinv(B, rcond=1e-10, hermitian=True) @ r, atol=1e-8)
    assert s.kind == "exact"


def test_block_solve_large_components(monkeypatch):
    # components above SMALL: pinned Cholesky, or the pseudo-inverse when that is singular
    monkeypatch.setattr(cx.BlockSolve, "SMALL", 10)
    for n_local in (1, 2):
        B = _gram(levels=80, groups=10, rows=400, n_local=n_local, seed=7)
        s = cx.BlockSolve(sp.csr_matrix(B), singular=True, name="f")
        r = B @ np.random.default_rng(1).standard_normal((80, 2))
        np.testing.assert_allclose(s.solve(r), np.linalg.pinv(B, rcond=1e-10, hermitian=True) @ r, atol=1e-8)


def test_amg_blocks_on_a_sparse_component():
    # worker-firm graph: one large sparse firm component, solved by AMG V-cycles; block-Jacobi CG
    # reaches the same solution as Jacobi in fewer steps
    pytest.importorskip("pyamg")
    rng = np.random.default_rng(4)
    workers, firms = 4000, 1500
    w = np.repeat(np.arange(workers), 2)
    f = rng.integers(0, firms, 2 * workers)
    n = np.ones(len(w))
    S = sp.csr_matrix((n, (w, f)), shape=(workers, firms))
    B = (
        sp.diags(np.asarray(S.sum(0)).ravel()) - S.T @ sp.diags(1 / np.asarray(S.sum(1)).ravel()) @ S
    ).tocsr()
    s = cx.BlockSolve(B, singular=True, name="firm")
    assert s.kinds["amg"] > 1000 and cx.choose_method([s], level_space=True) == "bjacobi"
    R = B @ rng.standard_normal((firms, 2))
    d = B.diagonal()
    act = d > 1e-12
    offs = np.array([0, firms])
    Xj, itj, _ = cx.pcg(lambda p: B @ p, R, cx.make_precond("jacobi", d, offs), act, 1e-10, 2000)
    Xa, ita, rel = cx.pcg(lambda p: B @ p, R, cx.make_precond("bjacobi", d, offs, [s]), act, 1e-10, 2000)
    assert rel <= 1e-10 and ita < itj
    np.testing.assert_allclose(B @ Xa, B @ Xj, atol=1e-7)


def test_level_gram_gives_up_above_budget():
    offs = np.array([0, 3, 5])
    part = {
        "full": True,
        "blocks": True,
        "nnz": 6,
        "r": np.array([0, 1, 3, 0, 4, 2]),
        "c": np.array([0, 1, 3, 4, 0, 2]),
        "v": np.ones(6),
    }
    g = cx.LevelGram(offs, ["a", "b"], max_nnz=100)
    g.add(dict(part), 0)
    g.add(dict(part), 1)
    A, blocks = g.finish()
    assert A is not None and A[0, 4] == 2 and [b.nnz for b in blocks] == [3, 1]
    # A over the budget: only the diagonal blocks are kept, and the reason names the blocks
    g = cx.LevelGram(offs, ["a", "b"], max_nnz=4)
    g.add(dict(part), 0)
    A, blocks = g.finish()
    assert A is None and [b.nnz for b in blocks] == [3, 1] and "a x b" in g.reason
    # a shard whose own blocks are too large: nothing but Jacobi
    g = cx.LevelGram(offs, ["a", "b"], max_nnz=4)
    g.add({"full": False, "blocks": False, "nnz": 9, "block_nnz": 7}, 3)
    assert g.finish() == (None, None) and "shard 3" in g.reason


def test_choose_method():
    B = sp.csr_matrix(_gram(20, 8, 100, 1, 0))
    exact = cx.BlockSolve(B, True)
    assert cx.choose_method([exact], level_space=True) == "sgs"
    assert cx.choose_method([exact], level_space=False) == "bjacobi"
    assert cx.choose_method(None, level_space=False) == "jacobi"
    assert cx.choose_method([exact], level_space=False, want="sgs") == "bjacobi"
    with pytest.raises(ValueError):
        cx.choose_method([exact], True, want="amg")


def test_pcg_solves_a_consistent_singular_system():
    B = _gram(40, 12, 200, 1, 3)
    R = B @ np.random.default_rng(2).standard_normal((40, 2))
    act = B.diagonal() > 1e-12
    M = cx.make_precond("jacobi", B.diagonal(), np.array([0, 40]))
    X, it, rel = cx.pcg(lambda p: B @ p, R, M, act, 1e-10, 500)
    assert rel <= 1e-10 and it < 500
    np.testing.assert_allclose(B @ X, R, atol=1e-8)


@pytest.mark.parametrize("max_nnz", [10**6, 1000, 800, 400, 20])  # A; A; blocks only; none; none
def test_combine_parts_as_level_gram(max_nnz):
    # summing parts on the workers keeps LevelGram's rules: A within the budget, else its
    # diagonal blocks, else nothing; the coordinator then ends with the same A and blocks
    from dfeols.crossing import LevelGram, combine_parts

    rng = np.random.default_rng(0)
    offs = np.array([0, 30, 50])
    parts = []
    for _ in range(9):
        r, c = rng.integers(0, 50, 60), rng.integers(0, 50, 60)
        S = sp.csr_matrix((rng.random(60), (r, c)), shape=(50, 50))
        S = (S + S.T).tocoo()
        parts.append(
            {
                "full": True,
                "blocks": True,
                "nnz": S.nnz,
                "r": S.row.astype(np.int32),
                "c": S.col.astype(np.int32),
                "v": S.data,
            }
        )
    one = LevelGram(offs, ["a", "b"], max_nnz)
    for i, p in enumerate(parts):
        one.add(p, i)
    tree = LevelGram(offs, ["a", "b"], max_nnz)
    kw = dict(offs=offs, max_nnz=max_nnz)
    tree.add(combine_parts(combine_parts(*parts[:4], **kw), combine_parts(*parts[4:], **kw), **kw), None)
    (A1, B1), (A2, B2) = one.finish(), tree.finish()
    assert one.full == tree.full and one.blocks_ok == tree.blocks_ok
    for x, y in [(A1, A2)] + list(zip(B1 or [], B2 or [])):
        assert (x is None) == (y is None)
        if x is not None:
            assert abs(x - y).max() < 1e-12
    if not one.blocks_ok:
        assert B1 is None and B2 is None


def test_step_combine_sums_levels_like_the_coordinator():
    # CG steps' tree reduction: shards' (levels, sums) merged on workers equal the
    # coordinator adding every shard's sums into a dense P x c block
    rng = np.random.default_rng(3)
    P, c = 40, 3
    parts = []
    for _ in range(7):
        idx = np.sort(rng.choice(P, size=rng.integers(1, 15), replace=False))
        parts.append({"idx": idx, "S": rng.standard_normal((len(idx), c)), "timing": {"total": 0.1}})
    dense = np.zeros((P, c))
    for p in parts:
        dense[p["idx"]] += p["S"]
    a = cx.step_combine(*(cx.step_part(p) for p in parts[:3]))
    b = cx.step_combine(*(cx.step_part(p) for p in parts[3:]), None)
    lv, S = cx.step_combine(a, b)
    tree = np.zeros((P, c))
    tree[lv] = S
    np.testing.assert_allclose(tree, dense, rtol=1e-13)
    assert cx.step_strip(parts[0]) == {"timing": {"total": 0.1}}
    assert cx.step_combine(None) is None
    # with P: parts over half the levels or more are summed densely, same result
    for P_ in (P, 2 * P, 10**6):
        lv2, S2 = cx.step_combine(
            cx.step_combine(*(cx.step_part(p) for p in parts[:3]), P=P_),
            cx.step_combine(*(cx.step_part(p) for p in parts[3:]), P=P_),
            P=P_,
        )
        np.testing.assert_array_equal(lv2, lv)
        np.testing.assert_allclose(S2, S, rtol=1e-13)
    assert cx.step_combine_gb(12_100_000, 7) < 5.5  # D6 lt365 r4: well under a 24 GB worker


def test_shard_matvec_on_its_own_levels(monkeypatch):
    # the cached dummies on the shard's own levels give the step of the full n x P product
    from dfeols import worker as wk

    monkeypatch.setattr(wk, "_ITER_CACHE", type(wk._ITER_CACHE)())
    rng = np.random.default_rng(5)
    n, P, c = 500, 3000, 4
    cols = np.concatenate([rng.integers(0, 1000, n), 2000 + rng.integers(0, 600, n)])
    Dm = sp.csr_matrix((np.ones(2 * n), (np.tile(np.arange(n), 2), cols)), shape=(n, P))
    local = [wk.densify(rng.integers(0, 40, n))[0]]
    w = rng.random(n) + 0.5
    plan = wk.Plan.__new__(wk.Plan)
    plan.iter_token, plan.iter_cache_bytes = "t", 10**9
    plan.fe_tol, plan.fe_maxiter, plan.fe_method = 1e-12, 1000, "map"
    wk._iter_store(plan, 0, local, Dm, w)
    p = rng.standard_normal((P, c))
    res = wk.shard_matvec(plan, 0, [], p)
    U = wk.demean(Dm @ p, local, w, 1e-12, 1000, "map")[0]
    full = Dm.T @ (U * w[:, None])
    np.testing.assert_array_equal(res["idx"], np.unique(cols))
    np.testing.assert_allclose(res["S"], full[res["idx"]], rtol=1e-12, atol=1e-12)
    assert res["timing"]["cache_hit"] and abs(full).sum(1)[np.setdiff1d(np.arange(P), cols)].max() == 0


def test_shard_matvec_codes_three_fes(monkeypatch):
    # the cache holds codes (uint16 on <= 65,536 levels, wider above), not a CSR matrix:
    # three crossing FEs, no local FE, and an empty shard
    from dfeols import worker as wk

    rng = np.random.default_rng(8)
    for n, sizes in [(400, (30, 70, 9)), (3000, (70_000, 20, 5))]:
        monkeypatch.setattr(wk, "_ITER_CACHE", type(wk._ITER_CACHE)())
        offs = np.cumsum((0,) + sizes)
        P, c = int(offs[-1]), 3
        cols = np.concatenate([o + rng.integers(0, s, n) for o, s in zip(offs, sizes)])
        Dm = sp.csr_matrix((np.ones(3 * n), (np.tile(np.arange(n), 3), cols)), shape=(n, P))
        w = rng.random(n) + 0.5
        plan = wk.Plan.__new__(wk.Plan)
        plan.iter_token, plan.iter_cache_bytes = "t", 10**9
        entry, kept = wk._iter_store(plan, 0, [], Dm, w)
        G = entry[1]
        assert kept and G.shape == (3, n)
        assert G.dtype == (np.uint16 if len(entry[3]) <= 2**16 else np.uint32)
        p = rng.standard_normal((P, c))
        res = wk.shard_matvec(plan, 0, [], p)
        full = Dm.T @ ((Dm @ p) * w[:, None])
        np.testing.assert_allclose(res["S"], full[res["idx"]], rtol=1e-12, atol=1e-12)
    empty = sp.csr_matrix((0, 10))
    entry, _ = wk._iter_store(plan, 1, [], empty, np.zeros(0))
    assert wk.shard_matvec(plan, 1, [], np.ones((10, 2)))["S"].shape == (0, 2)


def test_checkpoint_every_s_and_flush(tmp_path):
    R = np.ones((5, 2))
    ck = cx.Checkpoint(tmp_path / "cg.npz", R, 1e-8, "jacobi", every_s=3600)
    st = lambda it: {"X": R * it, "r": R, "p": R, "rz": np.ones(2), "it": it}  # noqa: E731
    ck.save(st(1))
    ck.save(st(2))  # within every_s: kept, not written
    assert int(ck.load()["it"]) == 1
    ck.flush()
    assert int(ck.load()["it"]) == 2


def test_pcg_resumes_from_a_checkpoint(tmp_path):
    B = _gram(40, 12, 200, 1, 3)
    R = B @ np.random.default_rng(2).standard_normal((40, 2))
    act = B.diagonal() > 1e-12
    M = cx.make_precond("jacobi", B.diagonal(), np.array([0, 40]))
    X0, it0, _ = cx.pcg(lambda p: B @ p, R, M, act, 1e-10, 500)
    ck = cx.Checkpoint(tmp_path / "cg.npz", R, 1e-10, "jacobi")
    X, it, rel = cx.pcg(lambda p: B @ p, R, M, act, 1e-10, 5, on_state=ck.save)
    assert it == 5 and rel > 1e-10  # stopped early
    state = ck.load()
    assert int(state["it"]) == 5
    X1, it1, _ = cx.pcg(lambda p: B @ p, R, M, act, 1e-10, 500, state=state)
    assert it1 == it0
    np.testing.assert_array_equal(X1, X0)  # the same steps, bit for bit
    assert cx.Checkpoint(tmp_path / "cg.npz", R * (1 + 1e-14), 1e-10, "jacobi").load() is not None
    assert cx.Checkpoint(tmp_path / "cg.npz", R * 1.01, 1e-10, "jacobi").load() is None
    assert cx.Checkpoint(tmp_path / "cg.npz", R, 1e-8, "jacobi").load() is None


def test_iter_cache_budget_and_earlier_fits(monkeypatch):
    # a worker keeps one fit's shard state (D5 job 35888031: fare's 8 GB stayed through
    # pair x year's round 1), within its plan's budget, counting every array it holds
    from dfeols import worker as wk

    monkeypatch.delenv("DFEOLS_ITER_CACHE_GB", raising=False)
    monkeypatch.setattr(wk, "_ITER_CACHE", type(wk._ITER_CACHE)())
    n, P = 1000, 50
    Dm = sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) % P)), shape=(n, P))
    codes, w = [np.zeros(n, np.int32)], np.ones(n)
    # local codes, the crossing FE as uint16 codes on the shard's 50 levels, weights, levels
    one = codes[0].nbytes + 2 * n + w.nbytes + np.arange(P, dtype=Dm.indices.dtype).nbytes
    assert cx.iter_cache_budget(24_000_000_000) == 9_600_000_000

    old = wk.Plan.__new__(wk.Plan)
    old.iter_token, old.iter_cache_bytes = "fare", 10 * one
    for sid in range(3):
        wk._iter_store(old, sid, codes, Dm, w)
    assert wk._iter_store(old, 9, codes, Dm, w)[0][-1] == one
    new = wk.Plan.__new__(wk.Plan)
    new.iter_token, new.iter_cache_bytes = "pairyear", int(2.5 * one)
    for sid in range(4):
        wk._iter_store(new, sid, codes, Dm, w)
    assert list(wk._ITER_CACHE) == [("pairyear", 0), ("pairyear", 1)]  # fare's gone; full: kept
    monkeypatch.setenv("DFEOLS_ITER_CACHE_GB", str(3.5 * one / 1e9))
    for sid in range(4, 8):
        wk._iter_store(new, sid, codes, Dm, w)
    assert len(wk._ITER_CACHE) == 3


def test_iter_cache_threads(monkeypatch):
    # a worker's threads share the cache: job 35991256 lost 43 round-1 tasks to KeyError when
    # threads starting a new fit cleared the previous fit's entries together. Many threads
    # store and evict (budget of 3 entries) while a new fit's first stores clear the old one.
    import sys
    import threading

    from dfeols import worker as wk

    monkeypatch.delenv("DFEOLS_ITER_CACHE_GB", raising=False)
    monkeypatch.setattr(wk, "_ITER_CACHE", type(wk._ITER_CACHE)())
    monkeypatch.setattr(sys, "getswitchinterval", sys.getswitchinterval)
    sys.setswitchinterval(1e-6)  # switch threads as often as possible
    n, P = 200, 20
    Dm = sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) % P)), shape=(n, P))
    codes, w = [np.zeros(n, np.int32)], np.ones(n)
    one = wk._iter_store(wk.Plan.__new__(wk.Plan), 0, codes, Dm, w)[0][-1]  # no token: not cached
    errors = []
    for rnd in range(30):
        old = wk.Plan.__new__(wk.Plan)
        old.iter_token, old.iter_cache_bytes = f"old{rnd}", 1000 * one
        for sid in range(200):
            wk._iter_store(old, sid, codes, Dm, w)
        new = wk.Plan.__new__(wk.Plan)
        new.iter_token, new.iter_cache_bytes = f"new{rnd}", 3 * one
        go = threading.Barrier(8)

        def work(t, go=go, new=new):
            try:
                go.wait()
                for sid in range(t, 64, 8):
                    wk._iter_store(new, sid, codes, Dm, w)
                    with wk._ITER_LOCK:
                        wk._ITER_CACHE.get((new.iter_token, sid))
            except Exception as e:
                errors.append(e)

        ts = [threading.Thread(target=work, args=(t,)) for t in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errors, errors[:3]
        assert all(k[0] == new.iter_token for k in wk._ITER_CACHE) and len(wk._ITER_CACHE) <= 3


def test_combine_past_the_budget_tells_the_shards_still_to_run():
    # D6 r4 35948257: every shard built its part of A though the sum was long past the budget
    P = 30
    offs = np.array([0, P])
    rng = np.random.default_rng(0)
    parts = []
    for _ in range(3):
        r, c = rng.integers(0, P, 200), rng.integers(0, P, 200)
        parts.append({"full": True, "blocks": True, "nnz": 200, "r": r, "c": c, "v": np.ones(200)})
    assert not cx.over_flag("fitA", "full") and not cx.over_flag(None, "full", set_it=True)
    out = cx.combine_parts(*parts, offs=offs, max_nnz=50, token="fitA")
    assert not out["full"] and not out["blocks"]
    assert cx.over_flag("fitA", "full") and cx.over_flag("fitA", "blocks")
    assert not cx.over_flag("fitB", "blocks")  # per fit


def test_level_matvec_threads_equal_one(monkeypatch):
    # A's rows split in blocks of equal nonzeros, multiplied on threads: A @ p to the bit
    monkeypatch.setattr(cx, "MATVEC_MIN_NNZ", 0)
    rng = np.random.default_rng(4)
    A = sp.random(3000, 3000, density=0.01, random_state=5, format="csr")
    A = (A + A.T).tocsr()
    p = rng.standard_normal((3000, 3))
    for t in (1, 2, 7):
        mv = cx.level_matvec(A, threads=t)
        np.testing.assert_array_equal(mv(p), A @ p)
        np.testing.assert_array_equal(mv(p[:, 0]), A @ p[:, 0])
    monkeypatch.setenv("DFEOLS_MATVEC_THREADS", "3")
    assert cx.matvec_threads() == 3


def _block_system(seed=0):
    """Two crossing FEs whose own blocks hold nearly all of A: block-Jacobi solves it in a few
    steps, Jacobi in many."""
    rng = np.random.default_rng(seed)
    n = 200
    blocks = []
    for _ in range(2):
        B = rng.standard_normal((n, n))
        blocks.append(B @ B.T + n * 0.05 * np.eye(n))
    import scipy.linalg as sla

    A = sla.block_diag(*blocks)
    A += 1e-3 * np.abs(rng.standard_normal(A.shape)) * (rng.random(A.shape) < 0.01)
    A = (A + A.T) / 2 + 1.0 * np.eye(2 * n)
    offs = np.array([0, n, 2 * n])
    solvers = [cx.BlockSolve(sp.csr_matrix(A[:n, :n]), False), cx.BlockSolve(sp.csr_matrix(A[n:, n:]), False)]
    R = A @ rng.standard_normal((2 * n, 2))
    return A, offs, solvers, R


def test_precond_trial_picks_by_the_clock(monkeypatch):
    A, offs, solvers, R = _block_system()
    diag = A.diagonal()
    act = np.ones(len(diag), bool)
    mv = lambda p: A @ p  # noqa: E731
    jac = cx.make_precond("jacobi", diag, offs)
    bj = cx.make_precond("bjacobi", diag, offs, solvers)
    name, state, rep = cx.precond_trial(mv, R, act, 1e-10, 5000, {"jacobi": jac, "bjacobi": bj})
    assert name == "bjacobi" and rep["bjacobi"]["est_seconds"] < rep["jacobi"]["est_seconds"]
    # the winner continues from its trial state, to the same solution
    X, it, rel = cx.pcg(mv, R, bj, act, 1e-10, 5000, state=state)
    assert rel <= 1e-10 and it >= rep["bjacobi"]["steps"]
    assert np.linalg.norm(A @ X - R) <= 1e-9 * np.linalg.norm(R)

    # the same blocks, made dear: Jacobi wins, and the block trial stops early (cannot win)
    def slow(r):
        import time

        time.sleep(0.05)
        return bj(r)

    name, state, rep = cx.precond_trial(mv, R, act, 1e-10, 5000, {"jacobi": jac, "bjacobi": slow})
    assert name == "jacobi"
    assert rep["bjacobi"]["stopped"] and rep["bjacobi"]["steps"] < cx.PRECOND_TRIAL_STEPS
    X, it, rel = cx.pcg(mv, R, jac, act, 1e-10, 5000, state=state)
    assert rel <= 1e-10 and np.linalg.norm(A @ X - R) <= 1e-9 * np.linalg.norm(R)


def _balanced_g1(G=2000, S=19616.0, seed=0, noise=1e-14):
    """D10 G g1's crossing system after the sample FE: a complete panel, so A = S (I - J/G)
    with null vector 1, and a matvec whose sums round in a different order each pass."""
    rng = np.random.default_rng(seed)

    def matvec(p):
        e = noise * S * np.linalg.norm(p, axis=0) / np.sqrt(G) * rng.standard_normal(p.shape)
        return S * (p - p.mean(0)) + e

    R = S * rng.standard_normal((G, 3))
    R -= R.mean(0)
    # column 2 is nearly all cancellation (rin:log_gene_length: |R| 5e-3 against a scale of 1e7),
    # with rounding along the null vector (3.8e-9 of it in job 36188818's checkpoint)
    R[:, 2] = 5e-3 * R[:, 2] / np.linalg.norm(R[:, 2])
    R[:, 2] += 3.8e-9 * 5e-3 / np.sqrt(G)
    scale = np.array([np.linalg.norm(R[:, 0]), np.linalg.norm(R[:, 1]), 1e7])
    return matvec, R, scale, (lambda r: r / S), np.ones(G, bool)


def test_pcg_cancelled_column_counts_as_rounding():
    mv, R, scale, M, act = _balanced_g1()
    # without the scale, column 2 is driven toward 1e-10 of its own rounding (36188818 wandered
    # for 700 steps); with it, that column is at rounding after step 1
    X, it, rel = cx.pcg(mv, R, M, act, 1e-10, 400, scale=scale)
    assert rel <= 1e-10 and it <= 3
    S = 19616.0
    for j in (0, 1):  # the ordinary columns are solved to tol
        assert np.linalg.norm(S * (X[:, j] - X[:, j].mean()) - R[:, j]) <= 1e-9 * np.linalg.norm(R[:, j])


def test_pcg_freezes_converged_columns():
    mv, R, scale, M, act = _balanced_g1()
    R = R.copy()
    R[:, 1] *= 1e-3  # converges with the rest; nothing else should move it afterwards
    seen = []
    X, it, rel = cx.pcg(
        mv, R, M, act, 1e-10, 50, on_state=lambda s: seen.append(s["X"][:, 0].copy()), scale=scale
    )
    assert rel <= 1e-10
    assert all(np.array_equal(seen[-1], s) for s in seen[1:])


def test_pcg_stops_when_stalled():
    mv, R, scale, M, act = _balanced_g1(noise=1e-9)  # sums too noisy for 1e-12
    X, it, rel = cx.pcg(mv, R, M, act, 1e-12, 5000, stall_steps=40)
    assert rel > 1e-12 and it < 500


# ---------------------------------------------------------------- cross-tab preconditioner


def _two_fe_rows(seed=0, groups=((40, 6), (3, 70), (2, 2), (9, 9)), rows=120):
    """Rows of two crossing FEs in several disconnected groups (each a component): sizes
    (FE 1 levels, FE 2 levels), so the Schur side is FE 2 in some and FE 1 in others; plus
    one unused level of each FE (no rows)."""
    rng = np.random.default_rng(seed)
    a, b, o1, o2 = [], [], 0, 0
    for n1, n2 in groups:
        a.append(o1 + np.r_[np.arange(n1), rng.integers(0, n1, rows)])
        b.append(o2 + np.r_[rng.integers(0, n2, n1), rng.integers(0, n2, rows)])
        b[-1][: min(n1, n2)] = o2 + np.arange(min(n1, n2))  # every level has a row
        if n2 > n1:
            a[-1] = np.r_[a[-1], o1 + rng.integers(0, n1, n2)]
            b[-1] = np.r_[b[-1], o2 + np.arange(n2)]
        o1, o2 = o1 + n1, o2 + n2
    a, b = np.concatenate(a), np.concatenate(b)
    P1, P2 = o1 + 1, o2 + 1  # the last level of each FE has no rows
    w = rng.uniform(0.5, 2.0, len(a))
    return a, b, w, P1, P2


def _xtab_dense(a, b, w, P1, P2):
    D = np.zeros((len(a), P1 + P2))
    D[np.arange(len(a)), a] = 1.0
    D[np.arange(len(a)), P1 + b] = 1.0
    return D, D.T @ (w[:, None] * D)


@pytest.mark.parametrize("schur_max", [64, 0, 5])  # Schur everywhere, LU everywhere, mixed
def test_xtab_solve_is_the_pseudo_inverse(monkeypatch, schur_max):
    from dfeols.worker import shard_xtab

    a, b, w, P1, P2 = _two_fe_rows()
    D, M = _xtab_dense(a, b, w, P1, P2)
    # the shard's cross-tab, in two shards summed as round 1's tree does
    h = len(a) // 2
    g = np.vstack([a, P1 + b])
    xt = cx.xtab_combine(shard_xtab(g[:, :h], w[:h], P1, P1 + P2), shard_xtab(g[:, h:], w[h:], P1, P1 + P2))
    whole = shard_xtab(g, w, P1, P1 + P2)
    np.testing.assert_array_equal(xt[0], whole[0])
    np.testing.assert_allclose(xt[1], whole[1], rtol=1e-14)
    monkeypatch.setattr(cx.XtabSolve, "SCHUR_MAX", schur_max)
    X = cx.XtabSolve(xt[0], xt[1], P1, P2)
    if schur_max == 64:
        assert X.kinds["lu"] == 0
    if schur_max == 0:
        assert X.kinds["schur"] == 0
    if schur_max == 5:
        assert X.kinds["lu"] and X.kinds["schur"]
    r = D.T @ (w[:, None] * np.random.default_rng(1).standard_normal((len(a), 3)))  # in M's range
    want = np.linalg.pinv(M, rcond=1e-12) @ r
    np.testing.assert_allclose(X.solve(r), want, atol=1e-12 * np.abs(want).max())


def test_xtab_schur_all_cancellation():
    from dfeols.worker import shard_xtab

    # each FE 1 level pairs with one FE 2 level (a gene's cell types each in one dataset):
    # FE 2's Schur complement is zero up to rounding. A cut relative to its own eigenvalues
    # inverted the noise (1e18 on D11 R1); the cut relative to D2 gives the pseudo-inverse
    rng = np.random.default_rng(3)
    P2, per = 4, 30
    a = np.repeat(np.arange(P2 * per), 3)
    b = a // per
    w = rng.uniform(0.1, 10.0, len(a)) * 1e3
    D, M = _xtab_dense(a, b, w, P2 * per, P2)
    k, v = shard_xtab(np.vstack([a, P2 * per + b]), w, P2 * per, P2 * per + P2)
    X = cx.XtabSolve(k, v, P2 * per, P2)
    assert X.kinds["schur"] == P2 * per + P2
    r = D.T @ (w[:, None] * rng.standard_normal((len(a), 2)))
    z = X.solve(r)
    want = np.linalg.pinv(M, rcond=1e-12) @ r
    assert np.abs(z).max() < 10 * np.abs(want).max()
    np.testing.assert_allclose(M @ z, r, atol=1e-9 * np.abs(r).max())


def test_xtab_pcg_and_method():
    from dfeols.worker import shard_xtab

    # A = D~'W D~ with a local FE: CG preconditioned by the cross-tab reaches tol, and its
    # solution gives the same D~ X as Jacobi's
    a, b, w, P1, P2 = _two_fe_rows(seed=4)
    n = len(a)
    loc = np.random.default_rng(5).integers(0, 25, n)
    D, _ = _xtab_dense(a, b, w, P1, P2)
    G = np.zeros((n, 25))
    G[np.arange(n), loc] = 1.0
    WG = w[:, None] * G
    Q = np.eye(n) - G @ np.linalg.pinv(G.T @ WG) @ WG.T
    Dt = Q @ D
    A = Dt.T @ (w[:, None] * Dt)
    R = Dt.T @ (w[:, None] * np.random.default_rng(6).standard_normal((n, 2)))
    k, v = cx.xtab_combine(shard_xtab(np.vstack([a, P1 + b]), w, P1, P1 + P2))
    X = cx.XtabSolve(k, v, P1, P2)
    offs = np.array([0, P1, P1 + P2])
    diag = A.diagonal()
    act = diag > 1e-12 * diag.max()
    assert cx.choose_method(None, level_space=False, xtab=X) == "xtab"
    assert cx.choose_method(None, level_space=True, xtab=X) == "jacobi"  # level space: its own choice
    assert cx.choose_method(None, level_space=True, want="xtab", xtab=X) == "xtab"
    assert cx.choose_method(None, level_space=False, want="xtab") == "jacobi"  # no cross-tab
    out = {}
    for m in ("jacobi", "xtab"):
        M = cx.make_precond(m, diag, offs, xtab=X)
        Xs, it, rel = cx.pcg(lambda p: A @ p, R, M, act, 1e-10, 2000)
        assert rel <= 1e-10
        out[m] = (Dt @ Xs, it)
    np.testing.assert_allclose(out["xtab"][0], out["jacobi"][0], atol=1e-8 * np.abs(out["jacobi"][0]).max())
    assert out["xtab"][1] < out["jacobi"][1]


def test_checkpoint_digest_has_the_solver_version(tmp_path, monkeypatch):
    R = np.ones((5, 2))
    st = {"X": R, "r": R, "p": R, "rz": np.ones(2), "it": 3}
    cx.Checkpoint(tmp_path / "cg.npz", R, 1e-8, "xtab").save(st)
    assert cx.Checkpoint(tmp_path / "cg.npz", R, 1e-8, "xtab").load() is not None
    assert cx.Checkpoint(tmp_path / "cg.npz", R, 1e-8, "jacobi").load() is None
    monkeypatch.setattr(cx, "CG_STATE_VERSION", "cg-older")
    assert cx.Checkpoint(tmp_path / "cg.npz", R, 1e-8, "xtab").load() is None


def test_xtab_combine_counts_worker_memory():
    # round 1's combines count the cross-tabs' sum against a worker's memory: past
    # XTAB_WORKER_SHARE the cross-tab is dropped (and stays dropped up the tree), not the worker killed
    import uuid

    rng = np.random.default_rng(3)

    def part(n):
        k = np.unique(rng.integers(0, 10**6, n))
        lev = np.unique(rng.integers(0, 50, 20))
        return (lev, rng.random((len(lev), 3))), (k, rng.random(len(k)))

    parts = [part(1000) for _ in range(4)]
    whole = cx.level_sums_combine(*parts, P=50)
    big = cx.level_sums_combine(*parts, P=50, worker_bytes=10**12, token="t")
    np.testing.assert_array_equal(big[1][0], whole[1][0])
    np.testing.assert_allclose(big[1][1], whole[1][1])
    ref = cx.xtab_combine(*[p[1] for p in parts])
    k = np.concatenate([p[1][0] for p in parts])
    assert np.array_equal(ref[0], np.unique(k))
    np.testing.assert_allclose(ref[1].sum(), sum(p[1][1].sum() for p in parts))
    token = uuid.uuid4().hex
    assert not cx.over_flag(token, "xtab")
    small = cx.level_sums_combine(*parts, P=50, worker_bytes=10**4, token=token)
    np.testing.assert_allclose(small[0][1], whole[0][1])  # the per-level sums are kept
    assert small[1]["none"] and "needs" in small[1]["reason"]
    assert cx.over_flag(token, "xtab")  # the shards still to run skip their cross-tabs
    # up the tree: the verdict's reason, not a skipping shard's, whatever the order
    skip = cx.xtab_dropped("skipped", skipped=True)
    up = cx.level_sums_combine(((np.arange(3), np.ones((3, 3))), skip), small, P=50, worker_bytes=10**12)
    assert up[1]["reason"] == small[1]["reason"]
    assert cx.xtab_combine(skip, None) is skip


def test_small_blocks_match_slicing():
    """_small_blocks scatters B's nonzeros into each small component's dense block: the same
    blocks as slicing B once a component (3 min 08 s on NFIP's 563,527 one-level components)."""
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(3)
    sizes = [1] * 50 + [2] * 20 + [3] * 7 + [5] * 4 + [12] * 2 + [30]
    perm = rng.permutation(sum(sizes))
    blocks, at = [], 0
    for s_ in sizes:
        M = rng.normal(size=(s_, s_))
        blocks.append(M @ M.T + (0.5 if s_ > 1 else 1.0) * np.eye(s_))
    B = sp.block_diag(blocks).tocsr()[perm][:, perm]  # components scattered over the levels
    B = sp.csr_matrix(B)
    ncomp, lab = connected_components(B, directed=False)
    cnt = np.bincount(lab, minlength=ncomp)
    order = np.argsort(lab, kind="stable")
    starts = np.r_[0, np.cumsum(cnt)]
    got = cx._small_blocks(B, lab, cnt, order, starts, small=12)
    assert sorted(I.shape[1] for I, _ in got) == [1, 2, 3, 5, 12]
    assert sum(len(I) for I, _ in got) == len(sizes) - 1  # the 30-level one is not small
    for I, bl in got:
        for i, b in zip(I, bl):
            np.testing.assert_array_equal(b, B[i][:, i].toarray())
    s = cx.BlockSolve(B, singular=False)
    r = rng.normal(size=(B.shape[0], 2))
    np.testing.assert_allclose(B @ s.solve(r), r, rtol=1e-8, atol=1e-8)


def test_many_one_level_components_fast():
    import time

    P = 500_000
    B = sp.diags(np.random.default_rng(0).uniform(1, 2, P)).tocsr()
    t = time.time()
    s = cx.BlockSolve(B, singular=False)
    assert time.time() - t < 10  # was ~150 s
    r = np.ones((P, 1))
    np.testing.assert_allclose(B @ s.solve(r), r)


def test_pcg_keep_best_returns_best_iterate():
    """Driven past what the right-hand side allows (a rounding-sized part along the null space
    that CG cannot remove), CG's iterates drift away again and the last one is not the best:
    keep_best returns each column's best (schur_pcg on a rectifier column, BACI chain 4: 1.3e-13
    at step 500, 2e-6 at the stall, then the slow fallback)."""
    rng = np.random.default_rng(0)
    n = 400
    i, j = rng.integers(0, n, 3 * n), rng.integers(0, n, 3 * n)
    W = sp.coo_matrix((rng.uniform(1e-4, 1, 3 * n), (i, j)), shape=(n, n))
    W = (W + W.T).tocsr()
    L = (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    d = L.diagonal()
    d = np.where(d > 0, d, 1.0)
    b = L @ rng.normal(size=n)
    R = (b + 1e-9 * np.linalg.norm(b) / np.sqrt(n) * np.ones(n))[:, None]

    def run(kb):
        hist = []
        X, it, rel = cx.pcg(lambda V: L @ V, R, lambda V: V / d[:, None], np.ones(n), 1e-14, 5000,
                            on_step=lambda it, r: hist.append(float(r.max())), stall_steps=200, keep_best=kb)
        true = float(np.linalg.norm(R[:, 0] - L @ X[:, 0]) / np.linalg.norm(R))
        return true, rel, min(hist), hist[-1]

    true0, _, best0, last0 = run(False)
    true1, rel1, best1, _ = run(True)
    assert last0 > 5 * best0 and true0 > 5 * best0  # without it: the drifted last iterate
    assert rel1 == pytest.approx(best1) and true1 == pytest.approx(best1, rel=1e-6)


def _slow_gram(seed: int = 0):
    """A = D'W Q D for one crossing FE with a few slow directions under Jacobi: groups of levels
    that only a handful of rows connect (as stores open for part of a panel do)."""
    rng = np.random.default_rng(seed)
    levels, blocks = 240, 6
    f = np.concatenate([rng.integers(b * 40, (b + 1) * 40, 600) for b in range(blocks)]
                       + [rng.integers(0, levels, 12)])
    g = np.concatenate([b * 30 + rng.integers(0, 30, 600) for b in range(blocks)]
                       + [rng.integers(0, blocks * 30, 12)])
    rows = len(f)
    D = np.zeros((rows, levels))
    D[np.arange(rows), f] = 1
    L = np.zeros((rows, blocks * 30))
    L[np.arange(rows), g] = 1
    Q = np.eye(rows) - L @ np.linalg.pinv(L)
    return D.T @ Q @ D


def test_block_pcg_matches_pcg_in_fewer_steps():
    # the same system and stopping rule: the same solution where it is used (through A), with
    # columns of very different sizes, one a multiple of another and one empty
    A = _slow_gram()
    P = len(A)
    rng = np.random.default_rng(1)
    G = rng.standard_normal((P, 12)) * 10.0 ** rng.uniform(-4, 4, 12)
    G[:, 1] = 2 * G[:, 0]
    R = A @ G
    R[:, 2] = 0
    d = A.diagonal()
    act = d > 1e-12 * d.max()
    M = cx.make_precond("jacobi", d, np.array([0, P]))
    widths = []

    def mv(p):
        widths.append(p.shape[1])
        return A @ p

    X0, it0, rel0 = cx.pcg(lambda p: A @ p, R, M, act, 1e-10, 2000)
    X1, it1, rel1 = cx.block_pcg(mv, R, M, act, 1e-10, 2000)
    assert rel0 <= 1e-10 and rel1 <= 1e-10
    assert it1 < 0.7 * it0, (it0, it1)
    bn = np.linalg.norm(R, axis=0)
    bn[bn == 0] = 1.0
    assert (np.linalg.norm(A @ X1 - R, axis=0) / bn).max() <= 2e-10  # the true residual, not the recurrence's
    assert (np.linalg.norm(A @ (X1 - X0), axis=0) / bn).max() <= 3e-10
    np.testing.assert_array_equal(X1[:, 2], 0.0)  # an empty column stays empty
    assert widths[0] == 10  # 12 columns less the multiple and the empty one
    assert max(widths) <= 10 and widths[-1] <= widths[0]  # never wider; narrows as columns converge


def test_block_pcg_freezes_converged_columns():
    # a column that converges early keeps the iterate it converged with (as pcg): the others'
    # later steps don't move it
    A = _slow_gram(3)
    P = len(A)
    d = A.diagonal()
    act = d > 1e-12 * d.max()
    M = cx.make_precond("jacobi", d, np.array([0, P]))
    rng = np.random.default_rng(5)
    R = A @ rng.standard_normal((P, 5))
    snaps = {}

    def on_step(it, rel):
        for j in np.flatnonzero(rel <= 1e-9):
            snaps.setdefault(int(j), it)

    states = {}
    X, it, rel = cx.block_pcg(lambda p: A @ p, R, M, act, 1e-9, 2000, on_step=on_step,
                              on_state=lambda s: states.__setitem__(s["it"], s["X"].copy()))
    assert rel <= 1e-9 and len(snaps) == 5
    first = min(snaps, key=snaps.get)
    assert snaps[first] < it  # one column was done before the last step
    np.testing.assert_array_equal(states[snaps[first]][:, first], X[:, first])


def test_block_pcg_resumes_from_a_checkpoint(tmp_path):
    A = _slow_gram(2)
    P = len(A)
    R = A @ np.random.default_rng(2).standard_normal((P, 6))
    d = A.diagonal()
    act = d > 1e-12 * d.max()
    M = cx.make_precond("jacobi", d, np.array([0, P]))
    X0, it0, _ = cx.block_pcg(lambda p: A @ p, R, M, act, 1e-10, 500)
    ck = cx.Checkpoint(tmp_path / "cg.npz", R, 1e-10, "jacobi+block")
    X, it, rel = cx.block_pcg(lambda p: A @ p, R, M, act, 1e-10, 4, on_state=ck.save)
    assert it == 4 and rel > 1e-10
    state = ck.load()
    assert int(state["it"]) == 4
    X1, it1, _ = cx.block_pcg(lambda p: A @ p, R, M, act, 1e-10, 500, state=state)
    assert it1 == it0
    np.testing.assert_array_equal(X1, X0)  # the same steps, bit for bit
    # pcg's checkpoints and block_pcg's don't mix: the method is in the digest
    assert cx.Checkpoint(tmp_path / "cg.npz", R, 1e-10, "jacobi").load() is None


def test_block_pcg_stops_at_the_rounding_level_and_on_a_stall():
    A = _slow_gram(4)
    P = len(A)
    d = A.diagonal()
    act = d > 1e-12 * d.max()
    M = cx.make_precond("jacobi", d, np.array([0, P]))
    R = A @ np.random.default_rng(6).standard_normal((P, 3))
    # a column whose R is noise at the rounding level of its scale counts as converged at once
    R[:, 1] *= 1e-16
    scale = np.array([0.0, 1.0, 0.0]) * np.abs(R[:, 0]).max() * 1e3
    X, it, rel = cx.block_pcg(lambda p: A @ p, R, M, act, 1e-8, 500, scale=scale)
    assert rel <= 1e-8
    np.testing.assert_array_equal(X[:, 1], 0.0)
    # an unreachable tolerance: stops when no new low in stall_steps, well before maxiter
    X, it, rel = cx.block_pcg(lambda p: A @ p, R, M, act, 1e-30, 5000, stall_steps=20)
    assert it < 5000 and rel > 1e-30


@pytest.mark.parametrize("dask", [False, True])
def test_fit_with_block_cg_matches_the_default(tmp_path, monkeypatch, caplog, dask):
    # DFEOLS_BLOCK_CG with a pass per step: the same coefficients and standard errors, no more
    # steps, through the serial executor and through Dask's combine trees (narrower blocks)
    import logging
    import sys
    from pathlib import Path

    import polars as pl

    sys.path.insert(0, str(Path(__file__).parent))
    import dfeols
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw"],
                     clusters=["id_a"], target_rows=3000)
    f = "eng + feat ~ posts | spell + cw"  # two outcomes and a regressor: three columns in CG
    kw = dict(crossing_fe="iterate", level_space_gb=0, iter_tol=1e-11, log_every=1e9, cluster="id_a")

    def run(wd):
        if not dask:
            return dfeols.fit(ds, f, workdir=str(tmp_path / wd), **kw)
        distributed = pytest.importorskip("distributed")
        from dfeols.executors import DaskExecutor

        with distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc, \
                distributed.Client(lc) as c:
            ex = DaskExecutor(c, max_workers=2, tick=0.1)
            return dfeols.fit(ds, f, executor=ex, workdir=str(tmp_path / wd), **kw)

    monkeypatch.delenv("DFEOLS_BLOCK_CG", raising=False)
    base = run("a")
    monkeypatch.setenv("DFEOLS_BLOCK_CG", "1")
    with caplog.at_level(logging.INFO, logger="dfeols"):
        blk = run("b")
    assert any("block CG" in r.getMessage() for r in caplog.records)
    np.testing.assert_allclose(np.asarray(blk.coef()), np.asarray(base.coef()), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(blk.vcov()), np.asarray(base.vcov()), rtol=1e-6, atol=1e-12)
    assert blk.N == base.N
    assert blk.options["crossing_cg"]["steps"] <= base.options["crossing_cg"]["steps"]


def test_block_file_rows_match_the_array(tmp_path):
    # a task's rows of the step's block, read from the file in stretches: sorted or not, with
    # gaps wider than a read, a read of one row, and no rows at all
    rng = np.random.default_rng(11)
    P, c = 5000, 7
    p = rng.standard_normal((P, c))
    bf = cx.BlockFile.write(tmp_path / "cg_block" / "p.bin", p[:, ::1])
    assert not list((tmp_path / "cg_block").glob("*.tmp"))
    idx = np.unique(np.r_[rng.integers(0, 300, 80), rng.integers(4000, P, 200), 0, P - 1])
    for read_bytes in (1, 8 * c * 64, 1 << 30):
        np.testing.assert_array_equal(bf.rows(idx, read_bytes), p[idx])
    shuffled = rng.permutation(np.r_[idx, idx[:5]])  # unsorted, with repeats
    np.testing.assert_array_equal(bf.rows(shuffled, 8 * c * 64), p[shuffled])
    assert bf.rows(np.zeros(0, dtype=np.int64)).shape == (0, c)
    with pytest.raises(IndexError):
        bf.rows(np.array([P]))
    short = cx.BlockFile(bf.path, (P + 1, c))  # a file that is not this block's
    with pytest.raises(OSError, match="holds"):
        short.rows(idx)


def test_block_file_threshold_from_the_environment(monkeypatch):
    monkeypatch.delenv("DFEOLS_CG_BLOCK_FILE_GB", raising=False)
    assert cx.block_file_bytes() == cx.BLOCK_FILE_GB * 1e9
    monkeypatch.setenv("DFEOLS_CG_BLOCK_FILE_GB", "2")
    assert cx.block_file_bytes() == 2e9
    monkeypatch.setenv("DFEOLS_CG_BLOCK_FILE_GB", "off")
    assert cx.block_file_bytes() == float("inf")


def test_shard_matvec_reads_its_rows_of_a_block_file(tmp_path, monkeypatch):
    # the step from the file is the step from the array, bit for bit
    from dfeols import worker as wk

    monkeypatch.setattr(wk, "_ITER_CACHE", type(wk._ITER_CACHE)())
    rng = np.random.default_rng(5)
    n, P, c = 500, 3000, 4
    cols = np.concatenate([rng.integers(0, 1000, n), 2000 + rng.integers(0, 600, n)])
    Dm = sp.csr_matrix((np.ones(2 * n), (np.tile(np.arange(n), 2), cols)), shape=(n, P))
    plan = wk.Plan.__new__(wk.Plan)
    plan.iter_token, plan.iter_cache_bytes = "t", 10**9
    plan.fe_tol, plan.fe_maxiter, plan.fe_method = 1e-12, 1000, "map"
    wk._iter_store(plan, 0, [wk.densify(rng.integers(0, 40, n))[0]], Dm, rng.random(n) + 0.5)
    p = rng.standard_normal((P, c))
    a = wk.shard_matvec(plan, 0, [], p)
    b = wk.shard_matvec(plan, 0, [], cx.BlockFile.write(tmp_path / "p.bin", p))
    np.testing.assert_array_equal(a["idx"], b["idx"])
    np.testing.assert_array_equal(a["S"], b["S"])


@pytest.mark.parametrize("dask", [False, True])
@pytest.mark.parametrize("block", [False, True])
def test_fit_with_the_step_block_in_a_file_matches(tmp_path, monkeypatch, caplog, dask, block):
    # a pass per step with each step's block read from a file in the run folder: the same fit
    # as with the block sent to the workers, for the column solver and block CG, and no block
    # left behind
    import logging
    import sys
    from pathlib import Path

    import polars as pl

    sys.path.insert(0, str(Path(__file__).parent))
    import dfeols
    from simdata import sim_panel

    d = sim_panel().with_columns(cw=(pl.col("id_f") % 100) * 100 + pl.col("week"))
    ds = dfeols.prep(d, shard_dir=tmp_path / "s", partition="id_a", fixed_effects=["spell", "cw"],
                     clusters=["id_a"], target_rows=3000)
    f = "eng + feat ~ posts | spell + cw"
    kw = dict(crossing_fe="iterate", level_space_gb=0, iter_tol=1e-11, log_every=1e9, cluster="id_a")
    if block:
        monkeypatch.setenv("DFEOLS_BLOCK_CG", "1")
    else:
        monkeypatch.delenv("DFEOLS_BLOCK_CG", raising=False)

    def run(wd):
        if not dask:
            return dfeols.fit(ds, f, workdir=str(tmp_path / wd), **kw)
        distributed = pytest.importorskip("distributed")
        from dfeols.executors import DaskExecutor

        with distributed.LocalCluster(n_workers=2, threads_per_worker=1, dashboard_address=None) as lc, \
                distributed.Client(lc) as c:
            ex = DaskExecutor(c, max_workers=2, tick=0.1)
            return dfeols.fit(ds, f, executor=ex, workdir=str(tmp_path / wd), **kw)

    monkeypatch.setenv("DFEOLS_CG_BLOCK_FILE_GB", "off")
    with caplog.at_level(logging.INFO, logger="dfeols"):
        base = run("a")
    assert not any("as a file" in r.getMessage() for r in caplog.records)
    assert not (tmp_path / "a" / "cg_block").exists()
    caplog.clear()
    monkeypatch.setenv("DFEOLS_CG_BLOCK_FILE_GB", "0")
    with caplog.at_level(logging.INFO, logger="dfeols"):
        filed = run("b")
    assert sum("as a file" in r.getMessage() for r in caplog.records) == 1
    assert not list((tmp_path / "b" / "cg_block").glob("*"))
    # the same rows of the same block; the last bit can differ with the arrays' alignment
    np.testing.assert_allclose(np.asarray(filed.coef()), np.asarray(base.coef()), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(filed.vcov()), np.asarray(base.vcov()), rtol=1e-10, atol=0)
    assert filed.options["crossing_cg"]["steps"] == base.options["crossing_cg"]["steps"]
