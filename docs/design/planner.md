# Design: `dfeols plan` (probe the FE structure, pick the path, size the job)

!!! note "Plan A, B and C"
    These design notes use the project's working names for the solver paths. **Plan A** is
    the sparse path with one nested FE and a dense solve of the crossing block on the
    coordinator. **Plan B** is the sparse path with several nested FEs, projected in each
    shard. **Plan C** is the conjugate gradient (CG) solve, `crossing_fe="iterate"`. The
    user guide calls them "the sparse path" and "the CG solve".

Status: draft for review (2026-10-27; Ted's answers folded in 2026-10-28). Build step 1 (probe
and report) is implemented in `src/dfeols/planner.py`, and `config init --from-slurm` in
`src/dfeols/slurm_site.py` (2026-10-28); the rest is not. Plan A (crossing FEs
above `max_dummy_levels` on the sparse path, 04ff7a7) is the only piece of the solver table
below that exists beyond the paths dfeols already had.

## Goal

Before anything is queued, tell the user how hard a specification will be and how to run it:
which partition key, which solver path, how much memory on workers and coordinator, how many
passes over the data, a wall-time range, and whether to run it as one job or as a demean-first
job whose output later fits reuse (the persisted demeaned data of `sessions.md`). Today the
user settles all of this implicitly by choosing `partition=` at prep time, and finds out it was
wrong from a NotImplementedError, a worker killed for memory, or a job that hits its walltime.

The probe is cheap: the level and pair counts below took 14 s on NFIP (75M rows) and 34 s on
DB1B's market table (683M rows) as Polars streaming queries on one node (2026-10-27).

## Workflow

Illustrative output: the level counts are D4's real ones (2026-10-27); group sizes, memory and
times are made up.

```text
$ dfeols plan 'raw/db1b/market/*.parquet' \
      --fe "carrier^route + carrier^quarter" --cluster route --vars lfare,hhi,lpax \
      --partition route,carrier --profile oscer
  683,414,514 rows, 3 variables + 1 outcome
  FE                 levels    nested in: route   carrier
  carrier^route     760,576               yes      yes
  carrier^quarter     7,474               no       yes
  route             193,758 (cluster)     yes      no
  partition    largest group   crossing FEs            path                     coordinator
  route        2.1M rows       carrier^quarter 7,474   sparse, dense solve (A)  ~3 GB, ~10 s
  carrier      61M rows (!)    none                    local                    -
  -> partition by route. One job: 1 fit pass + 1 pass for SEs; ~350 shards of 2M rows;
     workers ~4 GB each (64 GB nodes fine); est. 25-50 min on 20 workers.
```

The same command with `--fe "carrier^route + carrier^quarter + origin^quarter"` would report
two crossing FEs (72k levels together), a crossing block that is sparse and block-diagonal by
quarter, and the path the solver table picks for that (sparse direct solve, or iterative).

## What the probe measures

All from streaming aggregates on the raw (or prepped) data; nothing is sharded.

1. **Rows and missingness** of every variable in the spec (the sample after listwise deletion).
2. **Levels** of every FE, interaction and cluster variable.
3. **Nesting** between every FE or cluster and every candidate partition key: A is nested in K
   when `n_unique(A) == n_unique(A, K)`. Also FE-in-cluster nesting (degrees of freedom).
4. **Partition skew** per candidate key: rows in the largest groups, against the shard target.
   A key whose largest group exceeds what a worker can hold is flagged (state partitions put
   ~25M NFIP rows in Florida's shard).
5. **Crossing structure** for each candidate key: which crossing levels share a nested group
   (the nonzero pattern of the reduced dummy block `D'WD - C'diag(1/W_a)C`), its block
   structure and fill, and connected components of the FE graph (identified levels; a hint of
   how many iterations an iterative path needs).
6. **Singletons**, one pass's worth (enough to say whether they matter).

Candidate keys: the ones the user lists, else every FE, every component of an interaction, and
every cluster variable. Specifications rarely have more than 3 or 4 FEs, some with interactions
or nesting (Ted, 2026-10-28), so that is a handful of keys and the probe tries them all: the
nesting counts for every FE × key pair share one pass over the data.

## The solver table

For each candidate key the planner picks the first path that applies:

| Structure (given the key) | Path | Passes over the data | Status |
|---|---|---|---|
| every FE nested | local demeaning in each shard | 2 | exists |
| crossing FEs ≤ 2,000 levels, any nested FEs | dense dummy columns | 2 | exists |
| one nested FE, crossing block ≤ 5k dummies (was ~30k; 2026-11-17) | sparse path, dense solve on the coordinator | 2 | plan A, done |
| several nested FEs, crossing block ≤ 5k | sparse path, nested FEs projected in the shard | 2 | plan B, done |
| crossing block too large to solve directly, A fits the coordinator | level space: A built in round 1, preconditioned CG on the coordinator | 2 | proposed (below) |
| anything else | conjugate gradient across shards, with a slow-convergence warning | 2 + iterations | plan C, done; warning to build |

Every row except the last is a fixed number of passes. Iterations of the last depend on the
structure; the probe's connectivity statistics give a range, not a number. Level space
replaces the earlier "sparse direct solve on the coordinator" row: preconditioned CG on A took
seconds wherever A fit, without a factorisation's fill (see Crossing-FE solver).

## One job or demean-first

The planner recommends one of two shapes and says why.

**One job** (`dfeols submit` running `fit`): the right choice when the path has a fixed number of
passes and the estimate fits well inside the walltime, or there are only a few specifications.

**Demean-first** (the sessions design's persisted demeaned data): a job that residualises every
declared variable on all FEs and writes the result to scratch with its manifest; later fits
are one or two cheap passes over those columns. Recommended when any of these hold:

- the path is iterative (plan C), so the expensive part is the demeaning, and it should be done
  once for all specifications that share the FEs, sample and weights;
- the estimate exceeds 50% of the site's walltime limit (Ted, 2026-10-28), so the work should
  checkpoint and be able to resume in a new job. The limit is the profile's `max_walltime`
  (48 h on OSCER), never a constant in the code;
- several specifications share one FE set, sample and weights (the sessions use case, at any
  path). The planner suggests demean-first when `plan` is given more than one specification
  with the same FEs, and `fit` warns when it sees a second specification on FEs it has just
  absorbed for the same sample (it compares the persisted-data key of `sessions.md`), naming
  the demean-first command that would reuse the work. A suggestion, not a switch (Ted,
  2026-10-28).

**Demeaned data is kept by default** (Ted, 2026-10-28). Absorbing the FEs is the expensive part,
so every run that demeans, a one-job `fit` included, writes the demeaned columns and manifest to
the profile's scratch (`<scratch>/dfeols/demeaned/`, as in `sessions.md`) unless told not to
(`persist=False`), and a later run with the same key reuses them. Removal is explicit
(`dfeols demeaned list` / `dfeols demeaned rm <key>`). Whether storage is plentiful is a site
fact: the profile can say so (`demeaned_storage = "plentiful"`, the default, as on OSCER where
temporary storage is ample and free) or ask for confirmation above a size (`demeaned_confirm_gb
= 500`) where scratch is scarce or charged. A site that purges scratch says so in the profile
(`scratch_purge_days`; OSCER deletes scratch files after 14 days, Ted 2026-10-28). The manifest
records when persisted data was written, `plan` and `dfeols demeaned list` show when each key
will be purged, and `plan` budgets a re-demean when the key it would reuse expires before the
job can start. dfeols never touches files to dodge a purge.

## Plan C on OSCER

**As built (2026-10-28, `crossing_fe="iterate"`).** Not alternating projections on the data
but conjugate gradient on the crossing-FE coefficients, which needs less resident state and
fewer rounds. Round 1 returns D'W[X~ Y~] (per-level sums of the locally demeaned columns) and a
Jacobi diagonal; the coordinator solves (D~'W D~) Gamma = D~'W[X~ Y~], one column per regressor
and outcome, where each step broadcasts a levels x columns block p and every shard returns
D'W Q D p (Q its exact local demeaning: one FE closed form, two Schur, more iterate). Shards
keep their codes and weights, not the data, in worker memory between steps (a quarter of the
worker's memory, or `DFEOLS_ITER_CACHE_GB`; a fit's first entry drops earlier fits' state; a
worker without them re-reads the shard), and the Dask executor scatters p once
per step instead of once per task. beta follows by Frisch-Waugh-Lovell on the coordinator, and
round 2 is the sparse path's, so every vcov works. Equal to pyfixest and to the dense-solve
path; on a 1M-row worker panel with 8,000 firms it took 13 steps (5 s, against 11 s for plan
A's dense solve). Built since (2026-11-08): IV on this path (`_iv_solve_iterate`: CG solves
every column, so the k-class solve runs on cross-products net of the crossing FEs and round
2 subtracts each map's dummy part; equal to the dense path and pyfixest); a tree reduction of
the per-step sums (`crossing.step_combine` through the executor's `Reduce`: shards' levels and
sums merged on the workers, one block per step reaches the coordinator); and checkpoints
(`crossing.Checkpoint`: with a pass per step, CG's state X, r, p, rz is written after each
step to the fit's workdir, `cg_checkpoint.npz`, or beside a session's demeaned folder, and a
rerun of the same solve, with a right-hand side equal to 1e-10, resumes bit for bit; the
record's `crossing_cg` gives `resumed_from`). The sketch below was the starting point.

*Resuming everything before CG (2026-11-20, after D11 H L2 job 36294727 lost 7:21 of singleton
passes and 2:27 of round 1 when CG step 1 failed):*
- *Singleton masks:* the finished passes leave `singletons/DONE.json` beside the per-shard masks,
  with a digest of the spec (`spec_id`), the shards and the source checksum. A rerun in the same
  workdir reuses them (`timing.singletons_reused`), unless a mask is missing or the digest
  differs.
- *Round 1:* plan C with a pass per step pickles round 1's sums to `round1_checkpoint.pkl`
  (digest: singletons' plus the plan fields round 1 depends on, `_ROUND1_FIELDS`). A rerun
  loads them instead of a pass (`timing.round1_reused`). The workers' shard state is rebuilt by
  the first CG step's cache misses. Level space and GLM fits are not saved.
- All three files (masks, round 1, CG) are removed once `result.json` is written.

*Level-range trees (2026-11-20):* `Reduce.trees` sums each shard's part in k slices, one combine
tree a slice (`crossing.reduce_trees`, `tree_bounds`, `level_sums_slice`, `step_part_slice`).
The slices are the per-level sums by level range and the cross-tab by FE 1's levels, and the
coordinator gets k roots. k keeps one tree's top combine within `REDUCE_TREE_SHARE` (25%) of
a worker, by an estimate that takes the cross-tab at `XTAB_PER_LEVEL` (4) entries a level in
each input; `DFEOLS_REDUCE_TREES` overrides. D11 H L3 on 24 GB workers gets 8 trees in round 1
(~5 GB a combine against ~38 GB in one) and 2 a CG step; fits that fit in one tree are
unchanged (k = 1, the same tasks). The cost is k small slicing tasks a shard. `step_combine`'s
dense block spans the parts' own levels, so a slice's block is its width, not P.

Alternating projections distribute as map/reduce rounds: nested FEs are demeaned inside each
shard with no communication; for a crossing FE each shard returns per-level sums and counts,
the coordinator combines them into means, and broadcasts them back. One cycle is one round;
all variables go through it together.

- **Data in memory.** A cycle that re-reads Parquet from Lustre costs about a round-1 time
  (minutes at 683M rows); with the shards held in worker memory it is a memory-speed pass
  (seconds). The planner sizes the pool so the data fits: D4's market table at ~10 float64
  columns is ~55 GB, which is a few 250 GB nodes or a dozen 64 GB nodes. dfeols re-reads
  shards each round today, so keeping them resident is part of building C.
- **Reductions.** Per cycle each shard sends levels × variables × 8 bytes: at 64k levels and 10
  variables, 5 MB per shard, 1.5 GB per cycle over 300 shards into one coordinator. That needs
  a tree reduction across workers (Dask can do this), and is where the FDR10 InfiniBand nodes
  pay off.
- **Convergence and walltime.** A tolerance on the change in the demeaned columns, checked at the
  coordinator each cycle, a cap on cycles with a clear message, an acceleration step (Irons-Tuck
  as fixest, or conjugate gradient; each step is still one pass), and a checkpoint of the
  demeaned columns every N cycles so a run can resume in a new job.

## Crossing-FE solver (proposal, 2026-10-30)

From a bench of plan C's solve against alternating projections and other preconditioners on
DB1B's market fit, NFIP (two specs) and synthetic worker-firm panels (0.5/2/10% mobility).
The bench solves each spec exactly on its cells and reproduces OSCER job 35564818 to 2e-12 in
beta; results and code are in the project notes (`/srv/dfeols/docs/cgbench.md`,
`scripts/cgbench.py`), outside the repo. Parts marked *decided* are Ted's; the rest is for review.

**Two modes.** Plan C as built makes one pass over the shards per CG step: 293 steps, 90 of the
job's 94 minutes on 20 workers.

- *Level space* (to build): build A = D~'W D~ once and run CG on the coordinator with no further
  passes. Each shard returns its part, a sum over its local groups g of
  D_g'W_g D_g - (D_g'w_g)(w_g'D_g)/N_g (one nested FE; Q's other cases as plan C's matvec), and
  can do so in round 1, next to D'W[X~ Y~], so the path stays at two passes. DB1B: A is 66,821
  levels with 57M nonzeros (652 MB), and the solve takes 12 s instead of 90 min.
- *Fallback* (plan C as built): one pass per step, used when A would exceed the coordinator's
  memory budget. *Decided:* it warns, before the run and in the log, that convergence may be
  slow and names what made A too large.

**Size of A.** The probe's bound, the sum over local groups of (crossing levels the group
touches)^2, overstates A by about 110x on DB1B (6.4e9 against 57M), so it can only rule level
space in, not out. Above the budget by the bound, the build counts A's nonzeros exactly in row
chunks and stops at the budget, falling back with the warning.

**Partition.** *Decided:* the planner picks the partition key that makes the crossing system
smallest, subject to shard balance. NFIP B (`| tract + zone^month + community^month`) has 1.72M
crossing levels and A of ~3e9 nonzeros when sharded by tract; no fallback method reached 1e-8 in
2,000 passes. Sharded by community (largest group 3% of rows), community^month is nested, the
crossing system is tract + zone^month (235k levels, A 226M nonzeros), and it solves in level
space: the same beta, SEs and RSS.

**Preconditioner.** Chosen from the structure of each crossing FE's own block A_kk, which the
build has in hand: the sizes of its connected components (levels linked through local groups).

| A_kk components | Level space | Fallback (passes per step) |
|---|---|---|
| all small (<= ~400 levels), or few and dense | AP-sweep: symmetric block Gauss-Seidel | block-Jacobi (1; the AP-sweep costs 3) |
| some large and sparse (worker-firm graphs, NFIP's tract block) | block-Jacobi or AP-sweep, AMG on the large components | block-Jacobi with AMG blocks |
| neither affordable | Jacobi (as built) | Jacobi |

Steps to 1e-10: DB1B Jacobi 294, block-Jacobi 40, AP-sweep 19; NFIP A 537, 17, 8; synthetic
(0.5% mobility) 91, 22 and 18 with AMG blocks. But EVE contracts (market r2 / r3, 2026-11-17):
Jacobi 230 / 511, block-Jacobi 200 / 452, and a block-Jacobi step cost 4-5x a Jacobi one (a dense
Cholesky solve of a 15,334-level component 1.07 s, AMG 0.8 s, the product with A 0.64 s), so
Jacobi was 4x faster. *Built (2026-11-17):* in level space with `crossing_precond="auto"`, 10
trial steps of the structural choice and of Jacobi, each extrapolated to the tolerance by its rate
of fall and seconds a step; the faster continues from its trial state
(`crossing.precond_trial`; `crossing_cg.precond_trial` in the run record). Two rules from the bench:

- *Block solves are pseudo-inverses, never regularised.* Each A_kk is singular, one constant per
  component, absorbed by the local FE. Pin one level per component and remove the component mean
  before and after the solve. A + 1e-10 I stalled CG near 1e-6 on NFIP A.
- *AMG blocks use plain aggregation* (pyamg `smooth=None`, one V-cycle). The default smoothed
  aggregation filled in 293x on the 0.5%-mobility firm block (4 s a cycle, against 13 ms).
  Exact sparse LU of such blocks took over 185 s to set up; AMG setup is under a second.

**Cross-tab preconditioner (pass mode, two crossing FEs).** *Built (2026-11-18, Ted):* with a
pass per step and no A_kk (D11: each A_kk is dense within a cell type), Jacobi was all there was,
and D11 L3 (`cell + gene^cell_type + gene^dataset`, cell local) took 361 steps on R0 at 1e-8 and
1,503 on R1 at 1e-10. Without the local FE the two crossing FEs' system is
D'WD = [[D1, B], [B', D2]], D1 and D2 diagonal and B their cross-tab; on D11 it is one small
cell type x dataset block per gene, and the local FE couples genes only weakly. `XtabSolve`
solves it exactly per connected component (dense Schur on the smaller FE up to 64 levels, else a
pinned sparse LU of the signed Laplacian), as M for CG; round 1 sums B over the shards (one more
output beside D'W 1), and a step stays one pass. D11 L3 to 1e-10: R0 13 steps (Jacobi ~505), a 2%
cell sample of R1 11. `crossing_precond="auto"` takes it with a pass per step and exactly two
crossing FEs; level space keeps its own choice. One rule: the Schur pseudo-inverse cuts relative
to the pre-cancellation diagonal (D2), not the block's own eigenvalues, because where each level
of the larger FE pairs with one level of the smaller the Schur complement is pure rounding, and a
relative cut inverted it (eigenvalues ~1e18; CG diverged past 1e-8). Approximate solves of the
block (symmetric Gauss-Seidel sweeps) were far weaker: 85-270 steps on R0. Bench and H sizing in
the data project's `docs/cgprecond.md`. *Memory:* B's size is not known before round 1 (at most
the distinct level pairs, which only the data gives: D11 H, 124M), so round 1's combines count it
as they go (`crossing.level_sums_combine`: inputs plus 40 bytes an entry, `XTAB_MERGE_BYTES`,
beside the per-level sums' `step_combine_gb`). A combine past `XTAB_WORKER_SHARE` (85%) of a
worker's memory drops the cross-tab instead of the worker being killed: the shards still to run
skip theirs (`over_flag` "xtab"), CG takes Jacobi with a warning, and `crossing_cg.xtab_dropped`
says why. D11 H's worst case (4 x 124M entries in the last combine) is ~38 GB: kept on 48 GB
workers, dropped on 24 GB ones.

**Tolerance.** *Decided:* default 1e-8 on the relative residual (was 1e-10, next to the
floating-point floor of ~1e-11 on DB1B). beta settles well before: within 1e-4 SE after 3 to 9
steps of the AP-sweep or block-Jacobi on DB1B and NFIP A.

**Alternating projections are not adopted.** In passes, AP and Irons-Tuck reach 1e-2 SE as fast
as anything (about 8 on DB1B and NFIP A) but crawl after: never within 1e-4 SE in 6,000 passes
on NFIP A and B, and 1,724 passes for 1e-6 SE on DB1B with Irons-Tuck against 24 for
block-Jacobi CG. At 0.5% mobility AP needed 3,114 passes to 1e-4 SE; Jacobi CG 37.

**Built (2026-10-30).** Level space, the block-structure preconditioner and the fallback's
warning are in `crossing.py` (`fit(level_space_gb=, crossing_precond=)`); a shard that cannot
send its part, or whose part alone is over the budget, sends the diagonal blocks or nothing.
Two departures from the proposal: small components use eigh pseudo-inverses, and dense ones
pinned Cholesky with a pseudo-inverse fallback, because with several local FEs a crossing FE's
block has more null directions than one constant per component (pinning alone left it
singular); and the fallback warning is issued by `fit` after round 1, since `plan` cannot yet
bound A (it needs the (key, crossing level) pairs, part of the partition rule's step). The cell
path is `fit(cells=True)` (`cells.py`).

**Partition rule and pre-run warning (built 2026-10-30).** `plan` ranks keys by the size of the
crossing system (crossing levels; on plan C, level space before the fallback), after memory fit
and shard balance (largest group within `target_rows` or half a worker's share of the sample,
n / (2 x workers), workers from `plan(workers=)` or the profile's `max_workers`, else 20; Ted
2026-11-02, replacing a flat 5%: a group of 5% is a whole worker's share at 20 workers).
On plan C keys it bounds A's nonzeros by min(sum_g t_ga t_gb, L_a L_b) over local groups g
(exact with no local FE: the (a, b) pairs), and above the budget counts A's pattern exactly as
B'B for the group x level incidence, in chunks, stopped at the budget, so the fallback warning
comes before the run. Unbalanced keys get the bound only (counting near the budget took 45 s on
DB1B 2005Q2-Q3). The report also gives the cell count and recommends the cell path from 2 rows
per cell (Ted, 2026-11-02; 10 was provisional). `scripts/cellbench.py` in the build area held N
and the model fixed on DB1B 2005Q2-Q3 (10.3M rows, 4 local workers) and split cells by
clustering at route^bK: the cell path was faster at every K, 7.6x at 27.8 rows per cell, 5.1x at
10, 2.8x at 2.2 (11 s against 31), b within 1.1e-12. The default fit stayed at ~30 s; the cell
path costs ~4 s plus ~1.6 s and ~1 GB of coordinator memory per million cells, so the coordinator
memory estimate, not the ratio, limits it. Untested: below 2 rows per cell, and many more workers
(the cell solve runs on the coordinator alone). DB1B 2005Q2-Q3 (10.4M rows, `| carrier^route + carrier^time +
origin^time`): 373,730 cells (28 rows each); recommended key origin, 138 crossing levels on
dense dummies; probe 3 s.

**Separate fixes the bench found.** Workers use one Dask thread of the cores they are given
(4 on OSCER: 60 of 80 idle); the record labels plan C's numerics `one-pass group demeaning`,
`Cholesky`, `iterative: false`.

*Built (2026-11-01).* Worker tasks are mostly single-threaded (DB1B 2005Q2-Q3: 4 threads
made a task at most 15% faster), so a worker now gets a Dask thread per core and declares
its memory as the resource MEMORY, and each fit task asks for its memory estimate: a worker
runs as many shards at once as fit. Level-space round 1, prep and the combines below still
take a whole worker. On the full DB1B run (job 35624287) round 1 took 755 s of the 18 min
fit: the 342 shards shipped 3.4e9 nonzeros for an A of 5.7e7, taken one at a time by the
coordinator while finished results waited in worker memory (15.8 GB). The parts are now
summed on the workers in a balanced tree (four at a time, CSR), and the coordinator fetches
A once. The record labels were fixed with the level-space build.

*Combining in completion order (2026-11-01).* On OSCER (job 35633461, 342 shards) round 1 still
spent 57 s after its last shard: the tree's groups were fixed when the shards were submitted,
so the last shard started a chain of about five combines, each of four A-sized sums (one takes
6-9 s locally on 57M nonzeros, 85% of it in scipy's CSR add, plus 2 GB of inputs to move). On
Dask the parts and sums are now combined in the order they finish: four as soon as four are
ready, and once every part is in, any two at once, so the chain after the last shard is the
combines already running plus one or two. Local bench (64 shards on 4 workers, 40M-nonzero A):
tail 8 s to 3 s. The order of the sums now follows the workers, so A can differ between runs in
the last bits. The in-process executor keeps the fixed tree.

**Worker memory by path (built 2026-12-25, Ted).** The worker estimate was one figure, 4 copies
of [Y Z], for every path. A 360-column design held 9 on the default path and killed 48 GB
workers (2026-12-24); after that path was put in blocks, every path was measured on its own
(tracemalloc per task, shards of 300,000 and 600,000 rows x 200 regressors): local FEs by any
method 2.0-2.1 copies plus 0.3-0.8 GB of blocks, but the sparse crossing-FE path and plan C 6.1,
a `fit_glm` step 5.1 + 0.8 GB, `fe[x]` with a second FE 10.1. The sparse path, plan C's CG step,
the one-FE pass and the slopes iteration now work in blocks too (2.1 + 0.5 in round 1, 3.1 + 0.5
in the sparse path's round 2), and the estimate takes copies and a fixed part per path
(`estimate.WORKER_COPIES`: dense 3.1 + 0.5 GB, sparse and plan C 3.2 + 1.0, GLM steps 5.2 + 1.0),
in `fit`'s check and in `plan`, which now also counts plan C's level arrays. *Decided:* per path,
because a truthful figure before the job is queued is what a Slurm user needs and other tools
do not give; the 1.25 margin on each task's request stays. The GLM step's two avoidable copies
(the warm start copied twice, demean's scaled reference) went in b52bf0d: 3.1 + 0.8 GB measured
on every FE path, so GLM steps are 3.2 + 1.0 (2026-12-26). With per-level sums or plan C round 2
first measured 4.0: writing the step's prediction stacked the reported regressors and then
selected the estimated ones, two copies next to round 2's two (`worker._reported_xb` takes x'b
in blocks instead; `fit(predict=)` and `fixef` had the same). A cluster crossing the shards
(2026-12-27): round 2's `_meat` returns equations x clusters-in-shard x k score sums, which no
measured path had (all clustered on a variable nested in the partition); `cluster_scores_gb`
adds them, twice (the task's array and one result waiting on the worker), with min(rows,
levels) for the clusters a shard holds. Not done: the read and process terms (re-measured
under one local Dask worker: 1.8-2.5 GB generous, left as calibrated on OSCER); a bound on how
many unfetched round-2 results a worker may hold.

**Fitting from cells.** Every FE and the cluster are constant within a cell (a distinct
combination of their keys), so the fit, CRV1 included, can run on per-cell sums and
cross-products. DB1B's 669M rows are 21.3M cells; the whole fit took 2.5 min on one machine
(one streaming pass 58 s, system 81 s, solve 14 s; peak 15 GB). The gain is data-dependent:
NFIP compresses 3-14x, the worker-firm panels not at all. The probe could report the cell count
(one group-by) and recommend it when the ratio is large. *Decided:* pursue it, with CRV1 at a
cluster in the cell key; HC1 is not needed (users of large FE fits cluster). *Extended
2026-11-10 (dfeols tool backlog chat):* the cells give round 1's Gram matrices net of every FE
exactly, so OLS and IV (2SLS, LIML, Fuller) run through the row path's solvers, and round 2's
RSS and CRV1 meats are the solve's linear maps (E = T A, X = T H) applied to each cell's sums:
sum_i w_i T_i T_i' over a cell is its within cross-products plus W_c t~_c t~_c'. Two-way CRV1
puts the second cluster in the cell key (meats a, b, a&b). Equal to the row path in every number.
The cells advice checks the coordinator (2026-11-10): `fit(cells=True)` is recommended only when
its estimate (6 copies of the cells) fits the profile's coordinator memory; otherwise the report
gives the need and the smallest node class in service that holds it, or says none does (D5's
589M cells needed ~1,160 GB, and the planner had recommended them without checking).

## Site facts come from the profile

The planner never hard-codes a cluster: the walltime limit, the node classes and what each costs
are site facts, so they live in the site profile (`site.py`), next to today's single `worker`
and `coordinator` specs, which stay the defaults when a profile declares no classes. Proposed
additions:

```toml
[profiles.oscer]
max_walltime = "48:00:00"          # longest general job; drives checkpointing and the
                                   # demean-first threshold (50% of it). A class may override it
billing = "none"                   # what the site charges: none | cores | nodes | tres
                                   # (OSCER: none, Ted 2026-10-28)

[profiles.oscer.nodes.haswell32]   # one table per node class
partition = "32gb_20core"          # what selects it (partition, or constraint = "...")
count = 299
cores = 20
memory = "31916MB"                 # the most a job can request (MaxMemPerNode); a mixed class
                                   # gives the smallest it can promise
interconnect = "FDR10"             # "" if unknown
availability = "high"              # high | medium | low; optional, the planner prefers measured
                                   # queue waits from earlier runs when it has them

[profiles.oscer.nodes.hdr256]
partition = "256gb_64core"
count = 26
cores = 64
memory = "257442MB"
interconnect = "HDR100"

[profiles.oscer.nodes.long]
partition = "longjobs"
count = 60
cores = 20
memory = "31894MB"
max_walltime = "7-00:00:00"        # per-class override
```

OSCER's draft profile, from `sinfo`/`scontrol` output Ted pasted (2026-10-28), is in
`/srv/dfeols/docs/oscer.md` (project notes, outside the repo): haswell32 (299 nodes, 20 cores,
32 GB, FDR10), haswell64 (35, 24 cores, 64 GB, FDR10), hdr128 (40, 64 cores, 128 GB, Ice Lake /
Rome, HDR100), hdr256 (26, 64 cores, 256 GB), largemem (3, 2-4 TB), and `longjobs` (60 mixed
nodes, 7-day limit). Three things in that output shape the design:

- **Walltime is per class.** 2 days on general partitions, 7 days on `longjobs`; the planner
  weighs a 7-day class against checkpointing across 2-day jobs.
- **No charge.** OSCER bills nothing per use (Ted, 2026-10-28); Slurm's `billing` TRES (the CPU
  count, no weights) is bookkeeping. With `billing = "none"` the ranking drops the cost column
  and orders options by fit, estimated wall time and availability; at a site that does charge,
  `cores`, `nodes` or `tres` gives the cost of each option.
- **Slurm can draft the profile.** Partitions, cores, memory caps, CPU and interconnect
  features, walltime and billing weights all come from `sinfo` and `scontrol`, so `dfeols
  config init --from-slurm` writes the node classes for any Slurm site (Ted, 2026-10-28) and
  leaves only policy (eligibility, preemption, purge) to the user. Per class it records the
  total nodes and the nodes in service (state alloc, mix or idle): on 2026-10-28 `normal` had
  278 of 367 in service, `normal_hdr100` 34 of 54. Totals describe the class; nodes in service
  bound what a job can get, so `plan` re-reads them (a cheap `sinfo`) rather than trusting the
  profile. Groups of partitions over the same nodes (OSCER's `normal`, `normal_avx2`, `all`,
  `sooner_test` ...) collapse to classes by node set and memory; policy partitions (`debug`,
  `ood_*`, GPU, `largejobs` with its 13-node minimum) are listed but left out of worker choices
  unless the user keeps them.

The planner matches the job's needs to the classes: the coordinator on a class with enough
memory for the dense solve (~43 GB at 30k levels); workers on the class that holds a shard (and,
for plan C, the resident data) at the lowest cost, preferring fast interconnect when the path
moves data between workers every cycle (plan C's reductions; HDR100 nodes may suit those best).
It ranks the feasible options rather than picking one silently, since a class can be cheap but
contended, or fast but expensive in the site's accounting:

```text
  workers   option                          est. wall    core-hours   availability
  1 (rec.)  24 x haswell32 (8 cores, 28 GB) 3.5-6 h      670-1150     high
  2         6 x hdr256 (16 cores, 120 GB)   2.5-4 h      240-380      low
  3         12 x haswell64 (12 cores, 60 GB) 3-5 h       430-720      medium
```

(Illustrative numbers.) The chosen option becomes the overrides for `dfeols.executor(profile,
...)`, so a recommendation can be run as printed.

## Wall-time estimates

Rows × passes × columns over a throughput for this profile and path, taken from the local record
of earlier runs that `sessions.md` proposes (`<scratch>/dfeols/timings.jsonl`), shown as a
range; with no history, a wide range and a suggestion to calibrate on a few shards. Iterative
paths multiply by the iteration range.

*Built (steps 3 and 4, 2026-11-08; `src/dfeols/timings.py`).* Every `fit` appends a line to
`<scratch>/timings/fits.jsonl` (the default profile's scratch, or `DFEOLS_TIMINGS`; nothing
when neither names a folder): path (local, dense, sparse, iterate, cells), plan C's solve
(level or fallback) and CG steps, rows, columns (outcomes, regressors, dense dummies),
passes (2 + singleton passes + CG passes; cells 1), seconds, workers, shards. A run's rate
is rows × columns × passes / (seconds × workers). For each candidate key the planner
estimates rows × columns × passes over the range of rates of earlier runs on the same path
(all runs when none), at the fit's worker count (linear in workers: the low end is
optimistic). Passes: 2, plus singleton passes with crossing FEs (their range in earlier
runs, else 1-4), plus on plan C's fallback the earlier fallback runs' CG steps (unknown
without: the report says so). With no history the report says wall time is not estimated
and that every fit adds to the record; no calibration run.

*Narrowed (2026-11-10, dfeols tool backlog chat).* On OSCER's record of 122 fits, each
predicted from the runs before it, the rate range held 88% of fits but at a median width of 57x
(p90 5,600x, sparse fits up to 5,000x) with its midpoint off by 3x: small fits are mostly fixed
cost, so their rates are low and stretch the high end of every bigger fit's range. With 12 or
more earlier runs, one on the key's path and plan C solve, the estimate is now a regression of
log seconds on log(rows x columns), log(min(workers, shards)), the path with plan C's solve, and
whether FEs cross, over every earlier run; the range is the 5th-95th percentile of its misses
(the path's own, when it has 8 runs, may widen it). The run's passes are not an input: singleton
passes and CG steps are not known before the fit. Replayed in time order it held 80% of fits at
a median width of 9.8x (p90 15.5x), midpoint off by 1.7x; plan C stays the widest (CG steps).
Shorter histories keep the rate range. Leave-one-out and replay: run against
`<scratch>/timings/fits.jsonl`.

The shape (step 4) follows "One job or demean-first": demean-first when the key's path is
plan C, when the estimate's high end is over half the profile's `max_walltime`, or when
`plan(..., specs=N)` (`dfeols plan --specs N`) says more than one specification shares the
FEs; the report gives the reasons, the demeaning's estimate from earlier session builds,
and the `dfeols session start` to run. Otherwise one job. `fit` warns, after a run, when the
record holds another formula on the same dataset, FEs and weights (dense, sparse or plan C),
naming the session command; a suggestion, not a switch.

## Interfaces

- `dfeols plan SOURCE --fe ... [--cluster ...] [--vars ...] [--partition K1,K2] [--profile P] [--specs N]`:
  prints the report; `--json` writes it for scripts. Runs on a login or interactive node
  (streaming, bounded memory), or as a short job for very large sources.
- `dfeols.plan(source, formula, ...)` returns the same as a dict.
- `prep(..., partition="auto")` runs the probe and uses the recommended key (Ted, 2026-10-28);
  it logs the alternatives with their trade-offs, and an explicit key still wins. *Built
  (2026-11-02):* `prep(partition="auto", formula=...)` plans for that formula (its FEs among
  `fixed_effects`, the cluster the one entry of `clusters`), with the executor's profile and
  `max_workers`; the report is logged, the chosen key's warnings logged as warnings, and the
  report kept in `dfeols_meta.json` under `partition_plan`.
- `prep` and `fit` log the planner's verdict for the spec they were given, and `fit` refuses
  early, with the planner's explanation, where it now raises deep inside a run.

## Build order

1. Probe and report: levels, nesting, skew, the solver table and memory (no wall time yet).
   Delivers the pre-SLURM scale estimator Ted asked for (STATE.md, 2026-10-27). **Done**
   (`planner.py`): the group-bys run one at a time, since run together their hash tables
   peaked at 31 GB on DB1B's market table (7.5 GB one at a time, 32 s against 19 s). Plan C
   keys are reported as not built (plan B is now a path, b819291); "sparse direct or plan C" stays one row until
   step 2 measures fill.
2. ... `config init --from-slurm` **done** (`slurm_site.py`): it runs `sinfo -h -e -o
   "%R|%D|%c|%m|%l|%f|%G|%T|%N"` and `scontrol show partition -o`, or reads saved output
   (`--sinfo`, `--scontrol`). Classes are named after their partition (rename freely); the
   mixed `normal` and `normal_hdr100` come out as `use = false`, spanning the uniform
   classes, while `longjobs` stays usable for its 7-day limit. Tested on a fixture shaped
   like OSCER, not yet on OSCER's own output.
2. Crossing structure (fill, block structure, components); `partition="auto"` in prep; site
   profile additions (`max_walltime`, node classes, `scratch_purge_days`), `dfeols config init
   --from-slurm`, and ranked node-class options.
3. Wall-time ranges from recorded runs. **Done** (2026-11-08, `timings.py`).
4. One job vs demean-first, once sessions' persisted demeaned data exists. **Done** (2026-11-08).
5. New paths as they are built (B, sparse direct, C), each added to the table with its own
   estimate.

## Decided (Ted, 2026-10-28)

- Walltime limit and node classes (memory, interconnect, cost, availability) are site profile
  settings, not code.
- `prep` takes `partition="auto"`; the planner recommends and lists the other options.
- Demean-first above 50% of the site's walltime limit.
- The probe tries every FE, interaction component and cluster variable as a key (specs have at
  most 3-4 FEs).
- Several specifications on one FE set: suggest demean-first in `plan`, warn in `fit`; no hard
  threshold.
- Demeaned data persists in scratch by default; deletion is explicit; storage policy (plentiful,
  confirm above a size, purge age) is a profile setting.
- `dfeols config init --from-slurm` drafts the node classes from Slurm.

Added 2026-10-28/29: crossing-FE tolerance 1e-8 by default; the partition key that makes the
crossing system smallest, subject to shard balance; the per-pass fallback warns that it may
converge slowly.

Added 2026-10-30: level space (A built in round 1, CG on the coordinator) with the preconditioner
chosen by block structure, as proposed above; AP not added; a cell path for data that compresses,
CRV1 only.

## Open questions

- None for OSCER. `hep_killable` is unknown and left out; the 11 unlabelled 256 GB nodes are
  taken as 64 cores / 256 GB, interconnect unknown (`docs/oscer.md`).
