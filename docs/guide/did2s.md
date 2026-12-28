# Two-stage DiD (Gardner)

`dfeols.did2s` is Gardner's (2021) two-stage difference-in-differences, as `did2s` in R
and Stata (Butts) and in pyfixest:

```python
ds = dfeols.prep(src, shard_dir=..., partition="unit", fixed_effects=["unit", "year"],
                 clusters=["unit", "state"])
r = dfeols.did2s(ds, "y", first_stage="~ 0 | unit + year", second_stage="~ i(rel_year, ref=-1)",
                 treatment="treat", cluster="state")
r.tidy()
```

**Stage 1** fits the outcome on the untreated rows (`treat == 0`) with the first stage's FEs
(and covariates, `"~ x | unit + year"`). It is an ordinary `fit` with `subset="treat == 0"`.
Each row's outcome is then residualised, treated rows included: `y~ = y - x b1 - alpha_unit -
lambda_year`.

**Stage 2** regresses `y~` on the second stage's terms over every row, with no FEs and no
intercept.

**Variance.** The standard errors are the two-stage GMM variance that accounts for stage 1:
`B (sum over clusters of psi_g psi_g') B`. It has no small-sample factor, as in the other
implementations. t tests use N - K degrees of freedom, as pyfixest does. The result's vcov type
is `"gmm"`.

**Rows that can't be imputed.** A row whose unit has no untreated row in stage 1 can't be
residualised: an always-treated unit. The same goes for a row whose period has no untreated
row. Stage 1 keeps singletons by default (`drop_singletons=False`, as R's did2s): a unit with
one untreated row has its FE pinned exactly by that row, so its treated rows can be imputed.
With `drop_singletons=True` those units' rows are not identified too (pyfixest's did2s, whose
feols drops singletons, behaves this way). These rows are left out of
stage 2 and counted in `r.run["n_not_identified"]`, as Stata's `e(N_noid)`.

Rows can also fail for a subtler reason: their unit and period both have stage-1 rows, but in
different connected components of the stage-1 FE graph (fine time FEs such as specialty x state
x year can split it). There, alpha + lambda is fixed only by each component's arbitrary
normalisation, so these rows are dropped too, and counted in `run["n_cross_component"]` as part
of `n_not_identified`. One extra pass over the shards finds the components (`fe_components`
in `run["did2s"]`). With two FEs the test is exact; with three or more it is necessary but not
sufficient.

**When to reach for it.** If `Session.placebo` finds leads in a TWFE fit (it prints a note
when a lead's |t| is 1.96 or more), fit did2s with event-time terms on the same data. Under
staggered adoption, TWFE uses already-treated units as controls, which can produce leads on its
own; did2s's first stage never does. Leads that shrink here came from TWFE; leads that stay are
a pre-trend. See [the Part D example](inference.md#negative-controls-and-calibration).
[`dfeols.did_imputation`](did-imputation.md) gives the same estimates with Borusyak, Jaravel
and Spiess's variance. [`dfeols.sunab`](event-study.md) is the other robust estimator here, and
`dfeols.eventstudy` the two-way FE event study to compare with.

## How it runs

Stage 1 is a normal fit: its singleton passes, then two rounds. The second round also writes
each stage-1 row's FE sum and residual (`fit(predict=...)`). Stage 1's crossing FEs are kept
on the coordinator (as `fit(fixef=True)` reads them, without its normalisation). The unit FE is nested in the partition, so it is
recovered within each shard. Then come two more passes over the shards:

1. Stage 2's cross-products, and the right-hand side `c` of stage 1's correction to the score
   (`Gamma = (X10'W X10)^-1 X1'W X2`). On the dense and sparse crossing-FE paths, Gamma is then
   solved with the stage-1 Gram matrix the coordinator already has.
2. Each cluster's score. With the cluster nested in the partition, each shard returns its share
   of the meat. Otherwise it returns per-cluster sums.

**Crossing FEs solved by conjugate gradient** (`crossing_fe="iterate"`, or `"auto"` above 5,000
dummies). Gamma needs the same system that CG solves for stage 1. So did2s computes `c`'s
crossing-FE block in one extra pass between stage 1's round 1 and its CG, and adds it as extra
right-hand-side columns of that same CG run. CG freezes each column on its own, so stage 1's
solution doesn't change. With level space, the extra columns only add products on the
coordinator; with a pass per step, they widen each step's sums. The covariates' block of Gamma
then follows by Frisch-Waugh-Lovell from that run's columns, as plan C does for regressors.

Nothing is cached between passes. The workdir holds stage 1's fit (`stage1/`), its
predictions (`stage1_pred/`), `result.json` and the record.

## The record

`did2s` writes `<workdir>/result.estrec.json` (`record=` as in `fit`). It claims
`inference/0.1`, `did/0.1` and `did2s/0.1`:

- `meta.estimator`: `did` / `did2s`.
- `specification.did`: unit, time, treatment and covariates, with `comparison: "untreated"`.
  Unit and time are inferred when the first stage has two FEs; otherwise pass `unit=`, `time=`.
- `specification.options`: `first_stage` and `second_stage` as written.
- Parameter rows: `did: {type: "simple"}` for the treatment dummy, `{type: "event",
  event_time}` for relative-time levels.
- `structures.vcov`: `two_stage_gmm` with its cluster, `ssc.formula: "none"`, `df_t` N - K.
- `metrics`: `n_not_identified`, `n_units`, `n_periods`.
- `extensions.dfeols.did2s`: stage 1's facts (N, FE levels, crossing-FE path, CG).

The did profile's expected `structures.did` (cohort sizes) is left out, since did2s isn't told
the cohorts. Validation warns about it, and that is its only message.

## Limits (for now)

- One first-stage FE nested in the partition is solved per unit (the `unit=` FE if it is
  nested, else the first); any other nested FE is absorbed as a crossing one (dummies,
  sparse sums or CG, as `crossing_fe=` chooses), which needs dense codes (not hash ids from
  distributed prep). No varying slopes. Any number of crossing FEs is fine, on any path.
- One- or two-way clustering (`cluster="a + b"`: B (M_a + M_b - M_ab) B, Cameron, Gelbach
  and Miller 2011, no small-sample factor). One outcome.

## Validation

`tests/test_did2s.py` compares against an exact dense computation of the same estimator (every
FE a dummy column), to 1e-10 relative (1e-8 on the conjugate-gradient path, at
`iter_tol=1e-13`), on these cases:

- balanced and unbalanced panels;
- with and without weights;
- with a first-stage covariate;
- `D` and `i(rel_time)`;
- cluster nested in the partition and crossing it;
- the dense, sparse and conjugate-gradient paths (level space and a pass per step), and no FE
  nested in the partition;
- serial and Dask executors.

pyfixest's `did2s` agrees to about 1e-6. The gap is pyfixest's: its stage 1 recovers the FEs
with an iterative solver (`fixef()`), so its own estimates differ from the exact ones by that
much.
