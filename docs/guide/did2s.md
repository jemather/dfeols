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
residualised: an always-treated unit, or a unit whose one untreated row stage 1 drops as a
singleton. The same goes for a row whose period has no untreated row. These rows are left out of
stage 2 and counted in `r.run["n_not_identified"]`, as Stata's `e(N_noid)`.

## How it runs

Stage 1 is a normal fit: its singleton passes, then two rounds. The second round also writes
each stage-1 row's FE sum and residual (`fit(predict=...)`). Stage 1's crossing FEs are kept
on the coordinator (`fit(fixef=True)`). The unit FE is nested in the partition, so it is
recovered within each shard. Then come two more passes over the shards:

1. Stage 2's cross-products, and the right-hand side of stage 1's correction to the score
   (`Gamma = (X10'W X10)^-1 X1'W X2`). The correction is solved with the stage-1 Gram matrix
   the coordinator already has.
2. Each cluster's score. With the cluster nested in the partition, each shard returns its share
   of the meat. Otherwise it returns per-cluster sums.

Nothing is cached between passes. The workdir holds stage 1's fit (`stage1/`) and predictions
(`stage1_pred/`).

## Limits (for now)

- At most one first-stage FE nested in the partition (typically the unit), and no varying
  slopes. Any number of crossing FEs is fine, on the dense or sparse path.
- Crossing FEs large enough for the conjugate-gradient path (`crossing_fe="iterate"`, above
  5,000 dummies under `"auto"`) are refused. `crossing_fe="sparse"` solves them on the
  coordinator if its memory allows.
- One-way clustering, one outcome, no estimation record yet.

## Validation

`tests/test_did2s.py` compares against an exact dense computation of the same estimator (every
FE a dummy column), to 1e-10 relative, on these cases:

- balanced and unbalanced panels;
- with and without weights;
- with a first-stage covariate;
- `D` and `i(rel_time)`;
- cluster nested in the partition and crossing it;
- the dense and sparse paths, and no FE nested in the partition.

pyfixest's `did2s` agrees to about 1e-6. The gap is pyfixest's: its stage 1 recovers the FEs
with an iterative solver (`fixef()`), so its own estimates differ from the exact ones by that
much.
