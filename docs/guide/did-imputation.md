# Imputation DiD (Borusyak, Jaravel and Spiess)

`dfeols.did_imputation` is the imputation estimator of Borusyak, Jaravel and Spiess (2024), as
`did_imputation` in Stata and `didimputation` in R:

```python
ds = dfeols.prep(src, shard_dir=..., partition="unit", fixed_effects=["unit", "year"],
                 clusters=["unit", "state"])
r = dfeols.did_imputation(ds, "y", cohort="first_treated", period="year",
                          first_stage="~ 0 | unit + year", cluster="state",
                          horizon=True, pretrends=5)
r.tidy()                                   # year::0, year::1, ...
r.run["did_imputation"]["pretrends"]       # the leads and their joint test
```

**Treatment.** A row is treated from its cohort's period on. A cohort of 0 (or less), or a
period after the data end, is never treated. A null cohort drops the row.

**Estimates.** Stage 1 fits the outcome on the untreated rows with the first stage's FEs (and
covariates, `"~ x | unit + year"`). Each treated row's effect is its outcome less the imputed
one. An estimate is the weighted average of those effects:

- `horizon=None`: one estimate over every treated row, `ATT`.
- `horizon=True`: one per horizon (periods since treatment, from 0), named `year::0`, ...
- `horizon=[0, 1, 2]`: those horizons.

These are [`dfeols.did2s`](did2s.md)'s estimates: the average of the imputed effects at a
horizon is its second stage on that horizon's dummy. The two differ in the variance.

**Variance.** The standard errors are BJS's Theorem 3, clustered: the sum over clusters of
`(sum of v e)^2`. `v` is the estimate's weight on each outcome. `e` is the stage-1 residual on
an untreated row. On a treated row it is the row's effect less the average effect of its
cohort and horizon (with weights `w^2`), the default of both packages; did2s subtracts the
estimate instead. There is no small-sample factor. The result's vcov type is `"gmm"`, and t
tests use N - K as in did2s.

**Rows that can't be imputed** are dropped and counted in `run["n_not_identified"]`, as in
did2s: an always-treated unit, a period with no untreated row. A horizon left with no row is
reported as dropped.

**Pre-trends.** `pretrends=5` tests leads -5 to -1 (or pass a list). They come from a separate
regression on the untreated rows: the first stage plus a dummy per lead, clustered like the
estimates. `run["did_imputation"]["pretrends"]` has each lead's estimate and standard error
and the joint Wald test that all are zero; the fit is in `<workdir>/pretrends/`. The leads'
covariance with the effects is not computed, in either package.

## How it runs

One pass lists the data's cohort and period pairs (for the horizons). Then did2s's passes run
as they are: stage 1, the FE components, stage 2's sums, the scores. The sums pass also
returns each cohort and horizon's sums of `w^2 tau` and `w^2`, a small table that the scores
pass uses for the treated rows' residuals. Every crossing-FE path works, conjugate gradient
included. The pre-trend regression is one more `fit`.

## The record

`inference/0.1` and `did/0.1`, `meta.estimator` `did` / `imputation`; `specification.did` has
the time, cohort, unit and `comparison: "untreated"`; rows are `did: {type: "simple"}` or
`{type: "event", event_time}`; the vcov's type is `influence_function` with no small-sample
factor; the pre-trend test is in `tests`; stage 1's facts are in
`extensions.dfeols.did_imputation`.

## Limits (for now)

As did2s: one first-stage FE nested in the partition is solved per unit, any other nested FE
as a crossing one; one- or two-way clustering; one outcome.
The packages' custom weights (`wtr`) and other groupings for the treated rows' average
(`avgeffectsby`) are not there.

## Validation

`tests/test_imputation.py` compares against an exact dense computation of the estimator and
its variance (every FE a dummy column), to 1e-10 (1e-8 on conjugate gradient): the ATT and
horizons; weights; a covariate; clusters nested in and crossing the partition; the dense,
sparse and conjugate-gradient paths; serial and Dask.

Against R didimputation 0.5.1 without weights: estimates, standard errors and pre-trends agree
to 1e-6 or better (its imputation is iterative). With weights the estimates agree and the
standard errors differ by a few percent: the R package scales the FE design by `w` where
Theorem 3 has `sqrt(w)`. Its numbers equal the exact computation done that way; dfeols's equal
the theorem's.

Against Stata's `did_imputation` (Borusyak's, November 2023), with `autosample` and
`minn(0)`: estimates and standard errors agree to 1e-7 with and without weights, so on
weights Stata and dfeols agree and the R package is the one that differs (3% on the test
panel). The pre-trend estimates agree to 4e-7; their standard errors differ by 2e-4, the
difference between reghdfe's and fixest's small-sample factors.
