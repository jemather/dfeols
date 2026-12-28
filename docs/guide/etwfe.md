# Extended two-way FE (Wooldridge)

`dfeols.etwfe` is Wooldridge's (2021) extended two-way fixed effects, linear or Poisson, as
`etwfe()` followed by `emfx()` in R (Stata: `jwdid`):

```python
ds = dfeols.prep(src, shard_dir=..., partition="unit", fixed_effects=["unit", "year"],
                 clusters=["unit", "state"])
r = dfeols.etwfe(ds, "y ~ x | unit + year", cohort="first_treated", period="year", cluster="state")
r.tidy()                                  # ATT
dfeols.etwfe_aggregate(r, "event")        # event::0, event::1, ... without refitting
```

**The regression** has one dummy per cohort and calendar period on the treated rows, so each
cohort has its own effect in each period. With covariates, each dummy is also interacted with
the covariate less its cohort's mean, and the covariate enters by itself, by cohort and by
period (the R package's `fe = "feo"`, its default). The FEs are the formula's: the R package
absorbs cohort and period, or unit and period with `ivar`.

**What is reported** is the average of the effect over treated rows, as `emfx`:

- `agg="simple"` (default): all treated rows, `ATT`.
- `"group"`: by cohort. `"calendar"`: by period. `"event"`: by periods since treatment.
- `None`: the regression's coefficients, named as fixest names them
  (`.Dtreat:first_treated::2006:year::2008`).

A treated row's effect is its cell's coefficient plus the cell's covariate slopes times the
row's demeaned covariates. An average is therefore a linear combination of coefficients, with
fixed weights, and its covariance is `A V A'`. Rows count equally in the average whether or
not the fit is weighted, as in `emfx`.

**Poisson** (`family="poisson"`), as R's `etwfe(family = "poisson")`: the model is fitted by
`fit_glm` with the cohort and period as dummy regressors and no absorbed FEs (R's `fe =
"none"`, its default for that family), so the formula has no FE part: `"y ~ x"`, or `"y ~ 1"`
with no covariates. A treated row's effect is `exp(eta) - exp(eta0)`, with `eta0` its linear
predictor without its cell's terms (emfx's `.Dtreat = FALSE`); the averages are of that, and
their variance is the delta method's with the exact gradient. One pass after the fit returns
each cohort and period's rows, summed effects and summed gradients, so `etwfe_aggregate` needs
no refit. With `weights=` the fit is weighted and the averages count rows, as for the linear
model; `cells=True` fits on the cohort x period (x cluster x covariate) cells (`fit_glm`'s).

**Comparison rows.** `cgroup="notyet"` (default) uses not-yet-treated rows: dummies from each
cohort's treatment on. `cgroup="never"` uses the never treated only: a dummy for every period
of a treated cohort but the one before treatment, so `agg="event"` shows leads.

**Reference levels**, by the R package's rules. `gref` is the never-treated cohort: the
smallest cohort value after the last period, or else the smallest before the first. With
none and `cgroup="notyet"`, it is the last cohort, and that cohort's periods from its
treatment on leave the sample. `tref` is the first period. Both can be passed.

## How it runs

One pass over the data before the fit returns, by cohort and period, the rows and each
covariate's sum. From it come the reference levels, the cells, the cohorts' covariate means
and the averages' weights. Then one `fit`, with the cell column and the demeaned covariates
made when a shard is read, so every FE path, cluster and weight option applies. The workdir
holds the regression (`fit/`), its result under the R names (`cells.json`), `result.json` and
the record.

## The record

`inference/0.1` and `did/0.1`, `meta.estimator` `did` / `extended_twfe`;
`specification.did` has the time, cohort, covariates and `comparison` (`not_yet_treated` or
`never_treated`); rows are `simple`, `group`, `calendar`, `event` or `att_gt`;
`structures.did` has the cohorts' rows, the periods and each treated cell's rows.

With `family="poisson"` it also claims `glm/0.1`: `meta.estimator` adds `distribution`
`poisson` and `link` `log`. Deviance, log-likelihood and the IRLS convergence come from
`fit_glm`'s record and describe the model; the rows are the averaged effects on the
outcome's scale, as above.

## Limits (for now)

- Gaussian and Poisson. Not the R package's logit and other families, and Poisson only in
  its no-FE form (with absorbed FEs R gives no standard errors either).
- Covariates are plain variables. No heterogeneity variable (`xvar`), no `fe = "vs"` or
  `"none"` forms.
- The weights of the averages are counted on the data's rows where the cohort, period and
  covariates are not null, before the fit drops rows for other reasons (a missing outcome,
  singletons), as `emfx` counts them on the data.
- Rows `emfx` lists with no coefficient behind them (the period before treatment, a cell
  dropped as collinear) are left out instead of reported as 0.
- With an always-treated cohort and `cgroup="never"`, that cohort's last cells are not
  identified. Which coefficient is dropped follows the term order, here the R package's.

## Validation

`tests/test_etwfe.py` compares against the same regression with the dummies and demeaned
covariates built by hand as columns, averaged over the treated rows, to 1e-9: every average;
weights; clusters nested in and crossing the partition; never-treated controls; no
never-treated cohort; the dense, sparse and conjugate-gradient paths; serial and Dask.

Against R etwfe 0.6.2 with marginaleffects 1.0.0, on three specifications (cohort FEs with a
covariate; unit FEs with never-treated controls and a covariate; unit FEs with weights): the
regression's coefficients, standard errors and names agree to 1e-8, every `emfx` average to
1e-8, and its standard error to 1e-5 (marginaleffects differentiates numerically).

Poisson, against R `etwfe(family = "poisson")` and `emfx`, with and without a covariate:
coefficients and every average agree to 1e-13 on the test panel (test tolerance 1e-8), their
standard errors to 1e-7 (test 1e-5). Also equal to `fit_glm` on hand-built dummies with the
averages and gradients computed row by row, to 1e-7.
