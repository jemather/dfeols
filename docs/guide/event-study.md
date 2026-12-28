# Event studies and staggered adoption

Three designs share one mechanism here. Each is an ordinary `fit` with event-time dummies
made when a shard is read, so every FE path, cluster and weight option of `fit` applies.

| You want | Call | Other tools |
|---|---|---|
| One treatment effect, two-way FE | `dfeols.fit(ds, "y ~ D \| unit + year", cluster="state")` | Stata `xtdidregress` |
| An effect per period relative to treatment, two-way FE | `dfeols.eventstudy` | Stata `eventdd` |
| The same, robust to effects that differ by cohort | `dfeols.sunab` | fixest `sunab()`, Stata `eventstudyinteract` |

[`dfeols.did2s`](did2s.md), [`dfeols.did_imputation`](did-imputation.md) and
[`dfeols.etwfe`](etwfe.md) are the other robust estimators in dfeols.

```python
ds = dfeols.prep(src, shard_dir=..., partition="unit", fixed_effects=["unit", "year"],
                 clusters=["unit", "state"])
r = dfeols.sunab(ds, "y ~ x | unit + year", cohort="first_treated", period="year", cluster="state")
r.tidy()                       # year::-3, year::-2, year::0, year::1, ...
dfeols.event_tests(r)          # joint tests of the leads and of the lags
```

## Cohort and period

`period` is the calendar period and `cohort` each unit's first treated period, both whole
numbers in the same units. The relative period is `period - cohort`. The rules for who is a
control are fixest's:

- A cohort value that is not one of the periods marks a **never-treated** unit: 0, 9999, or a
  treatment date after the data end. A null cohort drops the row.
- In `sunab`, a cohort seen only before its treatment is a control too.
- A cohort seen only from its treatment on is **always treated**. `sunab` drops its rows: they
  identify no effect and would otherwise serve as controls. `eventstudy` keeps them. The count
  is in `run["sunab"]["n_always_treated_dropped"]` and the record's sample.
- The reference periods get no dummy: `ref_p=-1` by default. `".F"` and `".L"` are the first
  and last relative period. With no never-treated cohort, pass a control cohort as `ref_c`
  (usually the last treated) and `ref_p=[".F", -1]`.

One pass over the shards before the fit lists the (cohort, period) pairs in the data. The
never- and always-treated cohorts and the dummies follow from that list.

## Sun and Abraham: `dfeols.sunab`

The regression has one dummy per cohort and relative period. Each reported effect is the
average of its cohorts' coefficients, weighted by their rows in the estimation sample (their
summed weights, with `weights=`). The shares are taken as fixed, so an aggregate's variance is
`s'Vs`, as in fixest.

`agg` chooses what is reported:

- `"period"` (default): one effect per relative period.
- `"att"`: one effect, the average over the periods from 0 on.
- `"cohort"`: each cohort's average over its periods from 0 on.
- `None`: every cohort x period coefficient, named as fixest names them
  (`year::2:cohort::2006`).

`dfeols.sunab_aggregate(r, "att")` gives another aggregation of a finished result without
refitting. The formula's other regressors are reported as they are, and the result's vcov is
the joint one, so `r.wald(...)` can test aggregates against each other.

**Share variance.** By default the shares are taken as fixed, as in fixest. With
`share_variance=True` each aggregate's variance also includes the shares' own sampling
variance, as Stata's `eventstudyinteract` (Sun's own implementation) computes it: `d' Cov(s) d`,
with `d` the group's cohort coefficients and `Cov(s)` the heteroskedasticity-robust covariance
of the shares, estimated as a regression of cohort dummies on the group's rows. Different
aggregates share no rows, so no covariance between them is added. It needs no extra pass:
round 1 also sums each cell's `w^2`. `sunab_aggregate(r, agg, share_variance=)` switches it
without refitting. The shares' rows are the estimation sample's; Stata's are the rows before
reghdfe drops singletons, so the two differ only where singletons are dropped.

`cells=True` (the cohort x period cell is one of the cell keys, so the shares and
`share_variance=` stay exact) and `predict=` work as in `fit`.

The workdir holds the regression (`fit/`), its result under the cells' names (`cells.json`),
`result.json` and the record. `run["sunab"]` lists each cell with its weight, the shares
behind each aggregate, and the never- and always-treated cohorts.

## Two-way FE event study: `dfeols.eventstudy`

```python
r = dfeols.eventstudy(ds, "y ~ x | unit + year", cohort="first_treated", period="year",
                      cluster="state", window=(-5, 5))
```

One dummy per relative period, shared by the cohorts; never-treated units are 0 on all of
them. `window=(-5, 5)` bins the ends: periods before -5 share the -5 dummy and those after 5
the 5 dummy (eventdd's `accum`). Without it every relative period has its own dummy.

Under staggered adoption with effects that differ by cohort, these coefficients mix cohorts
with weights that can be negative, and leads can appear with no pre-trend. Compare with
`sunab` or `did2s` on the same data.

## Testing leads and lags

`dfeols.event_tests(r)` returns two joint Wald tests, that the leads are zero and that the
lags are zero, for an `eventstudy` result or a `sunab` result by period. Each is
`Result.wald`'s dict: `F = W/q` against `F(q, df)` with the vcov's t degrees of freedom, and
the chi-squared p-value of `W`.

`Result.wald` is general: a list of coefficient names (each zero), a list of
`{coefficient: weight}` rows, or a matrix.

```python
r.wald(["year::-3", "year::-2"])                  # both zero
r.wald([{"year::0": 1, "year::1": -1}])           # equal
```

## `xtdidregress`

Stata's `xtdidregress (y x) (D), group(state) time(year)` is the two-way FE regression of `y`
on the treatment dummy with group and time FEs, clustered on the group:

```python
dfeols.fit(ds, "y ~ D + x | state + year", cluster="state")
```

With unit-level panel data and unit FEs, `"y ~ D + x | unit + year"`. Its `estat ptrends` and
`estat granger` ask whether leads matter: `dfeols.eventstudy` with `dfeols.event_tests`, or
`Session.placebo`, answers the same question.

## The record

`sunab` writes `<workdir>/result.estrec.json` claiming `inference/0.1` and `did/0.1`:

- `meta.estimator`: `did` / `sun_abraham`.
- `specification.did`: time, cohort, `comparison: "never_treated"`, and the unit when the
  formula has two FEs.
- Parameter rows: `did: {type: "event", event_time}` by period, `{type: "simple"}` for the
  ATT, `{type: "group", cohort}` by cohort, `{type: "att_gt", cohort, period}` for the cells.
- `structures.vcov`, FEs, sample and numerics are the regression's. `metrics.df_model` counts
  the regression's coefficients, not the reported rows.
- `structures.did`: the data's rows by cohort (before the sample's other drops) and the periods.
- `extensions.dfeols.sunab`: the cells, their weights and the shares.

`eventstudy` is a regression, so its record is `linear-fe/0.1` like any `fit`, with the
dummies in `extensions.dfeols.eventstudy`.

## Limits (for now)

- Cohort and period must be whole numbers. fixest's `bin`, `bin.c`, `bin.p` and `bin.rel` are
  not there; `eventstudy(window=)` bins the ends.
- No IV part.
- Not in sessions yet.

## Validation

`tests/test_event.py` compares both functions against the same regression with the dummies
built by hand as columns of the data, to 1e-9: every aggregation; clusters nested in and
crossing the partition; weights; heteroskedastic SEs; two outcomes; several reference periods
and a reference cohort; the dense, sparse and conjugate-gradient paths; serial and Dask.

Against fixest 0.14.2, `sunab` agrees to 1e-8 on the coefficients, the standard errors and
the names, for every aggregation, with and without weights, and `Result.wald` equals fixest's
`wald()`. One difference, on purpose: with an always-treated cohort in the data, fixest keeps
its rows as controls and drops one unrelated row instead. dfeols drops the cohort, as Sun and
Abraham say to. Stata's `eventstudyinteract` (Sun's own), run on the sample without that
cohort, gives dfeols's estimates (2e-6, reghdfe's tolerance) on the same rows. Its standard
errors are up to 2% larger, because it adds the cohort shares' sampling variance. With
`share_variance=True` dfeols's standard errors equal its own to 1e-8, with and without weights.
