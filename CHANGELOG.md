# Changelog

All notable changes to dfeols are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) (before 1.0, minor versions may
break the API).

## [Unreleased]

### Added

- Worker parking under the IO ceiling (Ted: park, don't cancel). Once the ceiling is set, passes
  of the type it was measured on (CG steps) run on ceiling-many workers: those of the last such
  pass still connected, then those with the most lifetime left. Their tasks are pinned to their
  worker so work stealing can't move them to the idle ones, and a pinned task whose worker
  left may run anywhere (`_release_stranded`). The other workers stay connected for the stages
  that gain from more workers (round 1, residuals). Before a pass only workers over
  `max_workers` are retired, no longer those over the ceiling (part of f8c8d5b). The ceiling's
  samples count the active workers, so its lift test still works while parked. OSCER 37006892:
  CG at 12 workers gave 37.3M rows/s and at 15, 32.9M.
- `fit` warns before its first pass when the site may purge the shards before it ends: where
  the profile sets `scratch_purge_days` (OSCER: 14) and the shards are on the same filesystem
  as its `scratch`, the oldest shard file's write date plus the purge days is compared with now
  plus the last fit of these FEs' wall time (timings record) and a day's slack. Once per
  dataset in a process; a warning only. Elsewhere (no purge days, no scratch, data on
  /ourdisk) nothing is checked. OSCER 36737422 (H L3) lost its shards at CG start.
- Block CG for the crossing-FE solve with a pass per step, behind `DFEOLS_BLOCK_CG=1` (off by
  default while it is measured): `crossing.block_pcg` solves all columns (regressors and
  outcomes) in one shared search space, where `crossing.pcg` runs one CG per column in
  lockstep. A step is still one pass; every unconverged column takes its best step in the whole
  block of directions, so the directions one slow column builds serve the others. Same
  stopping rule, frozen converged columns and checkpoint/resume as before (its checkpoints
  are its own: the method in the digest gains `+block`). The block holds only directions that
  add something (pivoted QR on unit columns), so it is at most as wide as the unconverged
  columns and narrows as they converge, which also shortens the step's tasks. Kilts
  (three-way panel, 171 columns, Jacobi the only preconditioner): one year took 8 steps, three
  years 40+. On synthetic panels of that structure with stores present for part of the span,
  Jacobi's 53-91 steps fall to 21-24 with 17 columns and 13-14 with 60; on a thin-assortment
  panel 28 to 22 and 19. The gain depends on the columns outnumbering A's slow directions, so
  it is not known for the full panel. Not used in level space (its steps are cheap).

- `fit_glm` writes `glm_path.json` in its workdir after every iteration (atomically): the
  deviance and its change, the full step's deviance, b and how far it moved (on every step,
  shortened ones too), the step halvings, and with block halving which blocks were shortened:
  their partition key, the fraction of the step kept, and the block's deviance before and with
  the full step (the worst 2,000 an iteration). `options["glm"]` (and the estrec record) gain
  `coef_path` and `coef_moved`. The BYZ jackknife's six subpanels that ran to `maxiter`
  (OSCER 37198478) shortened 6-9 products at a 1e26-1e224 full-step deviance and then 200-2,000
  a step, with no record of which, nor of whether b had settled.

- Durable round-1 sums, with the same switch as the CG sums (`DFEOLS_DURABLE_CG=1`), in a
  crossing-FE fit with a pass per CG step and a work directory: each worker adds its shards'
  per-level sums and cross-tab into one running sum (`crossing.round1_fold`) and writes it to
  `<workdir>/round1_sums/` every `DFEOLS_DURABLE_ROUND1_FLUSH_S` seconds (default 3600, Ted:
  an hour, so only rounds of hours write in mid-round) and at the end of round 1. The
  coordinator sums the files and reruns only the shards a lost worker had not written. Before,
  round 1's sums stayed in worker memory in the combine trees: on OSCER (H L3, job 36853632)
  one worker killed at 00:00 sent 10,218 finished shards back to be computed again, the pool
  ran out before they were, and round 1 took 14 h against 1.5 h. A worker's running sums
  (up to ~3 GB of per-level sums and its cross-tab, at most 25% of the worker, past which the
  cross-tab is dropped and CG uses Jacobi) count against round 1's task memory. The combine
  trees' work moves to the coordinator, once.
- Worker pool: idle workers are kept about as long as a replacement would wait in the queue,
  1.25 x the measured queue wait (replace-ahead's), between `idle_minutes` and
  `keep_cap_minutes` (default 60), instead of a fixed `idle_minutes`; and while a fit holds the
  pool, a worker job still waiting in the queue is never withdrawn, only connected idle workers
  are released (`cluster._pool_keep`, `[worker] keep_with_queue`, default on). Dask withdraws
  queued jobs first whenever its target falls below the plan: on OSCER on 2026-12-07 ~480
  queued workers were withdrawn mid-fit after 15-145 min in the queue (median 44) as
  replace-ahead's extra rose and fell, and asked for again. OSCER bills CPUs only and a user
  far over their share gains no priority by releasing an idle worker (Ted, 2026-12-08).
- `fit_glm(record=True)`: an estimation record, as `fit` writes (`<workdir>/result.estrec.json`;
  `publication`, `redact`, `record_level`, `purpose` as in `fit`). Profiles glm/0.1 and
  inference/0.1: distribution and link, deviance, log-likelihood (Poisson: the saturated
  model's from the working-columns pass, less half the deviance; equal to pyfixest's fepois),
  rows dropped as separated (`metrics.n_separated`, `sample.dropped.separated`, no longer
  counted as missing), IRLS convergence in `structures.numerics`, the `fit_glm` call; the IRLS
  history in `extensions.dfeols.glm`. Before, `to_estimation` failed on a GLM result (no RSS).
  `Result.label` is the GLM's label, not its last IRLS step's.
- `fit_glm(beta_tol=1e-5)`: a second stopping rule. The fit also counts as converged after 3
  full IRLS steps in a row in which no coefficient moves by more than beta_tol * (1 + |b|) and
  the deviance changes by less than max(100 * tol, 1e-6). Rows separated by a combination of
  FEs (which no all-zero group shows) make the deviance creep down for ever while b is settled:
  the D13 RTA-pairs PPML fits stopped unconverged at 50 iterations with the deviance falling
  ~2e-8 a step, and their b equalled the fit without those rows to 4 digits. It also ends
  fits that merely converge slowly (BACI all pairs at 18 iterations instead of 21, b within
  1e-6 relative). A warning names separation="lp" as the check (information only when that
  check ran); `options["glm"]["stopped_by"]` is "deviance" or "coefficients", `coef_changes`
  the per-iteration moves. `beta_tol=None`: the deviance rule only.
- `fit_glm(separation="lp")` (Poisson, every FE nested in the partition): also drops the rows
  separated by a combination of FEs, by an exact LP per connected component of the FE graph in
  each shard (Correia, Guimaraes & Zylkin 2019; the max-support certificate z = D g with z = 0
  on positive rows, z >= 0 on zeros), alternating with the group loop until neither drops a
  row. `options["glm"]["lp_separated_rows"]` counts them. On the D13 RTA-pairs sample (8.35M
  rows, 837 chains) a standalone version dropped 23,574 rows in 10.5 min on 6 processes; the
  refit converged by the deviance rule and equalled fixest on the same rows (rel 2e-7).
  In dfeols at 6 workers it took 13 min on that sample (the group check 3 s). Opt-in:
  `separation="lp"`, or `"auto"` for the LP wherever it applies and the group check otherwise;
  `options["glm"]["separation"]` is the mode used. It changes N (not b) of fits with such rows.
  The LP's time grows about as rows^2.5 per component (BACI products: 19k rows 21 s, 50k rows
  400 s), so it doesn't scale to product-level panels (BYZ: ~158k rows a product). The default
  stays `separation=True`, the group check (Ted 2026-12-08: it was "auto" from a9441f8 until
  this was measured).
- `dfeols.sunab(ds, formula, cohort, period, ref_p=-1, ref_c=None, agg="period")`: Sun and
  Abraham's (2021) event study, as fixest's `sunab()`. One `fit` with a dummy per cohort and
  relative period, made when a shard is read (`Plan.factor`, so every FE path, cluster and
  weight option applies; one pass before it lists the data's cohort x period pairs), then
  averages weighted by each cell's rows in the sample, which round 1 already sums. `agg` is
  `"period"`, `"att"`, `"cohort"` or None (the cells); `dfeols.sunab_aggregate` gives another
  without refitting. Equal to fixest 0.14.2 to 1e-8 (coefficients, SEs, names; weights). On
  purpose not as fixest: an always-treated cohort's rows are dropped (fixest keeps them as
  controls and drops one unrelated row). Records claim inference/0.1 and did/0.1, method
  `sun_abraham`, with event, simple, group or att_gt rows and the cohorts' sizes.
- `dfeols.did_imputation(ds, y, cohort, period, first_stage, cluster, horizon=, pretrends=,
  weights=)`: Borusyak, Jaravel and Spiess's (2024) imputation estimator, as Stata's
  `did_imputation` and R's `didimputation`. It is did2s's passes with another residual for the
  treated rows (their effect less their cohort x horizon's average, weights w^2), so every
  crossing-FE path works; the sums pass returns that small table. Pre-trends are a regression
  on the untreated rows with a dummy per lead and a joint test. Equal to an exact dense
  computation to 1e-10, and to R didimputation 0.5.1 without weights (1e-6). With weights the
  R package's standard errors scale the design by w, not sqrt(w); dfeols follows Theorem 3.
  Records claim inference/0.1 and did/0.1, method `imputation`.
- `dfeols.etwfe(ds, formula, cohort, period, cgroup="notyet", agg="simple")`: Wooldridge's
  (2021) extended two-way FE for linear models, as R's `etwfe()` then `emfx()`. One `fit` with
  a dummy per cohort and period on the treated rows and, with covariates, their interactions
  with the covariate less its cohort's mean (`Plan.factor` now also makes those columns). A
  pass before it returns rows and covariate sums by cohort and period: the reference levels,
  cohort means and the averages' weights. `agg` is `"simple"`, `"group"`, `"calendar"`,
  `"event"` or None; `dfeols.etwfe_aggregate` gives another without refitting. Equal to R
  etwfe 0.6.2 and marginaleffects 1.0.0 (coefficients and averages 1e-8). Records claim
  inference/0.1 and did/0.1, method `extended_twfe`.
- `etwfe(family="poisson")`: Poisson extended TWFE as R's `etwfe(family = "poisson")`, fitted
  by `fit_glm` with cohort and period dummies (no absorbed FEs, as R), and emfx's averages of
  exp(eta) - exp(eta0) with the delta method from one pass of per-cell effects and gradients.
  Equal to R etwfe and emfx (1e-13; SEs 1e-7). Its record claims did/0.1 and glm/0.1:
  estimator `did` / `extended_twfe` with distribution `poisson` and link `log`, fit_glm's
  deviance, log-likelihood and IRLS convergence, and the averaged effects as rows.
- `sunab(share_variance=True)` (and `sunab_aggregate(..., share_variance=)`): adds the cohort
  shares' sampling variance to each aggregate's variance, as Stata's `eventstudyinteract`; equal
  to it to 1e-8, with and without weights. Round 1 also sums each cell's w^2 (`Plan.factor`), so
  no extra pass. Default off, as fixest.
- `dfeols.eventstudy(ds, formula, cohort, period, ref_p=-1, window=None)`: the two-way FE
  event study (Stata's `eventdd`), one dummy per relative period shared by the cohorts, ends
  binned with `window=(-5, 5)`.
- `Result.wald(R, r=None)`: a joint test of coefficients (names, weight rows or a matrix), as
  `Suest.wald` and fixest's `wald()`; `dfeols.event_tests(r)` tests the leads and the lags of
  an event study.
- Guide page "Event studies and staggered adoption", with the `xtdidregress` equivalent.
- `fit(keep_checkpoints=True)` leaves the restart checkpoints (singleton masks, round 1's sums,
  the crossing-FE CG solution) in `workdir` after a finished fit instead of deleting them, so a
  later fit of the same spec there starts at CG (D11 H L3 lost ~17 h of singletons and round 1
  when it finished). A kept CG solution is the converged one; delete `cg_checkpoint.npz` to
  time CG steps again.
- Durable CG step sums, opt-in with `DFEOLS_DURABLE_CG=1`: in a crossing-FE solve with a pass
  over the shards per CG step, each worker keeps a running sum of the shards it ran and writes
  it to the fit's workdir at the end of the step (and every `DFEOLS_DURABLE_FLUSH_S` seconds,
  default 1800); the coordinator sums the files and reruns only the shards no file covers, so a
  worker lost mid-step costs its unwritten shards, not the step. CG step tasks ask for more
  memory to cover the running sums (logged). OSCER TLC D5: no measurable write cost (job
  36574825); two workers SIGKILLed mid-step, 53 and 56 shards rerun, same coefficients (job
  36589135). Off by default until measured at H scale.
- `dfeols.suest`: the joint CRV1 covariance of separately fitted models (Stata's `suest`,
  clustered), for products, differences and joint tests of coefficients from fits that
  cannot share a `stack` (OLS with an `lpm_dthazard` IV, say). `fit(scores=True)` (and
  `lpm_dthazard(..., scores=True)`) keeps each cluster's influence ψ_g = c^½ B S_g in
  `<workdir>/influence.npz` from the residuals + SEs pass, with no extra pass. A cluster
  nested in the partition now returns its score sums too when asked. `suest([...])` stacks
  the fits' ψ on the union of their clusters (by value across prepared datasets; zero where
  a fit lacks a cluster) into a `Suest` with `tidy`, `lincom`, `nlcom` (delta method) and
  `wald`. Diagonal blocks equal each fit's own CRV1 V; two OLS fits equal the same equations
  in one stack to 1e-8 net of small-sample factors; the delta-method SE of an OLS × IV product
  matches a cluster bootstrap. One-way CRV1, the row path (Ted 2026-12-03: opt-in, a separate
  `Suest` object).
- `fit(fixef=True)` (or a folder) estimates every FE's value per level, as fixest's `fixef()`:
  FEs nested in the partition (one more pass over the shards: the nested FEs' least-squares
  fit to y - x'b - the crossing FEs, split by FE), crossing FEs from the solve, varying slopes
  (`fe[x]`, `fe[[x]]`, nested or crossing), several outcomes, IV (the FEs of y - x'b with the
  endogenous regressors' own values, as fixest) and `cells=True` (both by fitting that residual
  on the FEs alone). One Parquet file per FE in `<workdir>/fixef/`, with the level's code, raw
  columns, connected component and values (`Result.fixef_table(fe)`). Normalised as fixest:
  per connected component of the FE graph, the first FE with an intercept absorbs the level
  and the others are 0 at their lowest-coded level (Ted 2026-12-03). Equal to an exact dense
  solution to 1e-9 on the dense, sparse and conjugate-gradient paths, and to fixest 0.14.2's
  `fixef()` after the same shift per component. `Result.fixef` keeps the crossing FEs in memory as
  before, now normalised; did2s keeps the solver's values (`fit(_fixef_crossing=True)`). See
  the guide's "Fixed-effect values".
- `fit_glm(fixef=True)` (or a folder): the same FE values for Poisson and cloglog, as fixest's
  `fixef()` on `fepois`/`feglm`. The converged linear predictor's FE part, eta - x'b, is an
  exact sum of FE values (after step halving too), so one more fit of it on the FEs alone gives
  them, with the same files, normalisation and `Result.fixef`. Levels dropped as separated have
  no value. x'b plus the values equals the GLM's own eta to 1e-9 on the dense, sparse and
  conjugate-gradient paths; equal to fixest's `fixef()` after the shift per component.
- `Session.calibrate` takes the controls' covariance from the fits: one-way clustered session
  fits and `placebo` keep each coefficient's per-cluster influence (`influence.npz`,
  `Result.influence()`, `Placebo.influences()`; `dfeols.influence`), whose cross products are
  the CRV1 covariance of any two estimates on the same clusters, across sessions and prepared
  datasets too (matched by the cluster's values). μ is the inverse-variance weighted mean,
  its SE the sandwich w'(τ²I + Σ)w, τ the moment estimate allowing for Σ
  (`calibrate.joint_null`), so near-copies (placebo or borrowed dates on the same units)
  count about once. `controls=` takes `(name, result, coefficient)` fits as well as numbers.
  The shifted version's SE now adds μ's SE and subtracts twice the estimate's covariance with
  μ (plain-number controls: μ's SE only); before, it was sqrt(se² + τ²). On synthetic panels,
  40 fake dates gave μ an SE of 0.0005 against a spread over draws of 0.002; with the
  covariance it is 0.002.

- did2s records carry `structures.did` (did/0.1): units and rows by first treated period, never
  treated included, counted in the stage-2 sums pass. Written when the unit FE is nested in the
  partition and the period FE is a data column (not for an interaction such as
  `spec^state^year`).
- `dfeols submit --build REF`: run a job and its workers on dfeols at a branch, tag or full
  sha pushed to GitHub, in a venv of its own (`<envs>/dfeols-<sha12>`, next to the running
  venv). Built on the login node the first time (every package of this venv at its version,
  so optional ones such as dask and polars-runtime-64 come along, plus dfeols at that commit)
  and reused after; a marker written once the install is checked keeps a half-built venv from
  being reused. The job gets a copy of the config whose
  prologues source that venv (`$DFEOLS_CONFIG`, so it works for any commit, even one older
  than this option), and it stops at once if its dfeols isn't that commit. Two OSCER runs
  were lost to the shared venv being reinstalled under them (2026-11-30, 2026-12-01).
- `dfeols.did2s(ds, y, first_stage, second_stage, treatment, cluster, weights=)`: Gardner's
  (2021) two-stage DiD with its GMM variance (no small-sample factor; t on N - K, as pyfixest).
  Stage 1 is `fit(subset="treat == 0", predict=, fixef=True)`; two more passes give stage 2
  and the cluster scores, with Gamma solved by stage 1's own Gram matrix. Rows that can't be
  imputed are dropped and counted (`run["n_not_identified"]`). Stage 1 keeps singletons by
  default (`drop_singletons=False`), as R's did2s: a unit with one untreated row is imputable
  (on D9, dropping them lost 14% of stage 2's rows); equal to R did2s 1.2.1 on the same rows.
  Equal to an exact dense
  computation to 1e-10; pyfixest agrees to ~1e-6 (its fixef() is iterative). Every crossing-FE
  path: on conjugate gradient, Gamma's right-hand side joins stage 1's CG run as extra columns
  (one pass before it; `fit(_cg_rhs=)`). Writes an estrec record claiming inference/0.1,
  did/0.1 and did2s/0.1 (two_stage_gmm vcov, ssc none, event/simple rows, n_not_identified).
  Rows whose unit and period sit in different connected components of the stage-1 FE graph
  are not identified either (their alpha + lambda depends on each component's normalisation;
  fine time FEs split the graph, as on D9 with spec^state^year, where CG stalled on them):
  dropped and counted (`run["n_cross_component"]`), the components found in one extra pass.
  Not yet: several local FEs, two-way clustering.
- `fit(fixef=True)`: the crossing FEs' values per level in `Result.fixef` (dense, sparse and
  CG paths; NaN for a level with no rows). Saved with the result.
- FE-only formulas, `y ~ 1 | fe` (or `~ 0 |`): no reported coefficients, e.g. did2s's first stage.
- `fit(predict_keep=["__row"])`: the row's position in its shard's files, to join predictions
  back when the data have no id.
- Sessions: permutation (randomization) inference, `Session.permute(model, treatment, draws=1000,
  by=, time=, within=, stat="t", seed=, batch=20)`. Treatment paths of the `by` units are
  shuffled among them (within `within` strata; with `time=`, whole paths, so staggered timing
  is kept), each draw's placebo is made on the shards and demeaned on the session's FEs in
  batches, and the model is refitted with it. `stat="coef"` from cross-products alone;
  `stat="t"` under the model's vcov (one SE pass per batch for hetero/CRV1). Returns the draws,
  the two-sided randomization p-value and per-batch timing (`dfeols.permute.Permutation`);
  draws are reproducible from the seed whatever the batch size. Not yet: IV models, an
  unbalanced panel of paths. Matches pyfixest draw by draw (dense and
  iterated crossing FEs).
- Sessions: design-based variances of Abadie, Athey, Imbens and Wooldridge (2020, Econometrica
  88(1), Theorem 3): `vcov="causal_sample"`, `"causal"`, `"descriptive"` in `fit` and `refit`,
  with `treatments=` (the causes), `attributes=` (strata the scores are projected on, a column
  or a^b; Comment 17) and `sample_share=` (rho = N/n, for causal and descriptive). One pass of
  per-stratum score sums. Same N/(N-K) factor as hetero, so no attributes reproduces hetero.
  Warns when the strata are not spanned by the model's FEs or hold single rows. The summary
  prints the treatments' SEs at sample shares 0, .25, .5, .75 and 1; records carry the type,
  share and attributes in `ssc` (`dfeols.design`). OLS, unweighted. Tested against the paper's
  closed forms (Section 5's design) and an exact in-memory computation.
- Sessions: the causal cluster variance of Abadie, Athey, Imbens and Wooldridge (2023, QJE
  138(1), eq. 20), `vcov="CCV"` with `cluster=` (one), `treatments=` (one, 0/1) and
  `cluster_share=` (q, the sampled clusters' share of the population's): lambda CRV1 +
  (1 - lambda) hetero, lambda = 1 - q (mean g)^2 / mean g^2 with g each cluster's treated share
  times its control share. One extra pass for the treated shares (the meats come from the usual
  hetero/CRV1 pass). Refuses a non-binary treatment and a treatment constant within every
  cluster (undefined); warns outside the paper's case (other FEs or regressors, weights). The
  summary prints lambda and the SE at cluster shares 0, .25, .5, .75 and 1; records carry
  lambda, q and c in `ssc`. Follows eq. (20), not the approximation in the paper's text after
  it (a Monte Carlo of the paper's setup agrees with eq. 20).
- Docs: guide page "Inference at large N" (cluster_diagnostic, permute, placebo and calibrate,
  the AAIW 2020 design-based SEs, CCV), with why each is needed at large N and worked
  examples run for real: Parsons et al. (2011) for the clustering diagnostic, permutation,
  design-based SEs and CCV, and a synthetic panel with a known bias for placebo dates and
  calibration; the Session reference lists permute, placebo, calibrate and
  cluster_diagnostic and the result classes.
- Sessions: `Session.cluster_diagnostic(treatment, clusters=None, time=None)`, the data's
  evidence on clustered assignment (AAIW 2023): per cluster variable (or a^b), the clusters,
  how many have more than one treatment value and the share of rows in them, and the
  between-cluster share of the treatment's variance (R2 on cluster dummies); with `time=`, the
  same on (cluster, time) cells. One pass over the session's rows (`dfeols.clustering`).
- `Session.permute(..., interactions=, test=)`: interactions of the treatment permuted jointly
  with it. Each listed regressor (`{"upm_x_q": "upm * questec"}`) and each i() term on the
  treatment (`d:i(region)`, found without listing) is recomputed from the draw's placebo
  treatment, and the draw replaces the treatment and all of them; each expression is checked to
  reproduce its regressor. `test=` picks the tested term; every permuted term's draws and
  p-value are kept (`Permutation.terms`). A created regressor built on the treatment and not
  listed is refused. Matches pyfixest draw by draw.
- `Session.permute` without `by=`: single rows permuted (within `within=` strata of rows). Each
  treatment value's count is split across the shards by multivariate hypergeometric draws on the
  coordinator, and each shard shuffles its share over its rows: an exact uniform permutation for
  a treatment with at most 1,000 distinct values (a continuous one is refused). Matches pyfixest
  draw by draw; the split's uniformity (single rows and pairs across shards) is tested.
- `Session.permute(..., attribute=, expression=)`: shuffle an attribute of the `by` units
  (an umpire's race) and recompute the treatment from its expression on every row (the race
  match `ump_race == pitcher_race`); the expression is checked to reproduce the treatment.
  Refuses a model with an interaction of the treatment (it would stay at the observed
  assignment). Draws' SEs are kept (`Permutation.ses`).
- Sessions: placebo dates, `Session.placebo(model, treatment, unit=, time=, shifts=(-2, -3, -4))`.
  Each unit's treatment path is moved along the sorted times and added to the model next to
  the treatment (shift -k: an event-study lead), all shifts demeaned and their SEs taken in
  batches. Paths are held at their end value past the first or last time (counted per shift);
  a gap inside a unit's times is refused. `dfeols.permute.Placebo`. With `expression=`, the
  treatment as a formula in the time column (`"year >= entry"`), each shift is that formula at
  time - shift on every row instead: calendar arithmetic, exact when units have gaps in their
  times (D9's molecules), checked to reproduce the treatment.
  When a lead's |t| is 1.96 or more, the summary notes that more rows won't remove the bias
  and points to `dfeols.did2s` with event-time terms, to tell a pre-trend from TWFE's
  comparisons with already-treated units.
- Negative-control calibration (Schuemie et al. 2014), `Session.calibrate(model, treatment,
  outcomes=, placebos=, controls=)` and `dfeols.calibrate`: fits bias ~ N(mu, tau^2) to the
  controls by ML (each b_i ~ N(mu, tau^2 + se_i^2)) and reports the estimate as fitted,
  shifted by mu, and only widened by tau, with p-values and intervals, plus a test of tau = 0.
  The headline (`Calibration.calibrated`) is the shifted version, as in Schuemie et al.;
  `shift=False` makes the widened-only version the headline. When mu is clearly nonzero
  (|mu| / se(mu) above the level's z) the summary notes that the widened interval ignores the
  controls' average bias, and with `shift=False` a warning says so (a synthetic panel with a
  known confounding trend: the widened interval missed the true effect at 2M and 8M rows, the
  shifted one covered it). Negative-control outcomes are fitted in one multi-outcome model.
  Warns below 20 controls.
  Presented as a sensitivity analysis, not a correction: the summary leads with the estimate
  as fitted and the controls' mu and tau, labels the two versions "if the estimate carries the
  controls' bias" and "if the bias only adds spread", and states that both assume the controls
  share the estimate's bias and are independent. When 10 or more controls vary less than half
  their median SE (draws on the same data, such as placebo or borrowed dates: worth about one
  control, so mu's SE and tau are too small), the summary notes it and a warning says so
  (`Calibration.near_copies`, `.spread`). On the Medicare Part D example two control sets give
  -0.80 and -1.09 for the same estimate of -0.79.

- `Session.permute` takes IV models: permute an excluded instrument (a randomized
  encouragement) and the endogenous regressor is tested (Imbens and Rosenbaum 2005), or an
  exogenous regressor, tested on its own coefficient. Each draw refits the model's estimator
  (2SLS, LIML, Fuller) from the cross-products, and the SEs' pass uses each draw's own maps.
  Draws equal pyfixest's IV (coefficient and CRV1 / hetero t) on the draw's data, LIML's
  equal `fit(estimator="liml")`.
- `Session.placebo` takes IV models: shift an instrument or an exogenous regressor, and each
  lead is one more exogenous regressor of the model, the real instrument kept (the
  reduced-form lead), fitted with the model's estimator. `estimate=` names the coefficient
  the shifts control for (`Placebo.estimate`; default the endogenous regressor when an
  instrument is shifted). Leads and SEs equal pyfixest's IV (LIML: `fit`), and each shift's
  per-cluster influence is kept for `calibrate`. The endogenous regressor is refused.
- `did2s` and `did_imputation` cluster two ways (`cluster="a + b"`): the GMM meat is
  M_a + M_b - M_ab (Cameron, Gelbach and Miller 2011), each from the rows' scores by a, b and
  a&b; equal to the dense estimator's on the row and CG paths, nested and crossing clusters.
  The record lists both clusters and their counts.
- `did2s` and `did_imputation` take several first-stage FEs nested in the partition (unit +
  state-by-year with shards by state): one, the unit, is still solved per unit, and the others
  are absorbed as crossing FEs (`build_plan(as_crossing=)`); equal to the dense estimator. A
  hash-coded FE (distributed prep) is refused there.
- `fit_glm(..., weights=)`: prior weights, as fixest's `feglm(weights =)`. They multiply each
  row's working weight and deviance in every IRLS step and in the step control (global and
  block halving), and the log-likelihood is the weighted sum; rows of weight 0 are left out.
  Coefficients, deviance, Poisson log-likelihood and CRV1, hetero and iid SEs equal fixest's
  (Poisson to 1e-8, cloglog within the unweighted tolerance), and whole-number weights give
  the same steps, deviances and estimate as each row repeated that many times.
- `fit_glm(..., predict=, predict_keep=)`: each estimation row's `xb`, `d`, `eta`, `mu` and
  response residual `y - mu`, one part file a shard as `fit`'s, from the converged working
  columns (one more pass). eta and mu equal fixest's `predict()` with and without weights;
  `etwfe(family="poisson")` passes `predict=` through.
- `fit_glm(..., cells=True)`: one pass collapses the sample to one row per cell (a distinct value
  of every FE, cluster and regressor), and fit_glm fits the cells with their rows' prior weight
  and mean outcome. Separation and singletons count the cells' rows, and so do N, the df and
  small-sample factors (round 1's `n_count`). HC1 comes from each cell's sums of pw^2 y^2, pw^2 y
  and pw^2 (`worker._cells_hetero`), and the Poisson deviance and log-likelihood add each cell's
  constant. Coefficients, iid / hetero / CRV1 (one- and two-way) and their df, N, separated rows,
  deviance, log-likelihood and FE values equal the row fit's (Poisson to 1e-7, cloglog to its
  convergence error), with weights, `subset=` and sparse crossing FEs.
  `predict=` gives each row its cell's xb, d, eta and mu and its own y - mu (one pass joining
  the rows to their cells), equal to the row fit's predictions.
  `etwfe(family="poisson", cells=True)` uses it: the regression and every average equal the rows'.
- `fit(cells=True, vcov="hetero")`: HC1 on the cells. When every regressor is constant within
  them (treatment and covariates above the row level), each cell's sums of w^2 d and w^2 d d'
  about its mean, merged across shards like the cross-products, give the rows' sum of w^2 e^2
  with no pass over the rows. When one varies, one more pass (`worker.shard_cells_hc1`) nets
  each row of the FEs by its cell's FE part (the cell mean less the mean net of every FE,
  constant within the cell) and sums the meat; `options["cells_solve"]["hc1"]` says which.
  Equal to the row path's for OLS, IV (2SLS, LIML; a varying instrument too), weights, cells
  merged across shards, and one- and two-way clustering.
- Sessions take varying slopes in their FEs (`fe[x]`, `fe[[x]]`, `fe[x, z]`, `a^b[x]`): local
  ones and crossing ones as dense dummies, as `fit`; K counts every slope. With only
  slope-only FEs every model reports the constant (`Intercept`, a created variable of the
  session), as `fit` and fixest. Coefficients, every vcov and its df, IV first stages and
  records equal `fit`'s on 11 FE patterns; `crossing_fe="iterate"` with slopes is refused.
- `etwfe(family="poisson", weights=)`: the fit is weighted (`fit_glm`'s prior weights) and the
  averages count rows equally, as for the linear model and R's `emfx`. Coefficients, every
  average and their SEs equal R etwfe 0.6.2 with `weights = ~w`.
- `sunab`, `eventstudy` and `etwfe` (Gaussian) take `cells=True` and `predict=`, as `fit`. On the
  cell path the cohort x period cell is one of the cell keys, so each cell's weight and sum of
  w^2 give the aggregation shares and `share_variance=` exactly; coefficients, vcovs and cell
  weights equal the row path's to 1e-9, and sunab's predictions equal those of the same fit
  with the dummies built by hand.

### Changed

- With a pass per step, a large direction block reaches the workers as a file in the run
  folder (`<workdir>/cg_block/`), of which each step task reads only its shard's rows
  (`crossing.BlockFile`), instead of as an argument every worker holds whole. Blocks of
  0.25 GB or more go this way (`DFEOLS_CG_BLOCK_FILE_GB` sets the size, `off` keeps the old
  path); the file is written once a step and removed after it. On the full Kilts fit
  (37406857: 3.2M crossing levels x 171 columns) the block was 4.4 GB on each 32 GB worker and
  outside the step's memory budget, and a worker that restarted lost its copy, which Dask
  rebuilt on other workers until they held several and passed their limit in turn. The run
  folder must be visible to the workers, as it already is for the singleton masks.
- Limitations page brought up to date: `fit_glm`'s unsupported options and separation
  checks, `did2s` / `did_imputation` limits, event-study estimators, design-based and
  permutation inference.

- The accuracy check after demeaning sums each FE's levels for a block of columns in one compiled
  pass over the rows, instead of one `np.bincount` per column. Same statistics. On a wide design
  the check had cost more than the exact two-way solve it follows: on a synthetic shard of
  888,836 rows and 171 columns with two nested FEs, 3.5-4.2 s before and about 1.0 s after, which
  takes a conjugate-gradient step task with a pass per step from about 9.4 s to about 6.3 s.
- With a pass per step, the crossing-FE CG step line also says how many columns have converged
  (`step 4 residual 2.1e-05 (to 1e-08), 37 of 171 columns done`). Converged columns are frozen
  but still carried through every pass, so the count shows what leaving them out would save.
- Worker jobs are named after the job that starts them: `<coordinator job name>-worker` (for
  example `taxi2009-worker`, or `dfeols-session-main-worker` for a session) instead of
  `dfeols-worker` for every run, so `squeue` and `sacct` show which run a worker belongs to.
  On SLURM the worker log files take the same name (`<name>-worker-<worker job id>.err`, still
  in `<scratch>/logs/<coordinator job id>/`). Outside a batch job the name stays
  `dfeols-worker`. Scripts that select workers by the exact name need `*-worker` instead
  (`cluster.worker_job_name`).

- The worker memory estimate is per fit path (`estimate.WORKER_COPIES`; "Worker memory" in the
  planning guide). It was 4 copies of the outcome and regressor columns on every path; measured
  path by path, FEs nested in the shards, IV, slopes and dense dummies now count 3.1 copies +
  0.5 GB, crossing FEs as per-level sums or by conjugate gradient 3.2 + 1.0 GB, and a `fit_glm`
  step 3.2 + 1.0 GB, plus the level arrays where it has crossing FEs. Fits with large shards are
  estimated lower than before (fewer refusals of fits that run). `dfeols plan` uses the same
  figures and now counts the conjugate-gradient path's arrays over the crossing levels.

- Durable CG sums (`DFEOLS_DURABLE_CG=1`): each worker now writes one file a pass. A flush
  (every `DFEOLS_DURABLE_FLUSH_S`, 30 min) replaces the worker's file with its sums so far,
  through a temporary name and a rename, so a worker killed while writing leaves its last
  whole file; before, every flush added a file. H L3 on OSCER (job 36853632) summed 100-137
  files of up to 2.7 GB a step on the coordinator, in up to 15 min, while the workers waited;
  now about one file a worker. When two files share a task (Dask ran it again after its worker
  had written it), the smaller file is left out and its tasks run again, the fewest reruns,
  since a file is now a worker's whole pass (`select_sum_files`).

- `fit_glm(separation="ir")` (Poisson): after the group check, the iterative rectifier of
  Correia, Guimaraes & Zylkin (arXiv:1903.01633; ppmlhdfe's `sep(ir)`, which fereg and ppmlhdfe
  run by default) drops every row separated by any combination of regressors and FEs,
  including a regressor nonzero only on some y = 0 rows, which the group check and the LP miss
  (fixest and pyfixest keep such rows and report a coefficient). Each step is a weighted dfeols
  fit, so it works with crossing FEs and at any size. The paper's weighting method needs a
  weight K > N0 / eps^2 on y > 0 rows, which leaves the y = 0 rows solved only to sqrt(K) x the
  FE tolerance (in memory at 87k rows, K = 1e12 found none of 10 separated rows); dfeols keeps
  K = 1e4 and removes the leak by deferred correction. Rows are classified by a threshold
  tau = 1e-4 apart from the iteration's eps = 1e-8: on real data (D13 BACI) non-separated rows
  settle at 1-2.4 x eps rather than 0, and eps as the classifier flagged 3 rows a chain that an
  exact LP shows are not separated. On BACI chains 0-2 the fit then equals separation="lp" (N and
  b), but took 346-424 rectifier steps (31-70 s against 1-2 s), and on chain 3 it had not settled
  after 400; it raises at IR_MAXSTEPS rather than return a partial answer. Where every FE is
  nested, "lp" is the faster exact check. `options["glm"]["ir_separated_rows"]`. Opt-in.
- `fit_glm(adaptive_tol="auto")`: the early IRLS steps solve the FEs loosely, as ppmlhdfe and
  fereg do: a step's `fe_tol` and `iter_tol` are max(target, min(1e-4, 1e-4 x the last relative
  deviance change)). Only a step solved at the targets, whose weights came from another such
  step, can stop the loop, so the standard errors come from a fit as strict as before. It pays
  only where the FE solve dominates a step, crossing FEs by CG with a pass over the shards per
  step (600k-row Poisson: 921 s -> 555 s); with nested FEs or CG in level space the extra IRLS
  steps cost more (63 -> 73 s, 19 -> 25 s). "auto" solves the first step loosely and stays on
  only if that step's CG ran with a pass per step; `True` and `False` force it.
  `options["glm"]["inner_tols"]` lists each step's tolerances.
- Schur PCG: a column the FEs nearly absorb converges at the rounding level of its sums, as
  crossing CG does (crossing.pcg's `scale`), instead of stalling and falling back to alternating
  projections (40x slower, failing the accuracy check). Found on the rectifier's columns.
- Within-shard demeaning with two or more FEs (`fe_method="auto"`) eliminates the FE with
  the most levels and solves for the others by block-preconditioned conjugate gradient
  (`demean.schur_pcg`; the route of the fereg paper, Schmieder 2026, section 5.4), with
  fixest's alternating projections as the fallback. Each remaining FE's Schur block is
  solved per connected component (pinned; exact when small, AMG when large), as for crossing
  FEs. Two FEs keep the exact dense solve only while every component has at most 2,000
  levels: its Cholesky is cubic (10,000 firms in one component: 145 s on 1M rows). On 1M-row
  synthetic panels: worker x firm 145 s -> 1.3 s (10% movers) and 60 s -> 4 s (1%); with
  year 222 s -> 6 s (1% movers); four FEs like D2's taxi spec 2,001 s -> 55 s.
  `fe_method="pcg"` forces it; `"iterate"` keeps fixest's algorithm; `DFEOLS_DEMEAN=fixest`
  makes `"auto"` skip the PCG.

- `prep`'s source checksum no longer reads every file on the coordinator, one at a time,
  before the work starts (H's 901 files: 4.1 h, longer than its distributed scan; ZTF's 125:
  ~7 min). With an executor, the scan tasks hash their own files on the workers. And each
  file's sha256 is cached by resolved path, size and modification time
  (`$DFEOLS_HASH_CACHE`, default `~/.cache/dfeols/sha256`; `off` disables it), so re-prepping
  an unchanged source reads nothing for it. The checksum itself is unchanged.
- pyfixest is no longer a dependency, only the `compare` extra (also in `test`). dfeols
  never needed it to fit: demeaning is its own (one-way, exact two-way, and fixest's
  algorithm in `demean_fx`); pyfixest served `dfeols bench`'s baseline, which now skips
  with a warning without it, and `DFEOLS_DEMEAN=pyfixest`, which falls back to NumPy. A
  fresh install loses 42 packages (seaborn, matplotlib, maketables, ...).
- Progress output is quieter on long runs. By default (`dfeols.set_verbosity(1)`, or
  `DFEOLS_VERBOSITY=1`) the log gets a line when the stage, CG step or worker state changes,
  and otherwise once the stage has moved 5% or 10 minutes have passed, whichever comes first.
  Between those, a live line shows the latest status, updated every `log_every` seconds (30)
  and replaced by the next log line. In a terminal it is redrawn in place. In a log file
  (Slurm's `.out`) it is the last line, overwritten in place, so `tail`, `cat`, `less` and
  `grep` see the log lines plus one current live line, with no control codes; `tail -f` shows
  only appended lines, so use `watch -n 30 tail <file>` or `dfeols status --watch` to see it
  move. Pipes and files opened to append (`>>`) get no live line.
- A short stage no longer scrolls: a line for 5% more rows also waits until a minute has
  passed since the last one, so a stage of a minute or two gets its first line and the live
  line rather than one row every few seconds. In a session client (`Session.fit`,
  `add_variable`, `attach`) the live line now looks exactly like the printed rows (no time in
  front), the `[session <name>]` prefix is gone from its messages, and the server refreshes
  the status every 0.5 s (was 2 s), so the live line moves as tasks finish.
- A session client on another node shows a model's progress from its first shard. It
  opened the new `status.json` by name, which OSCER's `/scratch` can report missing for
  about 30 s, so a short fit showed its first row late or not at all. It now lists the
  folder first, as it already did for responses.
- A session's estimate for a model counts the columns its pass reads that were not read in
  the last 15 minutes. Those cost several times more than recently read ones (on OSCER about
  6-12 s against 1.3 s a column), and the estimate fits both costs to the session's passes
  instead of applying the last pass's rate to the next model, which put estimates off by up
  to 9x. Replayed over fpp_eng3's seven passes, they now fall within or near their range.
  Its passes also show "calibrating" for their first 10% of shards (at most 5 minutes),
  where the first, quickest shards made the rate run high.
- A session client prints less: on a terminal the column header and the latest row are
  redrawn in place, a row is printed for good only at a milestone after the first status (a
  new stage, waiting for workers, 5% more after a minute, the heartbeat), and the live rows
  are erased when the request ends. A short fit leaves only its estimate and `done in`.
- A fit resumed from its CG checkpoint knows the CG steps left at once (the residual history
  is kept beside the checkpoint, `cg_checkpoint.hist.json`), and one resumed from round 1's
  checkpoint projects round 2's time from round 1's saved rate, so "all left" and "done at"
  show after a resume. Checkpoints written by earlier versions resume as before. Verbosity 2 restores a line
  every `log_every` seconds; 0 prints no progress lines. `status.json` is still written every
  `log_every` seconds.
- Workers report Dask's "Event loop was unresponsive" only for stalls over 30 s
  (`DASK_DISTRIBUTED__ADMIN__TICK__LIMIT=30s`; it was 3 s and filled about 95% of a worker's
  `.err` on OSCER). A profile's `env` can set it lower.
- Public docstrings are in NumPy style, and every parameter of the public API is described.
- The README is a short landing page; its sections moved to the docs site. `HOWTO.md` moved to
  `docs/guide/workflow.md` ("Workflow on a cluster").
- The benchmarks page compares dfeols with pyfixest, fixest and reghdfe in speed and memory on
  four public datasets (9.5M to 1.6B rows), and dfeols on one large-memory node with dfeols on
  10-80 cluster workers.
- User-facing text no longer uses the internal names "plan B" and "plan C": `dfeols plan`'s
  report, `fit`'s and `plan`'s docstrings, `--level-space-gb`'s help and the docs say "the
  sparse path" and "conjugate gradient" (the CG solve, `crossing_fe="iterate"`). The JSON
  report's `path` keys (`"B"`, `"C"`) are unchanged.
- Faster crossing-FE solves on the coordinator (EVE contracts market r1-r4: 42 to 8 minutes
  locally, results equal to 1e-10):
  - `crossing_fe="auto"` takes conjugate gradient above 5,000 crossing-FE dummies (was 30,000).
    Between the two, the dense solve's Gram (up to 43 GB) took minutes where CG took seconds
    (28,879 dummies: 306 s dense, 15 s by CG). `crossing_fe="sparse"` still forces the dense
    solve. Fits in that range now meet `iter_tol` rather than being exact.
  - In level space, `crossing_precond="auto"` runs a short trial of Jacobi and of the
    block-structure choice (block-Jacobi or the AP-sweep) and keeps the one that reaches the
    tolerance sooner by the clock. The block preconditioner can cut steps 7-30x (DB1B, NFIP)
    or barely at all at 4-5x the cost a step (EVE). The trial is in the run record
    (`crossing_cg.precond_trial`).
  - The product with A in level space runs on up to 16 threads (`DFEOLS_MATVEC_THREADS`), with
    the same result to the bit.
- An acknowledgement of OSCER, where the computing for this project was performed, and of
  the OSCER staff who supported it.


### Fixed

- `fit(cells=True)` with CRV1 no longer fails when the FEs absorb every regressor (k = 0).
- `fit_glm(weights=)`'s record and call name the prior weights: `specification.weights` was
  left empty, and the call omitted `weights=`.
- `fit` with two-way `cluster=` and a vcov other than CRV1 (`vcov="iid"` or `"hetero"`) no longer
  fails in round 2 (KeyError 'c1_') when a cluster crosses the partition, and the workers skip
  the cluster sums nothing uses.
- A pass whose tasks go through the feeder (a crossing-FE fit's round 1 and CG steps, or tasks
  sharing a large argument) that starts with no worker connected waits for workers and hands
  the tasks out as they join. Before, it submitted every task, with its parts and rest, at once:
  a 27,139-shard fit on OSCER (jobs 37287568, 37297838) lost the client's connection to the
  scheduler 7-13 s into round 1 each time, and failed with FutureCancelledError
  (scheduler-connection-lost). The fit header's "CG cache" now shows `DFEOLS_ITER_CACHE_GB`
  when it is set, as the workers and the memory check use it.
- Session IV fits clustered one way keep their per-cluster influence (`influence.npz`,
  `Result.influence()`) as OLS fits do, so `suest` and `calibrate` take them: the second
  stage's, with the 2SLS, LIML or Fuller bread, equal to `dfeols.fit(..., scores=True)`'s.
  Before, the session kept it for OLS only.
- `fit_glm` with block halving: a block whose FE step has a huge entry is no longer stuck. With
  rows at the Poisson mean's floor (eta < -36, weight eps) the working response is
  (y - mu) / eps away from eta, and the FE levels those rows carry can move by 1e7 or more. Every
  fraction down to 2^-12 then overflowed. The block took s = 0, which left it where it was, so the
  next step was the same one, at every later iteration. The fit then stopped as "converged" by
  the coefficients short of the optimum: BYZ jackknife d1 B x B (OSCER 37264370) had product
  890130 at s = 0 from iteration 6 to 24, at a deviance of 7.86e8: the whole 3.7% by which that
  fit ended above 9954c4d's (b differed by 7e-6). When no fraction of the ladder works, the block
  now also tries the fractions that move its eta by at most 2^5, 2^4, ..., 2^-40 and takes the one
  with the lowest deviance (`BLOCK_SCALED`). The iteration row reads `shorter (N blocks, M scaled)`.
- `fit_glm` warns when blocks took no FE step in each of the last 3 iterations, naming them with
  their deviance and its share of the total. `options["glm"]["frozen_blocks"]` lists them, and
  `glm_path.json` records `block_scaled` per iteration.
- The worker memory estimate counts a cluster that is not nested in the shards: round 2 then
  returns the score sums of every cluster in the shard (outcomes × clusters × k doubles, up to
  two copies of the regressors per four outcomes at a cluster per three rows), which the
  estimate left out, so `fit`'s check and the Dask memory request were low for fine clusters
  that cross shards, two-way clustering and `fit(scores=True)`. `estimate.cluster_scores_gb`;
  the `memory:` log line says how much of a task's figure it is.

- Writing a prediction (`fit(predict=)`, every `fit_glm` step, `fixef`) rebuilt the reported
  regressors as one matrix and then selected the estimated columns from it: two more copies of
  the regressors on the worker, on top of round 2's own. The product with the coefficients is
  now taken in blocks as the columns are built. A `fit_glm` step with crossing FEs as per-level
  sums or by conjugate gradient held 4.0 copies in round 2 because of it (now 3.1, as round 1).

- Worker memory on the paths that still held whole-matrix temporaries: crossing FEs as
  per-level sums and by conjugate gradient held 6 copies of the outcome and regressor columns
  in rounds 1 and 2 (now 2.1 and 3.1, plus 0.5 GB of blocks), a conjugate-gradient step 4 (now
  2), `fe[x]` with a second FE 10 and with one FE 4 (now 2.1 and 2.0), one FE 3.1 flat (now
  2.0 + 0.5 GB). Results are unchanged; with slopes each block of columns now stops iterating
  on its own.

- `did2s` (and `did_imputation`) with three or more first-stage FEs: a row whose levels all
  have untreated rows, in one component of the stage-1 FE graph, can still have an FE sum stage
  1 doesn't identify. The dense and sparse paths imputed it with whatever normalisation the
  solver returned (on a 290-row synthetic panel, 7 such rows moved the estimate from 1.036 to
  between 0.75 and 1.91 by the choice of stage-1 solution), and the conjugate-gradient path
  stalled at stage 1 ("crossing-FE CG stalled", residual 0.25), its Gamma system having no
  solution. A null-space check now finds these rows exactly on every path (a random vector in
  the null space of stage 1's design: on the dense paths from its own matrix, on the CG path
  from one more CG solve of the same system, before Gamma's right-hand side, so about twice
  stage 1's CG steps). They leave stage 2 and are counted in `run["n_not_identified"]` and
  `run["n_fe_sum_not_identified"]` (details in `run["did2s"]["fe_sum_check"]`). With one or two
  FEs the component check is already exact and nothing changes. Note: R's did2s keeps such rows,
  with fixest's normalisation. Levels with no untreated row were already handled on every path.

- `fit` holds the worker pool again while it runs (`cluster.PoolHold`), as `prep`, `fit_glm`
  and `lpm_dthazard` do. Since dd106a4 (2026-12-04) its `@holds_pool` decorator sat on
  `_save_influence` instead, so in a fit Dask withdrew queued worker jobs whenever its own
  target dipped below the pool asked for: on OSCER (H L3, job 37006892) ~19 queued jobs were
  cancelled and asked for again, some after 13 h in the queue, and round 1 sat with no workers.

- Local demeaning in IRLS (`fit_glm` with nested FEs) was 2-5x slower with the Schur PCG than
  without, and the accuracy check retried. Both measured a warm-started column (the input minus
  the previous step's FE part, which is small once IRLS settles) against itself: the PCG's
  `tol` relative to that small right-hand side asked ever more steps (BACI R0 PPML on valiant:
  P1 34:19 and P2 42:00 against 6:48 and 11:39 before the PCG; one shard late in IRLS, 323 PCG
  steps against 164 cold), and the check failed and retried. The PCG now stops on fereg's
  accuracy statistic itself (per level of each non-eliminated FE, |residual sum| / sqrt(weight)
  relative to the column's weighted norm), and `demean(x_ref=...)` takes that norm, the
  scaling and the check on the un-warm columns, which the worker passes. On that shard a
  demean takes 0.7-1.4 s with no retries (demean_fx 4-10 s); on the synthetic designs of the
  PCG's benchmark it is 15-50% faster than before at the same check. The check's retry now
  follows `DFEOLS_DEMEAN` (it used the PCG even under `fixest`).
- The Schur PCG stopped right where fereg's statistic met `fe_tol` (above), which at
  fe_tol 1e-6 left BACI R0 PPML 3e-6 off fixest in b and 1.4e-5 in SE (P2's rta 2.5e-5;
  demean_fx at the same fe_tol lands at 1e-8 to 1e-10). It now iterates to `PCG_MARGIN` (1e-2)
  x tol and counts as converged at tol: P1 and P2 match fixest (b within 4.5e-7, SE 2e-7),
  7:43 and 10:05 on valiant with 6 workers, about the old demean_fx's times there.
- A Schur PCG solve that met `fe_tol` but not the margin below it (rounding) drifted on until
  the stall rule stopped it and returned its last iterate, far worse than its best (the
  rectifier's columns on BACI chain 4: 1.3e-13 at step 500, 2e-6 at the stall), which sent the
  demean to the slow fallback and the check's retry (25-30 s per demean instead of 0.4 s).
  `crossing.pcg(keep_best=True)` returns each column's best iterate when it stops early;
  `schur_pcg` uses it.
- A GLM step's round 1 held two more copies of [Y Z] than it needed: the warm start's
  subtracted copy was copied again (demean could not overwrite it while the warm save needed
  the built columns), and demean kept a scaled copy of `x_ref` though it uses only the
  reference's per-column weighted norms. `_warm_start` now says whether it made a new array
  (then demean may use it as working space), `demean` keeps `x_ref`'s norms only
  (`accuracy_check(vnorm=)`, `schur_pcg(ref_norm=)`), and the warm save builds the sorted
  offsets in one buffer by column blocks. Measured at 300k rows x 200 columns
  (`scripts/measure_worker_paths.py`): round 1 6.65 -> 4.65 copies (two local FEs), 6.72 ->
  4.72 (three); maxrss 3.83 -> 2.88 GB; results and time unchanged.
- `fit_glm` with block halving: a step shortened only by block halving now counts toward the
  coefficient rule (block halving keeps the step's coefficients; each block's FE part moves by
  its own fraction, so the point is one of the model). Only full steps counted before, so a fit
  where some blocks are shortened at every step, as FE-combination separation does, ran to
  `maxiter` unconverged: 6 of 12 BYZ jackknife subpanels (OSCER 37198478). The d1_AB rerun
  (37255547) had b at 0.0534864 from iteration 23, moving 1e-9 by 26 and 1e-16 from 34, with
  ~150 products shortened every step; it now stops there by the coefficients. The deviance-only
  rule and globally halved steps are unchanged.

- Iterated demeaning of FEs nested in the partition (three or more, two with `fe_method="iterate"`
  or a too-large Schur block, and varying slopes) stopped far too early on a column with a small
  scale: fixest's stopping rule compares absolute changes with `fe_tol`. With `x * 1e-9` and
  three FEs, b was 0.6% off and the fit reported converged (fereg paper, Schmieder 2026,
  footnote 1). `demean` now scales each column to unit
  weighted RMS before iterating and back after (exact, demeaning is linear), and checks every
  result independently, as fereg does: in every level of every FE, |sum_g w r| / sqrt(sum_g w)
  over the column's scale (and the slope moments for a FE with slopes) must be at most
  max(1e-8, `fe_tol`). Columns that fail are demeaned once more at `fe_tol` x 1e-3; still
  failing, the fit reports not converged. The worst statistic per local FE is in
  `Result.run["fe_check"]` and the record's `extensions.dfeols.fe_check`.

- A regressor or outcome whose mean is large next to its spread no longer loses its
  centered sum of squares: `x + 1e9` with `x` 0/1 was dropped as collinear in `fit` and in
  sessions, and R2's total sum of squares (and IV first stages') lost digits the same way.
  Shards now return each column's sum of squares about their own mean, merged on the
  coordinator by the pairwise update of Chan, Golub and LeVeque (`linalg.merge_centered`);
  before, the scale came from raw sums, `s2 - s1^2/W`. Round-1 checkpoints written before the
  fix still resume, with the old arithmetic. Reported by an external code review of 0.9.0.
- `fit` locks its run folder (`<workdir>.lock`, `lock.DirLock`). Two fits of the same model at
  once (the default folder `runs/<spec id>` leaves out `vcov`, among others) shared
  checkpoints, singleton masks and `result.json`, and the first to finish deleted the
  other's checkpoints. A fit whose default folder is in use now runs in
  `runs/<spec id>.<8 hex>`; a `workdir` given explicitly and in use raises `LockedError`
  after waiting up to 2 min for it. A lock without a heartbeat for 90 s is taken over,
  so a job requeued after its node died still resumes in its folder.
- Level-space CG setup: the preconditioner's dense blocks of the small components of a
  crossing FE are built in one scatter, not by slicing the sparse block once a component.
  On NFIP Flood B (county x month, 563,527 one-level components) that step took 3 min 08 s
  of the 210 s fit; it now takes 0.2 s.

- IV estimation records grew with the cube of the regressor count: every first stage's full
  k x k vcov sat in `extensions.dfeols.first_stage`, so an `lpm_dthazard` fit with ~88 binned
  terms wrote a 19.7-25.9 MB record, over estrec's 16 MB limit, and got none. The extension now
  keeps each vcov type's standard errors; the matrices are `structures.first_stage_vcov` (one
  table per vcov type, spilled to `<record>.first_stage_vcov_0.parquet` when large) or left out
  with `write_estimation(first_stage_vcov=False)`; `first_stage_params=False` keeps the
  first-stage coefficients out of `parameters`. At 88 terms the record is 3.6 MB, at 150 10.3 MB.
- A record still over the limit is written trimmed instead of not at all: first-stage parameter
  rows, then the extension's first-stage arrays, `dthazard.G`, timing, ... are left out until
  it fits, named in `meta.messages` (code `record_trimmed`) and `extensions.dfeols.trimmed`.
  `lpm_dthazard` puts a trimmed or missing record in the result's `warnings`, not only the log.
- `crossing_fe="iterate"`'s worker memory estimate (and `dfeols plan`'s) counted the
  regressor block twice more than its tasks hold: round 1 and 2 peak at 3.7-3.9 copies of
  [Y X], a CG step without level space at 2.5-2.7, within the 4 the other paths count
  (measured on one shard, k 40 and 120). It now counts the block as they do, plus the level
  arrays. fpp cbin's 259-regressor fit was refused at 26.6 GB on 24 GB workers (19.9 GB on
  the default path).
- A pass could wait for ever after every worker left at once (Dask: "Lost all workers"):
  the tasks Dask runs again to rebuild what was lost, pinned by affinity to workers that
  are gone (plan C's round 1 and CG steps), stayed in no-worker after new workers joined,
  since Dask only hands a joining worker the no-worker tasks it is named for and ignores
  `allow_other_workers` there (distributed 2026.8.0). Every 30 s a pass now sends such tasks
  to the workers there are, and logs it (fpp cbin 2026-12-03: round 1 sat at 36/36 for
  90 min after a drop to 0 workers).
- `suest` with an `lpm_dthazard` fit clustered on a variable other than the unit failed
  (`ColumnNotFoundError` in `influence.cluster_labels`): the derived sample keeps the
  cluster's code column but not its values, and the two datasets were matched by value.
  A derived sample now records its parent's `dfeols_meta.json` sha256 and fits on it and on
  its parent are matched by code (`influence.code_source`; samples built before are checked
  by their folder's key instead). If the parent has been re-prepared since, the error says
  so. Also applies to `calibrate`'s control covariances (fpp 2026-12-04).

- Log: the cluster's switch between asking for replacements ahead and only after workers leave is debug (it flipped every few minutes, 40 lines in 90 min). A pass whose shards are all done but whose sums are still out after 10 minutes now says so every 10 minutes, with the parts not arrived and each running part's or combine's scheduler state (fpp cbin 2026-12-03: demean + X'X sat at 36/36 for 90 min with nothing in the log).

- Log: the pool's routine upkeep lines (retiring N workers before the pass, N workers retire within M min and replacements asked, keeping N idle workers between passes) are debug; a long fit_glm (OSCER 36606965) printed one every few minutes between its iteration lines.

- Progress files: a finished stage's `elapsed_seconds` kept counting to the end of the run, so
  the first of did2s's three passes showed 150 s of a 200 s fit (cms_partd_did2s, OSCER
  36593636; it took 75 s). It now stops when the stage finishes.
- R2 of a response with no variation left (did2s stage 1 on an outcome constant across the
  untreated rows) is nan without numpy's 0/0 RuntimeWarning; also the IV first stage's R2.

- Progress: a CG step of a minute or more gets its own row (a new step prints a row once a minute has passed since the last), not only when the residual reaches a new power of ten; a 30-step solve of 65 s steps showed a row every 2 to 6 minutes.

- Log layout (Ted, OSCER 36563673): a fit's opening lines name the data set, put the formula
  on its own line and the model's size on the next; the plan's steps are one short line each;
  the column header is printed again at each new stage (CG steps and singleton passes count
  as one); a stage's last row shows its average rows a second (it showed the last minutes',
  6.91M for a stage that ran at 26M); a stage prints one `calibrating` row, not two; the
  wall-time `estimate:` (fit plans) and `wall time ~` (`dfeols plan`) lines appear only when
  the range is within 4x; `dfeols plan`'s FE table has a right-aligned column per key and each
  partition's details as bullets under it; `Result.summary()` starts with a blank line and a
  rule.

- `Session.permute` failed on a model with `i()` terms (the stored formula has them expanded
  to level names, which did not parse again).
- Every model fit lists its steps in the log before the first one starts (`<what> <label>:
  plan` and a bullet per step), with what is known ahead of time. `fit`: the data, workers and
  FEs (nested or crossing, with levels); drop singletons, demean + X'X, FE solve, residuals +
  SEs (or the cell sums on the cells path); an earlier run's singleton masks or round 1
  checkpoint in the workdir; from the timings record, the singleton passes, CG steps and time
  of the latest fit of the same FEs on the same data, and a wall-time range from earlier runs
  on the site. `fit_glm`: the family and link, separation passes, working columns, IRLS
  iterations (tolerance, cap) and step halving, quoting the last run of the same model
  (`glm_last.json` in its workdir: passes, rows dropped, iterations and time); iteration 1's
  fit lists its own stages, later iterations don't. `lpm_dthazard`: the hazard sample (or
  that it is reused) and the IV, first-difference and OLS fits. Sessions: a build's or a
  created variable's singletons, demean, FE solve and partial out with the estimate, and each
  model's solve, its SE pass (columns read, how many not read recently) and estimate. The
  session server also writes each plan to `plan.json` beside the request's `status.json`, and
  the Python and R clients print it before the first progress row, in place of the estimate
  line (the plan holds the estimate; a model with a pass adds the workers still to come); with
  a server older than `plan.json`, the clients print the estimate line as before.
- The R session client's progress line names the stage (was `[stage] 1/9 shards`).
- `fit_glm`'s log: its plan, a line for the separation (rows kept and dropped, passes,
  time) and one line per IRLS iteration (deviance, step halvings and the full step's
  deviance, the change against the tolerance, time), with the passes in between on the live
  line only. OSCER 36487273 printed about 3,000 lines for 22 iterations: a header and
  `0/158 0.0% calibrating` for each separation pass and halving, every iteration's fit setup,
  plan and progress rows, and a line per halving. Iteration 1's fit still logs its setup and
  plan; later iterations' fit lines are dropped (warnings pass). Iterations' fits are labelled
  `<label>:it1`, `<label>:it2`, ... (`label=`, default `glm_<family>`; was the spec hash).
  `Progress.quiet`: no printed row at a stage change, every 5% or a stage's end, only the live
  line, the heartbeat and a change in waiting for workers.
- fit_glm's separation check runs within each shard, to convergence, for the FEs nested in the
  partition, and sends back only the levels it dropped; crossing FEs are still checked in the
  coordinator, a pass at a time. With every FE nested it takes one pass. BACI BYZ p1
  (786,687,380 rows, 158 shards, every FE nested): 10-14 passes of ~25-30 s each in the
  coordinator, which gathered every shard's ~70M levels; now one pass of a few seconds a shard
  on the workers (3.4 s for a 5M-row shard with 3 FEs on valiant). Same rows, coefficients and
  SEs as before.
- `fit`, `fit_glm`, `lpm_dthazard` and `prep` keep their worker pool while they run
  (`cluster.PoolHold`): adaptive scaling's target stays at the highest it reached since the
  call began, so workers idle in one pass's tail or between passes aren't released and asked
  for again. OSCER 36487273 (fit_glm Poisson on BACI, 158 shards): IRLS iteration 1's last
  shards ran 15+ min, adaptive scaling released the idle workers after `idle_minutes`, and the
  next iteration would have waited ~30 min in the queue for them, at each of ~20 iterations.
  Workers that retire at their lifetime are still replaced, the IO ceiling still caps the
  pool, and idle workers go `idle_minutes` after the call returns, as before. `ex.keep_pool()`
  (also `dfeols.keep_pool(ex)`) holds it across several calls. fit_glm's and lpm_dthazard's
  holds count the work as lasting past each inner fit's progress report, so replace-ahead
  still asks for replacements of workers retiring near the end of one IRLS iteration.
- Progress lines name stages in words: `demean + X'X` (was `round1`), `FE solve step N`
  (`cgN`), `residuals + SEs` (`round2`), and in sessions `partial out <column>`,
  `SEs (cluster sums)` and `cross-products`, and `hazard sample` and `cell sums`; the CG note reads
  `solve step N: residual R, stops at T`. status.json keeps the short names. While CG steps
  are to come and not yet estimated (round 1, and a fit's first CG steps), the line shows no
  stage count or total, as in the singleton passes (was `5/6` in round 1, then `36/36`).
- Documentation site at https://jemather.github.io/dfeols/ (built with Zensical from
  `mkdocs.yml`, deployed to GitHub Pages by `.github/workflows/docs.yml`): getting started, a
  user guide, an API reference generated from the docstrings, benchmarks, validation and the
  design notes. `pip install -e ".[docs]"` and `zensical serve` build it locally. It was first
  built with MkDocs Material, which is now in maintenance mode.
- An IO ceiling on the worker pool (`io_ceiling`, on by default; settings
  `io_ceiling_larger`, `io_ceiling_gain`, `io_ceiling_window_minutes`, `io_ceiling_lift`,
  `io_ceiling_pair_minutes`). On a shared filesystem a bigger pool can be slower: D11 H on
  OSCER ran 28-30M rows/s with 23-24 workers, 26-27M with 40 and ~22M with 74-79. Every 10
  minutes in which the pool held steady and tasks were waiting gives a (workers, rows/s)
  reading for the current pass type (CG steps count as one type). When a pool at least 20%
  larger gained under 5% rows/s over a reading within 2 h, the smaller size becomes a soft
  ceiling for the rest of the fit: workers retiring above it aren't replaced, nothing is
  cancelled, and replace-ahead asks only for the replacements that keep the pool at the
  ceiling. The ceiling comes off when a reading at or below it beats the saturated rate by
  25% (other jobs on the filesystem ended), or when a new fit starts. Sessions (`hold`) keep
  their pool and are unaffected. On for testing, to see how often it sets and how close the
  ceiling is.

## [0.9.0] - 2026-11-18

The first release on PyPI. Late-task copies in round 1 and CG steps, row conditions at fit time
(`subset=`), and the scale fixes from the full-size runs.

### Added

- Late tasks copied: in the iterated crossing-FE stages (round 1 and each CG step), once no
  task is left to hand out, a task out for over `DFEOLS_COPY_AFTER_S` (default 30 s) and 4x
  its expected time (`DFEOLS_COPY_FACTOR`) is copied to the fastest idle worker; the first of
  the two to finish counts and the other is cancelled, so each part is summed once. In D11 L3
  (36130493) 65 of 310 CG steps each waited on one task of 60-430 s (median 3-4 s) on two
  nodes shared with other jobs: 3.2 of 8.1 h. The log says how many were copied and how many
  copies won. `DFEOLS_COPY_AFTER_S=0` turns it off.
- `fit(subset=...)` (and `fit_glm`): a row condition on the dataset's columns, e.g.
  `"vanished == 1"` or `"duration < 365 & is_buy == 0"` (comparisons joined by `&`, `|`, `!`,
  in `dfeols.expr` syntax; `expr.condition`). Rows where it does not hold, or where a column
  it reads is null or not finite, are left out in each shard before listwise deletion and
  singletons, so one prep serves every sample (D6 v2's `duration < 365` sample was a 96 GB
  filtered copy with its own 61-minute prep). Every path takes it (local, dense, sparse and
  iterated crossing FEs, two-way clusters, cells, IV, predict, GLM's separation scan); each
  equals a prep of the filtered rows (tests/test_subset.py). The record keeps the condition
  as written as the sample's restriction, counts the rows outside it as `dropped.subset`, and
  replays it in `call`; its canonical form is part of the spec id. i() levels come from the
  subset's rows (cached per condition in `_levels/`), so a subset that removes the reference
  level makes the next one the reference, as a prep of those rows and fixest do.
- Profile `interface = "ib"`: the coordinator and every worker use their own node's
  InfiniBand (IPoIB) address, found at job start (names differ by node type: `ib0`,
  `ibp4s0`); a worker node without one falls back to its primary address and says so in its
  log. A coordinator without one keeps every worker on its default address, with a warning:
  on OSCER a coordinator on a node without IB could not gather results from workers on IB
  addresses and the fit stalled. On OSCER dfeols' traffic went over `eno1` Ethernet while
  each node also has IPoIB: D6 r4's CG steps copy a 0.76 GB block to every worker and sum
  parts of that size, and waited 50-110 s a step before any task ran. Pair it with a
  scheduler constraint that keeps jobs on IB nodes (OSCER: `extra_directives =
  ["--constraint=hdr"]`).
- Run diagnostics (`dfeols.diag`): a Dask fit writes `tasks.jsonl` in its workdir (a line per
  task: the task's timing, seconds the coordinator spent fetching its result and in
  `on_result`; a summary per stage with wall time, summed task time, mean tasks running at
  once and task-time quantiles; CG steps after the second summarised only) and
  `cluster.jsonl` (every `DFEOLS_DIAG_SECONDS`, default 30: per worker the tasks assigned,
  threads and memory, the scheduler's task states and the bytes of results held, the
  coordinator's backlog of finished results). `dfeols.executor` sends the coordinator's
  `distributed` and `dask_jobqueue` log (the scheduler runs there) to `scheduler.log` next
  to the worker logs. `scheduler_profile.jsonl` (per stage, and for CG steps 1, 2 and every
  10th): the scheduler event loop's busy seconds and its top functions, from Dask's own
  profile of that thread (the client shares it). Stage summaries count CG cache hits
  and the seconds tasks spent reading shards. `DFEOLS_DIAG=0` turns the JSONL files off.

- HDFE GLMs by IRLS: `dfeols.fit_glm(ds, formula, family="poisson" | "cloglog", cluster=...)`.
  Each iteration is an ordinary weighted `fit` of the working response, so every FE path
  and executor applies; round 2 computes the new linear predictor (xb + every FE) in the
  shard and writes the next working response and weights to per-shard sidecar files, so
  only deviances reach the coordinator. FE groups whose outcome never varies (Poisson: all
  zero; binary: all 0 or all 1) are dropped first, repeated until stable. Poisson equals
  pyfixest's `fepois` (N, coefficients, CRV1, HC1 and iid SEs) with local FEs, the sparse
  crossing path and the CG solve; cloglog equals R fixest's `feglm(binomial("cloglog"))`.
  Convergence on relative deviance change (`tol`, default 1e-8 as fixest; tighten it for
  agreement beyond about 1e-5). Not yet: prior weights, varying slopes, `cells=True`.
- In-sample prediction including FEs: `fit(..., predict=folder, predict_keep=["row_id"])`
  writes each estimation row's `xb` (reported regressors), `d` (the sum of its FE terms,
  local and crossing) and `resid`, one Parquet part per shard, during round 2 (no extra
  pass over the shards beyond re-reading each shard's rows). Equal to pyfixest's
  `predict()` and `resid()` with local FEs, dense dummies, the sparse crossing path and
  the CG solve, with weights and several outcomes. OLS only; not with `cells=True`.
- Stacked regressions with per-equation FEs (`dfeols.stack`, `dfeols.Equation`): each
  equation's rows tagged by `k`, its outcome in `y`, regressor roles as per-equation
  columns (`x_k1`, `x_k2`, ... zero off the equation), and every FE interacted with `k`
  in slots lined up across equations (local FEs with local, crossing with crossing;
  missing slots filled with a level the equation's other FEs span). One fit gives every
  equation's coefficients and one joint clustered VCE for cross-equation tests.
  `Stacked.formula("x:i(tbin) + p")` expands roles per equation; `same_rows=True` gives
  every equation the same observations; `Stacked.coef_index` finds an equation's terms.
  Coefficients equal each equation fitted alone, and the stacked fit equals pyfixest on
  the stacked rows. `dfeols.sample_groups(by, frac, seed)`: a filter keeping a fixed
  share of groups with all their rows, from a hash stable across machines and Polars
  versions (nested fractions nest).
- `dfeols convert-dta SRC OUT` (`dfeols.convert.convert_dta`): streams a Stata `.dta` file
  into 1 GB Parquet parts with bounded memory. One Arrow schema comes from the header, so
  integer columns stay int8/16/32 even in chunks with missing values. Stata missing becomes
  null, value labels are kept as codes, dates as Stata codes, and labels, formats, value
  labels and null counts go to `_dta_meta.json` (written last, rows checked against the
  header).
- Varying slopes in `fit`, in fixest's syntax: `unit[t]` (unit FE plus a slope on t per
  unit), `unit[[t]]` (slopes only), `unit[t, z]`, `a^b[x]`. Slopes on an FE nested in the
  partition key are projected out in the shard, exactly with one local FE and by
  alternating projections with several. With slopes, crossing FEs are dense dummy columns
  (each slope variable times every level), up to `max_dummy_levels`. As fixest: only FEs with
  an intercept drop singletons, K counts every slope coefficient (also unidentified ones,
  and with no discount for nesting in the cluster), and a model with only slope-only FEs
  reports its intercept. Equal to fixest 0.14.2 (coefficients 1e-9, SEs 1e-8) on 19 specs:
  local and crossing slopes, weights, iid, HC1, one- and two-way CRV1, IV
  (`tests/test_slopes.py`). The sparse path, the CG solve, `cells=True` and sessions refuse
  slopes with a message; `dfeols plan` counts slope columns and marks such keys not built.
- Sessions take `i()` on text variables and interacted, `x:i(c)` and `x:i(c, ref=...)`, as
  `fit` does (columns `c::level:x`), equal to `fit` on dense and iterated crossing FEs.
- Created-variable expressions compare a column with a quoted string, `region == "west"`
  (`==` and `!=` only; the column is read as text, categoricals too).
- `fit(cells=True)` takes IV (2SLS, LIML, Fuller, with first stages and overidentification
  tests) and two-way CRV1. The cells give round 1's Gram matrices net of every FE exactly, so
  the row path's own solvers run on them, and round 2's RSS and meats are the solve's linear
  maps applied to each cell's sums. Equal to the row path in every number of the result.

### Changed

- On PyPI: `pip install "dfeols[dask]"`. estrec is now required by version
  (`estrec>=0.1,<0.2`, from PyPI) instead of a pinned git commit, which PyPI does not
  accept. The README has the dfeols mark (`docs/dfeols.svg`).
- CG steps with a pass per step (D6 r4 on 2.7-4.2B rows: ~10 min a pass; D11 L3):
  each task goes back to the worker that cached its shard in round 1 (`DaskExecutor.run(...,
  affinity=)`; job 36011018 hit the cache on 2.5% of tasks and reread every shard); a cached
  shard keeps its dummies on its own levels, so a step's product is over those, not a dense
  P x c block per task; the CG block reaches every worker as copies in a tree rather than
  each worker fetching it from one (~2.5 min a step at 0.68 GB x 36 workers); step tasks ask
  for their own memory, not round 1's level arrays; the step sums are merged by position
  (no `np.add.at`, dense above a quarter of the levels) and a combine asks for its estimate
  instead of a whole worker (whole-worker combines at the head of a worker's queue held it
  to one task at a time); the CG checkpoint is written at most every 5 min. The shard cache
  keeps what it holds when full instead of evicting (LRU on a loop that does not fit hit
  nothing, D11 L3: 2 of 1,443) and takes 40% of a worker (was 25%).
- CG steps on OSCER after the above (D6 lt365 r4 job 36097628, D11 L3 36097608): task
  time fell 3-5x but passes did not get faster. Now every step task is placed by the
  coordinator, largest first, on the worker where it would finish first (its shard cached
  there counts once, elsewhere 4x), so a worker holding many shards no longer queues 51-68
  tasks while most sit idle: a loose restriction stays on its worker however busy, and
  stealing will not move a task whose input is that worker's copy of the block. Each task
  takes its own worker's copy, never the single root copy (each miss fetched the block from
  one worker again). The affinity map follows a task only to a worker that kept its state
  (results say `cached`), and after a step where tasks moved, workers drop the stale copies
  (`worker.iter_cache_keep`); hits had fallen from 2,241 of 2,902 to 485. Finished results
  are fetched by 16 threads (`DFEOLS_FETCH_THREADS`) instead of one at a time: one fetch
  from a busy worker held up the rest (cg5: 148 s, with 1,078 results waiting), and
  fetching took 300-700 s of each 500-900 s pass.
- CG steps (with the placement above, D11 L3 job 36113341, cg836): a placement fixed
  at the start of a step still left six workers with 18-29 tasks queued at 100 s of a
  ~190 s step while the other 17 ran nothing. Step tasks are now handed out as workers free
  up: each worker holds at most 2x its threads submitted (`DFEOLS_QUEUE_DEPTH`), takes its
  own cached shards first, then unowned ones, then the tail of the worker that would finish
  last, when that worker would finish it later than this one reading the shard again
  (4x). Each worker's pace is learnt from its tasks' times and kept across steps, so a slow
  node sheds its queue. Workers that join mid-step get tasks at once; a gone worker's queue
  goes back to the shared one.
- CG steps asked far more worker memory than they use: every step task asked for the
  largest shard's estimate, with the cache share applied twice (round 1's estimate was
  already scaled for it), so D6 r4 (job 36113346) asked 14.7 GB of a 24 GB worker per task
  and ran one step task per worker: 4-5 tasks running on 34 workers, 400-900 s a step for
  ~2,000 task-seconds. Each step task now asks for its own shard's rows
  (`Progress.task_gb_of`, which `DaskExecutor` uses per task), the cache counted once:
  ~3.7 GB for a 1M-row D6 shard.
- `np.unique` without `return_*` in NumPy 2.5 hashes, 30-50x slower than a sort on many
  distinct integers (1M level codes: 0.69 s against 0.02 s). Shard level sets, present
  levels and cluster codes and the CG step combines use `crossing.sorted_unique`: a D6 step
  combine of 4 x 300k levels 0.77 -> 0.16 s (~970 combines a step). Combines switch to the
  dense P-row sum when the parts hold half the levels (was a quarter), where it is faster.
- The CG solve without level space: round 1's per-level sums are summed in a tree on the workers
  (D11 L3 36016180: 27 min fetching ~98 MB results one at a time). With level space, once a
  combine finds the summed parts of A past the budget, the shards still to run build only
  their diagonal blocks, or nothing (D6 r4 35948257 built ~4.5e10 nonzeros for a 4e8 budget).
- The progress line's rows/s and stage ETA follow the rows whose results have arrived (over
  the last 10 min), not the tasks' own seconds (D6 r4 35953385 round 1: 5.2M rows/s shown,
  0.25M achieved, ETA 7 min for 4 h).
- A fit using the CG solve logs its CG mode (level space budget or off) before round 1, not only after.
- `dfeols submit` refuses a script path that does not exist, and takes `--coordinator-memory`.

- Worker logs go in `<scratch>/logs/<coordinator job id>/` (outside a batch job,
  `logs/local-<time>-<pid>/`), not all in `<scratch>/logs/`. Each file is still named by the
  worker's own job id, so a run's worker logs could not be told apart from every other run's.
  The coordinator logs the folder at start.

- `dfeols plan` recommends `cells=True` only when the cells fit the coordinator's memory;
  otherwise it gives the need and the smallest node class that holds it. IV specs are eligible.

- `dfeols plan`'s wall-time ranges come from a regression on earlier runs (log time on size,
  parallelism and path; the range is 5-95% of its misses) once there are a dozen of them. On
  OSCER's record it held 80% of fits at a median width of 10x, where the old range of earlier
  runs' rates was 57x wide (up to 5,600x) and 3x off at its midpoint.

- The R client is tested on a cluster: on OSCER (R 4.5.2, login node, a 40-worker session on
  DB1B market flags) fit, refit, a created variable, two outcomes and LIML IV equal the same
  fits from Python to 1e-10; requests wait a median 0.6 s beyond the session's work. Its
  README and DESCRIPTION name broom, which modelsummary needs for the records.

### Fixed

- A pass whose tasks share a large argument (over `scatter_min_bytes`, 1 MiB) no longer runs
  on one worker. Dask sends a task whose only dependency is held by one worker to that worker,
  and tasks with the `MEMORY` resource are never root-ish, so all of them went to the worker
  holding the shared argument unless work stealing moved them. On OSCER 36499181 (D5
  duration), plan C's round 2 (its maps carry the crossing FEs' solution) ran all 4,427 tasks
  on one of 32 workers, 4 at a time: 4,178 s against 207 s on 0.8.0. Exposed since the shared
  task replaced broadcast scattering (2026-11-11). Such passes now go through the feeder, like
  passes with affinity: tasks are handed to workers as they free up, each worker with its own
  copy of the shared argument. Besides round 2, this covers singleton passes 2+ when the
  crossing FEs have more than about 130k levels, a session's partial-out pass, and any other
  pass with a large shared argument. Placements and paces of these passes are their own (CG
  steps' are untouched), and late tasks aren't copied in them.
- Progress rows keep their columns for the whole fit (OSCER 36513846, ZTF base 6: the header
  was reprinted and the columns shifted as CG steps were added). The `k/n` stage count is gone
  (CG steps are added as they run, so it read `8/9` with 57 steps to go); the stage column is
  at least 20 wide; `at N workers` is a column, not a parenthesis. CG steps print a row when
  the residual reaches a new power of ten, not every step; a step or singleton pass starts at
  the previous one's rate instead of `calibrating`. The per-pass lines (late tasks copied,
  parts summed in N combines) and the every-10-steps CG residual line are debug; the late-task
  total is on the `done in` line. The cluster's queue-wait line prints at most every 30 min.

- The slow-convergence warning (crossing-FE system too large for the coordinator) prints
  once, as its log line; it was printed again by Python's warnings module with the file and
  source line. It is still raised as `SlowConvergenceWarning` for code that catches it.

- A CG step's note (step, residual, tolerance, steps left) is on every printed line again,
  not only the first line of the step: a step runs for hours and `tail` shows the last lines
  (cellxgene H:L3). Between two steps, the line keeps naming the step just done instead of
  round 2 at 0% (which said "14/14 round2 0/27011 ... 0:30:12" for a minute each step).
- During the singleton passes, the status line showed "7/7 singletons7" and an 'all left' and
  'done at' for that pass alone: the passes, and the stages after them, are added only as they
  start (cellxgene H:L3). The stage now reads "singletons pass 7", with "-" for 'all left' and
  'done at' until the rest of the run is known; a session's demean pass, which partial_out
  follows, shows no total either. The cluster counts that unknown total as work to come when
  deciding whether a retiring worker needs a replacement (it used the last pass's total).
- A fit's passes (singletons, round 1, round 2) and a session's demean and partial_out show
  "calibrating" for their first 10% of shards (at most 5 min), as session models already did;
  their first rows/s are the quick shards' (H:L3 pass 7: 7.3M rows/s and 4:47 left at 0.4%,
  28M by 5%). CG steps keep their ETA.
- Round 2's rate before its first shards came from the first stage of the run, which after
  singleton passes is singletons1, not round 1.
- A session's `add_variable` (and its first build) failed with `FileNotFoundError` in
  `partial_out` when a worker was lost mid-stage: each shard's task deleted its stage file, so
  the run Dask gives the task again on another worker found nothing to read (fpp_eng3, OSCER
  36407756, shard 27). The stage files now stay until the stage ends.
- A resumed CG solve (`cg_checkpoint.npz`) estimated the steps left from a fall
  measured against step 0's residual of 1, so for its first 30 steps it said "about 10 more
  steps" when hundreds were left (D11 L3 resumed at step 808). The estimate now uses only the
  resumed steps.
- The DaskExecutor's result loop: `distributed.wait(FIRST_COMPLETED)` over every pending
  future, called after each completion, left a waiter per future on the event loop the
  scheduler shares, so the loop stalled more as a stage went on (D6 36011018, D11 36016180:
  877 stalls, median 5 s; found by the D11 chat). Done callbacks now feed a queue, once per
  future; the scheduler is queried once a tick.
- A result that cannot be fetched (a worker out of local disk for spilled data: job 35937527,
  53 min blocked in Dask's gather retries) fails the fit after `DFEOLS_GATHER_TIMEOUT_S`
  (900 s) with the worker named.
- A coordinator ended by SIGTERM (scancel, walltime) cancels its worker jobs, queued ones too.

- The CG solve's per-process shard cache (`worker._ITER_CACHE`) is now guarded by a lock. A worker's
  threads clearing the previous fit's entries together raised `KeyError` (OSCER job 35991256:
  43 round-1 tasks failed and were retried), and a CG step's check-then-read could lose its
  entry to another thread's eviction.
- The CG solve's worker-memory estimate counts round 1's arrays over every crossing level
  (P x (2(k+m)+4) doubles, ~0.6 GB a task at 6.24M levels) and the sparse level matrices, and
  a round-1 task's memory request reserves the worker's CG cache (scaled by W / (W - cache)),
  so fewer round-1 tasks share a worker when the cache is large.

- Round 1 with a large crossing FE no longer sends every shard's per-level arrays dense. Each
  shard returned a present mask and each level's smallest and largest cluster over all of the
  crossing FE's levels, ~265 MB a shard at 15.5M location-days (D6 r4 on OSCER: ~1.15 TB
  merged one shard at a time on the coordinator, round 1 ~4 h). Shards now send only their own
  levels (~18 MB there); results are unchanged, and dense arrays from older shard results
  still merge.
- The IV first-stage R² is net of every FE, as the outcomes' within R² is. It was net of the
  FEs nested in the partition only (or of none), so it changed with the partition key.
- The CG solve in level space no longer runs workers out of memory. Shards cap their part of A by
  the worker's memory, not the coordinator's, so four parts fit in one combine. Combines add
  their inputs one at a time, and keep only the diagonal blocks (then nothing) before passing
  60% of the worker's memory, so the fit falls back to a pass per CG step instead of losing
  workers. A 162M-row fit with 51,844 crossing levels killed 24 GB workers in round 1.
- Round 2 without a cache no longer rebuilds each shard's part of A when it recomputes
  round 1. The rebuild sat outside the task memory estimate, so several such tasks on one
  worker killed it.
- Shards count their part of A before building it, not after. A part over the cap, and
  diagonal blocks over it too, is never built. Blocks that fit are built one crossing FE at a
  time. Building first took 110 GB on two days of NYC rideshare trips, where A is nearly
  dense over 60,720 zone pairs; counting first takes 0.6 GB and 2 s.
- `dfeols plan` caps A's budget at what the workers can sum (60% of a worker's memory), as
  fit does.
- Arguments shared by every task that are dicts of large arrays (round 2's linear maps, with
  the CG solve's FE solution) go to the workers once instead of inside every task: a 758,405-level
  fit sent a 46 MiB task graph.
- Distributed prep's reduce no longer gathers the scan's level sets and nesting checks in the
  coordinator's memory. Scan tasks write those frames to `<shard_dir>/_scan/` and return only
  their paths; the coordinator counts levels, checks hash ids for collisions and nesting, and
  writes code tables in streaming passes of ~50M frame rows (`REDUCE_ROWS`), each over one
  bucket of the key's hash, so the counts stay exact. D6 v2's lt365 sample (2.9B rows, 424M
  type x region x day levels) had the 61 GB coordinator killed twice right after the scan
  (OSCER 35988182, 36008269): on the same frames, concat + `unique()` peaked at 71 GB (80 GB
  with the nesting check) and the streaming passes at 5 GB, 18 s instead of 93 s.

## [0.8.0] - 2026-11-09

Instrumental variables, two-way clustering, crossing FEs of any size, interactive sessions
with an R client, the planner, estrec records and discrete-time hazard models. dfeols is not
on PyPI: it depends on [estrec](https://github.com/estrec/estrec) by a pinned git commit
until estrec is there, so install from the tag
(`pip install "dfeols[dask] @ git+https://github.com/jemather/dfeols@v0.8.0"`).

Results can differ from 0.7.0 on the same data: singletons are now dropped over all FEs
(N no longer depends on the partition), `r2_within` nets y of every FE, and regressors an FE
absorbs are dropped as collinear (see Changed and Fixed).

### Added

#### Estimation
- Instrumental variables: `fit(ds, "y ~ x | fe | d1 + d2 ~ z1 + z2")` (fixest syntax) with
  `estimator="2sls"` (default) or `"liml"`, and `fuller=` for Fuller's modified LIML; any
  number of endogenous regressors; iid, hetero and CRV1 standard errors on every FE path
  (local, dense, sparse and iterated crossing FEs), from the same two passes over the shards.
  First-stage statistics per endogenous regressor (`Result.iv["first_stage"]`): coefficients
  on the instruments with their vcovs, R², partial R², the iid partial F, the Wald F under
  each vcov and, with one endogenous regressor, the Montiel Olea-Pflueger effective F. An
  endogenous regressor the instruments fit exactly (time dummies instrumented by their own
  differences) is marked `exact_fit` and gets no F tests. Per outcome, Sargan's
  overidentification test and, for LIML, the Anderson-Rubin tests
  (`Result.outcomes[y]["overid"]`). Tested against pyfixest, fixest, linearmodels,
  ivreghdfe and a direct LIML computation (docs/design/iv.md).
- Two-way clustering: `fit(..., cluster="a+b")` (or `["a", "b"]`) and in sessions.
  Cameron-Gelbach-Miller (V_a + V_b - V_ab) with pyfixest's and fixest's conventions: each
  term scaled with G the smaller count, which is also the t df. Round 2 sums the scores of
  a, b and their intersection (codes made per shard; summed by code when both clusters cross
  the partition). Equal to pyfixest for each kind of pair (nested in the partition or
  crossing it) on every crossing-FE path, with or without the cache, and for IV. Records list
  both clusters and their counts; the summary shows each count. Not with `cells=True`.
- `dfeols.lpm_dthazard`: discrete-time hazard linear probability models (an absorbing-state
  outcome) by the Farbmacher-Tauchmann (2021) IV, levels instrumented by their differences
  (Δ^j with `diff=`), with the first-difference and pooled OLS estimates and the G matrix
  linking them (docs/design/hazard.md). The sample is built per shard, partitioned by unit,
  and cached as a derived dataset; rows with gaps or missing lags are dropped and counted by
  reason in the result and the record. Extra FEs are absorbed, with a warning and counts where
  that is not equivalent to differencing their dummies (units that move between cells, or
  FEs constant within a unit). `i()` terms: each level's dummy is instrumented by its own
  difference, and levels absent from the sample are reported as `excluded_levels`.
  Reproduces Farbmacher and Tauchmann's Table 3 (Brown and Laschever 2012) to the printed
  digits.
- Crossing FEs on the sparse path with several FEs nested in the partition. The
  dummy block's projection on the local FEs is a Schur complement solved per connected
  component (pseudo-inverse, so redundant local FEs are fine); round 2 demeans the dummy
  terms with all local FEs. `crossing_fe="auto"` takes it when a crossing FE exceeds
  `max_dummy_levels` (below that, several local FEs keep dense dummies); `"sparse"` forces it.
- `crossing_fe="iterate"` (the CG solve): crossing-FE coefficients by preconditioned conjugate
  gradient, then OLS or IV by Frisch-Waugh-Lovell and the sparse path's round 2. Works with
  any number of local FEs, including none; `"auto"` takes it above 30,000 crossing-FE dummies
  or for a crossing FE above `max_dummy_levels` with no FE nested in the partition.
  - In level space (the default): round 1 also returns each shard's part of A = D~'W D~,
    summed on the workers in a tree as parts finish (only the root reaches the coordinator),
    and CG runs on the coordinator with no further passes. The preconditioner follows the
    connected components of each crossing FE's block: exact pinned or pseudo-inverse solves
    (AP-sweep, i.e. symmetric block Gauss-Seidel, when all are exact), AMG V-cycles on large
    sparse components (optional `dfeols[amg]`, pyamg), else Jacobi. DB1B 2005Q2-Q3 (10.3M
    rows): 7 steps in 0.14 s against 16 passes in 23 s.
  - Above `level_space_gb` (default a quarter of the coordinator's memory) each CG step is a
    pass over the shards, summed in a tree on the workers, and dfeols warns that convergence
    may be slow (`crossing.SlowConvergenceWarning`), naming what made A too large. The CG
    state is kept after each step (`cg_checkpoint.npz`), so a fit stopped by walltime or
    `iter_maxiter` resumes where it stopped.
  - Options `iter_tol` (default 1e-8), `iter_maxiter`, `level_space_gb`, `crossing_precond`;
    `Result.options["crossing_cg"]` gives the mode, preconditioner, steps and sizes, and the
    progress line shows the step, the residual and roughly how many steps are left.
- `fit(..., cells=True)`: the fit from per-cell sums (`dfeols.cells`). One pass groups each
  shard's rows by every FE key and the cluster; the coordinator drops singletons on the
  cells, absorbs the FE with most levels by group means and solves the others with the CG solve's
  level-space CG, then b by Frisch-Waugh-Lovell, RSS and CRV1 scores from the cell moments.
  Exact. OLS; vcov CRV1 (one-way) and iid. DB1B 2005Q2-Q3: 10.3M rows in 329k cells, 9.8 s
  against 27 s (level space) and 43 s (dense solve); b within 1e-11.

#### Interactive sessions
- `dfeols.Session` and `dfeols session start|serve|status|where|fit|refit|add-variable|export|persist|replay|stop`
  (docs/design/sessions.md). A manager demeans the declared variables on the session's FEs
  once (local FEs, dense crossing FEs, or one CG solve for every declared
  variable), keeps the residualised columns per shard and their Gram matrix, and fits models
  from request files: b and iid SEs with no pass over the data, hetero and CRV1 (one- or
  two-way) with one. OLS and IV (2SLS, LIML, Fuller) share the pass. Results equal
  `dfeols.fit` on the same sample.
- Created variables: `Session.add_variable(name, expression)` and `add_variables({...})`, on
  raw columns of the prepared data (`feat * posts`, `log(wt)`, `posts > 0`,
  `ifelse(x > 0, y, 0)`; R's `^`, `&`, `|`, `!` with R's precedence), parsed by `dfeols.expr`
  through an allowlist of `ast` nodes (no eval). Each is computed on the session's rows,
  demeaned like a declared variable in one batch, kept by digest and reused by later sessions
  on the same demeaned data. `i()` terms in session models become indicator columns created
  the same way.
- `Session.refit(model, vcov=, cluster=)`: an earlier model with another vcov or cluster, one
  pass for the new SEs (none for iid).
- Exports through the estrec table tool: `s.export([m1, m2], "table2.tex")` writes the table
  (.tex, .md, .html, .csv, .txt, .doc), its `estrec-table/0.1` spec and the session
  collection, so it renders again from the files alone. `dfeols session replay` runs a
  session collection's events again and compares each model with its record.
- The R client, package `dfeols` in `r/`: `attach_session`, `fit`, `refit`, `add_variable`,
  `export_table`, ...; it speaks the request files (no network path to the compute node, no
  Python) and returns estrec records, so `tidy()`, `glance()` and modelsummary work. Equal to
  the Python client to 1e-12 against a local session.
- Estimates and progress: the demeaning's estimate from earlier runs and its live progress
  while a client waits; per model, an estimate before it runs (a range until a pass has been
  measured, from this session's first pass and earlier sessions' in `passes.jsonl`) and its
  progress lines, with how many of the requested workers are running yet.
- Demeaned data under `<scratch>/demeaned/<dataset>/<key>/`, reused by a session with the
  same inputs; `Session.persist()` keeps a `--no-persist` session's. `dfeols demeaned list`
  (size, when written, purge date from `scratch_purge_days`, sessions using each key, created
  variables) and `dfeols demeaned rm <key>` (asks, refuses while in use). `session start`
  checks free space on scratch against the size estimate; profile settings
  `demeaned_storage` and `demeaned_confirm_gb` make it ask before a large write.

#### Planning
- `dfeols plan SOURCE --formula ... [--cluster] [--partition K1,K2] [--profile P] [--workers N] [--specs N] [--json]`
  and `dfeols.plan()`: probe a specification before prep (docs/design/planner.md). Streaming
  aggregates on the source report rows and missingness, levels and singletons of every FE,
  nesting of each FE and the cluster in each candidate key, the largest groups, and per key
  the solver path fit would take, shard count, and worker and coordinator memory against a
  profile (with the CG solve, A's size against the level-space budget). It recommends the key that
  makes the crossing system smallest among keys whose largest group is within `target_rows`
  or half a worker's share of the rows, and `fit(cells=True)` from 2 rows per cell. DB1B's
  683M-row market table probes in 72 s with 8.8 GB.
- Wall-time estimates: every `fit` appends its path, rows, columns, passes, seconds and
  workers to `<scratch>/timings/fits.jsonl` (`dfeols.timings`), and `dfeols plan` gives each
  key a wall-time range from earlier runs on the same path. It recommends demeaning first in
  a session for the CG solve, for estimates over half the profile's `max_walltime`, or with
  `--specs N` > 1, else one job. `fit` warns when another formula was fitted on the same
  data, FEs and weights before, naming the session command.
- `prep(partition="auto", formula=...)` shards by the key `dfeols plan` recommends and keeps
  the report in `dfeols_meta.json`.
- `dfeols config init --from-slurm [--profile NAME] [--exclude PATTERN] [--write] [--sinfo F --scontrol F]`:
  draft a profile's node classes from `sinfo` and `scontrol show partition`. Partitions over
  the same nodes, limits and policy collapse to one class with its partition, nodes (total
  and in service), cores (capped at MaxCPUsPerNode), memory (MaxMemPerNode or the smallest
  node), interconnect, CPU features and walltime. GPU, node-minimum, short-limit, down,
  hidden, redundant and `--exclude`d partitions get `use = false` with the reason. Prints by
  default; `--write` appends and never replaces a profile. Profiles load `max_walltime`,
  `billing`, `scratch_purge_days` and `nodes`.

#### Records
- Every fit writes an [estrec](https://github.com/estrec/estrec) record
  (`fit(record=True)`, the default): `<workdir>/result.estrec.json`, one per response
  (`result.<y>.estrec.json`), with provenance (software and git commit, environment,
  invocation, scheduler fields, workers), the sample by drop reason, canonical term names,
  each vcov's small-sample correction, IV's first-stage and overidentification tests, and
  the `dfeols/0.1` extension; `publication=` and `redact=`. `Result.write_estimation(path)`
  writes one later. Validated against estrec's schemas in the tests.
- Disclosure levels (estrec spec 4.9): `fit(record_level=, purpose=)`, from the argument,
  else the profile's `record_level`, else `$DFEOLS_RECORD_LEVEL`, else 4: no scheduler,
  timing, hosts or package list unless `record_level = 5`. Purpose profiles such as
  `dcas/0.1`.
- `prep` records the source's sha256 (per file, plus a manifest hash) or an in-memory frame's
  content hash, and its row count (`checksum=False` skips it); records carry it, and
  `extensions.dfeols.row_key` identifies the exact sample with a partition-independent hash
  of the rows used (`dfeols.rowhash`).
- `dfeols.write_collection(fits, path, kind=...)`: several fits as one
  `estrec-collection/0.1` file; sessions write theirs (`kind: "session"`, with events).
- `dfeols estrec {validate,redact,digest}` runs estrec's command line; extra
  `dfeols[estrec]` adds JSON Schema validation.

#### Execution
- Workers run several shards at once when they fit: a worker job gets a Dask thread per core
  and declares its memory as the resource MEMORY, and each fit task asks for its memory
  estimate, so a 24 GB, 4-core worker runs up to 4 tasks together. Prep tasks and the CG solve's
  round 1 in level space still take a whole worker.
- `DaskExecutor` scatters large arrays that every task takes once per round instead of
  sending them with each task. Executors take an optional `reduce` (`executors.Reduce`).
- `fit` logs which dfeols runs: version, commit (uncommitted changes flagged) and the folder
  it was imported from.

### Changed
- Singletons are dropped over all fixed effects, iterating across shards, as fixest and
  reghdfe do (previously only in the FE local to the partition, so N could depend on the
  partition).
- `r2_within` (and `tss`) take y net of all the FEs, as fixest does, on every path; with a
  crossing FE they were net of the local FEs only. Fits whose FEs all cross the partition
  report `r2_within` instead of `r2`.
- Crossing FEs above `max_dummy_levels` are fitted on the sparse path when the spec has one
  FE nested in the partition; `max_dummy_levels` now limits only dense dummy columns. Above
  2,000 levels shards return their Gram matrix sparse (a fit with 3,000 dummies went from
  26 s to 2 s).
- The NumPy demeaning fallback sweeps all columns at once with Irons-Tuck acceleration
  (419 s to 97 s on a 500k-row panel with 1% movers). pyfixest's compiled demeaner stays
  the default and a requirement.
- `prep` uses a two-level shuffle through buckets when one encode task would open more than
  `max_open` (128) shards (one 69M-row file into 3,434 shards peaked at 23.5 GB; now 5.8 GB).

### Fixed
- Regressors an FE absorbs are dropped as collinear, as fixest does, on every path. A column
  constant within a local FE is rounding noise net of it, and was kept (b ~ 4e11, the CG solve and
  the cell path failed to converge); a regressor a crossing FE absorbs (carrier x quarter
  with `carrier^time`) was kept while a dummy was dropped. Each column is now tested against
  its sum of squares before the FEs, dummies first (OLS and IV).
- IV round 2 builds one equation's scores at a time, and none for exact first stages: with
  ~100 endogenous regressors all at once was tens of GB per shard (EVE order-days: now
  3:54 and 7.9 GB for 2.6M rows).
- An empty estimation sample (every row a singleton, missing or zero-weight) is a ValueError
  saying where the rows went; `fit` returned an empty result.
- The sparse path crashed with two or more crossing FEs (offsets applied twice).
- Folder locks: two jobs that found the same stale lock could both take it, the second
  deleting the first's fresh lock. A takeover now sets the stale lock aside and deletes it
  only if it is the file it judged stale, and new locks are hard-linked into place fully
  written.
- `dfeols submit SCRIPT.py --profile P -- ARGS` passed `--profile P` to the script; options
  after the script and before `--` now go to `submit`.
- `executor(profile, **overrides)` ignored the overrides when given a Profile.
- `fit(cells=True)` sized workers as if it built dense dummy columns (the full DB1B fit was
  refused at "4601 GB" per shard) and warned of a dense coordinator Gram matrix it never
  builds.
- `dfeols plan` crashed when a candidate key shared a column with an FE, and counted NaN
  outcomes that fit drops.
- The CG solve's progress line showed round 2 with a 6-second ETA for the whole CG run.
- The CLI exits 141 without a traceback when its output is piped into `head`.
- Distributed prep with a relative `shard_dir` wrote its pieces under the PartitionBy base
  folder (Polars 2 reads relative paths against it) and failed its row check; task roots
  are now absolute.

## [0.7.0] - 2026-10-22

First public release.

### Added
- `dfeols --version`.
- CI on GitHub Actions: Linux and macOS, Python 3.10–3.14, a Dask job, a
  minimum-versions job and a nightly job against the newest polars and
  pyfixest.

### Changed
- Source moved to a `src/` layout; `examples/` and `tests/` are not installed.
- Licensed under GPL-3.0-or-later.
- Dependency ranges are now tested at both ends: `polars>=1.37,<3`,
  `pyfixest>=0.50.1,<1`, `numpy>=1.25`; Python 3.10–3.14.
- Dense FE codes are `int64` (were `uint64`), which fixes `np.bincount`
  failures under NumPy 1.x.
- pyfixest comparisons (tests, `dfeols.bench` baseline) use the typed
  `demeaner=MapDemeaner(...)` argument on pyfixest ≥ 0.60 and fall back to
  `fixef_tol`/`fixef_maxiter` on older releases
  (`dfeols.formula.pyfixest_tol_kwargs`).
- pyfixest's compiled demeaner (a private API) is imported defensively; if
  its location or signature changes, dfeols logs a warning and uses the NumPy
  fallback. A test fails if the compiled path is not found, so the nightly CI
  job catches upstream changes.
- The ETA bootstrap no longer shares one random generator across calls.
- Code formatted and linted with ruff.

### Fixed
These include the fixes from the 0.6.2 snapshot (below), merged into the new
layout, plus:
- The coordinator merges per-file scan results as they arrive instead of
  holding them until the scan ends. At 1e10 rows it kept 5,000 copies of the
  group × time level set and its nesting-check tables (well over 100 GB) and
  was killed; merged, these stay near the number of distinct keys.
- `fit` checks the largest shard's memory estimate against the profile's
  worker memory: it warns above it and refuses above 1.5×, instead of
  letting the scheduler kill worker after worker on the same shard.
- prep refuses to write a shard larger than twice the target plus the
  largest partition group (only a bug can produce one), and warns when one
  partition group is more than 4× the target.
- A `shard_dir` left by an interrupted prep (no `dfeols_meta.json`) is
  cleared before prepping again, so its stale pieces cannot join the new
  dataset.
- `fit` reads the levels of `i()` variables with executor tasks and caches
  them in `<shard_dir>/_levels/`; it read the column from every shard on
  the coordinator, 55 minutes before round 1 at 1e10 rows.
- The prep scan runs over batches of files (about 4 tasks per worker); each
  task reduces its level sets and nesting checks before returning, so the
  coordinator receives one copy per batch instead of one per file. At 1e10
  rows the per-file results made the by-unit scan coordinator-bound
  (50 minutes, against 16 for the by-group scan).
- Prep stages are no longer given an ETA projected from the scan rate (the
  split stage showed "8866M rows/s, ETA 0:00:01" while its 200M-row tasks ran
  for ~20 minutes); the round-1-to-round-2 prior now applies to fits only.
- The ETA no longer crashes with `OverflowError` when no workers are
  connected (an infinite ETA is reported as unknown).
- Prep tasks counted their output by listing the folder they had written
  into. On Lustre, listing a folder that 40 workers are writing into can
  return an entry twice, so a bucket file was counted twice per repeated
  entry: "encoded 10,002,000,000 rows, expected 10,000,000,000" at 1e10, with
  every file on disk correct (10 entries of 200,000 rows; the earlier +2.8M
  and +400k were the same). Tasks now count exactly the files they handed to
  Polars, and the input file list is deduplicated.
- Every encode and split task checks that it wrote exactly the rows the scan
  counted for its input; on a mismatch it logs which shards or buckets carry
  the difference, moves its files to `<shard_dir>/_rejected/` (the first 5
  attempts) and reruns, up to 3 attempts, and otherwise fails naming the task.
  At 1e10 rows on OSCER, 4 of 1,000 encode attempts wrote 200k–800k extra
  rows (whole multiples of one bucket's share) and were correct when rerun.
- Dask task keys include a per-run id; every prep used the same keys
  (`dfeols-encode-prep-17`), so a second prep in the same job could be handed
  a result Dask still held for the first.
- Folder locks also take over immediately when their holder ran on this
  host and is gone, and a release never removes another holder's lock.

### Removed
- `dfeols.slurm` (deprecated shim). Use `dfeols.executor(profile)` with a
  site profile (`dfeols config init`).
- `benchmarks/bench.py` stub; use `python -m dfeols.bench`.

## [0.6.2]

Fixes from the first 1e10 attempts on OSCER (a snapshot, not published).

### Fixed
- Range-based shard assignment (more than `range_groups` partition groups,
  new in 0.6.0) used polars' `UInt32` row counts, which wrap at 2**32: at
  2e9 rows it produced 2 shards instead of 1,000 (at 1e9 rows with 10M units,
  4 shards). Counts are Int64 and the bins and boundaries are checked to be
  monotone. **Shard sets prepared with range assignment before 0.6.2 must be
  rebuilt**; `dfeols bench` detects them (no `prep_version` in their
  metadata) and re-preps them.
- A task that ran twice at once (a rerun overlapping its first attempt, or
  another job writing the same folder) could be counted twice ("encoded
  2,000,400,000 rows, expected 2,000,000,000"). Every task attempt writes
  uniquely named files and reports them; the coordinator keeps one attempt
  per task, ignores duplicate results, sweeps the other files, and gives the
  split and merge steps explicit file lists. Merge inputs are deleted by the
  coordinator once the merge is accepted.
- Two jobs could write the same folder. Shard folders (during prep) and
  benchmark data sets (during generation and prep) are locked with a sibling
  `<folder>.lock` (O_EXCL, refreshed every 30 s, stale after 5 min); a
  second job fails at once with `dfeols.LockedError` naming the holder.
- Overwrites rename the old folder before deleting it, so a straggling
  writer cannot make the delete fail ("Directory not empty: '_buckets'").

### Added
- `prep_version` in `dfeols_meta.json`.

## [0.6.1]

### Added
- `dfeols bench`: submits a benchmark as a coordinator job with one
  `--profile`; the job's profile is passed through to the benchmark
  (`$DFEOLS_PROFILE`).

### Changed
- `dfeols submit` and `dfeols bench` print the profile and module lines used.
- `dfeols config init --force` backs up the existing config first.
- OSCER example coordinator raised to 16 cores / 64 GB (data generation runs
  on the coordinator).

## [0.6.0]

### Added
- Hash ids for nested FEs with more than 2e6 levels (collisions checked
  exactly, with a fallback to dense codes) and range-based shard assignment
  for more than 5e6 partition groups, for 1e10-row datasets.
- Two-level shuffle in distributed prep when there would be more than 5e4
  piece files.
- Stress presets `units100m_t100` (1e10 rows) and `skewed_groups`.
- Round-2 ETA prior.

### Fixed
- Nested-in-cluster detection with signed ids.
- Worker memory estimate.

## [0.5.1]

### Changed
- Flat piece files; shards are merged only when fragmented.
- Adaptive task size in distributed prep.
- The coordinator runs read-only scan tasks itself while no workers are
  connected.

## [0.5.0]

### Added
- Distributed prep on workers (scan → reduce → encode → merge/split).
- Polars spill directory and memory pinning to the job allocation.
- Collision-free data folders.

## [0.4.0]

### Added
- Sparse crossing FEs: with one local FE, crossing-FE blocks of X'WX come
  from per-level sums and no dummy columns are built.
- Billion-row benchmark presets.
- Lazy worker scale-down (`idle_minutes`).
- Append-only results layout and `dfeols results`.

## [0.3.0]

### Added
- General HDFE with a generic unit × time panel DGP.
- Scheduler-agnostic TOML site profiles (Slurm, PBS, SGE, LSF, local).
- Exact two-way demeaning (Schur complement per connected component).

## [0.2.0]

### Added
- Synthetic DGP with known parameters, validity suite, benchmark runner.

## [0.1.0]

### Added
- Two-round map/reduce fit, Serial and Dask executors, ETA, agreement with
  pyfixest.

[Unreleased]: https://github.com/jemather/dfeols/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/jemather/dfeols/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jemather/dfeols/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/jemather/dfeols/releases/tag/v0.7.0
