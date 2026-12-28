# Limitations

- **Clustering** is one-way or two-way; three or more cluster variables are not supported.
  CRV1 with a single cluster gives `nan` standard errors and a warning.
- **Varying slopes (`fe[x]`)** with crossing FEs take dense dummies only, so every crossing
  FE must fit `max_dummy_levels`, in fits and sessions alike; not on the sparse path, the
  conjugate-gradient solve or `cells=True` yet. `fit_glm` and `did2s`'s first stage take no varying slopes.
- **The cell path** (`cells=True`) gives HC1 SEs only when every regressor is constant within
  the cells (otherwise they need each row's residual), and takes no varying slopes.
  `fit_glm(cells=True)` compresses only rows that share every regressor value too, and
  takes no `predict=`.
- **FE values** (`fixef=True`) with IV, `cells=True` or `fit_glm` take a second fit, of the
  residual (GLM: the linear predictor's FE part) on the FEs alone, on the row path.
- **`fit_glm`** (Poisson and cloglog) takes no varying slopes or IV part (no IV-PPML). Its default separation check (FE groups whose
  outcome never varies, as fixest and pyfixest) does not find rows separated by a
  combination of FEs or regressors. `separation="lp"` finds those separated by the FEs when
  every FE is nested in the partition, but its time grows about as rows^2.5 per connected
  component; `separation="ir"` (the iterative rectifier, any FEs) can need hundreds of
  weighted fits and raises if it does not settle.
- **The conjugate-gradient solve's speed depends on the FE graph.** Crossing FEs too large for a direct solve
  are absorbed by conjugate gradient; when A does not fit `level_space_gb` each step is
  a pass over the shards, and steps grow as the FEs connect less well. `iter_tol` (1e-8)
  and `iter_maxiter` (5,000) control it, the step count is in
  `Result.options["crossing_cg"]`, and a fit stopped by walltime resumes from its
  checkpoint. `dfeols plan` shows which path a key gets and warns before a slow one.
- **Two local FEs plus crossing FEs** build dense dummy columns up to
  `max_dummy_levels` (a warning is logged above 300 columns; `crossing_fe="sparse"`
  avoids them). Above it they take the sparse path, which needs each connected
  component of the local FEs within a shard to have at most 20,000 levels outside
  its largest FE.
- **`did2s` and `did_imputation`** solve one first-stage FE nested in the partition per unit;
  any other nested FE is absorbed as a crossing FE, so it needs dense codes (a hash-coded FE
  from distributed prep is refused). With three or more first-stage FEs, rows whose FE sum
  stage 1 does not identify are dropped and counted (Borusyak, Jaravel & Spiess 2024, Prop. A1).
- **`etwfe`, `sunab` and `eventstudy`** have no IV part; `etwfe(family="poisson")` takes
  no FE part (cohort and period enter as dummies, as R's).
- **Inference tools:** design-based variances (AAIW) are for unweighted OLS. In IV models,
  permutation and placebo dates move an instrument or an exogenous regressor, not the
  endogenous regressor (its lead would need instruments of its own).
- **Prep reads whole files per task.** A dataset stored as a few very large
  Parquet files should be split into many smaller files (say 1–5 GB each)
  first, so prep can spread over the workers.
- **The ETA cannot foresee workers that have not started yet.** The "if all
  workers start" figure is a lower bound.
- **Schedulers:** Slurm is tested on a real cluster; the PBS, SGE and LSF
  templates are not yet. A fit's workers are single-node jobs; there is no
  multi-node launch.
- **Upstream APIs:** dfeols uses polars' `PartitionBy` sink (marked unstable
  by polars) and pyfixest's compiled demeaner (a private API, with a NumPy
  fallback). Supported version ranges are pinned in `pyproject.toml` and a
  nightly CI job tests the newest releases.
