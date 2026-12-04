# Fixed-effect values

`fit(..., fixef=True)` estimates every FE's value per level, as fixest's `fixef()` does, for
FEs nested in the partition and FEs that cross it, with varying slopes, IV and `cells=True`;
`fit_glm(..., fixef=True)` does the same for Poisson and cloglog.

```python
r = dfeols.fit(ds, "y ~ x | unit + time", cluster="unit", fixef=True)
units = r.fixef_table("unit")   # polars DataFrame, one row per unit in the sample
r.fixef["time"]["y"]            # crossing FEs also in memory: array by level code
```

`fixef=True` writes to `<workdir>/fixef/`; pass a path to write somewhere else (the folder is
replaced). There is one Parquet file per FE, `<fe>.parquet`, one row per level in the sample:

| column | |
|---|---|
| `__fe__<fe>` | the level's code from `prep` (the same column as in the shards and in `predict_keep`) |
| the FE's raw columns | e.g. `unit`, or `carrier` and `quarter` for `carrier^quarter` |
| `component` | the level's connected component in the FE graph (below); -1 for `fe[[x]]` |
| `value` | the FE's value; absent for a slope-only FE `fe[[x]]` |
| `slope_<x>` | the level's slope on `x`, for `fe[x]` and `fe[[x]]` |

With several outcomes the value columns are `value_<y>` and `slope_<x>_<y>`. A level with no
rows in the sample (after `subset`, missing values and singletons) has no row in the file,
and is NaN in `Result.fixef`.

## Normalisation

Only the FEs' sums along the data are identified. Within each connected component of the
graph whose nodes are the levels of the FEs with an intercept (two levels are joined when a
row has both), a constant can move from one FE to another without changing any row's sum.
dfeols fixes it as fixest does: the first FE with an intercept, in formula order, keeps the
level, and every other FE with an intercept is 0 at its **lowest-coded level** in each
component. Slopes are identified and are not shifted.

fixest chooses its reference levels with its own graph traversal, not by code, so its values
differ from dfeols's by one constant per component and FE (added to the first FE and taken
from the other). The tests compare against fixest after that shift.

With three or more FEs the values can be unidentified within a component too. This happens,
for example, when one FE is nested in another (`unit + group + time` with units inside groups);
fixest's note for this is "the fixed-effects are not regular". The row sums are still exact,
but the split between FEs is one of many.

## How it is computed

- **Crossing FEs** come from the model's own solve: the dense or sparse dummy block, or the
  conjugate-gradient solution.
- **FEs nested in the partition** take one more pass over the shards. With the coefficients and
  the crossing FEs held at their estimates, each shard fits the rest,
  `r = y - x'b - crossing FEs`, on its nested FEs. One FE, with or without slopes, is one
  group regression and is exact. Several are split by alternating group regressions to
  `fe_tol`. The same pass returns each shard's part of the FE graph, and the coordinator joins
  the parts into components.
- **IV**: the FEs are those of `y - x'b` with the endogenous regressors' own values, as in
  fixest. This residual is written next to each shard and fitted on the model's FEs alone,
  `y ~ 0 | fes`, on the row path.
- **`cells=True`**: the same second fit on the residual. It reads every row, so it costs about
  as much as a fit on the row path.
- **GLMs**: see below.

The pass's time is in `Result.run["fixef"]` (with the number of components) and in the log.

## GLMs

```python
r = dfeols.fit_glm(ds, "y ~ x | exporter^year + importer^year + pair", "poisson", fixef=True)
r.fixef_table("pair")
```

The same files, columns and normalisation as `fit`'s, in the GLM's `<workdir>/fixef/`, on
the link scale (Poisson: log). They are fixest's `fixef()` on `fepois` or `feglm`, up to the
shift per component above.

At convergence the linear predictor is `eta = x'b + the FEs' sum`, and its FE part
`eta - x'b` is an exact sum of FE values, also after step halving (a halved eta mixes two such
sums; per-block halving scales only FEs nested in the blocks). So after the last IRLS step,
`eta - x'b` is written next to each shard and fitted on the FEs alone, `y ~ 0 | fes`,
unweighted, on the row path. That adds one pass with a fit, about as much as one IRLS
iteration. Rows dropped as separated are not in it, so their levels, when no other row has
them, have no value. `fit_glm` takes no varying slopes, so the files have no `slope_` columns.
