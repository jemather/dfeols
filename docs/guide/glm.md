# Poisson and cloglog

```python
r = dfeols.fit_glm(ds, "unf ~ lfeat:i(tbin) + lposts | id_f + id_a + week",
                   family="cloglog", cluster="id_a")     # or family="poisson"
r.options["glm"]   # iterations, deviance, rows dropped as separated
```

`fixef=True` also estimates every FE's value per level, as fixest's `fixef()`; see
[Fixed-effect values](fixef.md#glms).

Fitted by IRLS, each step a weighted dfeols fit, so it scales and shards like `fit`; the
working response lives in per-shard files between steps. Separated FE groups are dropped
first. FEs nested in the partition key are settled inside each shard, so when every FE is
nested (say `i^k^t + j^k^t + i^j^k` partitioned by `k`) this takes a single pass; FEs that
cross partitions are checked across shards, a pass at a time. Equal to pyfixest's `fepois`
and R fixest's `feglm`. API:
[`fit_glm`](../reference/fitting.md#dfeols.glm.fit_glm).

`weights=` takes prior weights, as fixest's `weights =` (they multiply each row's working
weight and deviance), and `predict=<folder>` writes each estimation row's `xb`, `d`, `eta`, `mu`
and `y - mu`.

**Cells.** When the regressors are discrete (treatment dummies, `i()` terms), many rows share
every FE, cluster and regressor value, and so share their linear predictor. `cells=True`
collapses the sample to one row per such cell in one pass and fits those, each with its rows'
prior weight and mean outcome. Separation and singletons are counted in rows, and so are N,
the df, HC1 (from each cell's sums of pw²y², pw²y and pw²) and Poisson's deviance and
log-likelihood. The result is the rows' fit (`tests/test_glm_cells.py`). `predict=` gives
each row its cell's prediction and its own `y - mu`.
