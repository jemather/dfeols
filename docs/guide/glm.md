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
