# Planning a run

```bash
dfeols plan /data/panel/*.parquet --formula "y ~ x | unit + time" --cluster state \
    --profile mycluster
```

`dfeols plan` (or [`dfeols.plan()`](../reference/data.md#dfeols.planner.plan)) reads the source with streaming aggregates
before anything is written: rows and missingness, levels and singletons of
each FE, which FEs and the cluster each candidate shard key nests, the largest
groups, and for each key the solver path `fit` would take, shard count and
worker and coordinator memory, checked against the profile. It recommends a
key (`prep(partition="auto", formula=...)` takes it), and `fit(cells=True)`
where the data compress.

## Worker memory

Under Slurm every job states its memory, and a worker that passes it is killed. dfeols
estimates a worker's peak before anything runs, from the fit's path and the largest shard, and
`plan` reports it for each candidate key. `fit` logs the same figure (`memory: ~X GB a
worker`), refuses a fit whose largest shard would pass 95% of the profile's `[worker] memory`
(where Dask kills a worker) and warns past 80%. Each task asks its worker for the estimate
times 1.25, so a worker runs as many shards at once as fit.

The estimate for a shard of `rows` rows is

```
1.5 GB                                   the worker process
+ rows × columns read × 8 × 1.5          the Parquet read and the filtered frame
+ rows × dense columns × 8 × copies      [Y Z] and what the path holds beside it
+ fixed                                  the kernels' working blocks
```

where the dense columns are the outcomes, the endogenous regressors and the regressor columns
as built (`x:i(c)` counts one per level; crossing FEs count only when they are dense dummies).
`copies` and `fixed` depend on the path:

| Path | Copies | Fixed |
|---|---|---|
| FEs nested in the shards (any `fe_method`), varying slopes, IV, no FE, crossing FEs as dense dummies | 3.1 | 0.5 GB |
| Crossing FEs as per-level sums (`crossing_fe="sparse"`) and by conjugate gradient (`"iterate"`) | 3.2 | 1.0 GB, plus the level arrays |
| A step of `fit_glm` (any of the paths above) | 3.2 | 1.0 GB, plus the level arrays if it has them |
| `fit(cells=True)` | its own formula: the key and regressor columns and one row of sums per cell | |

The figures are measured, not derived: each path was run alone on shards of 300,000 and
600,000 rows with 200 regressors, and the peak of its arrays split into the part that grows
with the shard and the part that does not. The kernels work on 256 MB of columns or rows at a
time, so most paths hold [Y Z], its demeaned copy and a few blocks: 2.0-2.1 copies plus
0.3-0.8 GB. Round 2 holds a third copy where it reads the demeaned arrays from the disk cache
or subtracts the crossing FEs' terms, and a `fit_glm` step holds one for the warm start and
the offsets it saves for the next iteration (3.1 copies plus 0.8 GB). The table rounds these
up.

To size a job: take the largest shard from `dfeols plan` (or `dfeols info <shard_dir>`),
and choose `target_rows` so the estimate is under 80% of the worker memory you can request.
A design with many built columns is where this matters: 2.6M rows × 360 regressors is
7.6 GB a copy, about 26 GB a worker.

A cluster that is not nested in the shards adds to this. With the cluster inside the
partition key a shard returns one k × k matrix; otherwise it returns the score sums of every
cluster it holds, outcomes × clusters × k numbers, and the coordinator adds them up. The
estimate counts that array twice (the one a task builds, and a finished one waiting to be
fetched), taking the clusters in a shard as the smaller of its rows and the cluster's levels.
It is small for a coarse cluster and as large as two more copies of the regressors per outcome
when nearly every row is its own cluster. Two-way clustering returns the second cluster's and
the intersection's sums as well. The log's `memory:` line says how much of a task's figure
this is when it reaches 0.1 GB. Partitioning on the cluster, or on something it is nested in,
avoids it.

Limits: the process and read terms were calibrated on OSCER on narrow designs and are on the
generous side; the row-length vectors a path keeps (weights, a `fit_glm` step's offsets and
working outcome) are not counted on their own, and are a larger share when the design has few
columns; the level arrays of a crossing FE with thousands of levels that nearly every
group touches can exceed their term; with `DFEOLS_DEMEAN=pyfixest` and no compiled pyfixest
core the fallback demeaner holds 9 copies, which the estimate then counts.

## Wall time

It also estimates **wall time**. Every `fit` appends its path, size, passes,
seconds and workers to `<scratch>/timings/fits.jsonl`, and the report gives
each key a range from earlier runs: with a dozen or more (one on the key's path), a regression
of log time on the fit's size, parallelism and path, its range the 5-95% of earlier misses
(on OSCER's record it held 80% of fits, median width 10x); with fewer, the spread of earlier
runs' rates. It then advises one job or demeaning first in a session. It advises a session
when the crossing FEs are solved by conjugate gradient, when the estimate is over half the
profile's `max_walltime`, or when `--specs N` says several specifications will share the FEs.
