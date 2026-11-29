# Progress and ETA

Each fit writes `status.json` and `history.jsonl` to its run directory. Before the first
stage starts, every model fit (`fit`, `fit_glm`, `lpm_dthazard`, a session's build, created
variables and models) lists its steps. A session's plans are in the server's log and are
printed by the client (Python or R) too, before the request's first progress row:

```
09:00:02 fit H:L3: plan
  - data: 787,451,027 rows in 27,011 shards, up to 40 workers; FEs: 1 nested in the shards (cell), 2 crossing them (donor 1,234,000 levels, dataset 567 levels)
  - drop singletons: passes over the shards until one drops nothing (the last fit of these FEs took 7 passes)
  - demean + X'X: one pass over the 27,011 shards, demeaning within the local FEs and summing the cross-products
  - FE solve: conjugate gradient for the crossing FEs (donor, dataset; 1,234,567 levels) to a residual of 1e-08; on the coordinator if their matrix fits, else a pass over the shards per step (the last fit of these FEs took 14 steps)
  - residuals + SEs: one pass, each shard's residuals and its share of the standard errors
  - the last fit of these FEs (2026-11-20T04:12:00Z) took 9:12:40 at 40 workers
  - estimate: 4:10:00 to 31:00:00 (fit to 122 earlier runs (9 on this path, iterate fallback), 40 workers; their 5-95% misses)
```

`fit_glm` lists the separation passes, the working columns, the IRLS iterations and step
halving, and quotes the last run of the same model (separation passes, rows dropped,
iterations, time). Then it logs a line for the separation and one per iteration:

```
11:39:43 fit_glm pois: iteration 7, deviance 1.685872074e+12 after 2 step halvings (the full step's deviance was 4.125e+29), change 2.1e-01 (stops below 1e-08) (0:08:31)
```

Each iteration is a weighted `fit` labelled `<label>:itN`, shown on the live line; iteration
1's fit logs its setup and stages, later iterations' don't, and an iteration's `all left`
covers that iteration only.

The "last fit" notes come from the timings record (`timings.py`), when an earlier fit
absorbed the same FEs on the same data. Then a row per milestone, in columns that keep their
widths for the whole fit:

```
run           stage                 shards    rows  workers    rows/s   stage left  all left    done at  at 40 workers
4f6470f8bd9d  demean + X'X        1417/3209   44.2%    27/40    11.81M      0:05:03         -          -        0:03:13
4f6470f8bd9d  FE solve step 12     716/3209   22.3%    31/40   113.24M      0:00:44   1:01:22      10:37        0:00:34  step 11 residual 3.1e-02 (to 1e-08), about 48 more steps
```

A row is printed when a stage starts, every 5% of its rows (at least a minute apart), when it
ends, when workers are waited for, and every 10 minutes; in between, the live line (the
file's last line) moves. CG steps are short and may number hundreds, so they are one stage
for this: a row when the residual reaches a new power of ten (and when the steps left are
first estimated), not each step. `at 40 workers` is the stage's time left had all the
workers come. Per-pass details (late tasks copied to another worker, the combines that sum
the parts) are debug lines; the fit's `done in` line gives the late-task total. The cluster's
"a worker has waited N min in the queue" line prints the first time and then at most every
30 minutes.

| Stage | What it does |
|---|---|
| `singletons pass N` | drops rows whose FE level appears once, until a pass drops nothing (only when an FE crosses the partition) |
| `demean + X'X` | each shard demeans within its local FEs and sums the cross-products |
| `FE solve step N` | a conjugate-gradient step for the crossing FEs, when each step is a pass over the shards |
| `residuals + SEs` | each shard's residuals and its share of the standard errors |
| `cell sums` | the cells path's one pass: each cell's moments |
| `separation pass N` | `fit_glm`: drops FE groups whose outcome never varies (and singletons) |
| `working columns` | `fit_glm`: each shard's starting working response and weights |
| `step halving N (iteration K)` | `fit_glm`: an iteration raised the deviance; its step is halved |
| `hazard sample` | `lpm_dthazard`: the rows at risk and their differences |
| `demean`, `partial out <column>` | a session's build or created variables |
| `SEs (cluster sums)` | a session model's pass for robust or clustered SEs |

While stages are still to come whose number is unknown (the singleton passes, and the CG
steps until three steps give an estimate of the steps left), `all left` and `done at` show
`-`. A CG step or singleton pass starts at the previous one's rate, not `calibrating`. `status.json` names the stages `singletons1`,
`round1`, `cgN` and `round2`.

`dfeols status <run dir or shard dir> --watch 60` shows it from any login node.
The ETA divides remaining work (from measured seconds per row) by the workers
connected now, never less than the largest shard still waiting, with a
bootstrap band; round 2 is projected from round 1's timing until measured.
