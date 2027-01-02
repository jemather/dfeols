# Progress and ETA

Each fit writes `status.json` and `history.jsonl` to its run directory. Before the first
stage starts, every model fit (`fit`, `fit_glm`, `lpm_dthazard`, a session's build, created
variables and models) lists its steps. A session's plans are in the server's log and are
printed by the client (Python or R) too, before the request's first progress row:

```
03:48:06 fit tlc:duration: dfeols 0.9.0 93a81bf from /home/ted/envs/dfeols/lib/python3.12/site-packages/dfeols
03:48:06 fit tlc:duration: data /scratch/ted/dfeols/runs/tlc_fit/shards_full (partition pickup_date)
03:48:06 fit tlc:duration: log_time ~ i(service, ref="yellow") | pu^date_hour + do^date_hour + pu^do
03:48:06 fit tlc:duration: 6 regressors; nested in the shards: pu^date_hour, do^date_hour; crossing them: pu^do (69,246 levels); 4,426,617,367 rows in 4,427 shards
03:48:06 fit tlc:duration: plan
  - workers: up to 48
  - drop singletons: passes until one drops nothing (last fit: 4 passes)
  - demean + X'X: one pass
  - FE solve: conjugate gradient to 1e-08 (last fit: 30 steps)
  - residuals + SEs: one pass
  - last fit of these FEs: 1:11:48 at 36 workers (2026-12-01)
```

The opening lines give the data set, the formula on its own line, then the model's size.
An `estimate:` line (a wall-time range from earlier runs on the site) is added only when the
range is narrow enough to plan by (high at most 4 times low); `dfeols plan` follows the same
rule for its wall times.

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
stage                  shards    rows  workers   rows/s         left  done at
demean + X'X        1417/3209   44.2%    27/40   11.81M      0:05:03
                                                                 residual  columns  steps
stage                  shards    rows  workers   rows/s         left  to 1e-08     done  to go
FE solve step 12     716/3209   22.3%    31/40  113.24M      0:00:44   3.1e-02    12/14    ~48
```

The CG solve's steps add columns of their own: the largest residual the last step left, under
its tolerance; how many of the right-hand sides are done; and the steps to go, once the
residual's fall gives an estimate. Their header has a second line for the group names; only
its first line carries the log's timestamp. When a pass runs on fewer workers than are
connected (parking, over the IO ceiling), the workers column reads `act/req/prk` (active,
requested, parked) under `workers`: `40/150/110`.

The column header is printed again at each new stage (the CG steps count as one, and so do
the singleton passes), so the rows after a one-off line such as the solver's choice have
their header above them. A stage's last row shows its average rows a second. A row is
printed when a stage starts, every 5% of its rows (at least a minute apart), when it
ends, when workers are waited for, and every 10 minutes; in between, the live line (the
file's last line) moves. CG steps are short and may number hundreds, so they are one stage
for this: a row when the residual reaches a new power of ten (and when the steps left are
first estimated), and a row at a new step once a minute has passed since the last row, so
steps of a minute or more get a row each and shorter ones about one a minute. `at 40 workers` is the stage's time left had all the
workers come. Per-pass details (late tasks copied to another worker, the combines that sum
the parts) are debug lines; the fit's `done in` line gives the late-task total. The cluster's
"a worker has waited N min in the queue" line prints the first time and then at most every
30 minutes. The pool's routine upkeep (retiring workers before a pass, asking for their
replacements ahead, keeping idle workers between passes, switching between asking for
replacements ahead and only after workers leave) is debug too; the rows' `workers` column
shows its result. A pass whose shards are all done but whose sums (the parts combined on the
workers) are still out 10 minutes later logs a line every 10 minutes: parts not arrived, sums
ready to combine, and the scheduler state of each part or combine still running.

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
