# Log output

One layout for every model fit, OLS (`fit`) and GLM (`fit_glm`) alike, and for `prep`
(Ted, 2026-12-22: "one design for both. less prose for sure"). A job's log should read as a
list of fits, each one a block you can find by its label.

## A fit's block

```
08:00:01 dfeols 0.9.0 a2e3c98 from /home/ted/envs/.../dfeols       (once a process)
08:00:01 ── fit_d0_AB: poisson v ~ rta | i^k^t + j^k^t + i^j^k     (banner)
08:00:01 data: 787,451,027 rows in 158 shards by k; /scratch/.../shards_full
08:00:01 plan                                                       (or "plan: as for fit_full")
  - separation: drop FE groups with y = 0 throughout and singletons, one pass (FEs nested in the shards)
  - IRLS: until the deviance changes < 1e-08 (at most 50 iterations), one row each
  - a step that raises the deviance is shortened (FE blocks, then halving)
08:00:09 rows: 188,233,456 (14,895,159 separated; 1 pass, 0:00:08)
08:20:00 iter          deviance    change  coef moved      time  step
08:20:00    1    6.34482542e+12                         0:19:46  full
08:22:03    2   2.345931295e+12   1.7e+00     2.1e-03   0:02:03  full
08:33:24    5   1.399937967e+11   1.5e+00               0:05:10  shorter (4 blocks)
08:39:41 converged: deviance change 3.4e-09 < 1e-08
08:39:41 record: /scratch/.../result.estrec.json
08:39:41 done fit_d0_AB: rta 0.0421803 (0.0283215); N 188,233,456; 1:17:38; 23 iterations
```

An OLS fit has the same banner, `data:`, then `FEs:` and `memory:` lines, the plan, progress
rows for its passes, and the same `record:` and `done` lines.

## Rules

- **Label**: the caller's `label=`, else the workdir's name, else the spec id (OLS) or
  `glm_<family>`. Lines under the banner carry no `fit <label>:` prefix; warnings do,
  as they are read on their own.
- **Plan**: one short bullet a step (Ted 2026-12-01). fit_glm prints a model's plan once a
  process; later fits of it say `plan: as for <label>`.
- **Progress table** (`progress.status_line`): stage, shards, rows %, workers, rows/s, left,
  done at (the whole fit's finish clock, once known; blank before). Rows only for passes
  long enough to need them (verbosity 1: milestones and a 10-min heartbeat). A pass's
  slow last tasks are named in the note (`slow: shard 73 running since 20:58 ...`).
- **fit_glm**: a table row an iteration. An IRLS step's own fit says nothing at INFO (its
  header, plan and notes are debug; `glm._IterationLines`), apart from iteration 1's
  progress rows. Full-step deviances of shortened steps are debug.
- **Pool notes** (queue waits, keep times, IO ceiling, addresses) go to `pool.log` in the
  job's log folder (`cluster.pool_log`); the main log gets one `cluster:` line at the start,
  and warnings. Dask's console output is CRITICAL only once scheduler.log exists.
- Routine mechanics (trees of level ranges, durable-sum files, shuffle choices, hashing) are
  debug. `DFEOLS_VERBOSITY=2` or the `dfeols` logger at DEBUG shows them.
