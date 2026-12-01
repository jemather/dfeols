# Inference at large N

With tens of millions of rows, robust and cluster SEs get very small, and sampling noise
is seldom what limits a result. The doubts that remain are about the design: how the
treatment was assigned, whether it was assigned in clusters, how much bias the
specification carries, and what population the estimate describes. A session has tools for
each of these. They run on the session's demeaned data like any model, so they scale the
same way.

| Question | Tool | Cost |
|---|---|---|
| Was the treatment assigned in clusters? | [`cluster_diagnostic`](#clustered-assignment) | one group-by pass |
| Is the estimate larger than reassigning the treatment would give by chance? | [`permute`](#randomization-inference) | one demeaning per batch of draws |
| How large is the bias in estimates that should be zero? | [`placebo`, `calibrate`](#negative-controls-and-calibration) | one demeaning per batch of shifts; one model for control outcomes |
| What is the variance when the uncertainty comes from assignment, not sampling? | [`vcov="causal_sample"`, `"causal"`, `"descriptive"`](#design-based-standard-errors) | one pass |
| Should I cluster, when assignment is partly clustered? | [`vcov="CCV"`](#causal-cluster-variance-ccv) | one group-by pass on top of hetero and CRV1 |

The examples use [Parsons et al. (2011)](https://doi.org/10.1257/aer.101.4.1410) ("Strike
Three"): 1.84 million called pitches, with called strikes regressed on `upm` (umpire and
pitcher are the same race) and pitcher, umpire and batter FEs. Race varies across the 102
umpires, so umpires are the unit of assignment.

## Clustered assignment

Whether to cluster has two parts (Abadie, Athey, Imbens and Wooldridge 2023, QJE 138(1)):
whether clusters were sampled, which the data cannot tell you, and whether the treatment
was assigned by cluster, which they can. `cluster_diagnostic` reports the second:

```python
s.cluster_diagnostic("upm", ["umpire", "pitcher", "batter", "umpire^pitcher"])
```

For each grouping it reports:

- the number of clusters;
- how many clusters contain more than one treatment value, and the share of rows in them;
- the between-cluster share of the treatment's variance (the R² of the treatment on
  cluster dummies).

A share of 1 with no cluster varying means fully clustered assignment. Use cluster SEs:
CCV can't narrow them. A small share with most clusters varying means assignment happens
below that level.

For `upm` in Parsons, the between shares are:

| Grouping | Between share |
|---|---|
| umpire | 0.16 |
| pitcher | 0.69 |
| batter | 0.005 |
| umpire^pitcher | 1.00 |

`upm` is fixed within each umpire–pitcher pair, the level at which race is matched. With
`time=`, the same numbers are also reported on (cluster, time) cells. That suits staggered
adoption: the treatment varies within a state, but not within a state-year.

## Randomization inference

`permute` reassigns the treatment in the way the design could have, refits the model, and
compares the observed statistic with the draws:

```python
p = s.permute(m, "d", by="state", time="year", within="region", draws=1000, seed=1)
p.p_value         # {outcome: two-sided randomization p}
```

- **`by=`** is the unit of assignment. Each unit's treatment path moves to another unit
  as a whole. With `time=`, staggered timing is kept. Without `by=`, single rows are
  permuted (each row was randomized on its own); the treated count is split across
  shards exactly.
- **`within=`** restricts shuffling to within strata (blocks, cohorts, regions).
- **`attribute=` and `expression=`** handle a treatment computed from an attribute of the
  unit. In Parsons, `upm` is `ump_race == pitcher_race`. The design randomizes the
  umpire's race, not `upm`, so each draw shuffles race across umpires and recomputes `upm`:

    ```python
    p = s.permute(m, "upm", by="umpire", attribute="ump_race",
                  expression="ump_race == pitcher_race",
                  interactions={"upm_q": "upm * questec"}, test="upm_q")
    ```

- **`interactions=`** names regressors built from the treatment. Each draw recomputes
  them from the placebo treatment, and the whole block is replaced together.
  `test=` picks the term whose statistic is tested; every term's p-value is kept in
  `p.terms`. Interaction terms written with `i()` on the treatment are found
  automatically. A created regressor built on the treatment but not listed is refused.
- **`stat="t"`** (the default) uses the placebo's t statistic under the model's vcov.
  This test stays valid when effects are heterogeneous (Chung and Romano 2013). `stat="coef"`
  needs only cross-products: no SE pass, but it is an exact test only of the sharp null of
  no effect anywhere.

Parsons, Table 4 col. 3 (FEs interacted with QuesTec parks; `upm` and `upm:questec` permuted
together; 1,000 draws on one machine; 14.5 minutes):

```
permutation test: m1, treatment upm = ump_race == pitcher_race, jointly with upm_q, testing upm_q,
  1000 draws of the ump_race of 102 umpire units, statistic t (hetero), seed 20261130
  strike: coef -0.0115839 (analytic se 0.003716); placebo coef mean 2.146e-05, sd 0.00355;
  randomization p = 0.006993
  strike, upm: coef 0.00615333; randomization p = 0.01698
```

The spread of the placebo coefficients (0.00355) is about the size of the robust SE (0.00372).
Reassigning race across 102 umpires adds no uncertainty the robust SE misses.

**Cost.** Draws are demeaned `batch` at a time, and only their statistics are kept.
- A batch of 10 costs about as much as the session's original demeaning; a batch of 50
  costs about 1.5 times as much.
- `stat="t"` adds one SE pass per batch.
- Memory per shard grows with `batch`.
- A draw is reproducible from `seed`, whatever the batch size.

## Negative controls and calibration

A negative control is an estimate whose true effect is zero, so any spread in such
estimates beyond their own SEs is systematic error (Schuemie et al. 2014). `calibrate` fits
that error and carries it into the treatment's estimate:

```python
pl = s.placebo(m, "d", unit="state", time="year", shifts=[-2, -3, -4])   # leads
c = s.calibrate(m, "d", outcomes=["y_pre", "y_unrelated"], placebos=pl)
c.calibrated      # coef, se, p, ci
```

- **`placebo`** shifts each unit's treatment path along `time` and adds the shifted column
  next to the real one. Shift −k is a lead, k periods early. Past the panel's ends, a path
  is held at its end value; the result counts these held values per shift.
- **`calibrate`** collects controls from:
  - `outcomes=`: outcomes the treatment can't affect, fitted in one model;
  - `placebos=`: each shift of a `placebo` result;
  - `controls=`: `(name, coef, se)` estimates made elsewhere.

  It fits bias ~ N(μ, τ²), with each control b_i ~ N(μ, τ² + se_i²).
- **The headline result** keeps the estimate and widens its SE to sqrt(se² + τ²). The
  summary also shows an estimate shifted by −μ; to make that the headline, pass
  `shift=True`. Shifting assumes the treatment carries the controls' average bias.
- **With fewer than 20 controls**, μ and τ are poorly determined. dfeols warns but does
  not refuse.

## Design-based standard errors

With a large sample drawn from a population, or the whole population, sampling uncertainty
may be close to zero. Abadie, Athey, Imbens and Wooldridge (2020, Econometrica 88(1)) treat
the uncertainty as coming from assignment of the causes instead:

```python
m = s.fit("y ~ d + x", vcov=["hetero", "causal_sample", "causal", "descriptive"],
          treatments="d", attributes="region^year", sample_share=0.05)
s.refit(m, vcov="causal", sample_share=0.3)   # reuses treatments and attributes
```

- **`treatments=`** names the causes. Every other regressor and the FEs are fixed
  attributes.
- **`vcov="causal_sample"`** (Theorem 3) is the variance of the effect for the units in the
  sample. It demeans the treatments' scores within the strata of `attributes=` before
  summing them. It is never wider than `hetero` (Lemma 3), and narrower only when the
  attributes explain variation in the treatment effects. Without `attributes=` it equals
  `hetero`.
- **`"causal"`** is ρ · causal_sample + (1 − ρ) · hetero, and **`"descriptive"`** is
  (1 − ρ) · hetero, where ρ = `sample_share=` is the sample's share of the population.
  The data can't reveal ρ, so you supply it. The summary prints the treatment's SE under
  both at ρ = 0, .25, .5, .75 and 1. That range is the most the design-based view can move
  the SE.

**Limits, from the paper:**
- Assignment must be independent across rows. When it is clustered, use CRV1 or CCV.
- `attributes=` should be coarse, for example `region^year` rather than unit. Small strata
  soak up the scores' variance and make the SE too small (a one-row stratum's score
  demeans to zero); dfeols warns about one-row strata.
- The strata should be among the model's own attributes, meaning spanned by its FEs. Other
  strata fall outside the paper, and dfeols warns.
- OLS and unweighted only.

## Causal cluster variance (CCV)

When the treatment is partly assigned by cluster, cluster SEs can be far too wide and
robust SEs too narrow. Eq. 20 of AAIW (2023) blends them for the fixed-effects estimator
with a binary treatment:

```python
m = s.fit("y ~ d", vcov=["CCV", "hetero", "CRV1"], cluster="state",
          treatments="d", cluster_share=0.5)
```

The blend is V = λ · CRV1 + (1 − λ) · hetero, with λ = 1 − q · (mean g)² / mean(g²):

- q is `cluster_share=`, the share of the population's clusters that are in the sample.
  The data can't reveal it.
- g is each cluster's treated share times its control share.

With all clusters sampled and a common assignment rate, CCV is close to hetero. As q falls,
it approaches CRV1. The summary shows λ and the SE at q = 0, .25, .5, .75 and 1:

```
CCV (AAIW 2023, eq. 20): treatment d, cluster st; 30 of 30 clusters have treated and
  control rows; cluster share 0.5, lambda 0.5127 on CRV1
  SE of d (y) by cluster share:
    share            0      0.25       0.5      0.75         1
    lambda           1     0.756     0.513     0.269    0.0254
    CCV         0.1925    0.1695    0.1427    0.1096   0.06051
```

**When dfeols refuses or warns:**
- It refuses a treatment that isn't 0/1, more than one treatment, two-way clustering, and
  a treatment that is constant within every cluster (the estimator is undefined there; use
  `cluster_diagnostic` to see this first).
- The paper covers the cluster's FE alone, with the treatment as the only regressor and no
  weights. Anything else runs, but with a warning that it is outside the paper.

dfeols follows eq. 20 itself. The paper's text right after eq. 20 gives an approximation
that does not match it. At q = 1 with random assignment within clusters, that
approximation gives cluster SEs, where robust ones are right. A simulation of the paper's
setup agrees with eq. 20:

| q | true sd | robust | cluster | CCV (eq. 20) |
|---|---|---|---|---|
| 1 | 0.0103 | 0.0115 | 0.0642 | 0.0115 |
| 0.25 | 0.1142 | 0.0261 | 0.1316 | 0.1156 |

The simulation has 200 clusters of 200 rows and runs 800 repetitions. The q = 0.25 row
has assignment rates that vary across clusters.

## Records

Each variance is stored in the model's estrec record under its own type:

- `HC1` and `CRV1`;
- `causal_sample`, `causal` and `descriptive`;
- `CCV`.

The `ssc` entry of each records the formula and the citation, along with the inputs: the
sample or cluster share, the treatments, the attributes and strata, and λ. Each
permutation, placebo, calibration and cluster diagnostic is saved as JSON in the session
folder; each has a `summary()`.

## References

- Abadie, A., Athey, S., Imbens, G. W. and Wooldridge, J. M. (2020). Sampling-based versus
  design-based uncertainty in regression analysis. *Econometrica* 88(1), 265–296.
- Abadie, A., Athey, S., Imbens, G. W. and Wooldridge, J. M. (2023). When should you adjust
  standard errors for clustering? *Quarterly Journal of Economics* 138(1), 1–35.
- Chung, E. and Romano, J. P. (2013). Exact and asymptotically robust permutation tests.
  *Annals of Statistics* 41(2), 484–507.
- Parsons, C. A., Sulaeman, J., Yates, M. C. and Hamermesh, D. S. (2011). Strike three:
  discrimination, incentives, and evaluation. *American Economic Review* 101(4), 1410–1435.
- Schuemie, M. J., Ryan, P. B., DuMouchel, W., Suchard, M. A. and Madigan, D. (2014).
  Interpreting observational studies: why empirical calibration is needed to correct
  p-values. *Statistics in Medicine* 33(2), 209–218.

API: [`Session`](../reference/sessions.md).
