# Inference at large N

With tens of millions of rows, a tiny SE is easy to read as a precise answer. Two facts decide
whether it is one.

- **Precision comes from the units of assignment, not the rows.** With SEs clustered where the
  treatment varies, adding rows within those units barely changes the SE. In the Medicare
  Part D example (in [Negative controls](#negative-controls-and-calibration)), the effect of generic entry is
  −0.790 (SE 0.168) on a 2% sample of prescribers (5.7 million rows) and −0.791 (SE 0.168) on
  all of them (267 million rows). The information is in about 2,000 molecules.
  More rows shrink a clustered SE only down to the floor that the number of units sets.
  Part D is at that floor already at 2%. The synthetic panel below is not, so its SE still falls.
- **Bias from the design does not shrink at all.** On that same panel the placebo leads are
  0.23, 0.33 and 0.46 (t 4.2 to 5.7) at both sizes: a pre-entry gap more than half the size
  of the effect.

**A huge N does not make a well-clustered result over-precise. The risk is in the design, not
the SE.** The doubts that remain are about how the treatment was assigned, whether it was
assigned in clusters, how much bias the specification carries, and what population the
estimate describes. A session has tools for each of these. They run on the session's demeaned
data like any model, so they scale the same way.

## Why the usual SEs are not enough

**Bias does not shrink with N, but the SE does.** An SE falls like 1/√N, while the bias from
a confounder or a misspecified trend stays the same at any N. With enough rows, any bias is
many SEs wide, so "significant" ends up measuring N rather than the effect. In the synthetic
panel used [below](#negative-controls-and-calibration), the true effect is 0.02 and TWFE is
biased upward by 0.0238:

| Rows | TWFE estimate | SE (CRV1) | Bias ÷ SE | 95% CI covers 0.02? |
|---|---|---|---|---|
| 200,000 | 0.032 | 0.0080 | 3.0 | yes, [0.016, 0.048] |
| 2,000,000 | 0.044 | 0.0032 | 7.4 | no, [0.038, 0.051] |
| 8,000,000 | 0.046 | 0.0023 | 10.6 | no, [0.041, 0.050] |

More data makes the same wrong answer more certain. The design's error has to be probed
with estimates you know should be zero (placebo dates, negative controls). They can show
that a bias exists. How much to correct for it depends on assumptions they can't test.

**The sampling question may be empty.** Robust and cluster SEs ask what would happen with
another sample from the same population. Large datasets are often the whole population: every
called pitch in three seasons, every tax return, every claim. Then the uncertainty that
remains comes from how the treatment was assigned, not from which rows were drawn. Abadie,
Athey, Imbens and Wooldridge (2020) give the variance for that case, and it can be much
smaller than the robust one.

**Clustering is decided by the design, not by habit.** Clustering at the coarsest plausible
level is the usual rule. AAIW (2023) show that it is right when clusters were sampled or the
treatment was assigned by cluster, and too conservative otherwise. The second condition can
be checked in the data, and between the two extremes the right variance is a mix of the two.

**A permutation test asks the design's question directly.** Reassigning the treatment the way
the design could have gives the spread of estimates under no effect, without any model of
the errors.

| Question | Tool | Cost |
|---|---|---|
| Was the treatment assigned in clusters? | [`cluster_diagnostic`](#clustered-assignment) | one group-by pass |
| Is the estimate larger than reassigning the treatment would give by chance? | [`permute`](#randomization-inference) | one demeaning per batch of draws |
| How large is the bias in estimates that should be zero? | [`placebo`, `calibrate`](#negative-controls-and-calibration) | one demeaning per batch of shifts; one model for control outcomes |
| What is the variance when the uncertainty comes from assignment, not sampling? | [`vcov="causal_sample"`, `"causal"`, `"descriptive"`](#design-based-standard-errors) | one pass |
| Should I cluster, when assignment is partly clustered? | [`vcov="CCV"`](#causal-cluster-variance-ccv) | one group-by pass on top of hetero and CRV1 |

## The examples

**Parsons et al. (2011)** ("Strike Three", AER 101(4)): 1.84 million called pitches from the
2004–06 seasons, with called strikes regressed on `upm` (umpire and pitcher are the same
race), pitch-situation controls, and pitcher and umpire FEs (Table 3 col. 8). `upm` is
`ump_race == pitcher_race`. Race varies across the 102 umpires, so the umpire is the unit of
assignment. Every example on this data runs in under a minute on one machine, except the
permutation test (14.5 minutes).

**A synthetic panel** where the bias is known, for the negative controls:

- 200 states × 500 people × 20 years = 2 million rows.
- A policy adopted by states at staggered dates (142 adopt), with a true effect of 0.02.
- Early adopters were already on rising trends, so TWFE is biased by 0.0238.
- Thirty negative-control outcomes share the trend, each with its own loading, but the
  policy cannot affect them.

**Generic entry in Medicare Part D**, for negative controls on real data, where the bias is
unknown:

- Prescriber × molecule × year panel, 2013–2024, from CMS's Part D prescriber files.
- Of its 2,602 molecules, 203 get a generic during the panel at staggered dates, 1,798
  never do, and 601 have one throughout.
- `D` is 1 once a generic version of the molecule is on the market (`year >= entry`), and
  the outcome is log cost per claim.
- The examples use a 2% sample of prescribers: 5.7 million rows, with 1,567 molecules in the
  estimation sample.
- TWFE with prescriber × molecule and year FEs, SEs clustered by molecule.

The scripts are `scripts/guide_parsons.py`, `scripts/guide_synth_calibration.py` and
`scripts/calibration_partd.py` in the project folder (not in the package).

## Clustered assignment

Whether to cluster has two parts (AAIW 2023): whether clusters were sampled, which the data
cannot tell you, and whether the treatment was assigned by cluster, which they can.
`cluster_diagnostic` reports the second:

```python
d = s.cluster_diagnostic("upm", ["umpire", "pitcher", "batter", "umpire^pitcher"])
print(d.summary())
```

```
clustered assignment of upm: 1,838,675 rows, mean 0.6857, variance 0.2155 (binary)
  by                             clusters    varying  rows in them  between share
  umpire                              102        102       100.0%         0.1588
  pitcher                           1,175        907        97.2%         0.6870
  batter                            1,851      1,548        99.9%         0.0053
  umpire^pitcher                   44,446          0         0.0%         1.0000
  umpire^pitcher: upm is constant within every cluster (fully clustered assignment at this level or above): cluster SEs; CCV cannot narrow them
```

For each grouping, "varying" counts the clusters with more than one treatment value.
"Between share" is the R² of the treatment on cluster dummies.

- **umpire^pitcher, share 1, none varying:** `upm` is fixed within every umpire–pitcher
  pair, as it must be, since it is a function of the two races. Assignment is fully
  clustered at this level or above.
- **umpire, share 0.16, all 102 varying:** each umpire calls pitches for both matched and
  unmatched pitchers. The umpire's race is assigned as a whole, but `upm` within an umpire
  also depends on the pitcher. That is why the [permutation test](#randomization-inference)
  shuffles race across umpires and recomputes `upm`, rather than shuffling `upm`.
- **pitcher, share 0.69:** 91 of the 102 umpires are white, so `upm` is mostly set by the
  pitcher's race: white pitchers are matched on 92% of their pitches, other pitchers on 3–4%.
- **batter, share 0.005:** `upm` is close to random with respect to batters, so clustering
  by batter is not called for by the assignment.

With `time=`, the same numbers are also reported on (cluster, time) cells. That suits
staggered adoption, where the treatment varies within a state but not within a state-year.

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
  unit. In Parsons, the design randomizes the umpire's race, not `upm`, so each draw
  shuffles race across umpires and recomputes `upm`:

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
- **IV models** (`y ~ x | d ~ z`): permute an excluded instrument, as when the instrument was
  randomized (an encouragement, a lottery). The test is then on the endogenous regressor's
  coefficient by default (Imbens and Rosenbaum 2005); `test=` picks another. An exogenous
  regressor can be permuted too and is tested on its own coefficient. Each draw refits the
  model's estimator (2SLS, LIML, Fuller). The endogenous regressor itself cannot be permuted,
  since its draws would need instruments of their own.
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

**Reading it.** The spread of the placebo coefficients (0.00355) is about the size of the
robust SE (0.00372), and the randomization p (0.007) is close to the analytic one. Reassigning
race across 102 umpires adds no uncertainty the robust SE misses, so the paper's robust SEs
hold up under the design. Had the placebo spread been, say, three times the SE, the robust SE
would have overstated the evidence threefold, and only this test would show it.

**Cost.**
- Draws are demeaned `batch` at a time, and only their statistics are kept. A batch of 10
  costs about as much as the session's original demeaning; a batch of 50 about 1.5 times as
  much.
- `stat="t"` adds one SE pass per batch.
- Memory per shard grows with `batch`.
- A draw is reproducible from `seed`, whatever the batch size.

## Negative controls and calibration

A negative control is an estimate whose true effect is zero, so any spread in such estimates
beyond their own SEs is systematic error (Schuemie et al. 2014). There are two kinds:

- **placebo dates:** the treatment moved earlier in time (leads), which should have no
  effect without anticipation or pre-trends;
- **negative-control outcomes:** outcomes exposed to the same confounding as `y`, but which
  the treatment cannot affect.

`calibrate` fits the systematic error to them and reports what it would mean for the
treatment's estimate. It is a **sensitivity analysis, not a correction**: it says what the
estimate would be *if* it carried the controls' bias, and it cannot say whether it does. The
answer depends on which controls you choose. In the Part D example below, two reasonable
sets give −0.80 and −1.09 for the same estimate of −0.79.


```python
m  = s.fit("y ~ d", vcov="CRV1", cluster="state")
pl = s.placebo(m, "d", unit="unit", time="t", shifts=[-1, -2, -3])   # leads
c  = s.calibrate(m, "d", outcomes=[f"z{k}" for k in range(1, 31)])
c.shifted         # if d carries the controls' average bias: coef, se, p, ci
c.widened         # if the bias only adds spread
```

**Placebo dates.** `placebo` shifts each unit's treatment path along `time` and adds the
shifted column next to the real one. Shift −k is a lead, k periods early. Past the panel's
ends, a path is held at its end value; the result counts these held values per shift. A unit
with a gap in its times has no path value at some shifted times, so it is refused. When the
treatment is a formula in time, as with staggered adoption, pass it as `expression=`. Each
shift is then that formula at time − shift on every row (calendar arithmetic). This is exact
whatever the gaps:

```python
pl = s.placebo(m, "D", unit="generic", time="year", shifts=[-1, -2, -3],
               expression="year >= entry")
```

In an IV model, shift an instrument or an exogenous regressor. Each lead enters the model as
one more exogenous regressor next to the real instrument, so its coefficient is the
reduced-form lead, fitted with the model's own estimator. `estimate=` names the coefficient the
shifts are negative controls for (`Placebo.estimate`). It defaults to the endogenous
regressor when an instrument is shifted; with several endogenous regressors you name one.
Shifting the endogenous regressor is refused.

In the synthetic panel at 8 million rows (200 × 2,000 × 20), all three leads pick up the pre-trend:

```
placebo dates: m1, d shifted along t within 400,000 unit units, added next to d (CRV1)
  y: d 0.0455768 (se 0.002251)
    shift -1: 0.00766819 (se 0.002239, t 3.42); 400,000 unit-times held at the end value
    shift -2: 0.00673426 (se 0.001948, t 3.46); 800,000 unit-times held at the end value
    shift -3: 0.00715737 (se 0.001973, t 3.63); 1,200,000 unit-times held at the end value
```

At 2 million rows only one of the three is significant. Leads are a test that something is
wrong, but they measure the pre-trend, not the bias in the estimate, and three are too few
to calibrate on. The leads are draws on the same rows, so they aren't independent controls
either; `calibrate` takes their covariance into account (below), but three are still too few.

**Calibration.** `calibrate` collects controls from:
- `outcomes=`: outcomes the treatment can't affect, fitted in one model;
- `placebos=`: each shift of a `placebo` result;
- `controls=`: fits from other sessions as `(name, result, coefficient)`, for example
  placebo dates fitted on a subset prepared on its own; or plain `(name, coef, se)` numbers.

It fits the bias as N(μ, τ²), with each control b_i ~ N(μ, τ² + se_i²). Controls are often
draws on the same data, and their errors move together. A one-way clustered session fit
keeps each coefficient's per-cluster scores (`Result.influence()`), and `calibrate` uses them
for the controls' covariance, and for each control's covariance with the treatment's
estimate. This works across sessions and prepared datasets, matched by the cluster's values.
μ's SE then counts near-copies about once, τ is the spread beyond what the shared noise
explains, and the shifted version's SE carries μ's SE and its covariance with the estimate.
Controls given as plain numbers are taken as independent. On the 30 negative-control
outcomes at 2 million rows:

```
negative controls, a sensitivity analysis (Schuemie et al. 2014): m1, d; 30 controls
  as fitted: 0.0444689 (se 0.003195), p = 4.76e-44, 95% CI [0.03821, 0.05073]
  the controls' bias: mu 0.02357 (se 0.00261), tau 0.009591; covariance of 30 of the 30 controls from their clusters' scores
  if d carries the controls' bias (minus mu; se adds tau and mu's se): 0.0209014 (se 0.0101), p = 0.0385, 95% CI [0.001102, 0.0407]
  if the bias only adds spread (widened by tau): 0.0444689 (se 0.01011), p = 1.09e-05, 95% CI [0.02466, 0.06428]
  caveat: these assume the controls share the estimate's bias, which the data can't test
  note: the controls are biased on average (mu / se = 9.02); the widened version ignores that bias
```

**Reading it.** This panel was built so that every assumption holds: the 30 outcomes are
distinct, and each shares the confounding trend. The true bias is 0.0238, and the controls
estimate it as μ = 0.0236. The shifted version subtracts μ and widens the SE by τ and by
μ's own SE, giving 0.021 against a true effect of 0.02, with an interval that covers it.
The widened-only version keeps 0.044 and still excludes 0.02, because adding spread cannot
absorb a bias that has a consistent sign.

The same calibration across sizes:

| Rows | As fitted, 95% CI | Shifted by μ | Widened only |
|---|---|---|---|
| 200,000 | [0.016, 0.048] | [−0.021, 0.034] ✓ | [0.005, 0.059] ✓ |
| 2,000,000 | [0.038, 0.051] ✗ | [0.001, 0.041] ✓ | [0.025, 0.064] ✗ |
| 8,000,000 | [0.041, 0.050] ✗ | [0.003, 0.041] ✓ | [0.027, 0.065] ✗ |

The shifted SE stays near 0.01 from 2 to 8 million rows: once N is large, τ, not sampling,
sets the precision. Real data rarely give controls this good, and the next example shows
what happens when they aren't.

**Choices and limits.**
- **Shifting** assumes the treatment carries the controls' average bias. The data can't test
  this. Here it holds by construction (the treatment's loading is the controls' mean). In
  real data, controls built without the treated units' selection show no bias, and controls
  built from the treated units' own past assume their trend would have continued. Widening
  alone is right only when the controls' biases centre on zero; the summary flags a clearly
  nonzero μ. `shift=False` lists the widened version first.
- **Pass controls as fits, not numbers, when you can.** Placebo dates, borrowed dates and
  leads are draws on the same data, and draws on the same units can be near-copies: 40 of
  them may know as much as one. From their per-cluster scores `calibrate` sees this; from
  `(name, coef, se)` numbers it can't, and takes them as independent. It then says so, and
  warns when they vary less than their own SEs. Scores are kept for one-way clustered
  session fits, IV included; two-way clustered and hetero fits give numbers only.
- **Controls must share the outcome's scale and its confounding.** In Parsons, the only
  candidates are the pitch situation before the call (`top`, `score_adv`, `inning`). They are
  balance checks on different scales, not negative controls for strike calls: calibrating on
  them gives τ = 0.044, 23 times the SE, which says nothing about bias in strike calls.
  Real data need outcomes of the same kind as `y`: other rates, other years' outcomes, or
  outcomes measured before the treatment could act.
- **With fewer than 20 controls**, μ and τ are poorly determined. dfeols warns but does
  not refuse. μ's SE is carried into the shifted SE; τ's own uncertainty is not.

### On real data: generic entry

On the Part D panel the true effect is unknown, so this example cannot show which answer is
right. It shows what the tools report, how to read them when they disagree, and why
calibration can't settle it. TWFE gives D = −0.790 (SE 0.168): costs per claim fall by more than half once a
generic is available.

**Placebo dates.** Many molecules are missing some years in a 2% sample of prescribers, so
the leads use `expression=`:

```
placebo dates: S1, D = year >= entry_or_never at year - shift, added next to D (CRV1)
  log_cost_per_claim: D -0.7895 (se 0.1685)
    shift -1: 0.231435 (se 0.05487, t 4.22)
    shift -2: 0.33299 (se 0.06307, t 5.28)
    shift -3: 0.458801 (se 0.08174, t 5.61)
  note: placebo dates differ from zero (largest |t| 5.61): the estimate
  likely carries bias that more rows will not remove. With staggered adoption, TWFE's
  leads can also come from comparisons with already-treated units: fit dfeols.did2s
  with event-time terms (its first stage uses untreated rows only). Leads that remain
  there point to a pre-trend.
```

All three leads are large. Each lead is a step at entry − k, so a positive lead means costs
in the years just before entry are higher than earlier, compared with molecules that don't
get a generic then. Molecules that get a generic were already on a rising path before it
arrived, so the TWFE estimate is biased by that difference.

**Borrowed dates as controls.** The panel has no outcome that generic entry cannot affect.
Days' supply and fills per claim can both shift when a generic arrives (for example, through
switches to 90-day fills). The controls are placebo entries instead, on molecules that never
get a generic:

- Each of 40 draws gives every never-generic molecule a fake entry year.
- The fake year is set by drawing an age at entry from the real entries (entry year minus
  first year), so the fake dates follow the same molecule lifecycle.
- Each draw is fitted on the never-generic molecules alone, where the true effect is zero.

Each draw is a fit in a session on the never-generic molecules, and the 40 fits go to
`calibrate(controls=...)`:

```python
fits = [(f"B{j}", sb.fit(f"y ~ F{j}", vcov="CRV1", cluster="generic"), f"F{j}") for j in range(1, 41)]
c = s.calibrate(m, "D", controls=fits)
```

```
negative controls, a sensitivity analysis (Schuemie et al. 2014): S1, D; 40 controls
  as fitted: -0.7895 (se 0.1685), p = 2.78e-06, 95% CI [-1.12, -0.4593]
  the controls' bias: mu 0.01236 (se 0.0103), tau 0.01571; covariance of 40 of the 40 controls from their clusters' scores
  if D carries the controls' bias (minus mu; se adds tau and mu's se): -0.80186 (se 0.1694), p = 2.22e-06, 95% CI [-1.134, -0.4698]
  if the bias only adds spread (widened by tau): -0.7895 (se 0.1692), p = 3.07e-06, 95% CI [-1.121, -0.4579]
  caveat: these assume the controls share the estimate's bias, which the data can't test
```

The borrowed dates find a small bias (μ = 0.012, under a tenth of the SE) and little spread
beyond their SEs (τ = 0.016). The leads say the bias is large. The borrowed dates miss it
because their molecules lack the selection: they never get a generic.

**Pre-entry dates as controls: fake entries before the real one.** These controls use the molecules that do get a
generic, but only their years before it arrives, so no generic is present and the true effect
is still zero:

- Each molecule's rows are cut at its real entry year; the never-generic molecules stay in as
  comparisons, as in the real fit.
- Each of 40 draws gives every such molecule a fake entry year, drawn uniformly from its
  second year to the year before real entry (172 of the 203 have the two years this needs).

```
negative controls, a sensitivity analysis (Schuemie et al. 2014): S1, D; 40 controls
  as fitted: -0.7895 (se 0.1685), p = 2.78e-06, 95% CI [-1.12, -0.4593]
  the controls' bias: mu 0.2981 (se 0.0448), tau 0.005248; covariance of 40 of the 40 controls from their clusters' scores
  if D carries the controls' bias (minus mu; se adds tau and mu's se): -1.08763 (se 0.1745), p = 4.58e-10, 95% CI [-1.43, -0.7456]
  if the bias only adds spread (widened by tau): -0.7895 (se 0.1685), p = 2.81e-06, 95% CI [-1.12, -0.4592]
  caveat: these assume the controls share the estimate's bias, which the data can't test
  note: the controls are biased on average (mu / se = 6.65); the widened version ignores that bias
```

- **The pre-entry dates find the pre-trend.** A fake entry before the real one gives +0.30 every time.
  These fits have no rows after a real entry, so TWFE's comparisons with already-treated molecules
  can't produce this: the rise before entry is real.
- **Shifting by it makes the drop larger**, −1.09 instead of −0.79. That holds only if costs
  would have kept rising after entry without the generic. If the rise is pricing ahead of
  patent expiry that would have stopped anyway, the shift over-corrects.
- **The 40 draws are near-copies.** They come from the same molecules' years, so their
  estimates vary by 0.014 while each has an SE of 0.047. From the fits' scores `calibrate`
  sees this: μ's SE is 0.045, about one draw's SE, so 40 draws here know about as much as one.
  Passed as `(name, coef, se)` numbers instead, they would be taken as independent, giving
  μ's SE 0.007 and a warning that they vary less than their SEs.

**The controls decide the answer.** The same estimate, −0.79, becomes −0.80 with the borrowed dates and
−1.09 with the pre-entry dates. Each set of controls embodies an assumption about what would have happened without
entry, and the data can't choose between them. Read calibration as a range of what the
assumptions imply, not as a corrected estimate.

**Randomization by molecule.** `permute` shuffles entry years among the molecules that get a
generic and those that never do, and recomputes `D`. It shuffles across the whole pool, then
again within groups of similar molecules (`within=`): by first year in the data, and by
thirds of first-year spending. 500 draws each:

```python
p = s.permute(m, "D", by="generic", attribute="entry_or_never",
              expression="year >= entry_or_never", within="first_year", draws=500)
```

| Shuffled within | Randomization p | Placebo D: mean | Placebo D: sd |
|---|---|---|---|
| all molecules | 0.002 | −0.092 | 0.19 |
| first year | 0.002 | −0.112 | 0.16 |
| first-year spending third | 0.004 | −0.101 | 0.17 |

- **The test rejects.** The observed t is beyond all but at most one of 500 draws.
- **The placebo spread (0.16–0.19) is close to the clustered SE (0.168).** Clustering by
  molecule captures the assignment.
- **The draws centre near −0.1, not zero.** The real post-entry drop is still in the data:
  when the dates are shuffled, part of it lines up with the placebo dates. A randomization
  test centres on zero only under its null of no effect.
- **The strata barely matter.** Selection on first year or size does not show up here.

**The full panel.** The same steps on every prescriber (267 million rows in the estimation
sample, on OSCER) give the same picture:

| | 2% sample | Full panel |
|---|---|---|
| D (SE) | −0.790 (0.168) | −0.791 (0.168) |
| Leads −1 / −2 / −3 | 0.231 / 0.333 / 0.459 | 0.234 / 0.334 / 0.461 |
| Borrowed dates' μ | 0.012 | 0.012 |
| D shifted by the borrowed dates' μ | −0.802 | −0.803 |
| Randomization p: all / first year / spending | 0.002 / 0.002 / 0.004 | 0.004 / 0.002 / 0.002 |
| Placebo D, mean (sd): all molecules | −0.092 (0.19) | −0.077 (0.21) |

Fifty times the rows changes no estimate or SE by more than 0.003 (OSCER job 36576724). With
SEs clustered by molecule, the information is in the molecules, not the prescribers: the large
N did not make the result over-precise. It did not make it less biased either. The leads are
the same size on both samples, so the risk is in the design, not the SE.

**What to do when the leads fail.** Nonzero leads in TWFE have two possible sources, and the
tools on this page cannot tell them apart:

- **A pre-trend:** the molecules that get generics differ from the others (older drugs,
  heavily prescribed ones), and their costs were already moving.
- **TWFE's comparisons under staggered timing:** molecules that got generics earlier serve as
  controls for later ones. If costs keep falling for years after entry, those comparisons
  produce leads even without a pre-trend.

[`dfeols.did2s`](did2s.md) separates them. Its first stage estimates the unit and year effects
on untreated rows only, so already-treated molecules never act as controls. Fit it with
event-time terms (`second_stage="~ i(rel_year, ref=-1)"`) and read its leads: if they shrink,
the TWFE leads came from the comparisons; if they stay, the bias is a pre-trend, and the
estimate needs a design that addresses selection. `placebo` prints this advice whenever a
lead's |t| is 1.96 or more.

**Reading it together.** A large `n` is not the issue in this design: with SEs clustered
by molecule, precision is set by the 1,567 molecules, not the 5.7 million rows. Every check
is consistent with a large drop in cost per claim at entry, but the leads and the pre-entry dates show a
pre-entry rise that biases it.

- Borrowed dates reproduce the timing of entry, not the selection of which molecules
  get generics (those whose patents expire, often the most prescribed).
- Shuffling entry dates removes selection by construction.
- The leads and the pre-entry dates look at the molecules that actually get generics, and both show the
  pre-trend.

When a placebo test fails, trust it. Calibration can show what different assumptions imply
(here −0.80 to −1.09), but not which one holds. The response is a better design: check the
leads with `did2s`, and compare molecules that all get generics, or model the pre-entry path.

### What each check can and can't see

Each check looks at one kind of evidence, so each misses some problems. Synthetic panels that
each build in one known problem show the pattern:

| Problem in the design | Seen by | Missed by |
|---|---|---|
| A pre-trend that continues after entry | leads; pre-entry dates (fake entries before the real one); control outcomes that share the trend | borrowed dates (fake entries on never-treated units); `did2s`, which removes the timing problem, not the trend |
| A pre-trend that stops at entry | the same checks as above, with the same answers | nothing before entry can tell it from the trend that continues |
| A shock at entry (a concurrent policy) | only control outcomes the same shock hits | leads, `did2s`'s leads, borrowed dates, pre-entry dates: before entry nothing has happened yet |
| Effects that grow after entry, with staggered timing | TWFE's leads (from comparisons with already-treated units); `did2s` fits it | every control set: the bias is in the estimator, not the data |
| SEs not clustered at the level of assignment | SEs clustered where the treatment varies; [`cluster_diagnostic`](#clustered-assignment) says where that is | every check on bias: the estimate is fine, its SE is too small |

How to use this:

- **Run the leads first, and read a failure as real.** They fire when there is a pre-trend, but
  several leads at 5% fire now and then with none, and a pre-trend that matters can pass them.
  Passing proves little. With staggered timing, refit with `did2s` event-time terms before
  calling it a pre-trend.
- **Calibration corrects only the bias its controls share.** Choose controls that carry the
  treated units' selection: their own pre-entry years, or outcomes exposed to the same
  confounding. Controls built without that selection (borrowed dates) can only show there is no bias
  they share.
- **The shift answers "what if the bias continued as before entry".** Before entry, a trend
  that stops at entry and one that keeps going look the same, so every pre-entry check gives
  the same answer for both, and the shift can be right for at most one of them. Report it as
  that assumption, next to the unshifted estimate.
- **Pass controls as fits.** Draws on the same rows (placebo dates, leads, borrowed dates) are
  near-copies; from their per-cluster scores `calibrate` counts them about once, and the
  shifted interval then has the right width. As plain numbers they look far more precise
  than they are.
- **Some problems no data check finds.** A shock at entry or an effect path TWFE can't fit
  leaves no trace in the pre-entry data or the borrowed dates. Ruling them out is an argument
  about the design.
- **More rows don't change any of this.** Clustered at the level of assignment, the SE stays
  right at any N; more rows only remove the noise that hid a bias. Heteroskedasticity-robust
  SEs ignore the clustering and become over-precise as N grows.

## Design-based standard errors

When the sample is a large share of the population, or the whole of it, sampling uncertainty
is close to zero. Abadie, Athey, Imbens and Wooldridge (2020, Econometrica 88(1)) treat the
uncertainty as coming from assignment of the causes instead:

```python
m = s.fit("strike ~ upm + i(count) + i(inning) + top + score_adv",
          vcov=["hetero", "CRV1", "causal_sample", "causal", "descriptive"],
          cluster="umpire", treatments="upm", attributes="pitcher_race", sample_share=1.0)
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

On Parsons (`upm` coefficient 0.00206, hetero SE 0.001792, CRV1 by umpire 0.001992):

```
Design-based (AAIW 2020): treatments upm; attributes pitcher_race, 3 strata; sample share 1
  only the treatments' entries are design-based; the others are as computed
  SE of upm (strike) by sample share:
    share                 0      0.25       0.5      0.75         1
    causal         0.001792  0.001792  0.001792  0.001792  0.001792
    descriptive    0.001792  0.001552  0.001267 0.0008959         0
```

**Reading it.**
- **causal_sample equals hetero** to 9 digits with pitcher-race strata, and within 0.1%
  with 1,175 pitcher or 102 umpire strata. Demeaning within strata narrows the SE only by
  the variation of the effect across strata, and here the effect of `upm` is too small
  relative to the noise in a 0/1 outcome for that to matter. So the causal SE is the robust
  SE at every ρ.
- **descriptive falls to zero at ρ = 1.** If the question is how strike rates differed
  between matched and unmatched pitches in 2004–06, and the data hold all of them, there is
  nothing left to estimate: the difference is a fact about those pitches. If the question
  is causal (would changing the umpire's race change the call?), the causal row applies,
  and it does not shrink.
- **The choice of ρ is the decision.** Treat 2004–06 as a sample from many seasons (ρ near
  0) and every row agrees with hetero.

**Limits, from the paper:**
- Assignment must be independent across rows. When it is clustered, use CRV1 or CCV.
- `attributes=` should be coarse, for example `region^year` rather than unit. Small strata
  soak up the scores' variance and make the SE too small (a one-row stratum's score
  demeans to zero); dfeols warns about one-row strata.
- The strata should be among the model's own attributes, meaning spanned by its FEs (an FE's
  own column, as `attributes="pitcher"`, is). Other strata fall outside the paper, and
  dfeols warns.
- OLS and unweighted only.

## Causal cluster variance (CCV)

When the treatment is partly assigned by cluster, cluster SEs can be far too wide and
robust SEs too narrow. Eq. 20 of AAIW (2023) blends them for the fixed-effects estimator
with a binary treatment:

```python
m = s.fit("strike ~ upm", vcov=["CCV", "hetero", "CRV1"], cluster="umpire",
          treatments="upm", cluster_share=1.0)
```

The blend is V = λ · CRV1 + (1 − λ) · hetero, with λ = 1 − q · (mean g)² / mean(g²):

- q is `cluster_share=`, the share of the population's clusters that are in the sample.
  The data can't reveal it.
- g is each cluster's treated share times its control share.

With all clusters sampled and a common assignment rate, CCV is close to hetero. As q falls,
it approaches CRV1. The summary shows λ and the SE at q = 0, .25, .5, .75 and 1.

On Parsons, in the paper's own setup (the umpire FE alone, `upm` the only regressor), with
q = 1 because the 102 umpires are essentially all MLB umpires of those seasons:

```
CCV (AAIW 2023, eq. 20): treatment upm, cluster umpire; 102 of 102 clusters have treated and control rows; cluster share 1, lambda 0.04707 on CRV1
  only upm's entries have the paper's meaning; the others blend CRV1 and hetero alike
  SE of upm (strike) by cluster share:
    share            0      0.25       0.5      0.75         1
    lambda           1     0.762     0.524     0.285    0.0471
    CCV      0.0007771 0.0007837 0.0007903 0.0007968 0.0008033
```

**Reading it.** Umpires' treated shares are similar enough (mean g² close to (mean g)²) that
at q = 1 almost all weight goes to hetero: λ = 0.047. Here CRV1 by umpire is no wider than
hetero to begin with (0.00078 against 0.00080), so the choice hardly matters. In the full
Table 3 col. 8 model, CRV1 is 11% wider than hetero (0.00199 against 0.00179), and CCV at
q = 1 gives 0.00180, essentially hetero. The same conclusion as the permutation test,
reached differently: clustering by umpire is not needed for `upm`. That model has pitcher
FEs and controls, which fall outside the paper, and dfeols says so:

```
  note: FEs pitcher + umpire: AAIW (2023)'s estimator has the umpire FE alone; outside the paper
  note: regressors besides upm (count::1, ..., top, score_adv): outside the paper
```

**When dfeols refuses or warns:**
- It refuses a treatment that isn't 0/1, more than one treatment, two-way clustering, and
  a treatment that is constant within every cluster (the estimator is undefined there; use
  `cluster_diagnostic` to see this first, as with umpire^pitcher above).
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

## Joint covariance across fits (suest)

Some quantities combine coefficients from fits that cannot share one `stack`: an OLS fit
and the IV fit `lpm_dthazard` runs, say, on overlapping rows. A product a·b, a difference
across fits or a joint test needs the fits' covariance, which neither fit's own V has.
`dfeols.suest` gives it from each fit's per-cluster influence, as Stata's `suest` does for
clustered fits:

```python
kw = dict(cluster="firm", scores=True)
a = dfeols.fit(ds, "y1 ~ d | firm + year", **kw)
b = dfeols.fit(ds, "y2 ~ x | firm + year | d ~ z", **kw)
h = dfeols.lpm_dthazard(ds, "exit ~ d | year", unit="firm", time="year", cluster="firm",
                        scores=True)  # stands for its IV fit; h.ols, h.fd for the others
s = dfeols.suest([a, b, h], labels=["a", "b", "h"], cluster="firm")
s.tidy()
s.nlcom(lambda c: c["a:d"] * c["b:d"])  # delta method
s.lincom({"a:d": 1, "h:d": -1})
s.wald(["a:d", "b:d"])
```

`scores=True` keeps each cluster's influence ψ_g = c^½ B S_g on the coefficients, with
S_g the cluster's score sum, B the bread and c the fit's CRV1 small-sample factor.
It is computed in the residuals + SEs pass, with no extra pass over the data, and
written to `<workdir>/influence.npz`, which `Result.influence()` reads. It holds
G × k numbers per outcome. For OLS, S_g = X̃_g'ê_g and B = (X̃'X̃)⁻¹. For IV, the same
in the fitted regressors' basis, which is the 2SLS sandwich. The FE coefficients are not
needed.

The joint covariance is V[m, n] = Σ_g ψ_m,g ψ_n,g' over the union of the fits'
clusters. A cluster missing from one fit's sample contributes zero there. A derived
`lpm_dthazard` sample keeps its parent's cluster codes, so fits on it and on the data it
came from are matched by code. Fits on otherwise different prepared data are matched by
the cluster's values.

Each diagonal block is that fit's own CRV1 V exactly. An off-diagonal block carries
(c_m c_n)^½. Stata applies one G/(G−1) to every block instead, so its diagonal blocks
differ from the fits' own by the factor (N−1)/(N−K). Tests use t with min over fits of
G_m − 1 degrees of freedom.

The tests (`tests/test_suest.py`) check four things:

- Two OLS fits through `suest` equal the same two equations in one `stack`, to 1e-8 once
  each fit's small-sample factor is taken out.
- An OLS + IV pair equals a numpy sandwich of the influence functions, with the IV on
  fewer clusters and prepared separately.
- The delta-method SE of a product is within Monte Carlo error of a cluster bootstrap:
  0.0415 against 0.0408 at 2,000 draws.
- Treating the two fits as independent gives 0.0588 on the same data.

`suest` needs a one-way cluster and the CRV1 vcov, and the row path, not `cells=True`.
All fits must be clustered on the same variable.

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
- Imbens, G. W. and Rosenbaum, P. R. (2005). Robust, accurate confidence intervals with a weak
  instrument: quarter of birth and education. *Journal of the Royal Statistical Society A*
  168(1), 109–126.
- Parsons, C. A., Sulaeman, J., Yates, M. C. and Hamermesh, D. S. (2011). Strike three:
  discrimination, incentives, and evaluation. *American Economic Review* 101(4), 1410–1435.
- Schuemie, M. J., Ryan, P. B., DuMouchel, W., Suchard, M. A. and Madigan, D. (2014).
  Interpreting observational studies: why empirical calibration is needed to correct
  p-values. *Statistics in Medicine* 33(2), 209–218.

API: [`Session`](../reference/sessions.md).
