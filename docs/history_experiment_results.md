# The history experiment: what the results say

Read on 2026-11-19 from the four summaries `reports/models_run_here_<arm>.csv` and the saved
replications in `data/replays/models_run_here_<arm>/`; the own arm's IRT, factor-model and tiny
rows were added on 2026-11-20, when its last 52 methods had run. The page
`reports/analysis.html` shows the same numbers interactively. The design is in [planned_experiments.md](planned_experiments.md).

The experiment tests methods, not benchmarks. The two benchmarks matter only because they put
the methods in two different situations:

| | Situation A (GSM8K here) | Situation B (MMLU-Pro here) |
|---|---|---|
| True scores of the targets | 0.914 to 0.982, median 0.960: near the ceiling | 0.701 to 0.936, median 0.858 |
| Items | 1,319; 82% answered right by all 29 pool models | 1,000; 44% answered right by all 29 |
| Borrowed history | 4,618 older, weaker systems | 68 systems |

Terms. *Efficiency*: the mean squared error of a plain random sample of the same number of
items, divided by the method's. *Corrected*: the prediction-powered estimate. The code picks
which one: GREG when the predictor is fitted on the observed answers and fits few numbers per
system for them (at least 20 answers per number), the cross-fitted difference estimator when
it fits more, the difference estimator when it is fitted on the seed only, and cross-PPI, with
an assumed interval, for a seed with no random part. *Plug-in*: the observed scores on the
chosen items plus the predictions for all the others, over N; no correction and no interval.
*Borrowed / own / mixed*: the history is the downloaded systems only, 19 of the models run
here only, or both. Every figure is per benchmark, over 10 splits of 10 targets. Ranges in
square brackets are 95% intervals from resampling the 10 splits; a figure given with brackets
is recomputed from the saved replications, so it can differ by 0.01 to 0.03 from the same
figure in a table, which is the summary file's.

## 1. The plain mean of a random sample: the interval matters more than anything else

| Situation, n | MAE | t: coverage, width | Wilson: coverage, width | Exact: coverage, width |
|---|---|---|---|---|
| A, 30 | 0.0276 | 68.1%, 0.096 | 95.3%, 0.159 | 98.8%, 0.169 |
| A, 100 | 0.0148 | 90.7%, 0.069 | 95.5%, 0.077 | 97.8%, 0.082 |
| B, 30 | 0.0496 | 91.0%, 0.240 | 96.2%, 0.238 | 97.8%, 0.262 |
| B, 100 | 0.0263 | 93.8%, 0.132 | 95.2%, 0.130 | 96.6%, 0.137 |

Near the ceiling, 32% of samples of 30 are answered all right; the t and z intervals then have
zero width, and they miss. Where the width is not zero the t interval covers 99.9%. The Wilson
interval holds 95% in every cell; the exact interval is conservative. **For the plain mean of
right/wrong scores, Wilson should be the default interval.**

## 2. Fixed seeds with the plain mean

| Method, n = 100, mixed history | Bias | MAE | Efficiency | Wilson coverage | Wilson width |
|---|---|---|---|---|---|
| A: bestrand | -0.0001 | 0.0148 | 1.01 | 95.6% | 0.077 |
| A: tiny | -0.0413 | 0.0413 | 0.17 | 39.9% | 0.104 |
| A: anchors | -0.0049 | 0.0146 | 1.01 | 94.2% | 0.081 |
| B: bestrand | +0.0003 | 0.0237 | 1.26 | 97.3% | 0.129 |
| B: tiny | -0.0717 | 0.0720 | 0.18 | 41.1% | 0.151 |
| B: anchors | -0.0795 | 0.0797 | 0.14 | 38.3% | 0.151 |

- bestrand behaves like a slightly better random sample: no bias, efficiency 1.0 to 1.4 with
  the borrowed or mixed history and 1.5 to 1.7 with the own history (1.67 [1.59, 1.76] in A).
- tiny and anchors with the unweighted mean are biased downwards, and the bias does not shrink
  with the budget, so efficiency falls as n grows. With the own history of 19 strong models,
  anchors are off by -0.24 to -0.31 and cover 0%, and tiny is off by -0.06 in A (Wilson
  coverage 18% at n = 100) and -0.03 in B (81%). The likely reason: most items are answered
  right by every history model, so the clusters, and their medoids, are almost all hard items.
  These two methods are meant to be used with their own weighted or model-based estimates; the
  plain mean was run as a reference, and it shows why.

## 3. A random sample with a predictor

n = 100. Each cell: efficiency; then coverage and width of the t interval.

| Estimator | A borrowed | A own | A mixed | B borrowed | B own | B mixed |
|---|---|---|---|---|---|---|
| plain mean | 1.00; 90.7%, 0.069 | same | same | 1.01; 93.8%, 0.132 | same | same |
| ridge, corrected | 0.92; 90.9%, 0.071 | 1.80; 92.4%, 0.052 | 1.46; 92.0%, 0.058 | 1.80; 94.4%, 0.099 | 1.93; 94.5%, 0.094 | 1.96; 94.5%, 0.094 |
| curve, corrected | 1.00; 89.9%, 0.068 | 1.76; 79.5%, 0.043 | 1.01; 89.6%, 0.067 | 1.78; 93.4%, 0.097 | 1.96; 92.7%, 0.091 | 1.91; 93.2%, 0.094 |
| IRT, corrected | 0.98; 88.5%, 0.066 | 1.52; 73.4%, 0.040 | 1.37; 81.3%, 0.048 | 1.76; 89.8%, 0.087 | 1.29; 92.2%, 0.107 | 1.99; 93.0%, 0.088 |
| factor, corrected | 0.69; 91.5%, 0.077 | 1.90; 86.0%, 0.048 | 1.42; 90.3%, 0.057 | 1.27; 94.5%, 0.119 | 1.39; 94.3%, 0.109 | 1.47; 94.1%, 0.110 |
| p-IRT | 0.81; 90.2%, 0.070 | 1.61; 93.0%, 0.068 | 1.68; 93.1%, 0.067 | 1.78; 98.8%, 0.132 | 1.41; 97.2%, 0.132 | 2.03; 99.2%, 0.132 |
| ridge, plug-in (no interval) | 0.27; bias -0.026 | 2.11; bias +0.003 | 0.69; bias -0.014 | 1.40; bias -0.017 | 2.26; bias -0.001 | 1.76; bias -0.014 |

MAE at n = 100, mixed history: plain mean 0.0148 (A) and 0.0263 (B); ridge corrected 0.0121 and
0.0186. The bias of every corrected estimator in the table is at most 0.002.

- **In situation B the corrected estimators are worth almost twice the items**, whatever the
  history: ridge 1.78 [1.68, 1.90] borrowed, 1.92 [1.80, 2.04] own, 1.94 [1.82, 2.07] mixed,
  with coverage of 94% and an interval a quarter narrower than the plain mean's. At n = 30 the
  gain is 1.6 to 1.7 with 93% coverage.
- **The history has to contain models like the target.** In situation A the older history
  gives nothing (ridge 0.93 [0.90, 0.95]); 19 recent models give 1.81 [1.69, 1.96]. Adding the
  4,618 older systems to the 19 lowers it to 1.47 [1.38, 1.57], and the focus arm does not
  recover it (1.44).
- **The IRT and factor predictors also need the history to be large; the ridge does not.**
  With the 19 own models in B, the corrected IRT estimate is worth 1.28 [1.14, 1.48], the
  factor model 1.37 [1.25, 1.52] and p-IRT 1.40 [1.23, 1.61], against 1.92 [1.80, 2.04] for
  the ridge on the same history; the IRT estimate gets 1.74 [1.62, 1.87] from the 68 borrowed
  systems and 1.98 [1.87, 2.10] from both. In A, where the borrowed systems are unlike the
  targets, the 19 recent models still beat the 4,618 older ones with every predictor (IRT 1.53
  [1.27, 1.82] against 0.98; factor 1.91 [1.78, 2.05] against 0.69; p-IRT 1.62 [1.39, 1.87]
  against 0.81).
- **The correction is cheap insurance.** The plug-in is sometimes the most accurate row (2.1 to
  2.3 with the own history) and sometimes far worse than no predictor (0.27). It has no
  interval, and nothing in a single run says which case one is in. The corrected estimate
  keeps its bias at 0.002 or less.
- **p-IRT and gp-IRT** are as accurate as the corrected estimators when the history fits (1.7
  to 2.0), but their interval is the plain sample's: it does not get narrower, and in B it
  covers 97% to 99%. Their bias in A is between -0.006 and +0.009.
- **Near the ceiling the t interval of a corrected estimator fails the same way as the plain
  mean's.** An all-right sample makes the predictor predict all right, every residual is zero
  and so is the width (32% of samples at n = 30, coverage 68%). There is no Wilson interval for
  a corrected estimate. With the own history the curve, IRT and factor predictors are worse
  (t coverage 79%, 73% and 86% at n = 100; 65%, 62% and 53% at n = 30), and not through zero
  widths, which are at most 3% of their samples: the variance estimate is too small. Why was
  not tested. At n = 100 the curve and IRT estimates are GREG, with the predictor fitted on
  the same answers it corrects; but at n = 30 they are cross-fitted, as the factor model
  always is, and they under-cover there too, so fitting in-sample is not the whole story.
  Very skewed residuals are the other candidate. On the same samples at n = 100 the ridge
  (cross-fitted) covers 92% and p-IRT 93%.

## 4. Fixed seeds with a predictor, no random part

These are the most accurate point estimates of the experiment: tiny with p-IRT 2.68 [2.47,
2.98] in A (mixed, n = 100, MAE 0.0090, coverage 99.7%, width 0.074), anchors with gp-IRT 3.52
[3.36, 3.69] in B (mixed, n = 100, MAE 0.0137, coverage 100%, width 0.226). With the own
history, tiny does best in A: 3.15 [2.35, 3.91] with gp-IRT and 2.90 [2.06, 3.81] with p-IRT
(n = 100, MAE 0.008, coverage 99.8%, width 0.082). Three cautions:

- the interval is assumed, not design-based, and its coverage runs from 60% to 100%; in B it
  is far too wide (0.226 against 0.132 for the plain mean);
- the gain depends on the history: tiny with p-IRT falls to 1.44 [1.19, 1.69] with the
  borrowed history in A, and anchors with gp-IRT to 0.28; with the 19 own models in B, tiny
  with p-IRT gives 1.46 [1.21, 1.86] and anchors with gp-IRT 0.71 [0.47, 1.21], with an
  interval of width 0.51;
- these rows rest on 20 item draws per split, and with the own history they vary a lot from
  split to split, hence the wide intervals on their efficiency.

## 5. A seed plus 50 random items

At equal totals, the same number of items all drawn at random does better with every
corrected estimator, in every history and both situations, with one exception: anchors in A
with the own history. Of 378 comparisons (seed + 50 against all random at 80 and 150 items,
same predictor and estimator), the seed wins 14: 13 of them are that case, the other is tiny
+ 50 with the curve fitted on the seed, also own and A (1.39 against 1.33).

| Total items, mixed history | Method | MAE | Efficiency | t coverage | Width |
|---|---|---|---|---|---|
| B, 80 | random sample, ridge corrected | 0.0214 | 1.87 [1.77, 1.96] | 93.9% | 0.107 |
| B, 80 | bestrand 30 + 50 random, ridge corrected | 0.0263 | 1.24 [1.16, 1.31] | 93.9% | 0.133 |
| B, 80 | bestrand 30 + 50 random, mean | 0.0372 | 0.65 | 93.9% | 0.185 |
| B, 150 | random sample, ridge corrected | 0.0149 | 1.95 | 94.6% | 0.074 |
| B, 150 | bestrand 100 + 50 random, ridge corrected | 0.0245 | 0.71 | 93.9% | 0.122 |
| A, 150 | random sample, ridge corrected | 0.0092 | 1.62 | 92.1% | 0.044 |
| A, 150 | bestrand 100 + 50 random, ridge corrected | 0.0149 | 0.62 | 85.3% | 0.065 |

In a design-based estimate the seed is a stratum taken in full, and all the variance comes
from the 50 random items, so the efficiency against the total is about 50 / total times the
gain of the predictor. The seed only helps through the predictor, and a predictor fitted on
the observed answers does as well from a random sample. Fitting the predictor on the seed
alone or on everything observed makes little difference (within 0.1 of efficiency).

The exception does not change the advice. There, anchors + 50 random is about as efficient as
all random, or a little more (ratio 0.99 to 1.29; 1.13 [1.02, 1.25] with the ridge at 80
items, 1.29 [1.07, 1.56] with the curve fitted on the seed), but its t interval covers only
33% to 83%, against 73% to 92% for all random. A likely reason, not tested: the anchors are
almost all hard items (section 2), so the 50 random items come from items nearly every
target answers right, and their residuals understate the variance. With the plug-in, which
has no interval, the two are about equal (median ratio 1.01).

## 6. What follows

1. Default for a new run: a simple random sample, the score-vector regression (ridge) as
   predictor, the corrected estimate, and a history that includes recent models. The ridge
   holds up with a history of 19 models; the IRT and factor predictors do not.
2. Report the Wilson interval of the plain mean beside it whenever the sample is small or the
   system is near the ceiling: the corrected estimate has no interval that survives an
   all-right sample. This is the open gap.
3. Do not spend part of the budget on a fixed seed if a design-based interval is wanted.
4. A fixed seed with an IRT estimate is the most accurate point estimate when the history is
   like the target and not too small (3.15 with 19 recent models in A, but 1.46 to 1.63 with
   19 in B), and it has no dependable interval.

## 7. Limits of this reading

- Two benchmarks and 29 models; the ten splits share models, so the intervals on efficiency
  are indicative.
- The own arm first ran 31 of its 83 methods: the IRT, p-IRT, gp-IRT, tiny and factor-model
  methods were left out by a judgement that 19 history models are too few to fit them, not by
  a limit of the code, and against the plan. The other 52 ran on 2026-11-20 and are in the
  sections above.
- Section 5 first said that all random wins at equal totals in every history. That had been
  checked on the bestrand rows only, and it was already wrong for anchors + 50 with the ridge
  and the curve in the own arm in A, which were among the 31 first run. The section now gives
  the exception.
- Differences in efficiency of about 0.1 are within noise.
- The explanations given for anchors with the own history, for the intervals of the curve,
  IRT and factor predictors, and for the anchors + 50 exception fit the data but were not
  tested directly.

## 8. The smallest error and width with the coverage held

Added on 2026-11-20. Own history, 100 items. A method passes if its 95% interval covers at
least 93% on both benchmarks; passing methods are ranked by the geometric mean of two ratios
to the plain mean of a random sample: MAE (against its MAE) and width (against its t-interval
width), each averaged geometrically over the two benchmarks. One interval per method: its best.

| Rank | Method | Interval | MAE GSM8K / MMLU-Pro | Coverage | Width | Lowest coverage, mixed or borrowed history |
|---|---|---|---|---|---|---|
| 1 | BestRand + ridge, corrected (cross-PPI) | z, assumed | 0.0101 / 0.0186 | 95.6% / 94.4% | 0.052 / 0.092 | 90.9% |
| 2 | IRT anchors + curve, corrected (cross-PPI) | z, assumed | 0.0081 / 0.0186 | 98.8% / 95.5% | 0.064 / 0.098 | 96.4% |
| 3 | IRT anchors + ridge, corrected (cross-PPI) | z, assumed | 0.0118 / 0.0190 | 98.5% / 96.0% | 0.063 / 0.098 | 96.5% |
| 4 | IRT anchors + IRT, corrected (cross-PPI) | z, assumed | 0.0102 / 0.0225 | 98.6% / 96.0% | 0.068 / 0.117 | 97.5% |
| 5 | IRT anchors + gp-IRT | t, assumed | 0.0080 / 0.0197 | 99.9% / 99.2% | 0.082 / 0.148 | 95.3% |
| ref. | Random sample, mean | Wilson, design | 0.0148 / 0.0263 | 95.5% / 95.2% | 0.077 / 0.130 | 95.2% |
| ref. | Random sample + ridge, corrected | t, design | 0.0108 / 0.0187 | 92.4% / 94.5% | 0.052 / 0.094 | fails on GSM8K |

- **All five have assumed intervals.** Each is a fixed seed with no random part. Of the
  design-based intervals at 100 items, only the plain mean's Wilson interval passes. The
  random sample with the ridge is as accurate and as narrow as rank 1, but its t interval
  covers 92.4% on GSM8K (the near-ceiling problem of section 3).
- **Rank 1 does not hold its coverage under other histories** (90.9% on GSM8K, borrowed
  history). Ranks 2 to 5 cover 95% or more everywhere, but ranks 2 to 4 are 3 to 4 points
  above 95% on GSM8K, and rank 5 covers 99% at about 1.15 times the width of the random sample.
- **These rows rest on 20 item draws per split,** against 100 for the random-sample rows.
- **Other sizes.** At 30 items, IRT anchors + curve again passes with the lowest error
  (0.0159 / 0.0346, coverage 97.8% / 94.3%). At 150 items, the random sample with p-IRT or
  gp-IRT does (0.0086 / 0.0165, coverage 94.8% / 98.1%).

