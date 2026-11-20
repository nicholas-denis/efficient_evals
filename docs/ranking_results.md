# Ranking the models: what the own arm of the history experiment says

Read on 2026-11-20 from `reports/ranking_own.csv`, `reports/ranking_own_gaps.csv` and
`reports/ranking_own_models.csv`, written by `scripts/build_ranking.py` from the saved
replications in `data/replays/models_run_here_own/`. The page `reports/ranking.html` shows the
same numbers interactively. The experiment itself is in
[history_experiment_results.md](history_experiment_results.md); this note asks a different
question of the same runs: **do a method's estimates put the models in their true order?**

## Setup

- **Pool:** the 29 models run here.
- **Splits:** in each of the 10 splits, 10 models are targets and the other 19 are the history
  (the own arm).
- **Shared items:** in every replication the 10 targets are scored on the same items
  (`replay`: one plan per budget and replication, shared by all targets), as a batch of new
  models would be. Each replication therefore gives one estimated ranking of 10 models.
- **Truth:** the true ranking is by the score on the full benchmark.
- **Ties:** 450 pairs per benchmark are compared (45 per split). On GSM8K, 29% of them are
  closer than 0.005 in true score (2.2% exactly tied); on MMLU-Pro, 6% (1.1%).
- **Coverage:** all 83 methods, at every budget they ran. Ranking needs only point estimates,
  so the plug-ins and p-IRT are included like the others.

**Measures.** Each is computed in each replication of a split, averaged over the replications,
then over the 10 splits. Ranges in brackets are 95% intervals from resampling the 10 splits.
For a difference between two methods, the resampling is paired: both methods' values come
from the same resampled splits.

- **tau** (the headline): Kendall's tau over the pairs at least 0.005 apart in true score,
  that is 2 × (share of them in the right order) − 1. A tie in the estimates counts as half
  right, as if broken by a coin; pairs closer than 0.005 are dropped as near-ties.
- **Why not tau-b:** tau-b leaves tied estimates out of its count. The plain mean ties
  often, because its estimates are whole numbers of right answers: on GSM8K, 44% of pairs at
  30 items and 19% at 100. Whoever uses a ranking has to break those ties, so tau-b flatters
  the plain mean. Tau-b is in the files and on the page.
- **Others:** top-1 (the model ranked first is a true best), top 3, regret (true score lost
  by picking the model ranked first), rank shift, the gap told apart 90% of the time, ranking
  efficiency, and the efficiency for a difference between two models. All are defined on the
  page and in the script's docstring.

## 1. The yardstick: the plain mean of a random sample

| Items | GSM8K tau | top-1 | regret | gap told apart 90% | MMLU-Pro tau | top-1 | regret | gap 90% |
|---|---|---|---|---|---|---|---|---|
| 30 | 0.354 | 22% | 0.010 | 0.054 | 0.591 | 43% | 0.018 | 0.085 |
| 80 | 0.558 | 34% | 0.006 | 0.029 | 0.755 | 60% | 0.009 | 0.047 |
| 100 | 0.621 | 39% | 0.005 | 0.024 | 0.799 | 65% | 0.006 | 0.040 |
| 150 | 0.720 | 48% | 0.004 | 0.018 | 0.847 | 71% | 0.004 | 0.031 |

On GSM8K the plain mean tells apart a smaller gap than on MMLU-Pro (0.024 against 0.040 at
100 items): near the ceiling, answers vary less. Yet it ranks worse, because the models are
much closer together. The median gap within a split is 0.012 on GSM8K against 0.047.

## 2. A predictor on a random sample: a better score, the same ranking

Difference in tau from the plain mean, on the same items (paired over splits):

| Random sample + | GSM8K, 30 | GSM8K, 100 | MMLU-Pro, 30 | MMLU-Pro, 100 |
|---|---|---|---|---|
| ridge, corrected | +0.003 [−0.004, +0.010] | +0.012 [+0.004, +0.021] | +0.000 [−0.004, +0.005] | +0.001 [−0.002, +0.003] |
| ridge, plug-in | +0.012 [+0.007, +0.017] | +0.025 [+0.017, +0.033] | +0.014 [+0.010, +0.017] | +0.009 [+0.004, +0.014] |
| p-IRT | −0.048 [−0.119, −0.001] | −0.007 [−0.047, +0.030] | −0.034 [−0.059, −0.008] | −0.009 [−0.028, +0.014] |
| IRT, corrected | −0.056 [−0.101, −0.017] | −0.009 [−0.036, +0.020] | −0.102 [−0.142, −0.055] | −0.036 [−0.050, −0.020] |

- **The gain does not carry over.** For the score of one model, the ridge is worth 1.3 to
  2.3 times the items (the corrected estimate and the plug-in, own history). For the ranking
  it gains at most 0.025 in tau: at 100 items, as much as 0 to 11 more random items. The
  IRT-based predictors, which need a larger history (main analysis, section 3), make the
  ranking worse. Top-1 moves by 0.04 or less, within its noise.
- **A likely reason, supported by one measurement.** The 10 models are scored on the same
  items. Most of the plain mean's error for one model comes from which items were drawn, and
  that part is shared by all 10, so it cancels when two of them are compared: the
  comparison is paired. It is also the part a predictor removes. The measurement agrees:
  for the difference between two models' estimates, the corrected ridge's efficiency is
  0.97 to 1.03, against 1.3 to 2.0 for one model's score. In survey terms, a regression estimator
  reduces the variance of each level, but a common sample has already removed most of the
  variance of the differences.
- **Tau-b puts the ridge rows slightly below the plain mean** (−0.01 to −0.04), for the
  reason given under *Why not tau-b*.
- **BestRand changes nothing** (−0.007 to +0.018).

## 3. Choosing items that separate the models: anchor points rank best, with wrong scores

Anchor points (k-means medoids of the history's score vectors) with the plain mean, compared
with the plain mean of a random sample of the same size:

| | GSM8K, 30 | GSM8K, 100 | MMLU-Pro, 30 | MMLU-Pro, 100 |
|---|---|---|---|---|
| tau, anchor points | 0.766 | 0.869 | 0.701 | 0.877 |
| difference from a random sample | +0.412 [+0.365, +0.457] | +0.247 [+0.154, +0.333] | +0.110 [+0.051, +0.176] | +0.078 [+0.051, +0.109] |
| top-1, anchor points against random | 56% against 22% | 77% against 39% | 62% against 43% | 83% against 65% |
| splits where anchor points rank better | 10 of 10 | 9 of 10 | 9 of 10 | 10 of 10 |

- **More separation per item.** On GSM8K, 30 anchor points rank better than 150 random items
  (tau 0.766 against 0.720; paired difference +0.046 [+0.012, +0.083]). On MMLU-Pro, 30
  anchor points sit between 30 and 80 random items.
- **The worst score estimates of the experiment.** As estimates of a score they are biased
  by −0.24 to −0.31, with efficiency 0.004 to 0.06 (main analysis, section 2).
- **Why both can be true, measured.** The estimates stretch the true scores without
  reordering them: within a split at 100 items, the slope of the estimate on the true score
  is 6.0 on GSM8K and 1.8 on MMLU-Pro, against 1.0 for a random sample. The anchors are mostly hard
  items (main analysis, section 2), and those are the items on which strong models differ. A
  random sample spends most of its items on questions every model answers right, which say
  nothing about the order. In survey terms: for ranking, what counts is the variance of the
  item-score difference between models, and an item everyone gets right has none.
- **A predictor makes anchor points rank worse, or no better.** On GSM8K, gp-IRT costs −0.109
  [−0.167, −0.054] in tau at 30 items and −0.027 [−0.093, +0.042] at 100; on MMLU-Pro,
  −0.074 [−0.128, −0.025] and −0.007 [−0.017, +0.005]. Why was not tested.
- **The efficiency for a difference is misleading here.** It is 0.02 to 0.29 for anchor
  points: a stretched scale makes the differences wrong but keeps their order.

## 4. IRT anchors (tinyBenchmarks)

- **GSM8K:** IRT anchors with the plain mean rank better than a random sample, by +0.172
  [+0.082, +0.259] at 30 items and +0.118 [+0.051, +0.177] at 100. With gp-IRT the gains are
  +0.138 [+0.015, +0.238] and +0.144 [+0.103, +0.182].
- **MMLU-Pro:** no difference in tau (−0.024 to −0.007, every interval includes zero).
  Top-1 is better at 100 items, though: +0.110 [+0.025, +0.204] with the plain mean and +0.130
  [+0.040, +0.220] with gp-IRT.
- **Against anchor points:** with the plain mean, IRT anchors are below them in every cell.

## 5. A seed plus 50 random items, at equal totals

Difference in tau from a random sample of the same total:

| | GSM8K, 80 | GSM8K, 150 | MMLU-Pro, 80 | MMLU-Pro, 150 |
|---|---|---|---|---|
| anchor points + 50, mean | +0.155 [+0.121, +0.193] | +0.098 [+0.043, +0.146] | −0.003 [−0.017, +0.013] | −0.082 [−0.113, −0.055] |
| IRT anchors + 50, mean | +0.063 [+0.030, +0.098] | −0.032 [−0.069, +0.002] | −0.033 [−0.058, −0.010] | −0.104 [−0.126, −0.083] |
| BestRand + 50, mean | −0.003 [−0.017, +0.012] | −0.094 [−0.120, −0.068] | −0.033 [−0.049, −0.020] | −0.105 [−0.117, −0.095] |

- **Mostly worse than all random.** The only clear gains are anchor points + 50 on GSM8K, and
  IRT anchors + 50 at 80 items there.
- **Why the gain shrinks.** The seed-plus-sample estimator gives the seed its true weight,
  30 or 100 items of 1,319 or 1,000, so the stretch that made anchor points rank well is gone.
  What is left is that the seed's part of a difference between two models is known exactly.
  A likely reason for the GSM8K gain, not tested: there the models disagree on few items,
  and many of those are among the anchors. On MMLU-Pro the disagreements are spread over
  many items, and the seed is worth less than 30 more random items.
- **Consistent with the main analysis:** there too, a seed plus 50 lost to all random items
  for the score (section 5).

## 6. What follows

1. **For a ranking, how the items are chosen matters more than the estimator.** Of the 99
   rows that gain more than 0.03 in tau over a random sample of the same size, 67 are anchor
   points, 28 IRT anchors and 4 BestRand; none is a random sample with a predictor.
2. **Score accuracy is a poor guide to ranking accuracy.** Across methods, the efficiency for
   the score and the gain in tau have a rank correlation of 0.24 on GSM8K and 0.53 on
   MMLU-Pro. Among the rows with a score efficiency above 1.2, only 29% gain more than 0.03
   in tau.
3. **One run can serve both aims, with two estimates.** The best ranking came from a biased
   estimate, and the best score from a design-based one. A practical design, not tested as
   such here: anchor points to order the models, and a random sample with the ridge,
   corrected, for each model's score and its interval.
4. **Near the ceiling, random items are wasted on ordering.** On GSM8K, where 82% of items are
   answered right by every model, the plain mean of 150 random items orders models less well
   than 30 anchor points.

## 7. Limits

- **Small pool.** One history arm (own), two benchmarks and 29 models, ranked 10 at a time.
  The 10 splits share models, so the intervals are indicative.
- **Fewer replications for some methods.** Random-sample methods have 100 replications per
  split; the IRT, factor-model and anchor methods have 20.
- **Truth and near-ties.** The true order is that of the full benchmark (1,319 or 1,000
  items). Gaps under 0.005 (about 6 GSM8K or 5 MMLU-Pro questions) are treated as near-ties.
- **Bounds.** The ranking efficiency is bounded by the random samples that were run (30 to
  150 items), so many rows have only a bound.
- **The gap told apart 90% of the time** comes from a one-parameter fit to every pair. The
  page shows the bins it summarises.
- **Untested explanations.** The cancellation of the shared item error is supported by the
  efficiency for a difference. The stretch of the anchor-point scale is measured by the
  slope. Neither was tested further. Why a predictor makes anchor points rank worse, and
  why anchor points + 50 keep a gain on GSM8K, were not tested.
- **No interval for a difference.** Whether two models really differ would need an interval
  for their difference on shared items. The saved results hold one standard error per model,
  not the covariance between models, so it is not here.
