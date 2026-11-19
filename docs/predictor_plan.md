# Predictors: what is built, what to add, and how they will be used

Written 2026-11-18; revised the same day after the interface was built. A predictor estimates
a system's score on every item of a benchmark. It is the input to the prediction-powered
family of estimators (PPI, PPI++, GREG-type), which come next and are not built.

## 1. The interface (built)

```text
Predictor.fit(frame, history)                -> FittedPredictor     once per history
FittedPredictor.predict(positions, scores)   -> predictions [system, N items], each in [0, 1]
FittedPredictor.adaptive                     -> does it use the system's own scores?
```

- `positions`, `scores`: the items the predictor may look at for this system, and its scores
  on them. In two-stage terms, the first-stage sample.
- The predictions cover every item, the observed ones included; for those it returns the
  model's fitted value, not the observed score.
- Code: `src/efficient_evals/predict/`. In a config: `{kind: factor_model, rank: 16}`
  through `build_predictor`. Tests: `tests/test_predict.py`.

## 2. Predictors built

| Predictor | Kind | What it learns from the history | What it fits to the system | Source |
|---|---|---|---|---|
| `ItemMean` | `item_mean` | each item's mean score | nothing | baseline |
| `IRTPredictor` | `irt` | item discriminations and difficulties (py-irt) | its ability, by maximum likelihood | tinyBenchmarks; the prediction inside p-IRT and gp-IRT |
| `ScoreVectorRegression` | `score_vector_regression` | nothing ahead of time: each item is described by the history systems' scores on it | a ridge regression of its observed scores on those vectors | Zhang, Dorner, Hardt (NeurIPS 2025), their "AIPW" predictor |
| `FactorModel` | `factor_model` | a vector per item and per history system, P = sigmoid(u·v), fitted by AdamW | its vector, from a Gaussian prior (the history systems' vectors) and its answers | Wu, Nair, Candes (arXiv 2601.20251) |
| `DifficultyCurve` | `difficulty_curve` | each item's easiness (log-odds of its mean score) | a level and a slope | section 9.1 |
| `LogisticScoreVectorRegression` | `logistic_score_vector_regression` | each item described by the history systems' scores on it | a penalised logistic regression (l2, l1 or elastic net), strength by cross-validation | section 9.2 |
| `SelectedSources` | `selected_sources` | the same, over every benchmark of a suite | the history systems that predict it, selected on its results on other benchmarks | section 9.3 |

p-IRT and gp-IRT are estimators, not predictors: each is a rule for turning the IRT predictor's
output into a benchmark score. `imputed_score(predictions, positions, scores)` reproduces the
p-IRT estimate exactly from the IRT predictor (tested).

Notes on the two new ones:

- **Score-vector regression** is the item-level model described for this project: the
  representation of an item is the vector of M history systems' scores on it, and the model is
  fitted on the items the new system has been run on. `alpha` is the ridge penalty (10 in the
  paper), `sources` limits M, and `focus` chooses which history systems.
- **Factor model** follows the paper's code: random start, mean cross-entropy, AdamW with
  weight decay, learning rate 0.01, 2,000 full-batch steps. A new system's vector is updated
  either all at once (`inference: map`, the default; order of answers irrelevant) or one answer
  at a time with a single Newton step each (`inference: sequential`, the paper's update, meant
  for choosing the next question on the fly). The paper chose rank 64 on leaderboard data.

## 3. First measurements, on simulated data only

**One benchmark.** 120 history systems, 40 new systems, 240 items, two ability dimensions; one
random set of observed items per size. "Item-level error" is the mean squared distance between
a prediction and the true chance of a right answer. Not real data, and not a study.

| Predictor | Item-level error, n = 30 | n = 60 | n = 120 |
|---|---|---|---|
| Item mean | 0.037 | 0.037 | 0.037 |
| Difficulty curve | 0.013 | 0.009 | 0.007 |
| IRT with the true item parameters | 0.018 | 0.008 | 0.004 |
| Factor model, rank 3 | 0.010 | 0.009 | 0.008 |
| Factor model, rank 8 | 0.018 | 0.015 | 0.012 |
| Score-vector ridge, alpha 10 | 0.036 | 0.052 | 0.060 |
| Score-vector ridge, alpha 100 | 0.017 | 0.015 | 0.013 |
| Logistic score-vector, l2, strength by cross-validation | 0.027 | 0.021 | 0.013 |
| Logistic score-vector, l1, strength by cross-validation | 0.046 | 0.032 | 0.024 |

**A new benchmark, with nothing run on it.** The same kind of data cut into three benchmarks;
12 systems known on two of them (270 items) and predicted on the third (90 items).

| Predictor | Item-level error | Error of the predicted benchmark score |
|---|---|---|
| Item mean | 0.057 | 0.212 |
| Selected sources | 0.024 | 0.047 |

The lasso kept between 0 and 11 of the 100 history systems per system. For three planted
"twins" (a history system with one answer in ten flipped) it kept exactly the twin's source,
in every resample.

What these say, with the caution that the simulation is a two-dimensional IRT model and so
flatters anything close to it:

- **The difficulty curve is hard to beat.** Two numbers per system get within reach of the
  factor model and of IRT with the true parameters. It is the baseline for everything else.
- **Selecting history systems from one benchmark's sample does not work at these sizes.** With
  30 to 120 observed items the lasso is the weakest adaptive predictor, worse than the item
  mean at n = 30. The ridge version is better but still behind the low-dimensional models.
- **Selecting across benchmarks does work.** With 270 known items elsewhere, the selection
  predicts a benchmark it has never seen at an item-level error of 0.024, and its score to
  within 0.05, before a single item is run.

Two things to carry forward:

1. **The ridge penalty matters.** At the paper's alpha of 10, with 120 history systems as
   features, the fit gets worse as more items are observed, and by n = 60 it is worse than the
   item mean: the number of items approaches the number of features and the fit follows the
   sample. A penalty of 100 fixes it. The penalty has to be chosen, by cross-validation over
   the observed items or from the history.
2. **Right/wrong scores limit what any predictor can do for a difference estimator.** The
   residual y − f on an item cannot be smaller than the coin-flip noise of the answer itself.
   Here the residuals' standard deviation on unseen items was 0.43 for the best predictors
   against 0.47 for the scores themselves, a 15% cut in variance, even with the true model.
   An imputation estimator does not pay this, which is why p-IRT's error is so much lower than
   a random sample's; a difference estimator does, in exchange for a valid interval. How
   predictable single answers are on real benchmarks should be measured before anything else
   (section 6).

## 4. Other predictors worth adding

| Predictor | Idea | Why |
|---|---|---|
| Nearest history systems | find the history systems whose answers on the observed items are most like this system's; average their scores on each item | no model to fit; adapts to the system; a natural check on the others |
| Low-rank regression | the leading components of the items-by-history-systems matrix as item features, then a logistic regression per system | the linear relative of the factor model, with no AdamW fit; also score-vector regression with M reduced to a few dimensions, which removes its over-fitting |
| Logistic score-vector regression | the ridge model with a logistic link | predictions stay in [0, 1] without clipping, and are better calibrated near 0 and 1 |
| Item difficulty curve | a one-feature logistic regression of the system's scores on the item mean | two parameters per system; the cheapest adaptive predictor, and hard to over-fit |
| Stacking | a weighted combination of several predictors, weights from the history | usually at least as good as the best single one |
| Kernel ridge across systems | predict an item from the system's observed scores, trained across history systems (Bowyer et al. predict the benchmark mean this way; per item it is one model per item) | uses the history differently: learns which observed items predict which others. Heavier |
| Item text embeddings | features of the question itself | the only predictor that needs no history of scores; useful for a brand-new benchmark. Outside the current data |

The first three are small. The item difficulty curve is the one to add first: with two
parameters it is the natural low-variance baseline for an adaptive predictor.

## 5. On GREG-type use

Fitting the predictor on the sample and then using it on the same sample is the regression
(GREG) route, as opposed to the difference estimator with predictions fixed in advance.

- **What it buys.** The working model adapts to the system. For a ridge or least-squares fit
  with an intercept, the residuals on the sample sum to zero, so the estimator reduces to the
  mean prediction over all N items: a projection, or imputation, estimator. That is what the
  Zhang et al. code computes.
- **What it costs.** It is not unbiased, only approximately so for large n, and the bias grows
  with the number of fitted parameters relative to n. The residuals on the sample are smaller
  than the errors on new items, so a variance estimate from them is too small. With M history
  systems as auxiliary variables and M of the order of n, both problems are severe unless the
  fit is heavily penalised: the first measurement above is that effect.
- **Which predictors are safe to use this way.** Those with few parameters per system relative
  to n: IRT (D abilities), the factor model (k numbers, and a prior), the difficulty curve
  (2). The usual GREG argument holds for them once n is in the hundreds. The raw score-vector
  regression is the risky one.
- **How to keep a design-based interval with any predictor.** Either the predictor never sees
  the items being corrected (first-stage items feed the predictor, a second random sample
  corrects it), or the fit is cross-fitted over folds of the sample. Both are estimator
  choices, not predictor choices, which is why `adaptive` is all the predictor reports.
- **Calibration view.** GREG is also calibration: weights on the sampled items chosen so that
  the weighted totals of the auxiliary variables match their known totals over all N items.
  With the history systems' scores as auxiliary variables, that means choosing weights so that
  every history system's weighted score on the sample equals its true score on the benchmark.
  BestRand is an unweighted, selection-stage version of the same idea with 5 systems. A
  calibration estimator with a few well-chosen history systems (or the leading components) is
  therefore a natural member of the family, and needs no predictor fit per system at all.

## 6. What to measure first (planned, not run)

Before building estimators: compare the predictors on real results, including the models run
here. For each predictor and number of observed items, on held-out systems: the item-level
error and the error of the benchmark score implied by the predictions; for `SelectedSources`,
also the systems it selects and how stable that selection is.

This is experiment 6 in `docs/planned_experiments.md`. An earlier plan also asked how
predictable single answers are on these benchmarks (the share of score variance a predictor
explains). That was dropped on 2026-11-18: it is a question about the data, and the data are
only what we test the repository with.

## 7. Then, the estimators (not started)

In order: PPI and PPI++ on a random sample with the item-mean predictor (the case where the
interval is exactly design-based); first-stage items for the predictor and a second random
sample for the correction; cross-fitting; several predictors as auxiliary variables at once;
calibration on history systems. Each reported with mean absolute error, efficiency, coverage
and interval width.

## 8. Design notes from the discussion of 2026-11-18 (nothing built)

**Item difficulty curve.** One feature per item: how easy the history found it (its mean score,
on the log-odds scale). Two numbers per system, fitted by logistic regression to its observed
items: a level (how much stronger or weaker it is than the average history system) and a slope
(how closely its successes follow item easiness). It is a one-dimensional IRT model with the
item difficulties read off the history instead of fitted. It cannot say that a system is good
at one topic and poor at another: two items the history found equally easy get the same
prediction.

**Logistic score-vector regression.** The same features as the ridge version (the history
systems' scores on the item), but the model is for the log-odds of a right answer and is
fitted by penalised maximum likelihood. Predictions stay inside (0, 1); each agreeing history
system multiplies the odds. With an L2 penalty it is the logistic counterpart of the ridge
model; with an L1 penalty it selects history systems. In survey terms it is the logistic
working model of a logistic GREG estimator.

**Selecting the history systems that predict a given system (the proposal).** Treat every item
on which the target system has a score, over all benchmarks, as a row; the history systems'
scores on that item as the features; the target's score as the response; and select features.
Points agreed or suggested:

- The fitted model is not tied to a benchmark: a prediction for any item needs only the
  history systems' scores on it. Fitted on the benchmarks where the target is already known,
  it predicts a new benchmark before a single item of it is run. Those predictions do not
  depend on the new benchmark's sample, so a difference estimator that corrects them with a
  random sample is unbiased. This removes the objection to the within-benchmark version.
- Greedy elimination fold by fold depends on the order of the folds, and with many nearly
  identical history systems there is no single right set. Prefer an L1 or elastic-net
  logistic regression (selection and fit in one convex problem, no ordering), with the penalty
  chosen by cross-validation, and report how often each system is selected over repeated
  subsamples (stability selection).
- Validate the way it will be used: hold out whole benchmarks, not random items. Random folds
  mix items of the same benchmark into fit and test and overstate how well a set transfers.
- With thousands of history systems, screen first (keep the few hundred most associated with
  the target), then select.
- It needs history systems with results on every benchmark involved, measured the same way as
  the target, and a target with results on at least one other benchmark. A system with no
  results anywhere falls back on the within-benchmark fit.
- The selected systems are also an answer to "which history is relevant to this system", so
  they can replace a hand-set focus for the IRT fit and for BestRand's probes.
- The predictor interface needs one addition for this: a way to hand a predictor the target's
  results on other benchmarks.
- Test bed: the six-task leaderboard suite, holding out one task at a time; compare with the
  within-benchmark ridge model, IRT and the factor model; report item-level error and how
  stable the selected set is.

## 9. The three further predictors (built 2026-11-18; these were the implementation notes)

All three are built and tested (`tests/test_predict.py`, `tests/test_selected_sources.py`).
Where the result differs from the notes below:

- The logistic solver is our own (`predict/logistic.py`: proximal gradient with momentum,
  batched over systems). scikit-learn is used only in the tests, as the reference.
- `SelectedSources` takes `fit_on: other_benchmarks | both`. Fitting on the benchmark's own
  sample alone is `LogisticScoreVectorRegression` with `penalty: l1`.
- Screening is optional (`screen`) and off by default; the candidates are a draw of
  `sources` history systems (200 by default), shared by all systems so that they can be
  fitted together.
- The interface addition is `predict(positions, scores, known=None)`, as proposed.
- Not done: a disk cache for the selection, and the validation experiment on the leaderboard
  suite (experiment 6 in `docs/planned_experiments.md`).


Pick up here. The interface, the registry (`build_predictor`) and four predictors exist in
`src/efficient_evals/predict/`; follow `regression.py` and `factor.py` for style, and section 17
of `docs/methods.md` for the rules. Each predictor below needs tests in `tests/test_predict.py`,
a row in the README table, and no estimator.

### 9.1 Item difficulty curve

- **Class / kind:** `DifficultyCurve`, `difficulty_curve`. File `predict/curve.py`.
- **History:** each item mean score, on the log-odds scale, with the mean kept away from 0 and
  1 first (for example clip to [0.5/M, 1 - 0.5/M] for M history systems).
- **Per system:** two numbers, level and slope, in `P = sigmoid(level + slope * logit(item mean))`,
  by logistic regression on its observed items. Newton steps, batched over systems (a 2 x 2
  solve each). A small ridge penalty on the slope towards 1 keeps it stable when a system got
  every observed item right or wrong; make it an option.
- **Options:** `sources` and `focus` for which history systems define the item means.
- **Tests:** against scikit-learn `LogisticRegression` on one system; all-correct and all-wrong
  systems give finite predictions; slope 1 and level 0 reproduce the item mean; compare with
  `ItemMean` and the IRT predictor on simulated data.

### 9.2 Logistic score-vector regression

- **Class / kind:** `LogisticScoreVectorRegression`, `logistic_score_vector_regression`. Put it
  beside the ridge version in `predict/regression.py` and share the drawing of sources.
- **Model:** `P = sigmoid(b0 + sum_j b_j * x_ij)`, x_ij the score of history system j on item i.
  Intercept not penalised.
- **Penalty:** `penalty: l2 | l1 | elastic_net`, strength `alpha`, mix `l1_ratio`. L2 by batched
  Newton in the dual or with a truncated solve when M is large; L1 and elastic net by
  proximal gradient or coordinate descent. scikit-learn is already in the environment through
  py-irt and can be used behind a lazy import if a hand-written solver is not worth it; if so,
  add it to the dependencies explicitly.
- **Choosing the penalty:** an option `alpha: cv`, K-fold over the observed items, by log-loss.
  The first measurements showed that a fixed small penalty over-fits when M is near n.
- **Tests:** against scikit-learn on one system for each penalty; predictions strictly inside
  (0, 1); with L1, most coefficients exactly zero; the over-fitting case of section 3
  (120 sources, 60 items) no longer worse than the item mean when `alpha: cv`.

### 9.3 Selecting the history systems that predict a system (lasso, across benchmarks)

- **Class / kind:** `SelectedSources`, `selected_sources`. File `predict/selected.py`.
- **Idea:** rows are all the items on which the target system has a score, over every benchmark
  where it is known; features are the history systems scores on those items; the response is
  the target score. An L1 (or elastic-net) logistic regression selects the history systems
  that predict this target. The fitted model then predicts any item of any benchmark from the
  selected systems scores on it, including a benchmark the target has not been run on.
- **Steps:**
  1. Screen: keep the `screen` (a few hundred) history systems most associated with the
     target on its known items.
  2. Fit the L1 logistic regression over a grid of penalties.
  3. Choose the penalty by leave-one-benchmark-out validation (log-loss on the held-out
     benchmark). With a single known benchmark, fall back to K-fold over its items and say so
     in the result.
  4. Stability: refit on `resamples` random halves of the items and record how often each
     system is selected; keep those above `threshold`; refit an unpenalised or lightly
     penalised model on the kept systems.
  5. Report: the kept systems, their selection frequencies, the validation log-loss.
- **Two ways to use it,** to be kept apart in the options and in the output:
  - `fit_on: other_benchmarks` : fitted where the target is already known; predictions on the
    new benchmark do not depend on its sample (`adaptive = False` for that benchmark), so a
    difference estimator that corrects them with a random sample is unbiased.
  - `fit_on: sample` : fitted on the observed items of the benchmark itself, optionally
    starting from the selected set; `adaptive = True`.
- **Needs from the rest of the code:**
  - History systems with results on every benchmark involved, measured under the same
    definition as the target: a `Suite` (`data/suite.py`) gives exactly that.
  - One addition to the predictor interface: a way to hand a predictor the target results on
    other benchmarks. Proposal: an optional argument, `predict(positions, scores, known=...)`,
    where `known` maps a task name to (positions, scores) on that task, and
    `fit(frame, history=...)` finds the suite through `suite_of(history)`.
  - For the models run here, GSM8K and MMLU-Pro have different downloaded histories, so the
    only history common to both is the other models run here. The six-task leaderboard suite
    is the place to develop and test this.
- **Validation experiment (not to run before asked):** on the leaderboard suite, hold out one
  task at a time. For each target system, select on the other five tasks; predict the held-out
  task with no items, and with 25 to 500 items; compare with the ridge and logistic
  score-vector regressions fitted on the sample, the IRT predictor and the factor model.
  Report the item-level error, the share of variance explained on unseen items, the error of
  the implied benchmark score, the number of systems selected and how stable the set is.
- **Further use:** the selected systems can stand in for a hand-set `focus` in the IRT fit and
  as the probes of BestRand.

### Order

9.1, then 9.2 (9.3 reuses its solver), then the interface addition, then 9.3.
