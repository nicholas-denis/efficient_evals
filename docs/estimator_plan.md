# Estimators that use predictions: the plan

Agreed in discussion on 2026-11-19, including the three defaults of section 3. Built the same
day in `estimate/powered.py`; section 9 lists what the build changed and what is left. The
predictors are described in `docs/predictor_plan.md`.

## 1. Target and notation

**Target.** The mean score of one model on one benchmark, over all N items of the benchmark.
Every estimate is for one model on one benchmark. A predictor may return predictions for many
models at once; each model still gets its own fit and its own estimate.

| Symbol | Meaning |
|---|---|
| U | the N items of the benchmark |
| C | the seed part: n_c items chosen by a non-random selector (BestRand, anchors, a fixed list) and taken with certainty, pi = 1. Empty if there is none |
| R | the other items, N_R = N - n_c of them |
| s | a simple random sample of n_r items from R, pi = n_r / N_R. Empty if there is none |
| A | the observed items, C and s together; w = 1 / pi |
| y_i | the model's score on item i, known for i in A |
| f_i | the prediction for item i, available for every item of U |
| e_i | y_i - f_i |

A bar with a subscript is a mean over that set: fbar_R is the mean prediction over R.

A sample is a **probability sample** when a random part is present (s alone, or C and s): every
item then has a known, positive chance of being observed. A seed alone is a **non-probability
sample**.

## 2. Which estimator a setup is

A user states how items are chosen, which predictor to use and how the predictor may use the
model's own answers. The setup then determines the estimator:

| The predictor's fit for this model uses | Probability sample | Non-probability sample (seed only) |
|---|---|---|
| none of the answers being corrected | difference estimator | classic PPI |
| the observed answers | GREG | cross-PPI |

- "None of the answers being corrected" covers two cases: a predictor that needs no answer of
  the model on this benchmark (the item mean; selected sources fitted on other benchmarks), and
  a predictor fitted on the seed answers only when a random part does the correcting.
- With lambda (PPI++): the difference estimator and classic PPI each have a version with a
  coefficient lambda on the predictions. lambda = 1 is the estimator itself, lambda = 0 the
  plain mean. It is an option of those two, not a separate estimator.
- Cross-fitting is also available with a probability sample, for predictors that fit many
  numbers per model (section 4.5).
- The IRT, factor-model, difficulty-curve and score-vector predictors all need some of the
  model's answers. With a seed and a random part they have two routes: fitted on the seed
  answers only (difference estimator), or fitted on all observed answers (GREG).

## 3. How a config is resolved

The user does not have to know these names. One estimator kind, `prediction_powered`, looks at
the selection and the predictor and resolves to the right cell; the result records which one
was used. `ppi` is the same kind under another name: PPI named with a random sample is the
difference estimator. The explicit names (`difference`, `classic_ppi`, `greg`,
`cross_fitted_difference`, `cross_ppi`) are accepted too, and rejected with an explanation
when the setup is a different cell.

```yaml
methods:
  - name: bestrand-plus-random-irt
    selectors:
      - {kind: bestrand, share: 0.6}    # seed part: taken with certainty
      - {kind: srs, share: 0.4}         # random part, drawn from what the seed left
    predictor: {kind: irt}
    estimator:
      kind: prediction_powered
      predictor_fit: observed    # observed | seed | cross_fit
      lambda: 1                  # 1 | estimate | a number
      folds: 5                   # for cross_fit
      intervals: [t, z]          # one name, a list, or left out for all
```

`predictor_fit` says which of the model's answers its predictor is fitted on:

| `predictor_fit` | Meaning | Resolves to |
|---|---|---|
| `observed` | all observed answers, A | GREG with a random part; cross-PPI with a seed only |
| `seed` | the seed answers only; needs a seed and a random part | difference estimator |
| `cross_fit` | folds of the answers being corrected | cross-fitted difference with a random part; cross-PPI with a seed only |

It is ignored, and need not be given, for a predictor that uses none of the model's answers.

**Defaults (confirmed 2026-11-19).**

1. `predictor_fit` defaults to `observed`: GREG when there is a random part.
2. A predictor that fits many numbers per model for the answers observed is sent to
   `cross_fit` instead of GREG, because GREG's variance is too small for it (section 4.4).
   Each predictor reports how many numbers it fits per model; the rule is fewer than 20
   observed answers per number (section 9).
3. With a seed only and `observed`, the setup resolves to cross-PPI, never to GREG's formula
   computed in-sample.

## 4. The estimators

### 4.1 Difference estimator

Probability sample; the predictions do not depend on s.

```
estimate = (1/N) [ sum_U f  +  sum_A w e ]
         = (1/N) [ sum_C y  +  N_R ( fbar_R + ebar_s ) ]

variance = (N_R / N)^2  (1 - n_r / N_R)  s2_e / n_r
           s2_e: variance of e over s, divisor n_r - 1
```

With no seed: estimate = fbar_U + ebar_s, variance = (1 - n/N) s2_e / n.

- The first term runs over the frame and is a constant; the second runs over the sample, whose
  items are also in the frame. The variance comes from the second term only.
- The seed is one of two strata, taken whole: its terms cancel to sum_C y, so it adds nothing
  to the variance, whatever the predictor did with its answers.
- Exactly unbiased over the draw of s, for any predictor; the variance estimate is unbiased.

### 4.2 With lambda (PPI++)

Same setting.

```
estimate = (1/N) [ lambda sum_U f  +  sum_A w (y - lambda f) ]
         = (1/N) [ sum_C y  +  N_R ( ybar_s + lambda ( fbar_R - fbar_s ) ) ]

lambda   = s_yf / s_ff over s      (when estimated)
variance = (N_R / N)^2  (1 - n_r / N_R)  s2_(y - lambda f) / n_r
```

- With lambda estimated this is the regression estimator with the prediction as its one
  auxiliary variable. It has a bias of order 1/n_r from estimating lambda.
- If the predictions do not vary over s, lambda is set to 0 (the plain mean).

### 4.3 Classic PPI

Seed only; the predictor uses none of the model's answers on this benchmark.

```
estimate = (1/N) [ sum_C y  +  N_R ( fbar_R + ebar_C ) ]  =  fbar_U + ebar_C
variance = (1 - n_c / N)  s2_e,C / n_c
with lambda:  estimate = ybar_C + lambda ( fbar_U - fbar_C ),  lambda = s_yf / s_ff over C
```

- The PPI paper's estimate is fbar_R + ebar_C with variance s2_f,R / N_R + s2_e,C / n_c. That
  is for the mean of the distribution the items come from. Our target is the benchmark's own
  mean: the unlabelled items are the rest of the benchmark, their predictions are all known,
  and the truth contains exactly those items. The second variance component disappears and a
  finite-population factor appears. The two estimates differ by (n_c / N)(fbar_R - fbar_C).
- For this target, classic PPI is the difference estimator computed as if the seed were a
  simple random sample.
- The interval is labelled `assumed`: it is right if the seed items are exchangeable with the
  others, which a purposive seed does not guarantee.
- The paper's interval is offered as an extra named interval (`ppi_paper`), so that a study
  can show its coverage of the benchmark mean.

### 4.4 GREG

Probability sample; the predictor is fitted on the model's observed answers, A, giving fhat for
every item. Then the classic GREG estimator with the auxiliary vector x_i = (1, fhat_i).

```
B      = ( sum_A w x x' )^-1  sum_A w x y           weighted least squares on the sample
g_i    = 1 + ( X_U - sum_A w x )' ( sum_A w x x' )^-1 x_i
estimate = (1/N) sum_A w g y
         = (1/N) [ sum_U x'B  +  sum_A w ehat ]      ehat = y - x'B
         = (1/N) [ sum_C y  +  sum_R x'B  +  (N_R / n_r) sum_s ehat ]

variance = (N_R / N)^2  (1 - n_r / N_R)  s2_(g ehat) / n_r
           s2_(g ehat): variance of g_i ehat_i over s
```

- **What it is calibrated to.** GREG calibrates the weights to known population totals of the
  auxiliary variables, never to the total of y, which is what is being estimated. Here the
  auxiliary variables are 1 and the prediction, and a prediction exists for every item, so
  both totals (N and sum_U fhat) are known exactly. Nothing is assumed about the total of y.
  The weights w g reproduce both totals.
- The one thing that is not textbook: the auxiliary variable was itself built from the sample
  (the predictor was fitted on it). This is the model-calibration estimator of Wu and Sitter
  (2001). It is sound when the predictor fits few numbers per model compared with n: IRT
  (the abilities), the factor model, the difficulty curve.
- For a predictor that fits many numbers per model, the residuals on the sample are much
  smaller than the errors on new items, and the variance above is too small. Those predictors
  need cross-fitting.
- The seed still counts exactly (third form of the estimate); only the random part
  contributes variance.
- Approximately unbiased, not exactly.

### 4.5 Cross-fitted versions

For a predictor fitted on the answers being corrected, when GREG's argument does not hold, or
when there is no random part.

- The items being corrected (s with a probability sample, C with a seed only) are cut into K
  folds. An item in fold k gets its prediction from a fit that did not see fold k. With a
  probability sample the seed answers are in every fit. Unobserved items get the average of
  the K fits.
- Probability sample: formula 4.1 with those predictions (cross-fitted difference estimator).
- Seed only: formula 4.3 with those predictions (cross-PPI, Zrnic and Candes); interval
  labelled `assumed`.
- Variance: from the out-of-fold residuals, in the formula of 4.1 or 4.3. The cross-PPI paper
  estimates its variance with a bootstrap (about 30 refits on n - n/K labelled points), and
  has a second term for the unlabelled predictions, which drops for our target as in 4.3. The
  bootstrap is a later option; it multiplies the cost of a study.
- Cost: K fits of the model-specific part of the predictor per model and per replication.

### 4.6 Estimators that exist and stay

| Estimator | On a seed plus a random part |
|---|---|
| `srs_mean` | works already: the seed counts exactly, the sample mean estimates the rest |
| `mean` | refuses: an unweighted mean would weight the seed and the sample wrongly; `srs_mean` is the mean for this selection |
| `p_irt` | a single part only, as now; `plug_in` with the IRT predictor is the same estimate on any selection |
| `weighted_mean`, `gp_irt` | a single part only, as now: their weights are defined for the anchor set |
| plug-in (new) | observed scores plus predictions for the rest, for any predictor |

## 5. Intervals

- Each estimate can carry several named intervals. `intervals: t` computes that one; a list
  computes those; left out, all that apply are computed.
- For the estimators of section 4: `t` and `z` from the variance given, and `ppi_paper` for 4.3.
- Each interval has a kind, as now: `design` (4.1 exactly; 4.2, 4.4 and 4.5 with a probability
  sample approximately), `assumed` (4.3, and 4.5 with a seed only), `model`, `none`.
- Studies report coverage and width for each interval.

## 6. What is not in this branch

- Random parts other than a simple random sample. The estimators are written with inclusion
  probabilities so that stratified and unequal-probability designs can be added; their
  variance is not.
- Item categories or several predictors as auxiliary variables in GREG.
- A logistic working model in GREG's linear step.
- Benchmarks whose score is a weighted mean of items.

## 7. Identities used as tests

- lambda = 1 gives the difference estimator, lambda = 0 the mean of `srs_mean`.
- An empty seed changes nothing in 4.1, 4.2 and 4.4.
- The seed's scores enter every estimate exactly: changing the predictions on C changes
  nothing in 4.1 and 4.2.
- A perfect predictor gives zero variance.
- GREG's weights reproduce N and sum_U fhat.
- With predictions that do not depend on the sample, GREG's formula equals 4.2 with lambda
  estimated, when there is no seed.
- Classic PPI (4.3) equals 4.1 computed as if C were a simple random sample of U.
- The plug-in estimate with the IRT predictor equals `p_irt`.

## 8. References

- Angelopoulos, Bates, Fannjiang, Jordan, Zrnic (2023). Prediction-powered inference.
- Angelopoulos, Duchi, Zrnic (2023). PPI++: efficient prediction-powered inference.
- Zrnic, Candes (2024). Cross-prediction-powered inference.
- Sarndal, Swensson, Wretman (1992). Model Assisted Survey Sampling (difference and GREG
  estimators, g-weights).
- Wu, Sitter (2001). A model-calibration approach to using complete auxiliary information from
  survey data.

## 9. What the build changed, and what is left

Built on 2026-11-19: sections 4.1 to 4.5, several intervals per estimate, shares of the budget
per selector, the plug-in estimator, and the resolver.

**Changed from the plan.**

- **When GREG is the default.** The plan sent only the score-vector regressions to
  cross-fitting. The first simulation showed GREG's interval failing for the factor model too
  (16 numbers per model: 84% coverage at 60 answers, 93% at 200), so the rule is now about
  numbers, not predictor names: a predictor reports `numbers_per_system`, and with fewer than
  20 observed answers per number the default is cross-fitting. The difficulty curve (2
  numbers) is GREG from 40 answers on. The resolved estimator can therefore differ between
  the budgets of one study; the summary shows it per budget.
- **`ppi` resolves, it does not check.** See section 3.
- **GREG's variance divides by r - 2,** for the two fitted coefficients; so does lambda
  estimated.
- **`mean` still refuses a seed plus a random part:** an unweighted mean would weight the two
  groups wrongly. `srs_mean` is the mean for that selection.
- **Flat predictions.** A slope (lambda estimated, or GREG's) on predictions that do not vary
  over the answers being corrected is set to 0.
- **A bug found on the way:** the factor model's fit of a model's vector took full Newton
  steps and could run off to predictions of 0 or 1 everywhere; steps are now halved until the
  log posterior improves.
- **The same bug in the difficulty curve,** found on the first wiring check on real results
  (GSM8K, the models run here, which answer about 97% of items right): its Newton steps were
  capped but not checked, the fit did not settle, and the plug-in estimate was 21 points too
  low at n = 100. With steps halved until the penalised likelihood improves, the plug-in bias
  is -0.0004. The difference, GREG and cross-fitted estimates were unbiased before and after
  (the correction did its job) but were less accurate than they are now.

**Added on 2026-11-19, after the first pass.**

- Results on other benchmarks reach a predictor through a plan, a suite plan and a suite
  replay, so `selected_sources` works in a study of a suite. Its predictions do not depend on
  the benchmark's sample, so with a random sample it resolves to the exact difference estimator.
- A replay of the predictors alone: `scripts/replay_predictors.py`.
- The IRT predictor was run with the new estimators on a small fit: GREG, cross-fitted, fitted
  on IRT anchors as the seed; and the plug-in estimate with it equals `p_irt`.
- A run's output carries every interval and the estimator used.
- Configs for every planned experiment (`docs/planned_experiments.md`).

**Left.**

- The experiments themselves: none has been run on real data.
- `selected_sources` in a single-task replay or in a run (it needs the model's results on
  other benchmarks handed over there too).
- The reference check against the PPI authors' package.
- The cross-PPI paper's bootstrap variance, as an option.
