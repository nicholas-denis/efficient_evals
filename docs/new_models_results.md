# Replay on two models run through Inspect

Written 2026-11-18. Config: `configs/replay_new_models_mmlu_pro_gsm8k.yaml`. Data:
`reports/new_models_mmlu_pro_gsm8k.csv`; every replication is saved under
`data/replays/new_models_mmlu_pro_gsm8k/`. Regenerate the tables with
`scripts/summarize_study.py reports/new_models_mmlu_pro_gsm8k.csv --by-task`.

## What was done

1. Two models were run on every item of two benchmarks through Inspect
   (`configs/run_full_mmlu_pro_gsm8k.yaml`; 4,628 calls, no failures):

   | Model | GSM8K (1,319 items) | MMLU-Pro (1,000 items) |
   |---|---|---|
   | `openai/gpt-5.4-nano-2026-03-17` | 0.914 | 0.701 |
   | `gemini/gemini-3.5-flash-lite` | 0.954 | 0.858 |

   MMLU-Pro here is the 1,000 questions HELM Capabilities ran. Generation settings were the
   providers' defaults; the tasks are those of Inspect Evals 0.29 with their default options.

2. Each subsetting method was then replayed on these two models as targets. For every budget
   and replication a method chose items, the model's scores on them were read from the cache,
   and the estimate was compared with the model's full-benchmark score above.

3. **The history was borrowed** (`history_strict: false`): the methods learned from results for
   the same questions measured by another harness.

   | Benchmark | History | Systems | Its scores | Where the two targets fall |
   |---|---|---|---|---|
   | MMLU-Pro | HELM Capabilities | 68 | 0.17 to 0.90 | inside the range |
   | GSM8K | Open LLM Leaderboard v1 | 4,618 | 0.00 to 0.88 | above every history system |

   The correlation between a target's item scores and the history's item difficulty is 0.62 and
   0.65 on MMLU-Pro, and 0.24 and 0.29 on GSM8K. GSM8K is therefore an extrapolation: the
   targets are better than anything in the history, and the history says little about which
   questions they miss.

## How to read the tables

- **MAE**: mean absolute error of the estimate, in score points.
- **Efficiency**: (RMSE of a simple random sample of the same size, in theory / RMSE of the
  method)². Above 1 is better than simple random sampling.
- **Coverage**: share of 95% intervals containing the true score. For random sampling the
  interval is the t interval; for every other row it is a forced interval (`assumed`).
- **Width**: mean width of those intervals.
- **Bias**: mean error.

**How much to trust them.** There are two targets. Random sampling and BestRand have 1,000
replications, so 2,000 estimates per cell. Every other method has 20 replications, so 40
estimates per cell: their coverage moves in steps of 2.5 points and their efficiency is noisy
(it does not change smoothly with n). Read those rows for direction, not for rank. One seed,
one pair of models.

## MMLU-Pro, 1,000 items, history from HELM (68 systems)

**MAE**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.064 | 0.044 | 0.031 | 0.021 | 0.010 |
| BestRand (5 probes), mean | 0.058 | 0.038 | 0.026 | 0.017 | 0.008 |
| Score-vector anchors, weighted mean | 0.041 | 0.038 | 0.029 | 0.025 | 0.011 |
| IRT anchors, plain mean | 0.056 | 0.058 | 0.057 | 0.049 | 0.030 |
| IRT anchors, weighted mean | 0.050 | 0.030 | 0.020 | 0.018 | 0.008 |
| IRT anchors, p-IRT | 0.055 | 0.033 | 0.017 | 0.015 | 0.007 |
| IRT anchors, gp-IRT | 0.054 | 0.032 | 0.016 | 0.015 | 0.007 |
| Random sample, p-IRT | 0.051 | 0.028 | 0.028 | 0.017 | 0.008 |

**Efficiency**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 1.01 | 1.00 | 0.95 | 0.98 | 1.05 |
| BestRand (5 probes), mean | 1.24 | 1.36 | 1.37 | 1.44 | 1.45 |
| Score-vector anchors, weighted mean | 2.27 | 1.38 | 1.02 | 0.57 | 0.78 |
| IRT anchors, plain mean | 1.23 | 0.74 | 0.36 | 0.23 | 0.17 |
| IRT anchors, weighted mean | 1.91 | 2.14 | 2.25 | 1.28 | 1.51 |
| IRT anchors, p-IRT | 1.47 | 1.81 | 3.56 | 1.99 | 2.07 |
| IRT anchors, gp-IRT | 1.54 | 1.90 | 3.50 | 1.82 | 1.94 |
| Random sample, p-IRT | 1.59 | 2.17 | 1.43 | 1.56 | 1.91 |

**Coverage**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 91.7% | 93.2% | 94.5% | 94.8% | 96.0% |
| BestRand (5 probes), mean | 95.1% | 97.0% | 97.8% | 97.7% | 98.3% |
| Score-vector anchors, weighted mean | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| IRT anchors, plain mean | 100.0% | 100.0% | 85.0% | 50.0% | 35.0% |
| IRT anchors, weighted mean | 100.0% | 97.5% | 100.0% | 97.5% | 100.0% |
| IRT anchors, p-IRT | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| IRT anchors, gp-IRT | 100.0% | 100.0% | 100.0% | 97.5% | 100.0% |
| Random sample, p-IRT | 95.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**Width**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.318 | 0.222 | 0.151 | 0.101 | 0.050 |
| BestRand (5 probes), mean | 0.322 | 0.223 | 0.152 | 0.101 | 0.050 |
| Score-vector anchors, weighted mean | 0.403 | 0.321 | 0.257 | 0.181 | 0.090 |
| IRT anchors, plain mean | 0.358 | 0.245 | 0.166 | 0.108 | 0.053 |
| IRT anchors, weighted mean | 0.336 | 0.247 | 0.171 | 0.119 | 0.059 |
| IRT anchors, p-IRT | 0.342 | 0.247 | 0.171 | 0.119 | 0.059 |
| IRT anchors, gp-IRT | 0.342 | 0.247 | 0.171 | 0.119 | 0.059 |
| Random sample, p-IRT | 0.314 | 0.220 | 0.152 | 0.101 | 0.050 |

**Bias**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | -0.001 | +0.001 | -0.000 | +0.000 | -0.000 |
| BestRand (5 probes), mean | -0.001 | +0.002 | +0.001 | +0.001 | +0.000 |
| Score-vector anchors, weighted mean | +0.027 | +0.026 | +0.021 | +0.023 | +0.009 |
| IRT anchors, plain mean | -0.042 | -0.054 | -0.056 | -0.048 | -0.030 |
| IRT anchors, weighted mean | +0.021 | +0.002 | +0.009 | -0.001 | +0.000 |
| IRT anchors, p-IRT | -0.016 | -0.013 | +0.004 | +0.000 | +0.004 |
| IRT anchors, gp-IRT | -0.014 | -0.012 | +0.005 | -0.000 | +0.002 |
| Random sample, p-IRT | +0.002 | +0.004 | -0.003 | +0.002 | -0.002 |

- BestRand keeps its gain with a history measured by another harness: efficiency 1.24 to 1.45,
  no bias, intervals as wide as random sampling's and covering 95% to 98%.
- IRT anchors with a plain mean are biased by −0.03 to −0.06, and their forced interval's
  coverage falls to 35% at n = 500. The anchors over-represent questions these models miss.
- The cluster weights remove most of that bias, and the IRT estimators are the most accurate
  from n = 100, with error about half of random sampling's. At n = 25 and 50 they are biased
  (−0.01 to −0.02).
- The forced intervals of the weighted and IRT estimators cover nearly always: they are wider
  than the estimators' accuracy warrants.

## GSM8K, 1,319 items, history from the leaderboard (4,618 systems)

**MAE**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.039 | 0.027 | 0.019 | 0.013 | 0.007 |
| BestRand (5 probes), mean | 0.038 | 0.027 | 0.019 | 0.012 | 0.007 |
| Score-vector anchors, weighted mean | 0.069 | 0.056 | 0.079 | 0.059 | 0.053 |
| IRT anchors, plain mean | 0.035 | 0.022 | 0.029 | 0.015 | 0.013 |
| IRT anchors, weighted mean | 0.032 | 0.018 | 0.021 | 0.011 | 0.005 |
| IRT anchors, p-IRT | 0.029 | 0.015 | 0.022 | 0.009 | 0.005 |
| IRT anchors, gp-IRT | 0.030 | 0.015 | 0.021 | 0.009 | 0.005 |
| Random sample, p-IRT | 0.044 | 0.031 | 0.019 | 0.016 | 0.008 |

**Efficiency**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.97 | 1.01 | 0.99 | 1.03 | 1.03 |
| BestRand (5 probes), mean | 1.05 | 1.00 | 1.05 | 1.10 | 1.05 |
| Score-vector anchors, weighted mean | 0.34 | 0.24 | 0.07 | 0.05 | 0.02 |
| IRT anchors, plain mean | 1.38 | 1.70 | 0.45 | 0.71 | 0.34 |
| IRT anchors, weighted mean | 1.47 | 2.19 | 0.92 | 1.21 | 1.54 |
| IRT anchors, p-IRT | 1.64 | 3.31 | 0.80 | 1.92 | 2.23 |
| IRT anchors, gp-IRT | 1.63 | 3.20 | 0.88 | 1.75 | 1.87 |
| Random sample, p-IRT | 0.87 | 0.74 | 0.76 | 0.62 | 0.80 |

**Coverage**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 79.0% | 91.3% | 94.5% | 93.3% | 95.5% |
| BestRand (5 probes), mean | 81.5% | 91.5% | 95.0% | 94.0% | 95.7% |
| Score-vector anchors, weighted mean | 70.0% | 77.5% | 90.0% | 82.5% | 50.0% |
| IRT anchors, plain mean | 90.0% | 100.0% | 87.5% | 95.0% | 85.0% |
| IRT anchors, weighted mean | 87.5% | 97.5% | 92.5% | 97.5% | 95.0% |
| IRT anchors, p-IRT | 87.5% | 100.0% | 90.0% | 97.5% | 100.0% |
| IRT anchors, gp-IRT | 87.5% | 100.0% | 92.5% | 97.5% | 97.5% |
| Random sample, p-IRT | 72.5% | 80.0% | 85.0% | 90.0% | 95.0% |

**Width**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.153 | 0.122 | 0.092 | 0.063 | 0.034 |
| BestRand (5 probes), mean | 0.156 | 0.122 | 0.091 | 0.062 | 0.034 |
| Score-vector anchors, weighted mean | 0.200 | 0.186 | 0.219 | 0.165 | 0.107 |
| IRT anchors, plain mean | 0.158 | 0.148 | 0.104 | 0.069 | 0.037 |
| IRT anchors, weighted mean | 0.141 | 0.126 | 0.097 | 0.070 | 0.038 |
| IRT anchors, p-IRT | 0.144 | 0.129 | 0.098 | 0.070 | 0.038 |
| IRT anchors, gp-IRT | 0.143 | 0.129 | 0.098 | 0.070 | 0.038 |
| Random sample, p-IRT | 0.147 | 0.126 | 0.088 | 0.066 | 0.034 |

**Bias**

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | -0.001 | +0.001 | -0.000 | +0.000 | -0.000 |
| BestRand (5 probes), mean | -0.001 | +0.001 | +0.001 | +0.000 | -0.000 |
| Score-vector anchors, weighted mean | -0.019 | -0.019 | -0.059 | -0.042 | -0.034 |
| IRT anchors, plain mean | +0.002 | -0.015 | -0.021 | -0.014 | -0.013 |
| IRT anchors, weighted mean | +0.015 | +0.009 | +0.001 | +0.003 | +0.003 |
| IRT anchors, p-IRT | +0.012 | +0.006 | -0.005 | +0.004 | +0.001 |
| IRT anchors, gp-IRT | +0.012 | +0.006 | -0.003 | +0.003 | +0.003 |
| Random sample, p-IRT | -0.003 | -0.009 | -0.006 | -0.012 | -0.005 |

- BestRand gains nothing (efficiency 1.00 to 1.10): the probe systems it balances on are far
  weaker than the targets.
- Score-vector anchors fail: efficiency 0.02 to 0.34, bias up to −0.06.
- p-IRT on a random sample is worse than the plain mean of the same sample (efficiency 0.62 to
  0.87), and biased downward: the model predicts the unseen questions from weaker systems.
- The IRT anchors with the IRT estimators look better, but with 40 estimates per cell their
  efficiency ranges from 0.80 to 3.31 across budgets, which is noise as much as signal.
- The t interval of plain random sampling covers 79% at n = 25 and 91% at n = 50: with scores
  above 0.9 the sample often has few or no wrong answers. The exact or Wilson interval is the
  remedy for binary scores.

## What this does and does not show

- A method that uses history only to choose items (BestRand) is safe with borrowed history: at
  worst it gains nothing.
- A method that takes weights or predictions from the history is only as good as the history's
  resemblance to the new model. On MMLU-Pro it resembled; on GSM8K it did not.
- No forced interval was honest: they were either too wide or, with a biased estimate, too
  often wrong.
- Two models and one seed are not enough to rank the methods. More models with full results,
  and more replications for the clustering methods, are the next step.
