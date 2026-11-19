# tinyBenchmarks on the cached data: results

Written 2026-11-18. It covers the per-task study, the study of the three modes on the six
leaderboard tasks, and, in its last section, the per-task study repeated with the top-score
split.

## What was run

Config: `configs/replay_tinybenchmarks_small_tasks.yaml`. Data:
`reports/tinybenchmarks_small_tasks.csv` (one row per task, method and budget); every replication
is saved under `data/replays/tinybenchmarks_small_tasks/`. Print the tables with
`scripts/summarize_study.py reports/tinybenchmarks_small_tasks.csv --by-task`.

| Setting | Value |
|---|---|
| Tasks | 7 with fewer than 2,000 items: arc_challenge, winogrande, gsm8k, truthfulqa, gpqa, math_level5, musr |
| Systems | random split, seed 0: 70% history, 30% targets, at most 400 targets per task |
| Budgets | 25, 50, 100, 200, 500 items |
| Replications | 1,000 for random sampling and BestRand; 20 for the anchor and IRT methods |
| IRT model | one per task, the authors' recipe: 300 history systems, 2,000 epochs, dimension chosen among 2, 5, 10, 15 |
| Intervals | the t interval for random sampling; the forced interval (`assumed`) for every other row |
| Run time | 114 minutes on a CPU, of which about 5 minutes per task for the IRT fits |

Each method is a selector followed by an estimator. The table rows name both, because the two
are separate choices (the same IRT anchors appear with four estimators).

## The four measures, by method and budget

**MAE** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.069 [0.036, 0.076] | 0.047 [0.025, 0.054] | 0.032 [0.017, 0.037] | 0.022 [0.012, 0.024] | 0.011 [0.006, 0.013] |
| BestRand (5 probes), mean | 0.059 [0.034, 0.069] | 0.041 [0.024, 0.048] | 0.028 [0.017, 0.033] | 0.018 [0.011, 0.022] | 0.009 [0.006, 0.012] |
| Score-vector anchors, weighted mean | 0.041 [0.028, 0.094] | 0.034 [0.022, 0.074] | 0.028 [0.016, 0.062] | 0.023 [0.011, 0.050] | 0.013 [0.005, 0.030] |
| IRT anchors, plain mean | 0.054 [0.044, 0.078] | 0.045 [0.037, 0.070] | 0.033 [0.025, 0.069] | 0.028 [0.018, 0.074] | 0.019 [0.012, 0.061] |
| IRT anchors, weighted mean | 0.045 [0.029, 0.058] | 0.035 [0.021, 0.042] | 0.025 [0.015, 0.031] | 0.017 [0.011, 0.022] | 0.009 [0.006, 0.013] |
| IRT anchors, p-IRT | 0.038 [0.027, 0.067] | 0.026 [0.019, 0.041] | 0.018 [0.013, 0.027] | 0.013 [0.009, 0.018] | 0.007 [0.005, 0.009] |
| IRT anchors, gp-IRT | 0.037 [0.027, 0.062] | 0.026 [0.019, 0.039] | 0.018 [0.013, 0.026] | 0.013 [0.010, 0.019] | 0.008 [0.005, 0.011] |
| Random sample, p-IRT | 0.044 [0.035, 0.082] | 0.028 [0.023, 0.044] | 0.019 [0.016, 0.027] | 0.014 [0.010, 0.019] | 0.008 [0.006, 0.010] |

**Efficiency** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 1.00 [0.95, 1.04] | 1.01 [0.97, 1.04] | 1.01 [0.98, 1.02] | 1.00 [0.98, 1.04] | 1.01 [1.00, 1.02] |
| BestRand (5 probes), mean | 1.25 [1.07, 1.83] | 1.26 [1.08, 1.82] | 1.27 [1.10, 1.92] | 1.28 [1.11, 2.25] | 1.36 [1.11, 2.30] |
| Score-vector anchors, weighted mean | 1.73 [0.66, 5.05] | 1.16 [0.51, 4.08] | 0.88 [0.35, 3.46] | 0.66 [0.25, 2.99] | 0.51 [0.19, 3.20] |
| IRT anchors, plain mean | 1.39 [0.51, 2.36] | 1.24 [0.31, 1.72] | 0.93 [0.24, 1.67] | 0.74 [0.12, 1.34] | 0.37 [0.05, 0.69] |
| IRT anchors, weighted mean | 1.75 [1.44, 3.27] | 1.54 [1.32, 3.45] | 1.43 [1.20, 3.24] | 1.32 [1.08, 2.91] | 1.23 [0.91, 2.47] |
| IRT anchors, p-IRT | 2.67 [1.05, 5.39] | 2.77 [1.42, 5.43] | 2.72 [1.57, 4.34] | 2.36 [1.63, 3.61] | 1.96 [1.59, 3.46] |
| IRT anchors, gp-IRT | 2.74 [1.23, 5.18] | 2.75 [1.56, 4.75] | 2.64 [1.60, 3.94] | 2.23 [1.46, 3.83] | 1.51 [1.12, 3.21] |
| Random sample, p-IRT | 2.06 [0.68, 4.23] | 2.41 [1.20, 4.12] | 2.68 [1.31, 3.71] | 2.56 [1.33, 2.94] | 1.98 [1.36, 2.82] |

**Coverage of the 95% interval** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 93.8% [64.5%, 94.8%] | 94.5% [75.5%, 94.9%] | 94.7% [83.7%, 95.3%] | 94.7% [88.8%, 95.5%] | 95.0% [92.8%, 95.2%] |
| BestRand (5 probes), mean | 95.7% [66.0%, 98.9%] | 96.5% [76.8%, 99.0%] | 97.0% [84.6%, 99.2%] | 97.3% [89.8%, 99.5%] | 97.8% [94.1%, 99.5%] |
| Score-vector anchors, weighted mean | 98.1% [77.9%, 100.0%] | 99.3% [88.1%, 100.0%] | 99.7% [90.7%, 100.0%] | 99.5% [92.5%, 100.0%] | 99.3% [87.8%, 100.0%] |
| IRT anchors, plain mean | 97.6% [76.5%, 99.5%] | 97.2% [81.7%, 99.0%] | 95.2% [68.9%, 99.1%] | 92.2% [27.1%, 97.3%] | 78.1% [9.7%, 90.2%] |
| IRT anchors, weighted mean | 98.7% [74.3%, 99.9%] | 98.8% [85.8%, 100.0%] | 98.8% [91.5%, 100.0%] | 99.0% [93.8%, 100.0%] | 98.6% [95.3%, 99.9%] |
| IRT anchors, p-IRT | 99.8% [75.5%, 100.0%] | 99.9% [86.7%, 100.0%] | 99.9% [92.3%, 100.0%] | 99.8% [95.2%, 100.0%] | 99.7% [97.3%, 100.0%] |
| IRT anchors, gp-IRT | 99.8% [75.5%, 100.0%] | 99.8% [86.6%, 100.0%] | 99.8% [92.1%, 100.0%] | 99.7% [95.0%, 100.0%] | 99.4% [96.5%, 100.0%] |
| Random sample, p-IRT | 98.5% [65.0%, 100.0%] | 99.4% [78.1%, 100.0%] | 99.7% [83.7%, 100.0%] | 99.6% [90.3%, 99.9%] | 99.0% [93.7%, 99.9%] |

**Interval width** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.345 [0.142, 0.397] | 0.234 [0.110, 0.269] | 0.160 [0.082, 0.181] | 0.108 [0.057, 0.121] | 0.054 [0.031, 0.063] |
| BestRand (5 probes), mean | 0.350 [0.145, 0.399] | 0.236 [0.112, 0.270] | 0.160 [0.082, 0.181] | 0.108 [0.057, 0.121] | 0.054 [0.031, 0.063] |
| Score-vector anchors, weighted mean | 0.459 [0.175, 0.597] | 0.365 [0.175, 0.522] | 0.298 [0.166, 0.435] | 0.227 [0.164, 0.350] | 0.139 [0.105, 0.196] |
| IRT anchors, plain mean | 0.370 [0.198, 0.401] | 0.254 [0.149, 0.272] | 0.174 [0.103, 0.183] | 0.117 [0.069, 0.122] | 0.055 [0.036, 0.063] |
| IRT anchors, weighted mean | 0.381 [0.155, 0.423] | 0.267 [0.125, 0.296] | 0.189 [0.095, 0.209] | 0.132 [0.068, 0.139] | 0.063 [0.038, 0.073] |
| IRT anchors, p-IRT | 0.382 [0.157, 0.423] | 0.267 [0.126, 0.296] | 0.189 [0.095, 0.209] | 0.132 [0.068, 0.139] | 0.063 [0.038, 0.073] |
| IRT anchors, gp-IRT | 0.382 [0.157, 0.423] | 0.267 [0.126, 0.296] | 0.189 [0.095, 0.209] | 0.132 [0.068, 0.139] | 0.063 [0.038, 0.073] |
| Random sample, p-IRT | 0.346 [0.143, 0.398] | 0.232 [0.112, 0.268] | 0.158 [0.080, 0.182] | 0.107 [0.057, 0.121] | 0.054 [0.031, 0.063] |

**Bias** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | -0.0004 [-0.0018, +0.0047] | +0.0006 [-0.0009, +0.0022] | +0.0001 [-0.0014, +0.0012] | -0.0002 [-0.0004, +0.0007] | -0.0001 [-0.0005, +0.0006] |
| BestRand (5 probes), mean | +0.0003 [-0.0024, +0.0020] | +0.0005 [-0.0006, +0.0014] | -0.0000 [-0.0006, +0.0015] | +0.0000 [-0.0006, +0.0005] | +0.0001 [-0.0002, +0.0002] |
| Score-vector anchors, weighted mean | -0.0116 [-0.0816, +0.0327] | -0.0111 [-0.0618, +0.0283] | -0.0094 [-0.0543, +0.0260] | -0.0078 [-0.0436, +0.0228] | -0.0052 [-0.0263, +0.0112] |
| IRT anchors, plain mean | -0.0133 [-0.0586, +0.0403] | -0.0195 [-0.0619, +0.0429] | -0.0071 [-0.0651, +0.0370] | -0.0072 [-0.0718, +0.0323] | -0.0076 [-0.0604, +0.0246] |
| IRT anchors, weighted mean | -0.0021 [-0.0184, +0.0160] | -0.0014 [-0.0078, +0.0124] | +0.0012 [-0.0095, +0.0118] | +0.0014 [-0.0046, +0.0043] | +0.0006 [-0.0008, +0.0017] |
| IRT anchors, p-IRT | +0.0007 [-0.0047, +0.0500] | +0.0015 [-0.0016, +0.0187] | +0.0021 [-0.0004, +0.0067] | +0.0008 [-0.0003, +0.0027] | -0.0002 [-0.0004, +0.0014] |
| IRT anchors, gp-IRT | +0.0006 [-0.0030, +0.0410] | +0.0012 [-0.0016, +0.0127] | +0.0010 [-0.0002, +0.0040] | +0.0008 [-0.0014, +0.0031] | +0.0004 [-0.0006, +0.0016] |
| Random sample, p-IRT | +0.0005 [-0.0103, +0.0537] | +0.0004 [-0.0038, +0.0185] | +0.0011 [-0.0015, +0.0060] | -0.0006 [-0.0013, +0.0035] | -0.0001 [-0.0009, +0.0008] |

A median over tasks compares methods; it is not a result for any one benchmark. The per-task
numbers are in the CSV.

## Efficiency by task at n = 100

| Task | Items | Random sample, mean | BestRand (5 probes), mean | Score-vector anchors, weighted mean | IRT anchors, plain mean | IRT anchors, weighted mean | IRT anchors, p-IRT | IRT anchors, gp-IRT | Random sample, p-IRT |
|---|---|---|---|---|---|---|---|---|---|
| arc_challenge | 1,172 | 0.98 | 1.66 | 1.87 | 1.34 | 2.38 | 3.81 | 3.79 | 3.52 |
| winogrande | 1,267 | 1.01 | 1.27 | 0.73 | 0.28 | 1.43 | 2.72 | 2.64 | 2.68 |
| gsm8k | 1,319 | 1.02 | 1.26 | 0.88 | 0.89 | 1.29 | 1.65 | 1.60 | 1.63 |
| truthfulqa | 817 | 1.02 | 1.92 | 3.46 | 1.67 | 3.24 | 3.30 | 3.94 | 3.02 |
| gpqa | 1,192 | 1.01 | 1.10 | 0.35 | 1.07 | 1.20 | 1.57 | 1.62 | 1.50 |
| math_level5 | 1,324 | 1.01 | 1.15 | 0.39 | 0.24 | 1.35 | 1.72 | 1.68 | 1.31 |
| musr | 756 | 0.98 | 1.36 | 1.55 | 0.93 | 1.54 | 4.34 | 3.39 | 3.71 |

## What it shows

**The gain comes from the estimator, not from the selection.**

- p-IRT on a plain random sample is about as efficient as p-IRT on the IRT anchors from n = 100
  up (2.68 against 2.72 at n = 100; 1.98 against 1.96 at n = 500). The anchors add something
  only at n = 25 and 50.
- The IRT anchors on their own, with a plain mean, are no better than a random sample from
  n = 100 (0.93) and much worse at n = 500 (0.37). They are biased downward, by 0.007 to 0.02.
- The cluster weights repair most of that: with the weighted mean the same anchors reach 1.75
  at n = 25 and stay above 1.2.

**The IRT estimators roughly halve the error.** MAE at n = 100 is 0.018 against 0.032 for
random sampling, and they are nearly unbiased (about 0.002 or less). gp-IRT and p-IRT are close up
to n = 200; at n = 500 gp-IRT is clearly worse (1.51 against 1.96).

**No forced interval is honest.**

- For the IRT estimators it covers 99.7% to 99.9%. Its width is that of the weighted mean of
  the same anchors, which ignores the accuracy the model adds. An interval of the right size
  would be about 0.6 times as wide at n = 100.
- For the IRT anchors with a plain mean it under-covers as the budget grows (78% at n = 500,
  9.7% on the worst task), because the estimate is biased and the interval shrinks around it.
- For the score-vector anchors it is about twice as wide as random sampling's.

**BestRand is the steady one.** Efficiency 1.25 to 1.36 at every budget, no bias, on every task
(1.07 at worst), with intervals as wide as random sampling's that cover 96% to 98%.

**Simple random sampling's t interval** covers 94% to 95% in the median but only 64.5% on the
worst task at n = 25 (tasks where many systems score near zero). The exact interval is the
remedy there (see `docs/srs_results.md`).

## Limits

- A random split of systems: targets resemble history, which flatters every method that learns
  from history. The last section repeats the study with the top-score split. The chronological
  split has not been run.
- One seed. 20 replications for the clustering methods.
- One IRT model per task in this study; the joint modes are in the next section.
- Small tasks only. MMLU, HellaSwag, MMLU-Pro and BBH are not in this study.
- The forced intervals are a diagnostic. None of these methods has an interval of its own yet.

## The six-task leaderboard suite: per task, joint parameters, joint

Added 2026-11-18. Config: `configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml`. Data:
`reports/tinybenchmarks_leaderboard_v1_suite.csv`; replications under
`data/replays/tinybenchmarks_leaderboard_v1_suite/`. Run time: 4 hours 16 minutes on a CPU
(with other jobs running), of which the joint fit over 28,659 items took about 90 minutes.

| Setting | Value |
|---|---|
| Tasks | mmlu, arc_challenge, hellaswag, winogrande, gsm8k, truthfulqa, replayed together on the systems that have all six |
| Systems | random split, seed 0: 3,233 history, 400 targets |
| Budgets | 10, 30, 60, 100 items **per task**, as in the paper |
| Replications | 1,000 for random sampling; 20 for every other method |

Three ways of using the IRT model, as the authors do:

| Mode | Item parameters fitted on | A system's ability fitted on |
|---|---|---|
| Per task | one task | its answers on that task |
| Joint parameters, per-task ability | all six tasks | its answers on that task |
| Joint | all six tasks | its answers on all six tasks |

**MAE** (median over the 6 tasks, [lowest task, highest task])

| Model, then selector and estimator | n = 10 | n = 30 | n = 60 | n = 100 |
|---|---|---|---|---|
| Random sample, mean | 0.116 [0.099, 0.124] | 0.064 [0.056, 0.069] | 0.045 [0.040, 0.049] | 0.034 [0.030, 0.038] |
| Score-vector anchors, weighted mean | 0.042 [0.021, 0.062] | 0.032 [0.013, 0.044] | 0.025 [0.011, 0.035] | 0.021 [0.010, 0.032] |
| Per task: IRT anchors, plain mean | 0.078 [0.058, 0.095] | 0.052 [0.042, 0.093] | 0.041 [0.034, 0.086] | 0.036 [0.028, 0.077] |
| Per task: IRT anchors, gp-IRT | 0.064 [0.041, 0.079] | 0.033 [0.022, 0.044] | 0.023 [0.015, 0.032] | 0.017 [0.012, 0.024] |
| Joint parameters: IRT anchors, plain mean | 0.084 [0.075, 0.085] | 0.055 [0.039, 0.069] | 0.045 [0.034, 0.059] | 0.041 [0.026, 0.067] |
| Joint parameters: IRT anchors, weighted mean | 0.065 [0.033, 0.082] | 0.040 [0.021, 0.055] | 0.028 [0.016, 0.040] | 0.022 [0.013, 0.031] |
| Joint parameters, per-task ability: gp-IRT | 0.068 [0.040, 0.084] | 0.042 [0.033, 0.051] | 0.029 [0.022, 0.035] | 0.021 [0.018, 0.026] |
| Joint: IRT anchors, p-IRT | 0.072 [0.037, 0.109] | 0.027 [0.016, 0.047] | 0.021 [0.012, 0.033] | 0.019 [0.010, 0.028] |
| Joint: IRT anchors, gp-IRT | 0.064 [0.037, 0.087] | 0.022 [0.016, 0.043] | 0.018 [0.012, 0.032] | 0.017 [0.010, 0.025] |
| Joint: random sample, p-IRT | 0.062 [0.039, 0.106] | 0.028 [0.017, 0.050] | 0.022 [0.013, 0.034] | 0.020 [0.012, 0.029] |

**Efficiency** (median over the 6 tasks, [lowest task, highest task])

| Model, then selector and estimator | n = 10 | n = 30 | n = 60 | n = 100 |
|---|---|---|---|---|
| Random sample, mean | 0.97 [0.96, 1.02] | 1.00 [1.00, 1.04] | 0.99 [0.97, 1.05] | 1.01 [0.98, 1.02] |
| Score-vector anchors, weighted mean | 5.85 [2.36, 23.57] | 3.72 [1.63, 19.28] | 2.89 [1.20, 11.27] | 2.17 [0.88, 9.30] |
| Per task: IRT anchors, plain mean | 2.16 [1.19, 4.10] | 1.53 [0.49, 2.11] | 1.18 [0.30, 1.62] | 0.96 [0.22, 1.30] |
| Per task: IRT anchors, gp-IRT | 2.68 [1.59, 7.94] | 3.23 [1.63, 9.03] | 3.55 [1.56, 9.89] | 3.51 [1.60, 9.93] |
| Joint parameters: IRT anchors, plain mean | 2.03 [1.44, 2.31] | 1.39 [0.90, 2.38] | 1.21 [0.56, 1.54] | 0.89 [0.28, 1.43] |
| Joint parameters: IRT anchors, weighted mean | 2.92 [1.51, 11.10] | 2.66 [1.14, 8.78] | 2.63 [1.05, 7.40] | 2.32 [0.97, 6.86] |
| Joint parameters, per-task ability: gp-IRT | 2.71 [1.44, 7.53] | 2.08 [1.58, 3.73] | 2.32 [1.43, 3.43] | 2.69 [1.39, 4.23] |
| Joint: IRT anchors, p-IRT | 2.42 [0.94, 9.84] | 4.60 [1.64, 15.39] | 3.57 [1.53, 11.30] | 2.48 [1.28, 8.24] |
| Joint: IRT anchors, gp-IRT | 2.96 [1.46, 9.97] | 6.76 [1.78, 15.87] | 4.84 [1.58, 12.11] | 3.27 [1.48, 9.41] |
| Joint: random sample, p-IRT | 3.29 [0.93, 8.73] | 4.55 [1.41, 12.72] | 3.31 [1.43, 10.11] | 2.38 [1.12, 7.01] |

**Coverage of the 95% interval** (median over the 6 tasks, [lowest task, highest task])

| Model, then selector and estimator | n = 10 | n = 30 | n = 60 | n = 100 |
|---|---|---|---|---|
| Random sample, mean | 92.8% [77.1%, 93.7%] | 94.5% [83.8%, 94.9%] | 94.6% [86.9%, 95.4%] | 94.8% [89.3%, 95.3%] |
| Score-vector anchors, weighted mean | 99.4% [80.3%, 99.9%] | 99.7% [86.0%, 100.0%] | 99.9% [89.6%, 100.0%] | 99.8% [91.1%, 100.0%] |
| Per task: IRT anchors, plain mean | 98.8% [82.3%, 99.9%] | 98.7% [86.2%, 99.7%] | 97.3% [77.6%, 98.9%] | 93.6% [61.0%, 98.0%] |
| Per task: IRT anchors, gp-IRT | 99.1% [81.9%, 100.0%] | 99.9% [86.9%, 100.0%] | 99.9% [90.7%, 100.0%] | 100.0% [93.1%, 100.0%] |
| Joint parameters: IRT anchors, plain mean | 99.7% [80.3%, 100.0%] | 98.4% [86.8%, 99.8%] | 97.0% [89.6%, 99.1%] | 93.6% [70.1%, 97.5%] |
| Joint parameters: IRT anchors, weighted mean | 99.6% [80.8%, 100.0%] | 99.7% [87.4%, 100.0%] | 99.5% [90.0%, 100.0%] | 99.6% [92.2%, 100.0%] |
| Joint parameters, per-task ability: gp-IRT | 99.6% [80.8%, 100.0%] | 99.3% [87.9%, 100.0%] | 99.7% [90.3%, 100.0%] | 99.8% [92.5%, 100.0%] |
| Joint: IRT anchors, p-IRT | 99.9% [78.7%, 100.0%] | 100.0% [87.5%, 100.0%] | 99.8% [89.0%, 100.0%] | 99.7% [89.4%, 100.0%] |
| Joint: IRT anchors, gp-IRT | 99.9% [80.7%, 100.0%] | 100.0% [88.3%, 100.0%] | 99.8% [90.7%, 100.0%] | 99.8% [92.8%, 100.0%] |
| Joint: random sample, p-IRT | 97.0% [78.5%, 99.0%] | 99.8% [85.6%, 100.0%] | 99.6% [88.8%, 100.0%] | 99.0% [86.9%, 100.0%] |

**Interval width** (median over the 6 tasks, [lowest task, highest task])

| Model, then selector and estimator | n = 10 | n = 30 | n = 60 | n = 100 |
|---|---|---|---|---|
| Random sample, mean | 0.605 [0.483, 0.635] | 0.332 [0.279, 0.354] | 0.226 [0.194, 0.245] | 0.170 [0.147, 0.188] |
| Score-vector anchors, weighted mean | 0.709 [0.533, 0.855] | 0.477 [0.370, 0.691] | 0.405 [0.312, 0.618] | 0.363 [0.258, 0.572] |
| Per task: IRT anchors, plain mean | 0.640 [0.521, 0.690] | 0.349 [0.282, 0.361] | 0.239 [0.197, 0.249] | 0.179 [0.151, 0.190] |
| Per task: IRT anchors, gp-IRT | 0.652 [0.520, 0.726] | 0.363 [0.298, 0.438] | 0.255 [0.213, 0.299] | 0.196 [0.165, 0.225] |
| Joint parameters: IRT anchors, plain mean | 0.660 [0.486, 0.714] | 0.343 [0.281, 0.364] | 0.234 [0.195, 0.249] | 0.177 [0.149, 0.191] |
| Joint parameters: IRT anchors, weighted mean | 0.700 [0.496, 0.797] | 0.382 [0.289, 0.442] | 0.265 [0.209, 0.306] | 0.205 [0.166, 0.236] |
| Joint parameters, per-task ability: gp-IRT | 0.702 [0.504, 0.793] | 0.382 [0.291, 0.442] | 0.265 [0.210, 0.306] | 0.205 [0.166, 0.236] |
| Joint: IRT anchors, p-IRT | 0.721 [0.522, 0.793] | 0.382 [0.292, 0.442] | 0.265 [0.210, 0.306] | 0.205 [0.167, 0.236] |
| Joint: IRT anchors, gp-IRT | 0.722 [0.519, 0.793] | 0.382 [0.291, 0.442] | 0.265 [0.210, 0.306] | 0.205 [0.166, 0.236] |
| Joint: random sample, p-IRT | 0.605 [0.493, 0.680] | 0.330 [0.279, 0.356] | 0.226 [0.194, 0.246] | 0.170 [0.148, 0.189] |

**Efficiency by task at n = 100**

| Task | Items | Random sample, mean | Score-vector anchors, weighted mean | Per task: IRT anchors, plain mean | Per task: IRT anchors, gp-IRT | Joint parameters: IRT anchors, plain mean | Joint parameters: IRT anchors, weighted mean | Joint parameters, per-task ability: gp-IRT | Joint: IRT anchors, p-IRT | Joint: IRT anchors, gp-IRT | Joint: random sample, p-IRT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mmlu | 14,042 | 1.00 | 1.83 | 0.72 | 2.88 | 0.82 | 2.62 | 2.41 | 2.15 | 2.56 | 2.20 |
| arc_challenge | 1,172 | 0.98 | 2.50 | 1.03 | 4.05 | 0.95 | 2.34 | 3.23 | 5.74 | 5.68 | 5.55 |
| hellaswag | 10,042 | 1.02 | 9.30 | 1.06 | 9.93 | 0.57 | 6.86 | 4.23 | 8.24 | 9.41 | 7.01 |
| winogrande | 1,267 | 1.01 | 0.91 | 0.22 | 3.04 | 0.28 | 0.97 | 1.85 | 2.68 | 2.81 | 2.56 |
| gsm8k | 1,319 | 1.02 | 0.88 | 0.89 | 1.60 | 1.38 | 1.31 | 1.39 | 1.28 | 1.48 | 1.12 |
| truthfulqa | 817 | 1.02 | 3.87 | 1.30 | 3.98 | 1.43 | 2.30 | 2.97 | 2.28 | 3.73 | 2.02 |

### What it shows

- **Pooling a system's answers across tasks helps most at small budgets.** Joint gp-IRT has a
  median efficiency of 6.8 at 30 items per task and 4.8 at 60, against 3.2 and 3.6 for the
  per-task model. At 100 items the per-task model is as good (3.5 against 3.3), and at 10 the
  two are close (2.7 and 3.0).
- **Joint item parameters without pooled answers do not help.** With each task's ability fitted
  from its own items, the joint model (2.1 to 2.7) is worse than the per-task model at 30 to
  100 items. The gain of the joint mode comes from the ability, not from the item parameters.
- **Again the estimator matters more than the selection.** Joint p-IRT on a random sample per
  task (3.3, 4.6, 3.3, 2.4) does about as well as joint p-IRT on the IRT anchors (2.4, 4.6,
  3.6, 2.5).
- **The anchors alone are not better than a random sample at 100 items** (plain mean: 0.96 per
  task, 0.89 joint), and their forced interval falls below its level there (93.6%). At 10 and
  30 items they are better (about 2.1 and 1.5).
- **Score-vector anchors with the weighted mean are strong at very small budgets** (5.9 at 10
  items), falling to 2.2 at 100, with intervals about twice as wide as random sampling's.
- **The forced intervals of the model-based estimators cover 99% or more** at every budget:
  far wider than the estimators' accuracy warrants.
- **Tasks differ a great deal.** At 100 items the best method reaches 9.9 on HellaSwag and 1.6
  on GSM8K.

The limits of the per-task study apply here too: a random split, one seed, 20 replications for
the clustering methods. The joint mode needs a new system to be run on all six tasks.

## The top-score split: targets better than anything in the history

Written 2026-11-18. The per-task study above, repeated with one change: the split of systems.
On each task the 30% of systems that score highest are the targets and the methods learn
from the other 70%. Every target is therefore above every history system, which is how a new
frontier model looks to a method that learned from older ones. The random split flatters
methods that learn from history; this split is the opposite extreme.

Config: `configs/replay_tinybenchmarks_small_tasks_top_score.yaml`. Data:
`reports/tinybenchmarks_small_tasks_top_score.csv`; replications under
`data/replays/tinybenchmarks_small_tasks_top_score/`. Same tasks, budgets, methods, IRT recipe
and replication counts as above; 400 targets per task (the first 400 of the top 30% in the
cache's order of systems); a new IRT fit per task, since the history differs.

The targets differ between the two studies, so MAE and interval width should be compared
within a study (against the random sample's row), not across the two. Efficiency, coverage and
bias can be compared across.

### The four measures, by method and budget

**MAE** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.073 [0.062, 0.078] | 0.051 [0.040, 0.055] | 0.035 [0.028, 0.037] | 0.023 [0.019, 0.024] | 0.012 [0.009, 0.013] |
| BestRand (5 probes), mean | 0.063 [0.052, 0.072] | 0.045 [0.035, 0.050] | 0.031 [0.024, 0.035] | 0.020 [0.015, 0.023] | 0.010 [0.007, 0.012] |
| Score-vector anchors, weighted mean | 0.074 [0.018, 0.181] | 0.059 [0.017, 0.171] | 0.049 [0.013, 0.154] | 0.042 [0.011, 0.129] | 0.035 [0.006, 0.070] |
| IRT anchors, plain mean | 0.060 [0.043, 0.092] | 0.048 [0.036, 0.074] | 0.039 [0.031, 0.074] | 0.029 [0.024, 0.065] | 0.019 [0.013, 0.045] |
| IRT anchors, weighted mean | 0.056 [0.037, 0.067] | 0.039 [0.029, 0.049] | 0.029 [0.021, 0.035] | 0.021 [0.014, 0.025] | 0.009 [0.008, 0.015] |
| IRT anchors, p-IRT | 0.049 [0.037, 0.062] | 0.038 [0.026, 0.044] | 0.030 [0.021, 0.033] | 0.021 [0.016, 0.028] | 0.013 [0.011, 0.018] |
| IRT anchors, gp-IRT | 0.046 [0.037, 0.062] | 0.035 [0.026, 0.044] | 0.024 [0.019, 0.031] | 0.018 [0.013, 0.022] | 0.009 [0.008, 0.013] |
| Random sample, p-IRT | 0.055 [0.038, 0.079] | 0.038 [0.029, 0.050] | 0.029 [0.023, 0.033] | 0.021 [0.016, 0.028] | 0.011 [0.009, 0.020] |

**Efficiency** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 1.01 [0.93, 1.02] | 0.99 [0.97, 1.08] | 1.01 [0.97, 1.04] | 1.00 [0.99, 1.07] | 1.02 [0.98, 1.05] |
| BestRand (5 probes), mean | 1.18 [1.09, 1.61] | 1.20 [1.09, 1.69] | 1.19 [1.07, 1.70] | 1.24 [1.12, 1.90] | 1.26 [1.12, 2.01] |
| Score-vector anchors, weighted mean | 0.92 [0.19, 9.31] | 0.69 [0.10, 5.36] | 0.49 [0.06, 4.58] | 0.28 [0.04, 2.89] | 0.13 [0.04, 2.32] |
| IRT anchors, plain mean | 1.56 [0.58, 2.30] | 1.21 [0.47, 1.61] | 0.83 [0.25, 1.30] | 0.64 [0.16, 1.04] | 0.37 [0.08, 1.03] |
| IRT anchors, weighted mean | 1.90 [1.24, 3.08] | 1.57 [1.18, 2.30] | 1.56 [1.10, 2.01] | 1.31 [0.94, 2.11] | 1.18 [0.75, 1.69] |
| IRT anchors, p-IRT | 1.95 [1.41, 3.93] | 1.43 [1.14, 3.64] | 1.43 [0.86, 2.66] | 1.21 [0.54, 1.96] | 0.91 [0.30, 1.43] |
| IRT anchors, gp-IRT | 2.14 [1.44, 4.25] | 1.58 [1.36, 3.73] | 1.53 [1.29, 3.28] | 1.40 [1.27, 3.21] | 1.30 [1.03, 1.85] |
| Random sample, p-IRT | 1.34 [0.90, 4.11] | 1.43 [1.07, 3.48] | 1.29 [0.91, 2.38] | 1.29 [0.55, 2.32] | 1.31 [0.31, 2.01] |

**Coverage of the 95% interval** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 94.0% [91.6%, 94.9%] | 94.5% [93.7%, 94.8%] | 94.8% [94.5%, 95.4%] | 94.9% [94.4%, 95.8%] | 95.1% [94.9%, 95.4%] |
| BestRand (5 probes), mean | 96.1% [93.9%, 98.0%] | 96.4% [95.3%, 98.2%] | 96.7% [95.7%, 98.3%] | 96.9% [96.1%, 99.1%] | 97.2% [96.2%, 99.2%] |
| Score-vector anchors, weighted mean | 99.7% [76.9%, 100.0%] | 99.9% [72.3%, 100.0%] | 99.6% [72.0%, 100.0%] | 99.4% [67.5%, 100.0%] | 98.7% [66.0%, 100.0%] |
| IRT anchors, plain mean | 98.5% [94.7%, 99.0%] | 96.1% [89.1%, 98.4%] | 92.9% [66.2%, 97.5%] | 90.1% [40.2%, 95.6%] | 74.6% [9.8%, 95.2%] |
| IRT anchors, weighted mean | 98.8% [96.8%, 99.6%] | 99.1% [97.1%, 99.9%] | 99.4% [97.4%, 99.5%] | 98.8% [97.2%, 99.8%] | 98.0% [95.2%, 99.3%] |
| IRT anchors, p-IRT | 99.7% [98.4%, 100.0%] | 99.2% [98.6%, 100.0%] | 99.0% [98.5%, 99.6%] | 99.1% [92.6%, 99.2%] | 97.4% [73.5%, 99.5%] |
| IRT anchors, gp-IRT | 99.8% [98.4%, 100.0%] | 99.8% [98.7%, 100.0%] | 99.7% [98.7%, 99.9%] | 99.5% [98.7%, 99.7%] | 98.5% [97.8%, 99.7%] |
| Random sample, p-IRT | 97.2% [93.0%, 100.0%] | 97.2% [95.7%, 99.8%] | 96.8% [95.8%, 99.5%] | 98.0% [88.3%, 99.5%] | 97.1% [65.2%, 99.0%] |

**Interval width** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | 0.377 [0.290, 0.404] | 0.257 [0.206, 0.273] | 0.176 [0.142, 0.184] | 0.118 [0.095, 0.121] | 0.059 [0.046, 0.064] |
| BestRand (5 probes), mean | 0.377 [0.289, 0.405] | 0.257 [0.207, 0.274] | 0.176 [0.142, 0.184] | 0.118 [0.096, 0.121] | 0.059 [0.046, 0.064] |
| Score-vector anchors, weighted mean | 0.499 [0.390, 0.652] | 0.465 [0.313, 0.557] | 0.416 [0.255, 0.488] | 0.348 [0.193, 0.506] | 0.151 [0.103, 0.494] |
| IRT anchors, plain mean | 0.379 [0.328, 0.409] | 0.258 [0.224, 0.275] | 0.177 [0.149, 0.185] | 0.118 [0.098, 0.123] | 0.061 [0.044, 0.064] |
| IRT anchors, weighted mean | 0.398 [0.314, 0.433] | 0.281 [0.240, 0.307] | 0.196 [0.164, 0.217] | 0.136 [0.113, 0.149] | 0.070 [0.054, 0.077] |
| IRT anchors, p-IRT | 0.398 [0.332, 0.433] | 0.281 [0.241, 0.307] | 0.196 [0.164, 0.217] | 0.136 [0.113, 0.149] | 0.070 [0.054, 0.077] |
| IRT anchors, gp-IRT | 0.398 [0.332, 0.433] | 0.281 [0.241, 0.307] | 0.196 [0.164, 0.217] | 0.136 [0.113, 0.149] | 0.070 [0.054, 0.077] |
| Random sample, p-IRT | 0.380 [0.286, 0.405] | 0.256 [0.202, 0.273] | 0.175 [0.139, 0.184] | 0.119 [0.095, 0.121] | 0.059 [0.046, 0.064] |

**Bias** (median over the 7 tasks, [lowest task, highest task])

| Selector, then estimator | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| Random sample, mean | -0.000 [-0.004, +0.006] | +0.000 [-0.002, +0.003] | +0.000 [-0.002, +0.002] | -0.000 [-0.001, +0.001] | -0.000 [-0.001, +0.000] |
| BestRand (5 probes), mean | -0.000 [-0.003, +0.003] | +0.000 [-0.001, +0.001] | -0.000 [-0.001, +0.001] | -0.000 [-0.000, +0.001] | -0.000 [-0.000, +0.000] |
| Score-vector anchors, weighted mean | -0.065 [-0.164, +0.002] | -0.049 [-0.151, +0.001] | -0.040 [-0.136, -0.001] | -0.038 [-0.109, +0.000] | -0.020 [-0.069, -0.000] |
| IRT anchors, plain mean | +0.016 [-0.038, +0.081] | +0.019 [-0.060, +0.069] | +0.027 [-0.057, +0.073] | +0.025 [-0.054, +0.065] | +0.018 [-0.043, +0.045] |
| IRT anchors, weighted mean | -0.002 [-0.015, +0.015] | -0.014 [-0.016, +0.018] | -0.003 [-0.009, +0.013] | +0.001 [-0.007, +0.006] | +0.000 [-0.006, +0.006] |
| IRT anchors, p-IRT | -0.007 [-0.040, +0.016] | -0.018 [-0.040, +0.006] | -0.010 [-0.032, +0.000] | -0.012 [-0.028, -0.002] | -0.011 [-0.018, +0.004] |
| IRT anchors, gp-IRT | -0.006 [-0.036, +0.013] | -0.017 [-0.033, +0.007] | -0.010 [-0.023, -0.002] | -0.005 [-0.015, -0.003] | -0.004 [-0.006, +0.005] |
| Random sample, p-IRT | -0.008 [-0.046, +0.009] | -0.006 [-0.037, +0.005] | -0.009 [-0.031, +0.009] | -0.008 [-0.028, +0.003] | -0.004 [-0.020, +0.004] |

A negative bias means the method scores the targets lower than they are.

### Against the random split

**The two splits side by side at n = 100** (median over the 7 tasks; random split, then top-score split)

| Selector, then estimator | MAE | Efficiency | Coverage | Width | Bias |
|---|---|---|---|---|---|
| Random sample, mean | 0.032, 0.035 | 1.01, 1.01 | 94.7%, 94.8% | 0.160, 0.176 | +0.000, +0.000 |
| BestRand (5 probes), mean | 0.028, 0.031 | 1.27, 1.19 | 97.0%, 96.7% | 0.160, 0.176 | -0.000, -0.000 |
| Score-vector anchors, weighted mean | 0.028, 0.049 | 0.88, 0.49 | 99.7%, 99.6% | 0.298, 0.416 | -0.009, -0.040 |
| IRT anchors, plain mean | 0.033, 0.039 | 0.93, 0.83 | 95.2%, 92.9% | 0.174, 0.177 | -0.007, +0.027 |
| IRT anchors, weighted mean | 0.025, 0.029 | 1.43, 1.56 | 98.8%, 99.4% | 0.189, 0.196 | +0.001, -0.003 |
| IRT anchors, p-IRT | 0.018, 0.030 | 2.72, 1.43 | 99.9%, 99.0% | 0.189, 0.196 | +0.002, -0.010 |
| IRT anchors, gp-IRT | 0.018, 0.024 | 2.64, 1.53 | 99.8%, 99.7% | 0.189, 0.196 | +0.001, -0.010 |
| Random sample, p-IRT | 0.019, 0.029 | 2.68, 1.29 | 99.7%, 96.8% | 0.158, 0.175 | +0.001, -0.009 |

**The two splits side by side at n = 500** (median over the 7 tasks; random split, then top-score split)

| Selector, then estimator | MAE | Efficiency | Coverage | Width | Bias |
|---|---|---|---|---|---|
| Random sample, mean | 0.011, 0.012 | 1.01, 1.02 | 95.0%, 95.1% | 0.054, 0.059 | -0.000, -0.000 |
| BestRand (5 probes), mean | 0.009, 0.010 | 1.36, 1.26 | 97.8%, 97.2% | 0.054, 0.059 | +0.000, -0.000 |
| Score-vector anchors, weighted mean | 0.013, 0.035 | 0.51, 0.13 | 99.3%, 98.7% | 0.139, 0.151 | -0.005, -0.020 |
| IRT anchors, plain mean | 0.019, 0.019 | 0.37, 0.37 | 78.1%, 74.6% | 0.055, 0.061 | -0.008, +0.018 |
| IRT anchors, weighted mean | 0.009, 0.009 | 1.23, 1.18 | 98.6%, 98.0% | 0.063, 0.070 | +0.001, +0.000 |
| IRT anchors, p-IRT | 0.007, 0.013 | 1.96, 0.91 | 99.7%, 97.4% | 0.063, 0.070 | -0.000, -0.011 |
| IRT anchors, gp-IRT | 0.008, 0.009 | 1.51, 1.30 | 99.4%, 98.5% | 0.063, 0.070 | +0.000, -0.004 |
| Random sample, p-IRT | 0.008, 0.011 | 1.98, 1.31 | 99.0%, 97.1% | 0.054, 0.059 | -0.000, -0.004 |

**Efficiency by task at n = 100, top-score split**

| Selector, then estimator | arc_challenge | winogrande | gsm8k | truthfulqa | gpqa | math_level5 | musr |
|---|---|---|---|---|---|---|---|
| Random sample, mean | 0.97 | 1.03 | 1.01 | 1.04 | 1.01 | 1.00 | 0.99 |
| BestRand (5 probes), mean | 1.45 | 1.17 | 1.20 | 1.70 | 1.07 | 1.13 | 1.19 |
| Score-vector anchors, weighted mean | 0.60 | 4.58 | 0.15 | 0.49 | 0.19 | 0.06 | 0.78 |
| IRT anchors, plain mean | 1.09 | 0.30 | 1.30 | 0.83 | 0.87 | 0.25 | 0.82 |
| IRT anchors, weighted mean | 2.01 | 1.83 | 1.16 | 1.93 | 1.10 | 1.30 | 1.56 |
| IRT anchors, p-IRT | 2.66 | 0.86 | 1.29 | 1.01 | 1.43 | 1.45 | 1.77 |
| IRT anchors, gp-IRT | 3.28 | 1.51 | 1.29 | 1.69 | 1.40 | 1.53 | 2.42 |
| Random sample, p-IRT | 2.38 | 0.91 | 1.40 | 1.13 | 1.19 | 1.29 | 2.07 |

**Bias by task at n = 100, top-score split (and random split)**

| Selector, then estimator | arc_challenge | winogrande | gsm8k | truthfulqa | gpqa | math_level5 | musr |
|---|---|---|---|---|---|---|---|
| Random sample, mean | -0.002 (-0.001) | +0.000 (-0.000) | +0.000 (+0.000) | -0.000 (-0.000) | +0.002 (+0.001) | +0.001 (+0.000) | +0.001 (+0.001) |
| BestRand (5 probes), mean | -0.000 (+0.001) | -0.001 (+0.000) | -0.001 (-0.001) | +0.001 (+0.001) | -0.000 (-0.001) | +0.000 (-0.000) | +0.001 (-0.000) |
| Score-vector anchors, weighted mean | -0.040 (-0.002) | -0.001 (+0.026) | -0.106 (-0.009) | -0.030 (+0.000) | -0.094 (-0.054) | -0.136 (-0.026) | -0.040 (-0.018) |
| IRT anchors, plain mean | +0.027 (-0.019) | -0.057 (-0.065) | -0.006 (-0.017) | +0.031 (-0.007) | +0.025 (+0.014) | +0.073 (+0.037) | +0.032 (+0.027) |
| IRT anchors, weighted mean | +0.013 (+0.002) | +0.002 (+0.012) | -0.008 (+0.001) | -0.003 (+0.003) | -0.009 (-0.010) | +0.003 (+0.000) | -0.004 (-0.001) |
| IRT anchors, p-IRT | -0.009 (+0.002) | -0.032 (+0.001) | -0.010 (+0.000) | -0.026 (+0.003) | +0.000 (+0.007) | -0.007 (-0.000) | -0.025 (+0.002) |
| IRT anchors, gp-IRT | -0.003 (+0.002) | -0.023 (+0.004) | -0.010 (+0.000) | -0.017 (+0.003) | -0.002 (+0.001) | -0.004 (-0.000) | -0.014 (+0.001) |
| Random sample, p-IRT | -0.009 (+0.001) | -0.031 (-0.002) | +0.009 (-0.001) | -0.023 (+0.001) | +0.001 (+0.006) | -0.002 (-0.001) | -0.021 (+0.001) |

### What it shows

**Methods that do not learn the estimate from history are untouched.** A random sample with
its mean has no bias and its t interval covers 94.0% to 95.1% in the median, as in the random
split. Its worst task at n = 25 covers 91.6% here against 64.5% there: the systems that broke
the t interval were those scoring near zero, and none of them is among the top 30%. BestRand
keeps most of its gain (efficiency 1.19 at n = 100 against 1.27, above 1 on every task at
every budget), stays unbiased, and its interval stays a little conservative (96% to 97%).

**The IRT estimators lose about half of their gain, and p-IRT loses all of it at large
budgets.** At n = 100 the efficiency of p-IRT on IRT anchors falls from 2.72 to 1.43, gp-IRT
from 2.64 to 1.53, and p-IRT on a random sample from 2.68 to 1.29. The cause is a bias that
the random split did not have: the model scores these systems about 1 point too low in the
median, and 2 to 3 points too low on Winogrande, TruthfulQA and MuSR. It has only seen weaker
systems, and it predicts the unseen items as they would have answered them. The bias does
not shrink as items are added (-0.011 at n = 500 for p-IRT) while the random sample's error
does, so p-IRT falls below a plain random sample at n = 500 (0.91 in the median, 0.30 on
TruthfulQA and 0.37 on Winogrande).

**gp-IRT is the one that holds.** It is above 1 on every task at every budget (lowest 1.03),
because its mix moves from the model's prediction towards the weighted mean of the observed
scores as the sample grows. Its bias falls from -0.010 at n = 100 to -0.004 at n = 500.

**The weighted mean on IRT anchors is as good here as in the random split** (1.56 at n = 100
against 1.43; bias -0.003). It uses the model only to choose the items and their weights; the
estimate itself is made of the system's own answers. At n = 100 it equals gp-IRT in the
median, though not on every task.

**Anchors chosen from score vectors fail.** Efficiency 0.49 at n = 100 and 0.13 at n = 500,
with a bias of -0.040 in the median and -0.136 on MATH level 5. Groups of items that history
systems answer alike are not groups that top systems answer alike. Winogrande is the
exception (4.58).

**IRT anchors with a plain mean are biased, as before, and now in the other direction**
(+0.027 at n = 100 against -0.007): the anchors are not a sample of the benchmark, and which
way they lean depends on who is answering.

**Forced intervals fail exactly where the bias is.** They still cover 98% or more where the
estimate is nearly unbiased and are still wider than the random sample's. Where the bias
dominates they fall well below the level: at n = 500, p-IRT on anchors covers 73.5% on
TruthfulQA, p-IRT on a random sample 65.2% on Winogrande, and the plain mean on anchors 9.8%
on Winogrande.

**In one sentence.** For a system unlike the history, what survives is what rests on the
system's own answers (a random sample, BestRand, the weighted mean, gp-IRT at larger budgets),
and what suffers is whatever lets the history's model speak for the unseen items.

### Limits

- One deterministic split, and the extreme case: a new model is rarely above every earlier one
  on every task.
- 20 replications for the anchor and IRT methods, as above.
- The IRT fit drew its 300 systems evenly from the history. Whether drawing them near the top
  (`focus`) reduces the bias is experiment 2 of `docs/planned_experiments.md`; this section is
  its baseline.
- The models run here are not in this study: they have no results on these seven tasks. They
  enter the same question through the leave-one-out study (experiment 1).
