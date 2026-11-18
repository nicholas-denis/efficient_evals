# BestRand: agreement with the reference, and results on the cached data

Run on 2026-11-17. Two questions: does our `BestRand` do what the reference implementation does, and how much
does it gain over simple random sampling on the data we hold?

## Findings

- **Our implementation selects the same items as the reference.** With the reference's data, split and random
  streams, all 720 selections in its test fixture are reproduced exactly (12 benchmarks, 6 budgets, 10 seeds).
- **Our replay reproduces the reference's published errors.** Over 144 benchmark-and-budget cells, the
  mean absolute error differs from the published one by -0.1% on average for
  BestRand and -0.0% for random sampling. Two BestRand cells are about 4 standard errors off with replay seed 0, and agree with other seeds (section 1).
- **BestRand beats simple random sampling on every cached task.** With the paper's settings (5 probes), squared
  error on the 11 leaderboard tasks is lower by a factor of 1.08 to 2.30 (median 1.28); that is the
  efficiency column below. The RMSE is 3% to 34% lower.
- **The gain varies a lot by task.** It is smallest on gpqa (leaderboard v2) and largest on truthfulqa
  (leaderboard v1).
- **Unlucky subsets become rarer.** The 95th percentile over replications of the error across systems drops by
  3% to 55% with 5 probes.
- **More probes help.** The median efficiency on the leaderboard tasks rises from 1.28 with 5 probes to
  1.46 with 50 and 1.57 with 500. The paper uses 5 because probes cost evaluations; where
  full results of many past systems already exist, more probes are free.
- **It also works with a short history.** On the HELM tasks (48 history systems, frontier models) the efficiency
  with 5 probes is 1.25 to 1.77.
- **Bias.** None found. With replay seed 0, BestRand at n = 50 on MMLU and MMLU-Pro shows a mean error of +0.002 to +0.003, about 3.5 standard errors. Rerun with seeds 1 to 4, the pooled mean error is +0.0002 (standard error 0.0004) on MMLU and within 1.5 standard errors of zero on MMLU-Pro. These are the only cells more than 3 standard errors from zero, and in every cell the mean error is at most 5% of the RMSE.
- **No interval.** BestRand gives a point estimate. Its items were chosen by a search, so the interval of a simple
  random sample does not apply to them. A separate study measured what happens if it is applied anyway:
  averaged over the 10 leaderboard tasks with binary scores, at n = 200 a nominal 95% t interval covers 93.9% for a real simple random sample, 96.3% for BestRand with 5 probes and 97.1% with 50 probes. See `reports/bestrand_coverage/index.html`.

## 1. Agreement with the reference implementation

```sh
uv run --no-sync python scripts/check_bestrand_reference.py --replications 500 \
    --output reports/bestrand_reference_check.csv
```

Both checks use the reference's own split: its 5 construction models as the history, all used as probes, and
its 20 test models as targets.

**Exact check.** `draw_pool` and `best_of_candidates`, given the reference's random streams, select the same
items as the reference in 720 of 720 cases, with the same error. Two details mattered: exact ties between
candidate subsets are common at small budgets, and the reference breaks them by the items' positions in the
benchmark.

**End-to-end check.** Our `replay`, with our own random streams and 500 replications, against the errors the
reference publishes from 10,000 seeds. Cells show the mean absolute error in percentage points, ours then the
reference's, with the difference in standard errors in brackets.

| Benchmark | Method | 2% of items | 5% of items | 10% of items | 15% of items | 20% of items | 50% of items |
|---|---|---|---|---|---|---|---|
| arc-challenge | BestRand | 6.23 / 6.25 (-0.3) | 3.90 / 3.82 (+1.8) | 2.60 / 2.61 (-0.2) | 1.97 / 2.03 (-2.8) | 1.67 / 1.67 (-0.2) | 0.82 / 0.81 (+1.1) |
|  | Random | 7.64 / 7.73 (-0.7) | 4.75 / 4.73 (+0.3) | 3.32 / 3.26 (+1.2) | 2.52 / 2.58 (-1.6) | 2.18 / 2.19 (-0.4) | 1.10 / 1.09 (+0.5) |
| bbh | BestRand | 3.18 / 3.19 (-0.1) | 2.02 / 1.99 (+1.7) | 1.37 / 1.36 (+0.9) | 1.07 / 1.07 (-0.2) | 0.88 / 0.89 (-1.1) | 0.44 / 0.44 (+0.2) |
|  | Random | 3.54 / 3.56 (-0.7) | 2.21 / 2.22 (-0.2) | 1.50 / 1.52 (-1.4) | 1.21 / 1.21 (+0.1) | 1.03 / 1.02 (+0.6) | 0.51 / 0.51 (+0.6) |
| gpqa | BestRand | 10.48 / 10.56 (-0.8) | 6.70 / 6.64 (+1.0) | 4.48 / 4.53 (-1.1) | 3.54 / 3.58 (-1.3) | 3.00 / 3.00 (-0.0) | 1.48 / 1.49 (-0.3) |
|  | Random | 10.72 / 10.82 (-0.9) | 6.79 / 6.87 (-1.1) | 4.68 / 4.66 (+0.4) | 3.71 / 3.71 (-0.1) | 3.15 / 3.12 (+1.2) | 1.56 / 1.56 (-0.2) |
| gsm8k | BestRand | 4.88 / 4.87 (+0.2) | 2.98 / 2.99 (-0.3) | 2.10 / 2.04 (+2.5) | 1.60 / 1.62 (-1.2) | 1.36 / 1.35 (+0.8) | 0.67 / 0.67 (+0.1) |
|  | Random | 5.18 / 5.27 (-1.3) | 3.26 / 3.24 (+0.4) | 2.29 / 2.24 (+1.4) | 1.79 / 1.77 (+1.0) | 1.48 / 1.49 (-0.3) | 0.75 / 0.75 (+0.1) |
| hellaswag | BestRand | 1.79 / 1.81 (-0.5) | 1.11 / 1.10 (+0.2) | 0.75 / 0.72 (+2.4) | 0.54 / 0.55 (-1.4) | 0.44 / 0.44 (+0.8) | 0.21 / 0.20 (+1.2) |
|  | Random | 2.56 / 2.67 (-2.0) | 1.59 / 1.66 (-1.9) | 1.17 / 1.14 (+1.1) | 0.90 / 0.90 (+0.0) | 0.76 / 0.76 (-0.1) | 0.38 / 0.38 (+0.1) |
| ifeval | BestRand | 9.47 / 9.55 (-1.0) | 5.88 / 5.92 (-0.6) | 4.21 / 4.06 (+3.9) | 3.17 / 3.20 (-1.2) | 2.67 / 2.67 (+0.1) | 1.33 / 1.32 (+0.6) |
|  | Random | 10.35 / 10.43 (-0.7) | 6.48 / 6.49 (-0.0) | 4.53 / 4.48 (+1.0) | 3.56 / 3.52 (+1.1) | 3.01 / 2.97 (+1.4) | 1.50 / 1.48 (+1.0) |
| math | BestRand | 3.59 / 3.58 (+0.0) | 2.20 / 2.21 (-0.6) | 1.51 / 1.52 (-0.7) | 1.19 / 1.20 (-0.6) | 0.99 / 1.00 (-0.7) | 0.48 / 0.49 (-4.0) |
|  | Random | 4.10 / 3.95 (+2.5) | 2.48 / 2.46 (+0.6) | 1.69 / 1.70 (-0.4) | 1.37 / 1.34 (+1.6) | 1.11 / 1.13 (-1.2) | 0.57 / 0.57 (+0.4) |
| mmlu | BestRand | 2.05 / 2.02 (+1.0) | 1.24 / 1.26 (-0.8) | 0.86 / 0.86 (-0.1) | 0.68 / 0.68 (+0.6) | 0.56 / 0.56 (-0.1) | 0.28 / 0.28 (-1.4) |
|  | Random | 2.25 / 2.27 (-0.7) | 1.38 / 1.41 (-1.1) | 0.96 / 0.97 (-0.7) | 0.77 / 0.77 (-0.1) | 0.66 / 0.65 (+0.5) | 0.32 / 0.32 (-0.4) |
| mmlu-pro | BestRand | 2.06 / 2.08 (-0.5) | 1.30 / 1.29 (+0.7) | 0.86 / 0.89 (-2.2) | 0.69 / 0.70 (-0.1) | 0.58 / 0.58 (-0.8) | 0.28 / 0.29 (-1.1) |
|  | Random | 2.30 / 2.32 (-0.5) | 1.43 / 1.44 (-0.5) | 0.99 / 0.99 (-0.1) | 0.78 / 0.79 (-1.1) | 0.65 / 0.66 (-1.3) | 0.33 / 0.33 (+0.1) |
| musr | BestRand | 9.06 / 9.01 (+0.4) | 5.46 / 5.51 (-0.7) | 3.79 / 3.79 (+0.2) | 2.97 / 3.01 (-1.1) | 2.48 / 2.49 (-0.2) | 1.24 / 1.23 (+0.4) |
|  | Random | 9.90 / 10.04 (-1.1) | 6.05 / 6.19 (-1.9) | 4.24 / 4.24 (-0.1) | 3.36 / 3.40 (-0.9) | 2.89 / 2.83 (+1.5) | 1.41 / 1.41 (-0.2) |
| truthfulqa | BestRand | 6.30 / 6.34 (-0.4) | 3.88 / 3.85 (+0.6) | 2.59 / 2.60 (-0.3) | 1.98 / 2.00 (-0.9) | 1.64 / 1.64 (-0.2) | 0.78 / 0.79 (-0.3) |
|  | Random | 8.38 / 8.32 (+0.4) | 5.12 / 5.11 (+0.1) | 3.60 / 3.50 (+1.4) | 2.78 / 2.77 (+0.3) | 2.33 / 2.34 (-0.4) | 1.15 / 1.17 (-0.9) |
| winogrande | BestRand | 6.07 / 6.12 (-0.7) | 3.74 / 3.77 (-1.0) | 2.60 / 2.55 (+1.8) | 2.02 / 2.03 (-0.5) | 1.68 / 1.69 (-0.7) | 0.83 / 0.83 (+0.2) |
|  | Random | 7.03 / 6.75 (+2.8) | 4.12 / 4.17 (-0.9) | 2.88 / 2.86 (+0.4) | 2.28 / 2.27 (+0.4) | 1.90 / 1.91 (-0.4) | 0.97 / 0.95 (+1.3) |

Random sampling: differences have mean -0.01 and standard deviation
0.99 in standard-error units, as they should if the two agree. BestRand: mean
-0.14, standard deviation 1.16.

**Two cells stand out.** With replay seed 0, BestRand on IFEval at 10% of items is 3.9 standard errors above the reference and on MATH at 50% it is 4.0 below. Both cells were rerun: with seeds 1 to 39 (IFEval) and 1 to 23 (MATH), the 62 differences have mean -0.1 and standard deviation 0.9 in standard-error units, and none exceeds 2.0. With 2,000 replications at seeds 0, 1 and 2 they are within 1.5 standard errors, except IFEval at seed 0 (+2.5). So the implementations agree, and the seed-0 results for these two cells are unusual draws. See the last caveat.

## 2. BestRand against simple random sampling on the cached data

```sh
uv run --no-sync python scripts/replay.py configs/replay_bestrand_all_tasks.yaml
```

**Settings** (all in the config). Random split of systems with 30% held out as targets, at most 400 used; the
other 70% are the history, from which the probes are taken, spaced evenly over the range of scores; pool of 4n
items; 128 candidates; 1,000 replications; seed 0. The numbers are in `reports/bestrand_all_tasks.csv`.

**Efficiency** is (RMSE of simple random sampling in theory / RMSE of the method)². A value of 1.5 means the
method is as accurate as a simple random sample 1.5 times as large.

| Task | Source | Items | 5 probes: n=50 | n=200 | n=500 | 50 probes: n=50 | n=200 | n=500 | 500 probes: n=50 | n=200 | n=500 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | 14,042 | 1.26 | 1.24 | 1.29 | 1.46 | 1.45 | 1.51 | 1.57 | 1.56 | 1.59 |
| hellaswag | leaderboard v1 | 10,042 | 2.02 | 2.00 | 2.07 | 2.50 | 2.38 | 2.59 | 2.71 | 2.54 | 2.73 |
| arc_challenge | leaderboard v1 | 1,172 | 1.62 | 1.78 | 1.94 | 1.85 | 2.11 | 2.37 | 2.05 | 2.37 | 2.76 |
| winogrande | leaderboard v1 | 1,267 | 1.26 | 1.28 | 1.36 | 1.41 | 1.50 | 1.59 | 1.54 | 1.63 | 1.77 |
| gsm8k | leaderboard v1 | 1,319 | 1.23 | 1.28 | 1.32 | 1.36 | 1.41 | 1.50 | 1.47 | 1.52 | 1.64 |
| truthfulqa | leaderboard v1 | 817 | 1.82 | 2.25 | 2.30 | 2.21 | 2.99 | 3.05 | 2.43 | 3.51 | 3.56 |
| mmlu_pro | leaderboard v2 | 12,032 | 1.22 | 1.23 | 1.24 | 1.40 | 1.42 | 1.45 | 1.49 | 1.49 | 1.54 |
| bbh | leaderboard v2 | 5,761 | 1.22 | 1.22 | 1.27 | 1.38 | 1.39 | 1.43 | 1.46 | 1.48 | 1.55 |
| gpqa | leaderboard v2 | 1,192 | 1.08 | 1.11 | 1.11 | 1.28 | 1.33 | 1.39 | 1.35 | 1.41 | 1.49 |
| math_level5 | leaderboard v2 | 1,324 | 1.17 | 1.17 | 1.21 | 1.21 | 1.25 | 1.28 | 1.26 | 1.30 | 1.35 |
| musr | leaderboard v2 | 756 | 1.32 | 1.46 | 1.45 | 1.50 | 1.69 | 1.69 | 1.64 | 1.90 | 1.90 |
| mmlu_pro | HELM | 1,000 | 1.31 | 1.39 | 1.39 | 1.47 | 1.60 | 1.63 | 1.47 | 1.60 | 1.63 |
| gpqa | HELM | 446 | 1.25 | 1.31 | – | 1.40 | 1.49 | – | 1.40 | 1.49 | – |
| ifeval | HELM | 541 | 1.52 | 1.75 | 1.77 | 1.81 | 2.12 | 2.28 | 1.81 | 2.12 | 2.28 |
| omni_math | HELM | 1,000 | 1.50 | 1.71 | 1.75 | 1.76 | 2.08 | 2.23 | 1.76 | 2.08 | 2.23 |
| wildbench | HELM | 1,000 | 1.27 | 1.37 | 1.37 | 1.42 | 1.51 | 1.55 | 1.42 | 1.51 | 1.55 |

A dash means the budget exceeds the task. The HELM tasks have 48 history systems, so asking for 50 or 500
probes uses all 48 and the two columns coincide.

**Error and tail error with 5 probes.** RMSE over all target systems and replications, and the 95th percentile
over replications of the mean absolute error across target systems (how bad an unlucky subset is).

| Task | Source | RMSE n=50: SRS | BestRand | RMSE n=200: SRS | BestRand | RMSE n=500: SRS | BestRand | Tail n=200: SRS | BestRand |
|---|---|---|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | 0.0666 | 0.0595 | 0.0332 | 0.0298 | 0.0209 | 0.0183 | 0.0428 | 0.0357 |
| hellaswag | leaderboard v1 | 0.0666 | 0.0472 | 0.0336 | 0.0235 | 0.0209 | 0.0144 | 0.0571 | 0.0332 |
| arc_challenge | leaderboard v1 | 0.0670 | 0.0517 | 0.0301 | 0.0229 | 0.0160 | 0.0116 | 0.0440 | 0.0254 |
| winogrande | leaderboard v1 | 0.0576 | 0.0523 | 0.0274 | 0.0243 | 0.0147 | 0.0126 | 0.0342 | 0.0260 |
| gsm8k | leaderboard v1 | 0.0575 | 0.0521 | 0.0271 | 0.0240 | 0.0145 | 0.0127 | 0.0292 | 0.0225 |
| truthfulqa | leaderboard v1 | 0.0590 | 0.0433 | 0.0266 | 0.0175 | 0.0119 | 0.0079 | 0.0406 | 0.0186 |
| mmlu_pro | leaderboard v2 | 0.0632 | 0.0569 | 0.0315 | 0.0282 | 0.0195 | 0.0176 | 0.0381 | 0.0306 |
| bbh | leaderboard v2 | 0.0699 | 0.0625 | 0.0343 | 0.0307 | 0.0209 | 0.0185 | 0.0403 | 0.0321 |
| gpqa | leaderboard v2 | 0.0624 | 0.0603 | 0.0291 | 0.0277 | 0.0153 | 0.0146 | 0.0311 | 0.0276 |
| math_level5 | leaderboard v2 | 0.0346 | 0.0322 | 0.0163 | 0.0151 | 0.0088 | 0.0080 | 0.0161 | 0.0134 |
| musr | leaderboard v2 | 0.0670 | 0.0582 | 0.0295 | 0.0246 | 0.0127 | 0.0106 | 0.0369 | 0.0246 |
| mmlu_pro | HELM | 0.0595 | 0.0525 | 0.0275 | 0.0234 | 0.0140 | 0.0117 | 0.0355 | 0.0254 |
| gpqa | HELM | 0.0629 | 0.0562 | 0.0251 | 0.0217 | – | – | 0.0299 | 0.0236 |
| ifeval | HELM | 0.0462 | 0.0368 | 0.0188 | 0.0143 | 0.0041 | 0.0031 | 0.0255 | 0.0163 |
| omni_math | HELM | 0.0610 | 0.0499 | 0.0284 | 0.0215 | 0.0141 | 0.0106 | 0.0384 | 0.0241 |
| wildbench | HELM | 0.0215 | 0.0189 | 0.0097 | 0.0083 | 0.0049 | 0.0042 | 0.0117 | 0.0088 |

Simple random sampling itself matches theory in this run: its efficiency is 0.96 to 1.04 across all cells.

## Caveats

- The split is random, and the leaderboard data holds many near-identical systems (fine-tunes and merges of
  the same base models). Probes then resemble the targets closely, which flatters any method that learns from
  history. The chronological and held-out-family splits will be a fairer test.
- The Monte Carlo standard errors hold the target systems fixed.
- One seed. Replay seed 0 has produced several cells that sit 3.5 to 4 standard errors from where other seeds put them: the two in section 1, the mean error at n = 50 above, and one cell of simple random sampling (MMLU-Pro at n = 100, noted when that method was tested). That is more than chance should give. The random streams built from seed 0 pass uniformity checks (the mean error of simple random sampling at 85 budgets, and the mean of the first numbers of each stream at 350 budgets, look the same for seed 0 as for seeds 1 to 3), and the code treats seed 0 like any other, so the cause is not known. The affected cells are few and the conclusions above do not rest on them, and the seed is set in the config (`seed`), so a surprising cell can be checked by rerunning with another seed.
