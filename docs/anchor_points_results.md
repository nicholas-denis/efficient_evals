# Anchor points: two implementations against simple random sampling and BestRand

Run on 2026-11-18:

```sh
uv run --no-sync python scripts/replay.py configs/replay_anchor_points_all_tasks.yaml      # about an hour
uv run --no-sync python scripts/replay.py configs/replay_anchor_points_more_sources.yaml   # about 7 minutes
```

The numbers come from the tables those commands write: `reports/anchor_points_all_tasks.csv` and
`reports/anchor_points_more_sources.csv`. Every replication is saved under `data/replays/`.

## What was compared

| Method | Selection | Estimate | Replications |
|---|---|---|---|
| SRS | n items at random | plain mean | 1000 |
| BestRand, 5 probes | best of 128 random subsets, judged on 5 probe systems | plain mean | 1000 |
| Original, 10 sources | Vivek et al.: k-medoids on 1 − correlation between items, over 10 source systems | weighted mean | 100 |
| Score vector, 300 sources | tinyBenchmarks' baseline: k-means on raw score vectors over 300 source systems, best of 5 runs | weighted mean | 20 |
| Original, 300 sources | as the original, with 300 source systems; tasks under 2,000 items only | weighted mean | 20 |

**Settings** (all in the configs). Random split of systems with 30% held out as targets, at most 400 used; the
other 70% are the history that source systems and probes are drawn from; budgets of 25, 50, 100, 200 and 500
items; seed 0. A replication of an anchor-point method is a new draw of source systems and a new random start
of the clustering, which is why those methods have fewer replications.

**Measures.** *Efficiency* is (RMSE of simple random sampling in theory / RMSE of the method)²: 1.5 means as
accurate as a simple random sample 1.5 times as large, and below 1 means worse than simple random sampling.
*Tau* is Kendall's tau between estimated and true scores across the target systems, averaged over
replications: how well the method ranks systems. *Mean error* is estimate minus truth, averaged over
everything: a bias. Every target system gets its own estimate; these measures summarise how the method did
over all of them.

## Findings

- **Neither version beats simple random sampling across budgets; each has a range where it works.** The table
  below gives the medians over the 11 leaderboard tasks.
- **The score-vector version is strong at small budgets and weak at large ones.** Its median efficiency falls from
  2.29 at n = 25 to 1.49 at n = 100, 1.02 at n = 200 and 0.79 at n = 500. It beats
  simple random sampling on 10 of 11 leaderboard tasks at n = 25 and on 5 of 11 at n = 500.
- **The score-vector version is biased.** Its median mean error is -0.017 at n = 25 and -0.005 at n = 500; the largest is 0.082 in absolute value (gpqa, leaderboard v2, n = 25). The bias does not shrink as fast as the random error, which is why
  the method falls behind at large budgets.
- **The original, at the paper's 10 source systems, beats simple random sampling only at the smallest budget.**
  Median efficiency: 1.31 at n = 25, 0.81 at n = 50, 0.51 at n = 100, 0.33 at n = 200. Its bias is small:
  at most 0.019 in any cell. The paper tested 1 to 30 anchors, which is the range where it does well here too.
- **At n = 500 the original looks good again (1.21), for a reason outside the paper.** Ten
  binary source systems give at most 1,024 distinct score patterns, and usually a few hundred. Once the budget
  exceeds that number, our rule spreads the anchors over the patterns in proportion to their size and picks
  items at random within each. That is stratified random sampling with the patterns as strata, not anchor
  points as the paper describes them.
- **Ranking.** The score-vector version ranks systems better than simple random sampling at every budget: its tau is higher by +0.126 at n = 25 (10 of 11 tasks), +0.030 at n = 100 and +0.008 at n = 500 (medians of the per-task differences). The original is better at n = 25 (+0.034, 9 of 11 tasks), level at n = 50 (+0.004) and worse at n = 100 and 200 (-0.030 and -0.065). Ranking with few items is what the Anchor Points paper set out to do, and at
  its budgets the method does it.
- **BestRand is the steady one.** Its median efficiency is 1.24 to 1.32 at every budget, with no bias, and it beats simple random sampling on every
  leaderboard task at every budget. It never reaches the score-vector version's gains at n = 25.
- **More source systems help the original on some tasks and break it on others.** With 300 sources (7 small
  tasks), efficiency at n = 50 ranges from 0.27 to 1.61, and the mean error reaches 0.085 in absolute value (gsm8k, n = 25). Correlation ignores how hard an item is, so an anchor can stand for items
  much harder or easier than itself.
- **The forced interval should not be used.** Two failures, depending on the task:
  - It is far too wide. On the leaderboard tasks at n = 200 the score-vector interval is 2.2 times as wide as the simple-random-sampling interval, and the original's 2.7 times, while their actual errors are no smaller than simple random sampling's (efficiency 1.02 and 0.33). Coverage is then 99.5% and 97.8% for a nominal 95%.
  - Where the method is biased, it fails to cover. The lowest coverage is 77.9% for the score-vector version (math_level5, leaderboard v2, n = 25), 77.7% for the original with 10 sources (math_level5, leaderboard v2, n = 25), and 52.7% for the original with 300 sources.
  Unequal weights make the effective sample small, so the interval is wide; and nothing in it accounts for bias.

## Medians over the 11 leaderboard tasks

**Efficiency against simple random sampling (above 1 is better)**

| Method | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| SRS | 1.00 | 1.01 | 1.01 | 1.00 | 1.01 |
| BestRand, 5 probes | 1.24 | 1.26 | 1.26 | 1.28 | 1.32 |
| Original, 10 sources | 1.31 | 0.81 | 0.51 | 0.33 | 1.21 |
| Score vector, 300 sources | 2.29 | 1.90 | 1.49 | 1.02 | 0.79 |

**Kendall's tau between estimated and true scores**

| Method | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| SRS | 0.601 | 0.700 | 0.774 | 0.835 | 0.904 |
| BestRand, 5 probes | 0.604 | 0.707 | 0.777 | 0.837 | 0.905 |
| Original, 10 sources | 0.653 | 0.704 | 0.739 | 0.759 | 0.914 |
| Score vector, 300 sources | 0.746 | 0.797 | 0.824 | 0.857 | 0.912 |

**Mean error (estimate minus truth)**

| Method | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| SRS | -0.0003 | +0.0004 | -0.0003 | +0.0000 | +0.0000 |
| BestRand, 5 probes | +0.0003 | +0.0005 | +0.0001 | +0.0000 | +0.0000 |
| Original, 10 sources | -0.0026 | -0.0004 | -0.0004 | +0.0010 | -0.0001 |
| Score vector, 300 sources | -0.0166 | -0.0125 | -0.0094 | -0.0070 | -0.0052 |

**Coverage of the nominal 95% interval (valid for SRS; forced, labelled `assumed`, for the others)**

| Method | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| SRS | 94.2% | 94.5% | 94.7% | 94.7% | 95.0% |
| BestRand, 5 probes | 96.7% | 96.7% | 97.0% | 96.9% | 97.3% |
| Original, 10 sources | 97.6% | 98.2% | 98.2% | 97.8% | 98.5% |
| Score vector, 300 sources | 98.1% | 99.3% | 99.7% | 99.5% | 99.3% |

**Mean width of that interval**

| Method | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|---|---|---|---|---|---|
| SRS | 0.366 | 0.251 | 0.174 | 0.117 | 0.060 |
| BestRand, 5 probes | 0.367 | 0.251 | 0.175 | 0.117 | 0.060 |
| Original, 10 sources | 0.474 | 0.416 | 0.369 | 0.321 | 0.071 |
| Score vector, 300 sources | 0.459 | 0.350 | 0.278 | 0.225 | 0.139 |

BestRand's interval here is the simple-random-sampling formula applied to its items (see
`reports/bestrand_coverage/index.html`). The anchor-point intervals are the forced interval of `weighted_mean`.

## Efficiency task by task

| Task | Source | Items | BestRand: n=50 | BestRand: n=200 | BestRand: n=500 | Original: n=50 | Original: n=200 | Original: n=500 | Score vector: n=50 | Score vector: n=200 | Score vector: n=500 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | 14,042 | 1.26 | 1.24 | 1.29 | 0.91 | 0.30 | 0.15 | 1.90 | 1.10 | 0.79 |
| hellaswag | leaderboard v1 | 10,042 | 2.02 | 2.00 | 2.07 | 0.68 | 0.18 | 2.48 | 11.61 | 3.98 | 3.88 |
| arc_challenge | leaderboard v1 | 1,172 | 1.62 | 1.78 | 1.94 | 0.81 | 0.26 | 2.36 | 2.81 | 1.45 | 1.30 |
| winogrande | leaderboard v1 | 1,267 | 1.26 | 1.28 | 1.36 | 0.46 | 0.13 | 1.42 | 1.09 | 0.47 | 0.39 |
| gsm8k | leaderboard v1 | 1,319 | 1.23 | 1.28 | 1.32 | 0.61 | 0.33 | 1.21 | 1.16 | 0.66 | 0.51 |
| truthfulqa | leaderboard v1 | 817 | 1.82 | 2.25 | 2.30 | 1.80 | 0.92 | 0.60 | 4.08 | 2.99 | 3.20 |
| mmlu_pro | leaderboard v2 | 12,032 | 1.22 | 1.23 | 1.24 | 0.78 | 0.25 | 0.12 | 1.44 | 0.60 | 0.34 |
| bbh | leaderboard v2 | 5,761 | 1.22 | 1.22 | 1.27 | 1.23 | 0.58 | 0.23 | 2.19 | 1.96 | 1.59 |
| gpqa | leaderboard v2 | 1,192 | 1.08 | 1.11 | 1.11 | 0.89 | 0.33 | 0.82 | 0.51 | 0.25 | 0.20 |
| math_level5 | leaderboard v2 | 1,324 | 1.17 | 1.17 | 1.21 | 0.23 | 0.39 | 1.37 | 0.67 | 0.26 | 0.19 |
| musr | leaderboard v2 | 756 | 1.32 | 1.46 | 1.45 | 1.10 | 0.33 | 1.60 | 2.22 | 1.02 | 1.07 |
| mmlu_pro | HELM | 1,000 | 1.31 | 1.39 | 1.39 | 0.67 | 0.17 | 1.55 | 1.38 | 0.67 | 0.54 |
| gpqa | HELM | 446 | 1.25 | 1.31 | – | 0.95 | 0.49 | – | 1.10 | 0.85 | – |
| ifeval | HELM | 541 | 1.52 | 1.75 | 1.77 | 0.16 | 0.07 | 2.43 | 1.04 | 0.48 | 3.65 |
| omni_math | HELM | 1,000 | 1.50 | 1.71 | 1.75 | 0.80 | 0.23 | 1.77 | 1.95 | 1.04 | 1.20 |
| wildbench | HELM | 1,000 | 1.27 | 1.37 | 1.37 | 0.82 | 0.56 | 0.36 | 0.49 | 0.33 | 0.39 |

A dash means the budget exceeds the task. HELM tasks have 48 history systems, so the score-vector version uses
all 48 as sources there.

## Mean error task by task

| Task | Source | Original: n=50 | Original: n=200 | Original: n=500 | Score vector: n=50 | Score vector: n=200 | Score vector: n=500 |
|---|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | +0.007 | +0.001 | -0.000 | -0.013 | -0.007 | -0.005 |
| hellaswag | leaderboard v1 | -0.001 | +0.001 | +0.000 | -0.001 | +0.000 | -0.000 |
| arc_challenge | leaderboard v1 | +0.003 | +0.002 | -0.000 | -0.004 | -0.002 | -0.002 |
| winogrande | leaderboard v1 | +0.008 | +0.001 | -0.000 | +0.028 | +0.023 | +0.011 |
| gsm8k | leaderboard v1 | +0.007 | +0.001 | +0.000 | -0.011 | -0.008 | -0.005 |
| truthfulqa | leaderboard v1 | -0.011 | -0.004 | -0.001 | +0.001 | -0.000 | +0.001 |
| mmlu_pro | leaderboard v2 | -0.000 | -0.001 | -0.000 | -0.035 | -0.031 | -0.027 |
| bbh | leaderboard v2 | +0.004 | +0.002 | -0.004 | -0.012 | -0.006 | -0.002 |
| gpqa | leaderboard v2 | -0.006 | +0.000 | -0.001 | -0.062 | -0.044 | -0.026 |
| math_level5 | leaderboard v2 | -0.003 | -0.000 | +0.000 | -0.028 | -0.022 | -0.011 |
| musr | leaderboard v2 | -0.001 | +0.002 | -0.000 | -0.021 | -0.017 | -0.007 |
| mmlu_pro | HELM | +0.010 | -0.003 | +0.000 | +0.020 | +0.012 | +0.004 |
| gpqa | HELM | +0.011 | +0.000 | – | -0.001 | +0.001 | – |
| ifeval | HELM | -0.045 | -0.031 | -0.000 | +0.016 | +0.005 | +0.000 |
| omni_math | HELM | -0.008 | -0.010 | -0.000 | -0.008 | -0.006 | -0.004 |
| wildbench | HELM | -0.001 | -0.000 | +0.001 | +0.007 | +0.004 | +0.002 |

## The forced interval task by task (n = 200)

Coverage of a nominal 95% interval, and its width as a multiple of the simple-random-sampling interval's width.

| Task | Source | SRS coverage | Original: coverage | width × | Score vector: coverage | width × |
|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | 94.9% | 98.4% | 2.8 | 96.0% | 1.5 |
| hellaswag | leaderboard v1 | 94.6% | 95.8% | 5.6 | 99.8% | 3.3 |
| arc_challenge | leaderboard v1 | 95.5% | 97.8% | 3.5 | 99.9% | 2.7 |
| winogrande | leaderboard v1 | 94.7% | 98.5% | 3.9 | 99.5% | 2.4 |
| gsm8k | leaderboard v1 | 91.3% | 93.0% | 1.9 | 94.5% | 2.2 |
| truthfulqa | leaderboard v1 | 94.7% | 99.0% | 1.7 | 100.0% | 2.2 |
| mmlu_pro | leaderboard v2 | 94.7% | 98.8% | 3.2 | 98.8% | 1.8 |
| bbh | leaderboard v2 | 94.7% | 98.6% | 1.8 | 99.9% | 1.4 |
| gpqa | leaderboard v2 | 95.0% | 97.3% | 2.0 | 92.5% | 1.7 |
| math_level5 | leaderboard v2 | 88.8% | 95.8% | 1.6 | 97.5% | 2.9 |
| musr | leaderboard v2 | 95.1% | 97.5% | 2.7 | 100.0% | 3.0 |
| mmlu_pro | HELM | 94.8% | 96.8% | 3.0 | 98.5% | 1.9 |
| gpqa | HELM | 94.7% | 96.0% | 1.6 | 98.5% | 1.5 |
| ifeval | HELM | 95.0% | 97.0% | 2.9 | 98.8% | 2.7 |
| omni_math | HELM | 94.6% | 98.5% | 3.4 | 99.5% | 2.5 |
| wildbench | HELM | 94.6% | 95.1% | 1.3 | 99.2% | 1.9 |

## The original with 300 source systems (tasks under 2,000 items)

Each cell: efficiency / mean error / tau / coverage of the forced interval.

| Task | Original, 300 sources: n=50 | n=200 | Original, 10 sources: n=50 | n=200 | Score vector: n=50 | n=200 |
|---|---|---|---|---|---|---|
| arc_challenge (leaderboard v1) | 1.43 / -0.006 / 0.840 / 94.0% | 0.51 / -0.008 / 0.877 / 93.0% | 0.81 / +0.003 / 0.781 / 97.5% | 0.26 / +0.002 / 0.829 / 97.8% | 2.81 / -0.004 / 0.840 / 99.3% | 1.45 / -0.002 / 0.903 / 99.9% |
| winogrande (leaderboard v1) | 1.12 / -0.013 / 0.770 / 96.9% | 0.52 / -0.006 / 0.830 / 96.3% | 0.46 / +0.008 / 0.661 / 98.9% | 0.13 / +0.001 / 0.750 / 98.5% | 1.09 / +0.028 / 0.723 / 99.6% | 0.47 / +0.023 / 0.830 / 99.5% |
| gsm8k (leaderboard v1) | 0.27 / +0.069 / 0.850 / 65.6% | 0.09 / +0.057 / 0.870 / 70.8% | 0.61 / +0.007 / 0.826 / 88.4% | 0.33 / +0.001 / 0.886 / 93.0% | 1.16 / -0.011 / 0.846 / 88.1% | 0.66 / -0.008 / 0.898 / 94.5% |
| truthfulqa (leaderboard v1) | 0.68 / -0.043 / 0.856 / 97.1% | 0.33 / -0.026 / 0.889 / 95.0% | 1.80 / -0.011 / 0.828 / 99.6% | 0.92 / -0.004 / 0.890 / 99.0% | 4.08 / +0.001 / 0.848 / 100.0% | 2.99 / -0.000 / 0.918 / 100.0% |
| gpqa (leaderboard v2) | 1.61 / -0.007 / 0.378 / 98.0% | 1.18 / -0.005 / 0.529 / 98.2% | 0.89 / -0.006 / 0.269 / 97.4% | 0.33 / +0.000 / 0.375 / 97.3% | 0.51 / -0.062 / 0.057 / 92.2% | 0.25 / -0.044 / 0.231 / 92.5% |
| math_level5 (leaderboard v2) | 0.84 / -0.011 / 0.658 / 64.7% | 0.37 / -0.013 / 0.785 / 82.4% | 0.23 / -0.003 / 0.738 / 89.8% | 0.39 / -0.000 / 0.843 / 95.8% | 0.67 / -0.028 / 0.764 / 88.2% | 0.26 / -0.022 / 0.873 / 97.5% |
| musr (leaderboard v2) | 1.53 / +0.008 / 0.544 / 99.1% | 1.10 / +0.005 / 0.682 / 99.3% | 1.10 / -0.001 / 0.437 / 99.0% | 0.33 / +0.002 / 0.565 / 97.5% | 2.22 / -0.021 / 0.538 / 99.9% | 1.02 / -0.017 / 0.690 / 100.0% |

## How the implementations were checked

- Both were written from the authors' code: `anchor_points_weighted` in github.com/rvivek3/AnchorPoints
  (commit `64b6087`) and `get_anchor_points_weights` in github.com/felipemaiapolo/efficbench (commit `c9df154`).
- Tests rebuild each one's steps independently on small data: the correlation matrix, the assignment of items
  to their most correlated anchor and the cluster-share weights for the original; the k-means centres, the
  nearest item and the cluster-share weights for the score-vector version.
- The original's k-medoids search was compared with the `kmedoids` package (FasterPAM) that the official code
  calls, on four test problems of 572 to 1,200 items: mean distance to the nearest medoid 0.2309 against 0.2304,
  0.6156 against 0.6156, 0.5914 against 0.5914 and 0.0483 against 0.0483. On small cases it reaches the
  exhaustive optimum.

## Caveats

- **Correctness, not confidence.** The paper clusters on each system's probability of the correct answer. Our
  data holds right or wrong on most tasks, which makes correlations coarse, above all with 10 source systems.
- **Budgets.** The paper studies 1 to 30 anchors and judges by ranking. Most of the budgets here are larger
  than that, and the main measure is absolute error.
- **The split is random**, and the leaderboard data holds many near-identical systems, which favours every
  method that learns from history.
- **Few replications for the anchor-point methods** (100 and 20), each with up to 400 target systems.
  Medians over tasks are stable; single cells carry more noise than those of SRS and BestRand.
- **One seed.** See the caveat on replay seed 0 in `docs/bestrand_results.md`.
- **The original with many sources was not run on the large tasks**, where it takes about a minute per selection.
