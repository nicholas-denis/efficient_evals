# Simple random sampling on the cached data

Replay of `SRS` with `SRSMean` on every cached task, run on 2026-11-17:

```sh
uv run --no-sync python scripts/replay.py configs/replay_srs_all_tasks.yaml
```

The numbers below come from the table that command writes, `reports/srs_all_tasks.csv`.

**Settings** (all in the config). Random split of systems with 30% held out as targets, of which at most 400 are used; 1,000 replications per budget; 95% intervals; seed 0. HELM tasks have 68 systems, so 20 targets.

**How to read it.** Every target system is estimated on its own: from its scores on the sampled items it gets its own estimate and its own interval. The tables then report how often that worked, over all target systems and replications.

## Findings

- **The error is what theory says.** At every task and budget the RMSE is within 2% of √((1 − n/N) · S² / n), and no bias is visible.
- **The central-limit intervals (`t`, `z`) work on most tasks.** On the 10 binary tasks without very low scorers, `t` covers 93% to 95% at n = 50 and 94% to 95% from n = 200.
- **`z` and `t` are nearly the same.** `z` is 2.4% narrower at n = 50 and 0.6% at n = 200, and its coverage at n = 50 is lower by 0.2 to 0.8 percentage points.
- **They fail where systems score near zero.** On GSM8K and MATH level 5 many systems get only a handful of items right. At n = 50, `t` covers 86% and 75% of the time instead of 95%, and the 5th-percentile system is covered 26% and 20% of the time. At n = 500 it is still 94% and 93%. A sample with no right answers gives a standard error of zero and so an interval of zero width.
- **The exact interval holds everywhere it applies.** It covers 95% to 98% overall, and the 5th-percentile system at least 94% of the time. On the tasks where `t` works it is 1% to 3% wider.
- **Graded scores.** `t` covers 94% to 96% from n = 200. At n = 50 it covers 92% to 95%; the low end is WildBench, whose scores are skewed.

## Coverage of 95% intervals

Each cell gives overall coverage, with the 5th percentile over target systems in brackets.

| Task | Source | Items | Interval | n=50 | n=200 | n=500 |
|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | 14,042 | z | 0.942 (0.919) | 0.948 (0.937) | 0.949 (0.937) |
| | | | t | 0.949 (0.930) | 0.949 (0.937) | 0.950 (0.938) |
| | | | exact | 0.965 (0.953) | 0.959 (0.947) | 0.956 (0.944) |
| hellaswag | leaderboard v1 | 10,042 | z | 0.944 (0.926) | 0.945 (0.934) | 0.947 (0.938) |
| | | | t | 0.951 (0.934) | 0.946 (0.935) | 0.948 (0.939) |
| | | | exact | 0.966 (0.954) | 0.955 (0.945) | 0.953 (0.946) |
| arc_challenge | leaderboard v1 | 1,172 | z | 0.937 (0.919) | 0.953 (0.940) | 0.951 (0.941) |
| | | | t | 0.943 (0.924) | 0.955 (0.942) | 0.952 (0.942) |
| | | | exact | 0.962 (0.949) | 0.963 (0.953) | 0.958 (0.948) |
| winogrande | leaderboard v1 | 1,267 | z | 0.942 (0.917) | 0.945 (0.931) | 0.949 (0.934) |
| | | | t | 0.947 (0.923) | 0.947 (0.932) | 0.950 (0.935) |
| | | | exact | 0.970 (0.957) | 0.959 (0.948) | 0.958 (0.945) |
| gsm8k | leaderboard v1 | 1,319 | z | 0.857 (0.258) | 0.912 (0.707) | 0.937 (0.880) |
| | | | t | 0.862 (0.258) | 0.913 (0.707) | 0.937 (0.880) |
| | | | exact | 0.970 (0.951) | 0.963 (0.947) | 0.962 (0.948) |
| truthfulqa | leaderboard v1 | 817 | z | 0.939 (0.928) | 0.945 (0.934) | 0.949 (0.939) |
| | | | t | 0.945 (0.934) | 0.947 (0.936) | 0.950 (0.939) |
| mmlu_pro | leaderboard v2 | 12,032 | z | 0.939 (0.913) | 0.946 (0.931) | 0.950 (0.936) |
| | | | t | 0.943 (0.918) | 0.947 (0.933) | 0.950 (0.937) |
| | | | exact | 0.965 (0.951) | 0.958 (0.945) | 0.956 (0.946) |
| bbh | leaderboard v2 | 5,761 | z | 0.939 (0.919) | 0.946 (0.933) | 0.949 (0.938) |
| | | | t | 0.946 (0.926) | 0.947 (0.935) | 0.950 (0.939) |
| | | | exact | 0.962 (0.945) | 0.955 (0.944) | 0.956 (0.945) |
| gpqa | leaderboard v2 | 1,192 | z | 0.940 (0.919) | 0.948 (0.935) | 0.951 (0.939) |
| | | | t | 0.945 (0.926) | 0.950 (0.937) | 0.951 (0.940) |
| | | | exact | 0.966 (0.952) | 0.959 (0.948) | 0.958 (0.947) |
| math_level5 | leaderboard v2 | 1,324 | z | 0.753 (0.198) | 0.887 (0.608) | 0.927 (0.849) |
| | | | t | 0.755 (0.198) | 0.888 (0.608) | 0.928 (0.849) |
| | | | exact | 0.982 (0.961) | 0.971 (0.951) | 0.965 (0.949) |
| musr | leaderboard v2 | 756 | z | 0.944 (0.925) | 0.950 (0.937) | 0.950 (0.939) |
| | | | t | 0.949 (0.935) | 0.951 (0.938) | 0.951 (0.940) |
| | | | exact | 0.964 (0.952) | 0.959 (0.947) | 0.959 (0.949) |
| mmlu_pro | HELM | 1,000 | z | 0.930 (0.902) | 0.947 (0.935) | 0.944 (0.936) |
| | | | t | 0.934 (0.902) | 0.948 (0.935) | 0.944 (0.938) |
| | | | exact | 0.969 (0.958) | 0.961 (0.946) | 0.953 (0.944) |
| gpqa | HELM | 446 | z | 0.942 (0.921) | 0.946 (0.935) | – |
| | | | t | 0.946 (0.930) | 0.947 (0.935) | – |
| | | | exact | 0.967 (0.958) | 0.959 (0.945) | – |
| ifeval | HELM | 541 | z | 0.928 (0.914) | 0.949 (0.942) | 0.957 (0.948) |
| | | | t | 0.935 (0.922) | 0.950 (0.943) | 0.957 (0.948) |
| omni_math | HELM | 1,000 | z | 0.939 (0.920) | 0.945 (0.935) | 0.948 (0.938) |
| | | | t | 0.942 (0.920) | 0.946 (0.936) | 0.949 (0.938) |
| wildbench | HELM | 1,000 | z | 0.919 (0.879) | 0.944 (0.925) | 0.942 (0.935) |
| | | | t | 0.924 (0.886) | 0.946 (0.927) | 0.943 (0.935) |

A dash means the budget exceeds the task. Tasks with no `exact` row have graded scores.

## Error and interval width

| Task | Source | RMSE, n=50 | theory | RMSE, n=200 | theory | RMSE, n=500 | theory | Width at n=200: z | t | exact |
|---|---|---|---|---|---|---|---|---|---|---|
| mmlu | leaderboard v1 | 0.0666 | 0.0668 | 0.0332 | 0.0332 | 0.0209 | 0.0208 | 0.1298 | 0.1306 | 0.1337 |
| hellaswag | leaderboard v1 | 0.0666 | 0.0670 | 0.0336 | 0.0332 | 0.0209 | 0.0207 | 0.1302 | 0.1310 | 0.1340 |
| arc_challenge | leaderboard v1 | 0.0670 | 0.0658 | 0.0301 | 0.0306 | 0.0160 | 0.0161 | 0.1199 | 0.1206 | 0.1230 |
| winogrande | leaderboard v1 | 0.0576 | 0.0587 | 0.0274 | 0.0275 | 0.0147 | 0.0147 | 0.1069 | 0.1075 | 0.1103 |
| gsm8k | leaderboard v1 | 0.0575 | 0.0577 | 0.0271 | 0.0271 | 0.0145 | 0.0147 | 0.0993 | 0.0999 | 0.1037 |
| truthfulqa | leaderboard v1 | 0.0590 | 0.0585 | 0.0266 | 0.0262 | 0.0119 | 0.0119 | 0.1028 | 0.1034 | – |
| mmlu_pro | leaderboard v2 | 0.0632 | 0.0630 | 0.0315 | 0.0313 | 0.0195 | 0.0195 | 0.1217 | 0.1224 | 0.1256 |
| bbh | leaderboard v2 | 0.0699 | 0.0689 | 0.0343 | 0.0340 | 0.0209 | 0.0209 | 0.1332 | 0.1340 | 0.1368 |
| gpqa | leaderboard v2 | 0.0624 | 0.0626 | 0.0291 | 0.0292 | 0.0153 | 0.0154 | 0.1142 | 0.1149 | 0.1174 |
| math_level5 | leaderboard v2 | 0.0346 | 0.0348 | 0.0163 | 0.0163 | 0.0088 | 0.0088 | 0.0566 | 0.0569 | 0.0623 |
| musr | leaderboard v2 | 0.0670 | 0.0669 | 0.0295 | 0.0297 | 0.0127 | 0.0127 | 0.1164 | 0.1171 | 0.1191 |
| mmlu_pro | HELM | 0.0595 | 0.0601 | 0.0275 | 0.0276 | 0.0140 | 0.0138 | 0.1073 | 0.1080 | 0.1105 |
| gpqa | HELM | 0.0629 | 0.0628 | 0.0251 | 0.0248 | – | – | 0.0969 | 0.0975 | 0.0988 |
| ifeval | HELM | 0.0462 | 0.0454 | 0.0188 | 0.0189 | 0.0041 | 0.0041 | 0.0735 | 0.0740 | – |
| omni_math | HELM | 0.0610 | 0.0612 | 0.0284 | 0.0281 | 0.0141 | 0.0140 | 0.1089 | 0.1095 | – |
| wildbench | HELM | 0.0215 | 0.0213 | 0.0097 | 0.0098 | 0.0049 | 0.0049 | 0.0358 | 0.0360 | – |
