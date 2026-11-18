# Planned experiments

Written 2026-11-18. Nothing here is running unless the status says so. Every experiment is a
replay on cached scores: no model is called. Each reports, per method and budget, the mean
absolute error, the efficiency against simple random sampling, the coverage of the 95%
interval and its width (`scripts/summarize_study.py`), per benchmark, never pooled over
benchmarks.

Times are estimates from earlier runs on this machine (8 cores, CPU only) and assume nothing
else is running. A study can be interrupted: finished methods and fitted models are kept.

## Where things stand

| What | State on 2026-11-18, 15:00 |
|---|---|
| Models run in full on GSM8K and MMLU-Pro | `gpt-5.4-nano`, `gemini-3.5-flash-lite`, `kimi-k3` done. Five more running (`configs/run_full_more_models.yaml`): their GSM8K is done, their MMLU-Pro under way |
| tinyBenchmarks, per task, random split | done: `docs/tinybenchmarks_results.md` |
| tinyBenchmarks, six-task suite, three modes | done at 16:28: `docs/tinybenchmarks_results.md`, last section |
| tinyBenchmarks, per task, top-score split | running since 14:40; resumable |
| Replay on the first two models, borrowed history | done: `docs/new_models_results.md` |

## 1. Leave-one-out on the models run here

**Question.** When a new model is evaluated, which history should a method learn from: the
downloaded results, the models we ran ourselves, or both?

**Design.** Each model run here is held out in turn and estimated from a history built without
it. Benchmarks: MMLU-Pro (1,000 items) and GSM8K (1,319). Budgets 25, 50, 100, 200, 500.

| Arm | History | Config |
|---|---|---|
| Borrowed | downloaded only: HELM (68 systems) for MMLU-Pro, leaderboard (4,618) for GSM8K | `replay_leave_one_out_mmlu_pro_gsm8k.yaml` with `history_mix: false` |
| Own | the other models run here only (7) | the same with `history_strict: true`; random sampling and BestRand only, since 7 systems are too few for an IRT fit |
| Mixed | both, stacked; our models always included in any fit | `configs/replay_leave_one_out_mmlu_pro_gsm8k.yaml` as written |

Methods: random sample with mean; BestRand with mean; IRT anchors with plain mean, weighted
mean, p-IRT and gp-IRT; random sample with p-IRT. 1,000 replications for the first two, 100
for the others.

**What would change our mind.** If mixed is no better than borrowed on MMLU-Pro and better on
GSM8K, the models run here matter only where the downloaded history does not resemble the
target. If own beats both for BestRand, a handful of relevant models is worth more than
thousands of irrelevant ones.

**Needs.** The five-model run finished (eight models with full results).
**Cost.** About 1.5 hours for the mixed arm (an IRT fit per held-out model: 8 x 2 fits of 5
runs each), 20 minutes for borrowed (its fits are already cached), 5 minutes for own.
**Status.** Not started. Mixed config written; the other two are two-line changes.

## 2. How the history systems are drawn: uniform, focused, all, mixed

**Question.** An IRT fit uses 300 history systems. Does it matter which 300?

**Design.** The same selector and estimator (IRT anchors with p-IRT, and a random sample with
p-IRT), with four ways of choosing the systems the model is fitted on:

| Arm | Setting in `irt:` | Meaning |
|---|---|---|
| Uniform 300 | `systems: 300` | today's default |
| Focused 300 | `systems: 300, focus: {at: 1.0, width: 0.15, floor: 0.1}` | mostly the history systems nearest the target's expected place |
| All | `systems: null` | every history system, no draw |
| Mixed | `history_mix: true` (leave-one-out only) | the models run here always included |

Two test beds, both cases where the targets are better than the history:

- **2a. Top-score split** on the seven small leaderboard tasks (the top 30% of systems are the
  targets). `at: 1.0`, since every target is above the history. Also BestRand with and without
  the focus, and score-vector anchors with and without it.
- **2b. Leave-one-out** on GSM8K and MMLU-Pro with the models run here. `at: 1.0` on GSM8K
  (all eight are above the whole leaderboard history). On MMLU-Pro the four models finished so
  far sit at the 44th, 51st, 90th and 99th percentile of HELM's systems, so one `at` does not
  suit them all: use `at: 0.8` with `width: 0.3`. HELM has only 68 systems, so "uniform 300"
  and "all" are the same arm there.

**Cautions built into the design.** Report the dimension each fit chose and its validation
error, to see whether a narrow draw starves the fit of spread in ability. Try two widths
(0.15 and 0.30) before concluding anything about the focus.

**Needs.** Experiment 1 (for 2b) and the top-score study below (for 2a) as baselines.
**Cost.** 2a: the "all" arm fits on 3,500 systems, roughly 12 times a normal fit, so about an
hour per task with the dimension search; fix the dimension to the one the uniform fit chose to
bring that to about 15 minutes per task. The focused arm costs what a normal study costs: about
2 hours for seven tasks. 2b: about 1.5 hours per arm.
**Status.** Not started. `focus` is implemented and off by default; the configs are to be written.

## 3. Realistic splits

**Question.** How much of each method's gain survives when the targets are not like the history?

| Arm | Split | Tasks | Config | Status |
|---|---|---|---|---|
| Top-score | the 30% of systems that score highest are the targets | 7 small leaderboard tasks | `configs/replay_tinybenchmarks_small_tasks_top_score.yaml` | running since 14:40; about 20 minutes per task |
| Chronological | the newest 30% of systems are the targets | GPQA, MATH level 5, MuSR (the tasks whose systems have dates: 4,423 of 4,476) | to be written | not started |
| Random (baseline) | a random 30% | 7 small leaderboard tasks | `configs/replay_tinybenchmarks_small_tasks.yaml` | done |

Leaderboard v1 tasks have dates for only 234 of 5,000 systems, and HELM and the models run
here have none, so the chronological split is limited to the three v2 tasks.

**Cost.** About 2.5 hours for top-score, about 1 hour for chronological.

## 4. The three tinyBenchmarks modes on the leaderboard suite

**Question.** Does fitting one IRT model across six tasks, and pooling a model's answers across
them, beat treating each task alone? At the paper's budgets (10, 30, 60, 100 items per task),
which also allows a comparison with the paper's numbers.

**Config.** `configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml`.
**Status.** Done 2026-11-18 (4 hours 16 minutes). Results in `docs/tinybenchmarks_results.md`.

## 5. Intervals for models that score near the top

**Question.** The t interval of a random sample covered 79% at n = 25 on GSM8K for models
scoring above 0.9. Do the exact and Wilson intervals hold their level there, and at what width?

**Design.** Random sampling with the t, z, exact and Wilson intervals on the models run here,
GSM8K and MMLU-Pro, budgets 25 to 500, 1,000 replications.
**Cost.** Minutes. **Status.** Not started; config to be written.

## 6. How predictable are single answers?

**Question.** A difference estimator (PPI) can gain no more than the share of the variance of
the item scores that a predictor explains. With right/wrong scores that share is limited by
the answers' own noise. How large is it on the real benchmarks, and which predictor gets
closest?

**Design.** For each benchmark, each predictor (item mean, IRT, score-vector regression at
several penalties, factor model at several ranks) and each number of observed items (25, 50,
100, 200, 500, chosen at random), on held-out systems: the item-level squared error on unseen
items; the share of the score variance explained there; the error of the benchmark score the
predictions imply. Random split, top-score split, and the models run here.

**Why first.** It says, before any estimator is written, how much a prediction-powered
estimator can deliver on these data and which predictors are worth carrying forward. On
simulated data the share explained was about 15% even with the true model.

**Needs.** A small script that replays predictors (to be written; the predictors exist).
**Cost.** Minutes per benchmark for all but the factor model, whose fit is about a minute per
history and rank on a small task. **Status.** Not started.

## Order

1. Let the running jobs finish, or resume them (4, then 3's top-score arm).
2. Experiment 1, all three arms.
3. Experiment 5 (cheap, and it settles which interval to report for random sampling).
4. Experiment 2b, then 2a.
5. Experiment 3's chronological arm.

6. Experiment 6, before any prediction-powered estimator is built.

After 1 and 2 the branch can be merged; 3 to 6 can be run from main.
