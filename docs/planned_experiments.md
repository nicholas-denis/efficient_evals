# Planned experiments

Written 2026-11-18. Nothing here is running unless the status says so. Every experiment is a
replay on cached scores: no model is called. Each reports, per method and budget, the mean
absolute error, the efficiency against simple random sampling, the coverage of the 95%
interval and its width (`scripts/summarize_study.py`), per benchmark, never pooled over
benchmarks.

Times are estimates from earlier runs on this machine (8 cores, CPU only) and assume nothing
else is running. A study can be interrupted: finished methods and fitted models are kept.

**What an experiment here is for.** It tests a method of this repository. The benchmarks are
the data we happen to have for that, and we are agnostic to them: no experiment asks how
well something works on these benchmarks in particular. (An experiment that asked how
predictable single answers are on these benchmarks was removed for that reason.)

**Every experiment includes the models run here.** There are 16 with full results on
GSM8K and MMLU-Pro (both model runs finished on 2026-11-19), and every experiment below
uses them:

| Experiment | How the models run here enter |
|---|---|
| 1. Leave-one-out | they are the targets, and the history in the own and mixed arms |
| 2. How the history systems are drawn | arm 2b is a leave-one-out on them; arm 2a (leaderboard tasks) is its companion and is run with it |
| 3. Realistic splits | a third arm: the downloaded results as history, the 16 models as targets. They are newer than everything downloaded, so this is the realistic split in its plainest form |
| 5. Intervals near the top | they are the targets |
| 6. Selecting history systems across benchmarks | a second arm: GSM8K and MMLU-Pro as a two-benchmark suite over the 16 models |

## Where things stand

State on 2026-11-19 at 08:20.

| What | State |
|---|---|
| Models run in full on GSM8K (1,319 items) | all 16 done |
| Models run in full on MMLU-Pro (1,000 items) | all 16 done (finished 2026-11-19 at 08:17). `Qwen3.8-27B` and `Qwen3.8-Max` each have one unanswered question counted as wrong |
| tinyBenchmarks, per task, random split | done: `docs/tinybenchmarks_results.md` |
| tinyBenchmarks, six-task suite, three modes | done: `docs/tinybenchmarks_results.md`, last section |
| tinyBenchmarks, per task, top-score split | done: `docs/tinybenchmarks_results.md`, section "The top-score split" |
| Replay on the first two models, borrowed history | done: `docs/new_models_results.md` |

The 16 models and their full scores (reports: `run_full_mmlu_pro_gsm8k.csv`,
`run_full_kimi_k3.csv`, `run_full_more_models.csv`, `run_full_eight_models.csv`):

| Model | GSM8K | MMLU-Pro |
|---|---|---|
| `gpt-5.4-nano` | 0.914 | 0.701 |
| `gemini-3.5-flash-lite` | 0.954 | 0.858 |
| `qwen3-32b` | 0.945 | 0.731 |
| `nemotron-super-3-120b` | 0.957 | 0.830 |
| `grok-4.7` | 0.966 | 0.892 |
| `minimax-m3` | 0.970 | 0.852 |
| `kimi-k3` | 0.977 | 0.896 |
| `Qwen3.8-27B` | 0.974 | 0.868 |
| `gpt-6.1-terra` | 0.957 | 0.885 |
| `Ling-3.0-flash` | 0.969 | 0.829 |
| `Muse-Glimmer-30B` | 0.968 | 0.802 |
| `Inkling` | 0.956 | 0.879 |
| `gemini-3.8-flash` | 0.964 | 0.919 |
| `gemini-4-argon` | 0.982 | 0.936 |
| `gpt-6-sol` | 0.952 | 0.885 |
| `Qwen3.8-Max` | 0.980 | 0.898 |

Both model runs are finished: there are 16 models with full results on both benchmarks, not 8.
Experiment 1 then holds out 16 models in turn: its "own" history has 15 systems, and its
mixed arm costs about twice the time given below.

What happened to the evening run of `run_full_more_models.yaml`: `grok-4.7` took 1 h 49 min
for MMLU-Pro and `Qwen3.8-27B` had finished 603 items in 1 h 53 min (about two minutes and
3,300 output tokens per answer, 10 calls at a time) when the run was interrupted. An
interrupted Inspect run returns nothing, and the adapter then reported all 1,000 calls as
failed and stored none. Fixed: an interrupted run now stores what had finished and stops. The
603 answers were recovered from the Inspect log. Both configs now use 30 calls at a time.

What happened overnight (18 to 19 November): both runs stood still, each on one MMLU-Pro
question. `Qwen3.8-27B` had 999 of 1,000 at 23:44 and `Qwen3.8-Max` 999 of 1,000 at 02:43;
nothing moved after that, and the five models queued behind them were never started. The
cause: on a few questions these two models reason for 25,000 to 35,000 tokens, which takes
7 to 9 minutes when it works; the client gives up on a request after 10 minutes, and
Inspect retries a timed-out request without end. Several questions were retried seven or
eight times before one attempt came in under the limit; the last one never did. No
call was reported as failed, because a retry is not a failure. Fixed: a run config can now
set `endpoint.request_timeout` and `endpoint.max_retries`. Both configs use 30 minutes per
request and 3 retries, after which the question is reported as a failed call and the run
goes on. The answers already obtained were stored from the Inspect logs.

Decision for the two Qwen models (2026-11-19): the question each never answered is counted
as wrong. Item 11819 for `Qwen3.8-27B` and item 7268 for `Qwen3.8-Max` are stored in the
cache with score 0 and a note saying why, so both models have 1,000 of 1,000 scores (0.868
and 0.898). Neither question was tried again under the 30-minute limit.

## 1. Leave-one-out on the models run here

**Question.** When a new model is evaluated, which history should a method learn from: the
downloaded results, the models we ran ourselves, or both?

**Design.** Each model run here is held out in turn and estimated from a history built without
it. Benchmarks: MMLU-Pro (1,000 items) and GSM8K (1,319). Budgets 25, 50, 100, 200, 500.

| Arm | History | Config |
|---|---|---|
| Borrowed | downloaded only: HELM (68 systems) for MMLU-Pro, leaderboard (4,618) for GSM8K | `replay_leave_one_out_mmlu_pro_gsm8k.yaml` with `history_mix: false` |
| Own | the other models run here only (15) | the same with `history_strict: true`; random sampling and BestRand only, since 15 systems are too few for an IRT fit |
| Mixed | both, stacked; our models always included in any fit | `configs/replay_leave_one_out_mmlu_pro_gsm8k.yaml` as written |

Methods: random sample with mean; BestRand with mean; IRT anchors with plain mean, weighted
mean, p-IRT and gp-IRT; random sample with p-IRT. 1,000 replications for the first two, 100
for the others.

**What would change our mind.** If mixed is no better than borrowed on MMLU-Pro and better on
GSM8K, the models run here matter only where the downloaded history does not resemble the
target. If own beats both for BestRand, a handful of relevant models is worth more than
thousands of irrelevant ones.

**Needs.** Both model runs finished (16 models with full results).
**Cost.** About 3 hours for the mixed arm (an IRT fit per held-out model: 16 x 2 fits of 5
runs each), 40 minutes for borrowed (its fits are already cached), 10 minutes for own.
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
- **2b. Leave-one-out** on GSM8K and MMLU-Pro with the 16 models run here. `at: 1.0` on GSM8K
  (the first eight are all above the whole leaderboard history; check the other eight when
  they finish). On MMLU-Pro the first four models sat at the 44th, 51st, 90th and 99th
  percentile of HELM's systems, so one `at` does not suit them all: use `at: 0.8` with
  `width: 0.3`, and recompute the percentiles for all 16 first. HELM has only 68 systems, so
  "uniform 300" and "all" are the same arm there.

**Cautions built into the design.** Report the dimension each fit chose and its validation
error, to see whether a narrow draw starves the fit of spread in ability. Try two widths
(0.15 and 0.30) before concluding anything about the focus.

**Needs.** Experiment 1 (for 2b) and the top-score study below (for 2a) as baselines.
**Cost.** 2a: the "all" arm fits on 3,500 systems, roughly 12 times a normal fit, so about an
hour per task with the dimension search; fix the dimension to the one the uniform fit chose to
bring that to about 15 minutes per task. The focused arm costs what a normal study costs: about
2 hours for seven tasks. 2b: about 3 hours per arm.
**Status.** Not started. `focus` is implemented and off by default; the configs are to be written.

## 3. Realistic splits

**Question.** How much of each method's gain survives when the targets are not like the history?

| Arm | Split | Tasks | Config | Status |
|---|---|---|---|---|
| Top-score | the 30% of systems that score highest are the targets | 7 small leaderboard tasks | `configs/replay_tinybenchmarks_small_tasks_top_score.yaml` | done: `docs/tinybenchmarks_results.md`, section "The top-score split" |
| Models run here | the downloaded results are the history, the 16 models run here are the targets | MMLU-Pro, GSM8K | `configs/replay_new_models_mmlu_pro_gsm8k.yaml`, with all 16 models as targets | done for the first two models (`docs/new_models_results.md`); to be rerun with 16. It is the same replay as the borrowed arm of experiment 1 |
| Chronological | the newest 30% of systems are the targets | GPQA, MATH level 5, MuSR (the tasks whose systems have dates: 4,423 of 4,476) | to be written | not started |
| Random (baseline) | a random 30% | 7 small leaderboard tasks | `configs/replay_tinybenchmarks_small_tasks.yaml` | done |

Leaderboard v1 tasks have dates for only 234 of 5,000 systems, and HELM has none, so a split by
date within the downloaded results is limited to the three v2 tasks. The models run here need
no dates: all of them are newer than everything downloaded.

**Cost.** About 1 hour for chronological; the models-run-here arm is counted in experiment 1.

## 4. The three tinyBenchmarks modes on the leaderboard suite

**Question.** Does fitting one IRT model across six tasks, and pooling a model's answers across
them, beat treating each task alone? At the paper's budgets (10, 30, 60, 100 items per task),
which also allows a comparison with the paper's numbers.

**Config.** `configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml`.
**Status.** Done 2026-11-18 (4 hours 16 minutes). Results in `docs/tinybenchmarks_results.md`.

## 5. Intervals for models that score near the top

**Question.** The t interval of a random sample covered 79% at n = 25 on GSM8K for models
scoring above 0.9. Do the exact and Wilson intervals hold their level there, and at what width?

**Design.** Random sampling with the t, z, exact and Wilson intervals on the 16 models run here,
GSM8K and MMLU-Pro, budgets 25 to 500, 1,000 replications.
**Cost.** Minutes. **Status.** Not started; config to be written.

## 6. Selecting history systems across benchmarks, on real results

**Question.** `SelectedSources` picks, for a given system, the history systems that predict it
on the benchmarks where it is known, and uses them on a new benchmark. On simulated data it
predicted an unseen benchmark well. Does it beat the other predictors on real results, and
how stable is the set it picks?

**Design.** Two arms.

- **6a. The models run here.** GSM8K and MMLU-Pro as a suite of two benchmarks over the 16
  models. Each model is held out in turn; the other 15 are the candidates. Select on one
  benchmark, predict the other with no items run, then with 25 to 500 items (`fit_on: both`).
  A small test bed (15 candidates, one known benchmark, so the strength is chosen over folds
  of items): it shows the predictor working end to end on our own results, and how it does
  when candidates are few.
- **6b. The six-task leaderboard suite,** one task held out at a time. For each held-out
  system: select on the other five tasks; predict the held-out task with no items run, and
  with 25 to 500 items. Then the same under the top-score split.

In both, compare with the difficulty curve, the factor model, the IRT predictor and the
score-vector regressions fitted on the sample. Report the item-level error, the error of the
implied benchmark score, the number of systems selected, and their selection frequencies.

**Why it matters.** Its predictions on a new benchmark do not depend on that benchmark's
sample, so they can be corrected by a random sample without bias. If it also predicts well,
it is the natural predictor for PPI.

**Needs.** Both model runs finished, and a small script that replays predictors (to be
written). **Cost.** A few minutes per held-out task for some tens of systems at the default
settings. **Status.** Not started.

## Order

The two model runs are finished (16 models with full results), so nothing below is
waiting on data.

1. Experiment 1, all three arms. Its borrowed arm is also experiment 3's "models run here" arm.
2. Experiment 5 (cheap, and it settles which interval to report for random sampling).
3. Experiment 2b, then 2a.
4. Experiment 3's chronological arm.
5. Experiment 6, before any prediction-powered estimator is built. It needs a small script that
   replays predictors, which is not written yet.
