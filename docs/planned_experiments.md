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

**Every experiment includes the models run here** (how many there are is under "Where things
stand"):

| Experiment | How the models run here enter |
|---|---|
| 1. Leave-one-out | they are the targets, and the history in the own and mixed arms |
| 2. How the history systems are drawn | arm 2b is a leave-one-out on them; arm 2a (leaderboard tasks) is its companion and is run with it |
| 3. Realistic splits | a third arm: the downloaded results as history, the models run here as targets. They are newer than everything downloaded, so this is the realistic split in its plainest form |
| 5. Intervals near the top | they are the targets |
| 6. Selecting history systems across benchmarks | a second arm: GSM8K and MMLU-Pro as a two-benchmark suite over the models run here |

## Where things stand

State on 2026-11-19 at 12:10.

| What | State |
|---|---|
| Models run in full on GSM8K (1,319 items) | 31 |
| Models run in full on MMLU-Pro (1,000 items) | 20, all of them among the 31. Four more batches are running (`configs/run_full_more_models_batch1.yaml` to `batch4`); the other 11 have MMLU-Pro still to finish. `Qwen3.8-27B` and `Qwen3.8-Max` each have one unanswered question counted as wrong |
| Estimators that use predictions | built and checked on simulated data: `docs/estimator_plan.md` |
| Configs for every experiment below | written and loading; none run |
| tinyBenchmarks, per task, random split | done: `docs/tinybenchmarks_results.md` |
| tinyBenchmarks, six-task suite, three modes | done: `docs/tinybenchmarks_results.md`, last section |
| tinyBenchmarks, per task, top-score split | done: `docs/tinybenchmarks_results.md`, section "The top-score split" |
| Replay on the first two models, borrowed history | done: `docs/new_models_results.md` |

The first 16 models and their full scores (reports: `run_full_mmlu_pro_gsm8k.csv`,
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

The pool of models run here keeps growing, and no config names it: a study takes every
model that has full results on the benchmark at the time it runs. "The models run here"
therefore means 31 on GSM8K and 20 on MMLU-Pro today, and more when the batches finish.
Decide when the pool is frozen before running the experiments, so that all of them use the
same models.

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

## The plan now: one experiment on the models run here

Decided on 2026-11-19. Time is short, so experiments 1, 2, 3, 5, 6 and 7 below are replaced by
one experiment, and their sections are kept only as a record of the earlier plan.

**Question.** Which history should a method learn from when it estimates a model newer than
everything downloaded, and which combination of item selection, predictor and estimator does
best there?

**Data.** H_old: the downloaded results (the Open LLM Leaderboard for GSM8K, HELM for
MMLU-Pro). H_new: the models run here with full results on both GSM8K and MMLU-Pro, minus
`gemini-3.1-flash-lite` and `gemini-2.5-flash`, whose MMLU-Pro answers are right but written
in a form the scorer marks wrong (they score 0.35 and about 0.2 there, against 0.95 and
0.96 on GSM8K). The two Gemma models never completed (rate limits).

**Design.** Ten times, 10 models of H_new are drawn as targets. Within each split every method
chooses its items 100 times (20 times for methods with an IRT model, a factor model or anchor
points). A row of the results therefore summarises 10 splits x 10 targets x that many item
draws. The same splits are used in every arm and on both benchmarks. Budgets: n = 30 and
n = 100.

| Arm | The methods learn from | Config |
|---|---|---|
| Borrowed | H_old only | `configs/replay_models_run_here_borrowed.yaml` |
| Own | the rest of H_new only (about 20 models: no IRT model, no factor model) | `configs/replay_models_run_here_own.yaml` |
| Mixed | H_old and the rest of H_new; H_new is always in any draw of history models | `configs/replay_models_run_here_mixed.yaml` |
| Mixed, focus | the same, each draw of 300 history models taken mostly from the top of H_old's ranking; GSM8K only, since HELM has 68 systems | `configs/replay_models_run_here_mixed_focus.yaml` |

**Methods** (83 in every arm):

1. References: a random sample, BestRand, IRT anchors and score-vector anchor points, each
   with the plain mean and every interval (forced for all but the random sample).
2. A random sample with each predictor (IRT, factor model, score-vector regression, difficulty
   curve): the predictions alone (for IRT this is p-IRT), corrected by the sample (the setup
   decides the estimator), and gp-IRT.
3. A seed only, with the same predictors and estimators: BestRand, IRT anchors, anchor points.
   Corrected here means cross-PPI, with an interval labelled "assumed".
4. A seed plus a random sample of 50 of the remaining items (80 and 150 items in all): the
   mean; and each predictor fitted on the seed, fitted on everything observed, and
   uncorrected. With a random sample as the seed, only the fitted-on-the-seed rows are new.

The random-sample methods of blocks 1 and 2 are also run at 80 and 150 items, so that block 4
can be compared with spending the same total differently. Efficiency is always against a
simple random sample of the number of items a method used.

**What it replaces.** Experiment 1 is its first three arms, without leave-one-out. Experiment 2
is its fourth arm. Experiment 3 is dropped: the split of H_new stands for "new models that may
or may not resemble the history". Experiment 5 is in every row, since every method reports
every interval. Experiment 6 is in the plug-in rows (predictions with no correction) and in
the efficiency of the corrected ones. Experiment 7 is the method grid itself.

**What it cannot say.** It rests on two benchmarks and about 30 models, and on GSM8K those
models score between 0.91 and 0.98, where a random sample is already hard to beat. The number
of distinct models, not the number of item draws, limits how far the result generalises.
`selected_sources` is not in it: H_old holds no system with results on both benchmarks.

**Status.** Complete. Run on 2026-11-19, 15:04 to 21:44, with one stop and restart, and
finished on 2026-11-20 at 07:18. Every arm has all its methods: borrowed, own and mixed 83 on
both benchmarks, mixed with focus 83 on GSM8K. The own arm first ran only 31 of the 83: the
IRT methods (tiny, the IRT predictor, p-IRT, gp-IRT) and the factor model were left out
because 19 history models seemed too few to fit them. That was a judgement made when the
configs were written, not a limit of the code (an IRT fit needs at least 10 systems, and one
on 19 takes under a minute), and it departed from the plan. The other 52 ran on 2026-11-20,
through a reboot and a stop for low memory; the saved methods were reused each time. No
method was skipped. Summaries: `reports/models_run_here_<arm>.csv`;
every replication: `data/replays/models_run_here_<arm>/`. What the results say is in
[history_experiment_results.md](history_experiment_results.md); the report below shows them in full.

**Report.** One self-contained page, built from whatever results exist:

    uv run --no-sync python scripts/build_analysis.py        # writes reports/analysis.html

It reads each arm's summary CSV, and for an arm still running the methods saved so far, and
says which parts are complete. Sections: what was run; the selectors with the plain mean
(error, efficiency, coverage and width of every interval); every predictor and estimator for
one selector; every method ranked in a sortable table, with efficiency against coverage; the
four histories side by side; a seed alone against a seed plus 50 random items. Run it again
whenever more has finished. `--demo` builds the same page from made-up numbers, to test the
page; it says so in a banner.

## 1. Leave-one-out on the models run here

*Superseded on 2026-11-19 by the experiment above; not to be run as written.*

**Question.** When a new model is evaluated, which history should a method learn from: the
downloaded results, the models we ran ourselves, or both?

**Design.** Each model run here is held out in turn and estimated from a history built without
it. Benchmarks: MMLU-Pro (1,000 items) and GSM8K (1,319). Budgets 25, 50, 100, 200, 500.

| Arm | History | Config |
|---|---|---|
| Borrowed | downloaded only: HELM (68 systems) for MMLU-Pro, leaderboard (4,618) for GSM8K | `configs/replay_leave_one_out_mmlu_pro_gsm8k_borrowed.yaml` |
| Own | the other models run here only | `configs/replay_leave_one_out_mmlu_pro_gsm8k_own.yaml`; no IRT methods, since these systems are too few for an IRT fit |
| Mixed | both, stacked; our models always included in any fit | `configs/replay_leave_one_out_mmlu_pro_gsm8k.yaml` |

Methods: random sample with mean; BestRand with mean; IRT anchors with plain mean, weighted
mean, p-IRT and gp-IRT; random sample with p-IRT. 1,000 replications for the first two, 100
for the others. And six prediction-powered methods, so that the history question is also
asked of them: a random sample with the item mean (lambda estimated), with the difficulty
curve and with the IRT predictor; BestRand alone with the item mean (classic PPI); BestRand
plus a random sample with the curve fitted on the seed; IRT anchors plus a random sample
with the ability fitted on the anchors. The own arm has the four without IRT.

**What would change our mind.** If mixed is no better than borrowed on MMLU-Pro and better on
GSM8K, the models run here matter only where the downloaded history does not resemble the
target. If own beats both for BestRand, a handful of relevant models is worth more than
thousands of irrelevant ones.

**Needs.** The pool of models frozen.
**Cost.** The mixed arm fits an IRT model per held-out model and benchmark (about 5 minutes
each at the default settings): about 3 hours at 16 models, more in proportion with a larger
pool. Borrowed: under an hour (one fit per benchmark, already cached). Own: minutes.
**Status.** Not started. All three configs written.

## 2. How the history systems are drawn: uniform, focused, all, mixed

*Superseded on 2026-11-19 by the experiment above; not to be run as written.*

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
  (the first eight are all above the whole leaderboard history; check the other eight when
  they finish). On MMLU-Pro the first four models sat at the 44th, 51st, 90th and 99th
  percentile of HELM's systems, so one `at` does not suit them all: use `at: 0.8` with
  `width: 0.3`, and recompute the percentiles for all of them first. HELM has only 68 systems, so
  "uniform 300" and "all" are the same arm there.

**Cautions built into the design.** Report the dimension each fit chose and its validation
error, to see whether a narrow draw starves the fit of spread in ability. Try two widths
(0.15 and 0.30) before concluding anything about the focus.

**Needs.** Experiment 1 (for 2b) and the top-score study below (for 2a) as baselines.
**Cost.** 2a: the "all" arm fits on 3,500 systems, roughly 12 times a normal fit, so about an
hour per task with the dimension search; fix the dimension to the one the uniform fit chose to
bring that to about 15 minutes per task. The focused arm costs what a normal study costs: about
2 hours for seven tasks. 2b: about 3 hours per arm.
**Configs.** 2a: `configs/replay_history_draw_top_score.yaml`. 2b:
`configs/replay_history_draw_models_run_here_gsm8k.yaml` and `..._mmlu_pro.yaml` (two files,
because the focus sits at a different place on each benchmark); its mixed arm is experiment
1's mixed config. Each draw is tried with IRT anchors and p-IRT, a random sample and p-IRT,
and a random sample with the IRT predictor corrected by the sample (GREG or cross-fitted),
to see whether the draw still matters once the estimate is corrected.
**Status.** Not started. Configs written.

## 3. Realistic splits

*Superseded on 2026-11-19 by the experiment above; not to be run as written.*

**Question.** How much of each method's gain survives when the targets are not like the history?

| Arm | Split | Tasks | Config | Status |
|---|---|---|---|---|
| Top-score | the 30% of systems that score highest are the targets | 7 small leaderboard tasks | `configs/replay_tinybenchmarks_small_tasks_top_score.yaml` | done: `docs/tinybenchmarks_results.md`, section "The top-score split" |
| Models run here | the downloaded results are the history, the models run here are the targets | MMLU-Pro, GSM8K | the borrowed arm of experiment 1 | done for the first two models (`docs/new_models_results.md`); the rest comes with experiment 1 |
| Chronological | the newest 30% of systems are the targets (dated 21 January to 15 March 2025) | GPQA, MATH level 5, MuSR (the tasks whose systems have dates) | `configs/replay_small_tasks_chronological.yaml` | not started; the split itself was checked: 0, 47 and 53 systems without a date are dropped |
| Random (baseline) | a random 30% | 7 small leaderboard tasks | `configs/replay_tinybenchmarks_small_tasks.yaml` | done |

Leaderboard v1 tasks have dates for only 234 of 5,000 systems, and HELM has none, so a split by
date within the downloaded results is limited to the three v2 tasks. The models run here need
no dates: all of them are newer than everything downloaded.

**Cost.** About 1 hour for chronological; the models-run-here arm is counted in experiment 1.

The finished random and top-score studies hold only the subsetting methods. The same two
splits with the prediction-powered methods are arm 7b of experiment 7.

## 4. The three tinyBenchmarks modes on the leaderboard suite

**Question.** Does fitting one IRT model across six tasks, and pooling a model's answers across
them, beat treating each task alone? At the paper's budgets (10, 30, 60, 100 items per task),
which also allows a comparison with the paper's numbers.

**Config.** `configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml`.
**Status.** Done 2026-11-18 (4 hours 16 minutes). Results in `docs/tinybenchmarks_results.md`.

## 5. Intervals for models that score near the top

*Superseded on 2026-11-19 by the experiment above; not to be run as written.*

**Question.** The t interval of a random sample covered 79% at n = 25 on GSM8K for models
scoring above 0.9. Do the exact and Wilson intervals hold their level there, and at what width?

**Design.** Random sampling with the t, z, exact and Wilson intervals on the models run here,
GSM8K and MMLU-Pro, budgets 25 to 500, 1,000 replications. The four intervals are computed
from the same samples. Two prediction-powered methods ride along (item mean with lambda
estimated; difficulty curve), to see how their t and z intervals behave near the top.
**Config.** `configs/replay_intervals_near_the_top.yaml`.
**Cost.** Minutes. **Status.** Not started. Config written.

## 6. Selecting history systems across benchmarks, on real results

*Superseded on 2026-11-19 by the experiment above; not to be run as written.*

**Question.** `SelectedSources` picks, for a given system, the history systems that predict it
on the benchmarks where it is known, and uses them on a new benchmark. On simulated data it
predicted an unseen benchmark well. Does it beat the other predictors on real results, and
how stable is the set it picks?

**Design.** Two arms.

- **6a. The models run here.** GSM8K and MMLU-Pro as a suite of two benchmarks over the
  models run here. Each model is held out in turn; the others are the candidates. Select on one
  benchmark, predict the other with no items run, then with 25 to 500 items (`fit_on: both`).
  A small test bed (few candidates, one known benchmark, so the strength is chosen over folds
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

**How.** `scripts/replay_predictors.py` replays predictors without any estimator: for each
task, predictor and number of observed items it reports the Brier score and log loss on the
items that were not shown, the error of the implied benchmark score, and for
`SelectedSources` the number of systems kept and the share kept in every resample.
**Configs.** 6a: `configs/predictors_run_here.yaml`. 6b:
`configs/predictors_leaderboard_suite.yaml` and `..._top_score.yaml`.
**Cost.** Not measured on real data. **Status.** Not started. Script and configs written.

## 7. Selectors x predictors x estimator settings

*Superseded on 2026-11-19 by the experiment above; not to be run as written.*

**Question.** For each way of choosing items (a random sample, a seed, a seed plus a random
sample) and each predictor, what do the prediction-powered estimators give: MAE, efficiency
against a random sample of the same total size, coverage and width of every interval, and
bias? Three sub-questions:

- Does any predictor make a seed plus a random sample worth its cost? In simulation, giving
  half the budget to a seed dropped efficiency to about 0.66, and the predictions did not win
  it back.
- With a seed and a random part, is the predictor better fitted on the seed only (exact) or
  on everything observed (GREG, or cross-fitted)?
- Do the `assumed` intervals of a seed alone (classic PPI, cross-PPI) hold on real results,
  and for which seed selectors?

**Design.** Selectors: `srs`; `bestrand`, `anchor_points_irt` alone; each of those two with
`srs` at shares 0.5/0.5 and 0.25/0.75. Predictors: `item_mean`, `difficulty_curve`, `irt`,
`factor_model`, `score_vector_regression`. Settings: the default `predictor_fit`, `seed`,
`cross_fit`; `lambda` 1 and estimated; all intervals. Reference rows: `srs_mean` on the same
selections. Two arms, as in every experiment:

- **7a. The models run here,** leave-one-out on GSM8K and MMLU-Pro, with the borrowed and the
  mixed history.
- **7b. The seven small leaderboard tasks,** random split and top-score split.

**Configs.** 37 methods in each of 7a and 7b; the method names read "how items are chosen -
predictor - setting".

| Arm | Config |
|---|---|
| 7a, borrowed history | `configs/replay_prediction_powered_leave_one_out_borrowed.yaml` |
| 7a, mixed history | `configs/replay_prediction_powered_leave_one_out_mixed.yaml` |
| 7b, random split | `configs/replay_prediction_powered_small_tasks.yaml` |
| 7b, top-score split | `configs/replay_prediction_powered_small_tasks_top_score.yaml` |
| Suite arm, for `selected_sources` | `configs/replay_prediction_powered_leaderboard_suite.yaml`: the six leaderboard tasks together, each target's full results on the other five handed to the predictor |

The grid is pruned, not a full cross: every predictor with a random sample; the item mean,
the curve and IRT with a seed only; the item mean, the curve and IRT with a seed plus a
random sample at 50/50, and IRT at 25/75. The 0.5/0.5 and 0.25/0.75 shares, the `seed`,
default and `cross_fit` fits, and lambda fixed and estimated are all represented.

**Cost.** Not measured on real data; the cross-fitted setups cost about five fits per model
and replication, and the mixed arm of 7a an IRT fit per held-out model as in experiment 1.
**Status.** Not started. Configs written. Wiring checks only (not results): the borrowed 7a
config ran once with one replication on GSM8K (31 models): all 37 methods executed and
resolved as intended, in 17 minutes, most of it one IRT fit and a factor-model fit per held-out
model (since changed to one fit per history content). The suite config ran on three small
tasks with three targets. `selected_sources` with `fit_on: both` is left out of the suite
config: cross-fitted, it needs five selections per task, budget and replication.

## Order

One experiment, four arms. The borrowed arm needs no new IRT fit and can run first; the own
and mixed arms fit an IRT model per split and benchmark (on 19 models in the own arm, about 5
minutes each; on 87 or more in the mixed arm); the focus arm does the same on GSM8K.
The pool is whatever has full results on both benchmarks when an arm starts, so all four arms
should be started after the last model run has finished.
