# tinyBenchmarks: what the authors' code does, and how ours compares

Written 2026-11-18, before any tinyBenchmarks study was run; section 6 updated the same day when
suites were built. Sources read:

- the experiment code, github.com/felipemaiapolo/efficbench at commit `c9df154`
  (`run_experiment.py`, `experiments.py`, `selection.py`, `acc.py`, `irt.py`, `utils.py`);
- the authors' fork of py-irt (github.com/felipemaiapolo/py-irt), model `multidim_2pl`;
- the released package, github.com/felipemaiapolo/tinyBenchmarks (`tinyBenchmarks/__init__.py`).

## 1. The model

`a` is an item's discriminations, `θ` a system's abilities, D the number of dimensions.

| | Logit for item i, system l | Difficulties per item | Discriminations |
|---|---|---|---|
| py-irt 0.8 stock `multidim_2pl` | Σ_d a_id × (θ_ld − b_id) | D | positive (log-normal) |
| tinyBenchmarks (authors' fork) | Σ_d (a_id × θ_ld − b_i) | 1 | any sign (normal) |

- **Stock model.** The sum expands to a_i·θ_l − Σ_d a_id b_id. The data see only that one
  combined intercept, so the D difficulties of an item are not separately identified; the prior
  splits them. Positive discriminations mean every ability helps on every item.
- **Fork model.** One difficulty per item. The code subtracts b_i once per dimension, so the
  intercept is D × b_i. This is harmless and we keep it so that fitted parameters mean what
  theirs mean.

**We implement the fork's model** (`models/_pyro_2pl.py`), run by py-irt's unchanged trainer.

## 2. Two computations of the same likelihood

| Data | Computation | Where |
|---|---|---|
| Complete: every system has a response on every item | Logits of all pairs from one matrix product, `θ·aᵀ − D·bᵀ` | `TinyBenchmarks2PL.logits`, fast path |
| Anything else, including missing responses | Parameters looked up per observation, as in the authors' code | same method, per-observation path |

The choice is automatic: `fit_2pl` hands the model either the full grid or the observed pairs
only, and the model checks which it received. Measured once by hand (60 systems × 150 items,
60 epochs, same seed): the two fits differed by at most 1.8e-7. Timing on complete data: about
8 times faster (300 systems × 14,000 items, 2,000 epochs: 48 minutes down to about 6).

Tests (`tests/test_irt.py`):

- `test_fast_path_computes_the_same_logits`: both paths against the formula written out.
- `test_fast_path_gives_the_same_fit`: the same data and seed fitted both ways.
- `test_fitting_with_missing_scores`: complete data takes the matrix path and incomplete data
  the per-observation path; flipping every unobserved cell leaves the fit unchanged.

## 3. Incomplete history

`fit_irt` accepts a history with missing scores. Each step uses the observed cells only.

| Step | Complete history | Incomplete history |
|---|---|---|
| Fit | full grid, matrix path | observed pairs, per-observation path |
| Threshold for graded scores | share above c against the mean score, per system | the same, over each system's observed items |
| Prediction error (choice of D) | ability from even-numbered items, compared on odd-numbered items | the same, over each held-out system's observed items; a system with nothing on one half is left out |
| Score variance (gp-IRT) | variance of a system's scores over all items | over its observed items |

A fit refuses data in which some item or some system has no observed response at all.
Scope: IRT only. BestRand and the two score-based anchor-point selectors still need complete
history. Target systems in replay are still complete.

## 4. How the authors handle several tasks

Their word for a task is "scenario". The code has one matrix of systems × items with all
scenarios' items side by side, and `scenarios_position` giving each scenario's columns.
Three ways of using it appear in their work:

| Mode | Item parameters fitted on | Ability θ of a new system fitted on | Where the authors use it |
|---|---|---|---|
| A. Joint | all tasks of a bundle | its anchors on all tasks together | paper experiments on the Open LLM Leaderboard (6 tasks) and HELM Lite; package `evaluate(y, "lb")` |
| B. Joint parameters, single-task ability | all tasks of a bundle | its anchors on one task | package `evaluate(y, "gsm8k")` and the other single leaderboard tasks |
| C. Single task | one task | its anchors on that task | paper experiments on MMLU alone, AlpacaEval, ICL templates; package `evaluate(y, "mmlu")` |

**All three modes are implemented** (section 6). Mode C is the authors' code with a bundle of
one task, and is the default.

Mode A in detail (`evaluate_scenarios`):

1. **Split.** Test systems are every fourth; the rest train. Every fifth training system is
   held out for validation.
2. **Threshold.** Chosen separately for each scenario.
3. **Choice of D.** One joint fit per candidate on the training systems not held out. For each
   held-out system, one θ from the even-numbered items of all scenarios. The error is computed
   per scenario on its odd-numbered items, then averaged over scenarios with equal weight.
   The smallest D within 0.0025 of the best is kept.
4. **gp-IRT constants.** b (the validation error at the chosen D) and v (score variance) are
   kept per scenario.
5. **Final fit.** Joint, on all training systems.
6. **Selection.** n anchors per scenario, so the budget is n × number of scenarios. k-means is
   run separately inside each scenario, on that scenario's columns of the joint parameters;
   weights sum to 1 within a scenario.
7. **Estimation.** One θ per system from its answers on all chosen items of all scenarios.
   Then, per scenario: the weighted mean of its anchors, p-IRT with λ = n / N of that scenario,
   and gp-IRT with that scenario's blend weight.

Balance weights: every step above carries a weight per item, N_scenario / (number of
sub-scenarios × size of the item's sub-scenario). It is 1 everywhere except in scenarios made
of sub-scenarios (MMLU's 57 subjects, some HELM scenarios), where it makes each sub-scenario
count equally. Their "true" MMLU score is therefore the average over subjects, not over items.

## 5. Differences between our implementation and theirs

| Point | Authors | Ours | Status |
|---|---|---|---|
| Model | fork's `multidim_2pl` | the same | matches |
| Fit settings | 2,000 epochs, lr 0.1, hierarchical priors, seed 42 | the same | matches |
| Ability of a new system | BFGS from zero, no prior | the same | matches |
| Choice of D | Ds 2, 5, 10, 15; tolerance 0.0025 | the same | matches |
| Tasks fitted together | modes A, B and C | modes A, B and C | matches (section 6) |
| Training systems | all training systems (about 300) | a random draw of `systems` (default 300) from the history | config value; `systems: null` uses all |
| Balance weights | applied throughout | a task can carry item weights (section 7), but the IRT pieces do not use them yet; the target is the mean over items | partly built |
| k-means | scikit-learn, best of 5 | our own k-means, best of 5 | same algorithm, different random streams |
| Thresholded variant (CIRT), adaptive selection | implemented | not implemented | not planned |
| Missing responses | not handled (complete matrices) | handled in the fit | extension |

## 6. Suites (built)

A **suite** is a set of tasks scored on the same systems. Two options select the mode:

| Option | Where | Values | Meaning |
|---|---|---|---|
| `scope` | IRT settings (`irt:`) | `task` (default), `suite` | which matrix the item parameters are fitted on |
| `ability` | the `p_irt` and `gp_irt` estimators | `task` (default), `suite` | which answers a new system's θ is fitted to; `suite` needs a model fitted with `scope: suite` |

`ability` sits on the estimator and not in the IRT settings because it does not change the fit:
modes A and B share one fitted model.

| Mode | `scope` | `ability` |
|---|---|---|
| A | suite | suite |
| B | suite | task |
| C | task | task |

### Representation

A suite wraps per-task objects; nothing that existed changed shape.

- `Suite` (`data/suite.py`): an ordered mapping task → `ScoreMatrix` over the systems common to
  all tasks, rows aligned. Each task keeps its own `ItemFrame`.
- Joint fit (`fit_irt_suite`): the tasks' matrices are placed side by side only inside the fit,
  which follows steps 2 to 5 of section 4. The result is one `IRTModel` per task: that task's
  rows of the joint parameters, with its own threshold, validation error and score variance.
  `irt_for(history, settings)` returns the task's part when the history belongs to a suite, so
  `IRTAnchors`, `PIRT` and `GPIRT` are unchanged. This alone gives mode B.
- Mode A adds a shared θ. A `SuitePlan` (`suite.py`) holds one ordinary `Plan` per task, fits θ
  once from all tasks' chosen items (`joint_abilities`), and hands it to each task's estimator.
  It returns one `Result` per task.
- `replay_suite` returns one `ReplayResult` per task, so `summarise`, the CSV and the reports
  work as before. For a method without a shared ability it returns exactly what `replay`
  returns on each task.

```yaml
suites:
  - name: leaderboard-v1
    context: {harness: open-llm-leaderboard-v1}
    tasks: [mmlu, arc_challenge, hellaswag, winogrande, gsm8k, truthfulqa]
budgets: [10, 30, 60, 100]        # items per task, as in the paper
methods:
  - name: tiny-gp-irt-joint
    selectors: [{kind: anchor_points_irt, irt: {scope: suite}}]
    estimator: {kind: gp_irt, ability: suite}
```

Alternative considered and not taken: one combined `ItemFrame` whose items carry a task label,
with a `Result` holding one estimate per task. It mirrors the authors' arrays most literally,
but `Part`, `Selection`, `Result` and `replay` would all gain a task dimension that every other
method has to ignore. The computation is the same either way.

### Three kinds of "error", kept apart

| Where | Computed on | Used for | Averaged over tasks? |
|---|---|---|---|
| Inside the fit | held-out *history* systems | choosing D; gp-IRT's constant b | only to choose D (equal weight per task); b is kept per task |
| Replay | target systems, against their true per-task scores | judging a method | no: one row per task, method and budget |
| Production | nothing: there is no truth | | no: an estimate and interval per benchmark |

### Tests of the suite

`tests/test_suite.py` checks, among other things: the joint fit against a by-hand fit of the
items side by side, with per-task thresholds and errors; that the shared θ equals the
maximum-likelihood ability on one model holding all the items; p-IRT and gp-IRT with a shared θ
against the formulas written out task by task; that `replay_suite` equals `replay` for methods
without a shared ability; and that a shared θ lowers the error on every task of a simulated
suite at 8 items per task. `tests/test_suite_study.py` covers suites in a study config.

### Is it equivalent to the authors' mode A?

Yes in what is computed. The build follows section 4: threshold per task, error for
the choice of D averaged over tasks with equal weight, b and v per task, clustering inside each
task on the joint parameters, one θ from all chosen items, n items per task. The differences
that remain are those of section 5 (balance weights, training-system draw, k-means random
streams).

### Trade-offs

| | Joint (A) | Joint parameters, task ability (B) | Per task (C) |
|---|---|---|---|
| Answers used for θ | all tasks' anchors, e.g. 600 for 6 × 100 | one task's n | one task's n |
| Stability of θ at small n | best | weak: D abilities from n answers | weak |
| Data needed | the same systems on every task; a new system evaluated on every task | the same systems on every task for the fit; a new system on one task | one task |
| A task's estimate depends on other tasks | yes | through the item parameters only | no |
| Fit size | one fit over all items (about 29,000 for the leaderboard bundle) | the same | several small fits |

### What remains

1. Run the studies: `configs/replay_tinybenchmarks_small_tasks.yaml` (mode C) and
   `configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml` (modes A, B and C at the paper's
   budgets).
2. Item weights (below).

## 7. Item weights (abstraction built; IRT support not yet)

The authors' balance weights are a property of the target: with them, a task's score is the
mean over sub-tasks of the sub-task's accuracy. We represent that on the frame.

| Piece | State |
|---|---|
| `ItemFrame.weights`; `ScoreMatrix.truth()` returns the weighted score | built |
| Config: `item_weights` on a task (`balance` by id prefix or by a groups file; or a weights file) | built |
| Guard: a method runs on a weighted frame only if every piece declares `handles_item_weights` | built |
| `SRS` with `SRSMean` (`t`, `z`) | supported |
| `IRTAnchors`, `PIRT`, `GPIRT`, `WeightedMean`, score-based anchor points, BestRand | refused for now |

What the IRT pieces need, following the authors' code:

1. k-means with the item weights as sample weights; an anchor's weight is the sum of the item
   weights in its cluster.
2. p-IRT: the mean of wᵢyᵢ over the seen items, and the mean of wᵢpᵢ(θ) over the unseen items.
3. The validation error for the choice of D: predicted means weighted the same way.

Measured on simulated data (sub-tasks of 200, 80 and 20 items, 20 target systems, 2,000
replications): a simple random sample estimates the balanced score without bias and with the
error theory predicts, but that error is 1.5 times the unweighted one at n = 100, and the 95% t
interval covers 87.6%, 91.3% and 93.4% at n = 50, 100 and 200. The cause is the skew of wᵢyᵢ
when a small sub-task carries large weights. Stratified sampling by sub-task is the natural
design for a balanced target (the authors' random baseline is stratified); we do not have it yet.

Open questions for the group: which benchmarks should be reported with balance weights, and
whether to add a stratified selector with its design-based estimator before giving the IRT
pieces weights.
