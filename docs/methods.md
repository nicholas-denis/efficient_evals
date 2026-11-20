# How the code fits together, and how to extend it

This page explains every abstraction in `efficient_evals`, how they interact, and how to add
a selector or an estimator of your own. The [Wiki section of the README](../README.md#wiki)
covers the same pieces from the user's side (what each is for, with results on the cached
data); this page is the developer's view.

Contents:

1. [The one idea](#1-the-one-idea)
2. [The layers](#2-the-layers)
3. [Data: frame, scores, history, suite](#3-data-frame-scores-history-suite)
4. [Selection: parts, selections, selectors](#4-selection-parts-selections-selectors)
5. [Estimation: estimators and results](#5-estimation-estimators-and-results)
6. [Which estimator goes with which selector](#6-which-estimator-goes-with-which-selector)
7. [Methods and plans](#7-methods-and-plans)
8. [Models: the IRT model](#8-models-the-irt-model)
9. [Suites: learning across tasks](#9-suites-learning-across-tasks)
10. [Evaluation: replay and studies](#10-evaluation-replay-and-studies)
11. [Configs and the registry](#11-configs-and-the-registry)
12. [Adding a selector](#12-adding-a-selector)
13. [Adding an estimator](#13-adding-an-estimator)
14. [Rules that keep results honest](#14-rules-that-keep-results-honest)
15. [Testing a new method](#15-testing-a-new-method)
16. [Running models: the run loop and backends](#16-running-models-the-run-loop-and-backends)
17. [Predictors](#17-predictors)

## 1. The one idea

A method for cheap evaluation does two separate things:

- it **selects** which items a new system is run on, and
- it **estimates** the system's score on the whole task from its scores on those items.

The code keeps these apart. A selector knows nothing about how the scores will be used. An
estimator sees which items were chosen and how, and decides whether it can say anything. They
are combined by name in a config, so the same subset can be given to several estimators, and
the same estimator can be given several subsets.

Example: the IRT anchor selector of tinyBenchmarks (an IRT model, then k-means on the item
parameters) is one thing. What is computed from the anchors' scores is another:

| Estimator after `anchor_points_irt` | Uses | Result |
|---|---|---|
| `mean` | the scores only | the plain mean, a point estimate |
| `srs_mean` with `assume_srs` | the scores only | the plain mean, with the interval a random sample would get, labelled `assumed` |
| `weighted_mean` | the selector's cluster weights | the anchor-weighted mean |
| `p_irt`, `gp_irt` | the IRT model's predictions for the items not run | a model-based estimate |

Only the last row uses predictions. The published tinyBenchmarks method is the selector with
`gp_irt`; nothing forces that pairing.

## 2. The layers

```text
data/       ItemFrame   ScoreMatrix   Suite   ResultCache   split_systems   item weights
              │              │           │
select/     Selector ──► Part ──► Selection              which items, and how they were chosen
              │                        │
estimate/   Estimator.supports(selection)?  ──► fit ──► FittedEstimator ──► Result
              │                                              │
method.py   Method = selectors + estimator  ──► plan() ──► Plan(item_ids, estimate)
suite.py    plan_suite() ──► SuitePlan: one Plan per task, estimated together
models/     IRTModel: used by a selector (IRTAnchors) and by estimators (PIRT, GPIRT)
predict/    Predictor ──► FittedPredictor.predict(positions, scores) ──► [system, N]
evaluate/   replay / replay_suite ──► ReplayResult ──► summarise;   run_study(config)
run/        run_evaluations(config, backend): plan ──► cache lookup ──► backend.run ──► estimate
adapters/   inspect.py: InspectBackend, the only code that imports Inspect
registry.py build_method(config): names in YAML ──► classes
```

Dependencies point one way: `data` knows nothing of selectors, `select` nothing of
estimators, and neither knows about replay. `models` is used by both `select` and `estimate`.
`run` uses methods and the cache and knows nothing of Inspect: it talks to a `Backend`.
Imports of Inspect are allowed only in `adapters/` (enforced by ruff).

A call, end to end:

```text
method.plan(frame, n, history, rng)
   1. each selector:  select(frame, n, history, rng, exclude) ──► Part
   2. Selection(parts, N)            checked against the frame
   3. estimator.supports(selection)  False ──► ValueError, nothing is estimated
   4. estimator.fit(selection, frame, history) ──► FittedEstimator
   ──► Plan

run the system on plan.item_ids   (result cache: look up, run only what is missing)

plan.estimate(y) ──► Result(estimate, interval, interval_kind, n, N, details)
```

## 3. Data: frame, scores, history, suite

| Object | What it is | Key members |
|---|---|---|
| `SystemKey(provider, model)` | What is evaluated | |
| `ResultCache` | Item-level scores on disk, keyed by task, item, system, context, repeat | `get_or_run`, `read_scope`, `scopes`, `system_meta` |
| `ItemFrame` | The items of one task, in a fixed order; the population | `N`, `item_ids`, `positions(ids)`, `weights`, `sub(ids)`, `frame_hash` |
| `ScoreMatrix` | Scores `[system, item]` over one frame | `scores`, `mask`, `complete`, `truth()`, `values(ids, systems)`, `subset(...)`, `cached(key, compute)` |
| `Split` | History and target systems | `split_systems(systems, kind=..., targets=...)` |
| `Suite` | Several `ScoreMatrix` over the same systems | `suite[task]`, `frames`, `truth()`, `subset(systems)`, `cached` |

How they relate:

- **The frame defines the target.** An estimate is always "this system's score on this frame".
  With `frame.weights` the score is the weighted mean Σ wᵢyᵢ / Σ wᵢ; without (the default) it
  is the plain mean. `ScoreMatrix.truth()` returns whichever applies.
- **History is a `ScoreMatrix`.** A method may learn from the full results of past systems.
  It is always passed explicitly; nothing reads the cache behind a method's back.
- **Targets are another `ScoreMatrix`**, used only by replay, over the same frame.
- **`cached` is how expensive work is shared.** A matrix never changes, so anything computed
  from it alone (a clustering input, a choice of probes, a fitted IRT model) is stored on it
  with `history.cached(key, compute)` and reused by every replication, selector and estimator
  that asks with the same key.
- **A suite adds one fact**: its matrices have the same systems in the same order.
  `suite_of(matrix)` tells a matrix which suite it belongs to, which is how a per-task
  selector finds a model fitted across tasks.

### History with missing scores

`history.complete` says whether every history system has a score on every item. When it is
false, `history.mask` marks the observed cells and the other cells hold 0, which is not a score.

- A selector or estimator that needs complete history should say so and raise, as BestRand and
  the score-based anchor points do.
- One that can use partial history should read scores only where the mask is true. The IRT fit
  is the example: `fit_2pl(responses, dims, mask=...)` fits the observed cells, and every step
  of `fit_irt` (threshold, validation error, score variance) is computed over observed cells.
- Do not fill missing cells with a guess before fitting. Test instead that changing the
  unobserved cells leaves the result unchanged (`test_fitting_with_missing_scores`).

### Item weights

A frame may carry item weights (`frame.weights`, averaging 1). They are off by default, and
every result so far is unweighted. When present, the target is the weighted mean.

- A selector or estimator that is correct for a weighted target declares it with a class
  attribute: `handles_item_weights: ClassVar[bool] = True`. Without it, `Method.plan` raises
  `ItemWeightsError` on a frame with weights, so a method can never silently estimate the
  wrong quantity.
- A selector whose choice does not depend on the scores' meaning (a random draw, a fixed list)
  can declare it at once. One that returns weights of its own (anchor points) must compute them
  from the item weights: a cluster's weight is the sum of its items' weights, not their count.
- An estimator reads the chosen items' weights in `fit`:
  `frame.weights[frame.positions(selection.item_ids)]`. `SRSMean` is the example: it multiplies
  the scores by the weights and applies its usual formulas. Check `frame.weights is None`
  first, and leave the unweighted path as it was.
- If part of your estimator cannot work with weights (an interval for binary scores), raise
  `ScoreTypeError` in `fit`; a study then lists the method as skipped with your message.
- Today only `SRS`, `FixedIds`, `Custom` and `SRSMean` (`t`, `z`) have opted in.

## 4. Selection: parts, selections, selectors

A **`Part`** is one group of chosen items plus how they were chosen:

| Field | Meaning |
|---|---|
| `item_ids` | the chosen items |
| `kind` | `take_all` (taken with certainty, or with unknown probabilities) or `probability` (drawn at random with known probabilities) |
| `pi` | each item's inclusion probability; 1 for take-all items |
| `design` | a name for the procedure: `srs`, `bestrand`, `anchor_points_irt`, ... |
| `pool_size` | how many items the part was drawn from |
| `meta` | anything an estimator may need: weights, a fitted model, diagnostics |

A **`Selection`** is one or more parts in order, plus N. `selection.covered` is true when
every item of the frame had a known chance of being chosen, which is what an interval resting
only on the random choice of items requires.

A **`Selector`** has `needs_history` and `select(frame, n, *, history, rng, exclude)`, and
returns a `Part`.

| Selector | Config kind | Part it returns | Learns from history | `meta` it leaves |
|---|---|---|---|---|
| `SRS` | `srs` | `probability`, π = n / pool | no | |
| `BestRand` | `bestrand` | `take_all`: random, but its inclusion probabilities are not known | yes: probe systems | probes, candidates |
| `AnchorPointsOriginal` | `anchor_points_original` | `take_all` | yes: item correlations | `weights` |
| `AnchorPointsScoreVector` | `anchor_points_score_vector` | `take_all` | yes: item score vectors | `weights` |
| `IRTAnchors` | `anchor_points_irt` | `take_all` | yes: an IRT model | `weights`, `irt` (the model) |
| `FixedIds` | `ids` | `take_all` | no | |
| `Custom` | `custom` | whatever the function returns | optional | |

`meta` is the only channel from a selector to an estimator. An anchor selector leaves the
cluster weights there for `WeightedMean`; `IRTAnchors` also leaves the fitted model, so that
`PIRT` and `GPIRT` use the same model the anchors came from. An estimator that does not need
them (`Mean`, `SRSMean`) ignores them.

## 5. Estimation: estimators and results

An **`Estimator`** has two methods:

- `supports(selection) -> bool`: whether it is valid for this selection. Returning `False`
  makes `Method.plan` raise, so an invalid pairing never produces a number.
- `fit(selection, frame, *, history) -> FittedEstimator`: everything that does not depend on
  the new system (weights, a model, constants). One fit serves every system evaluated on that
  selection.

A **`FittedEstimator`** has `estimate(y, level=, method=) -> Result` for one system and,
optionally, `estimate_many(Y, ...) -> Results` for several systems at once. Each system gets
its own estimate and interval; `estimate_many` exists for speed and pools nothing.

| Estimator | Config kind | What it computes | Needs from the selection | Interval |
|---|---|---|---|---|
| `Mean` | `mean` | plain mean of the chosen items' scores | one part | none |
| `SRSMean` | `srs_mean` | mean of a simple random sample (plus exact take-all scores) | an SRS part, after any take-all parts | `design`: t, z, exact, Wilson |
| `SRSMean(assume_srs=True)` | `srs_mean` | the plain mean | one part of any kind | `assumed`: the SRS formulas, forced |
| `WeightedMean` | `weighted_mean` | Σ wᵢyᵢ with the selector's weights | one part with `meta["weights"]` | none, or `assumed` with `assume_srs` |
| `PIRT` | `p_irt` | seen scores + IRT predictions for unseen items | one part; the model from `meta["irt"]` or fitted from history | none, or `assumed` |
| `GPIRT` | `gp_irt` | a blend of the weighted (or plain) mean and p-IRT | as `PIRT` | none, or `assumed` |

A **`Result`** holds `estimate`, `n`, `N`, `method`, and optionally `interval`, `level`, `se`,
plus `details`. `interval_kind` says what the interval rests on:

| `interval_kind` | Valid when | Who may claim it |
|---|---|---|
| `design` | always, over the random choice of items | only an estimator whose selection is `covered` and whose interval follows from the inclusion probabilities |
| `model` | the fitted model is right | none yet |
| `assumed` | the items behave like a random sample, which they were not | any estimator with `assume_srs`; it exists to be measured in replay |
| `none` | there is no interval | point estimators |

Three families of estimator, by what they use beyond the scores:

1. **Nothing** (`Mean`, `SRSMean`): the scores of the chosen items, and for `SRSMean` the design.
2. **The selector's weights** (`WeightedMean`): no model at estimation time.
3. **A model's predictions** (`PIRT`, `GPIRT`): predictions for the items not run. These are
   model-based: they add predictions to the observed scores and have no correction term, so
   they are unbiased only as far as the model is right. An estimator that corrects predictions
   with a probability sample (prediction-powered inference) is a later stage.

## 6. Which estimator goes with which selector

Selection and estimation are independent, within what each estimator can justify. The table is
checked by `test_which_estimator_goes_with_which_selector` in `tests/test_irt.py`.

| Selector ↓ / Estimator → | `mean` | `srs_mean` | `srs_mean`, `assume_srs` | `weighted_mean` | `p_irt` | `gp_irt` |
|---|---|---|---|---|---|---|
| `srs` | yes | yes (`design`) | yes | no: no weights | yes | yes |
| `bestrand` | yes | no: not an SRS | yes | no: no weights | yes | yes |
| `anchor_points_original` | yes | no: not random | yes | yes | yes | yes |
| `anchor_points_score_vector` | yes | no: not random | yes | yes | yes | yes |
| `anchor_points_irt` | yes | no: not random | yes | yes | yes | yes |
| `ids` | yes | no: not random | yes | no: no weights | yes | yes |

"no" means `Method.plan` raises. Notes:

- `mean` and `srs_mean` with `assume_srs` give the same point estimate; the second adds the
  forced interval.
- `p_irt` and `gp_irt` take any selection: the model predicts the items that were not chosen,
  however the others were chosen. When the selection carries no model, they fit one from the
  history with their own `irt` settings.
- `gp_irt` blends with the weighted mean when the selection has weights, and with the plain
  mean otherwise.
- `prediction_powered` (and the names it resolves to) and `plug_in` are not in the table. They
  take a random sample, a seed (any selector that takes its items with certainty), or a seed
  followed by a random sample of the rest, together with a predictor: see section 18. `srs_mean`
  also takes a seed followed by a random sample; `mean`, `weighted_mean`, `p_irt` and `gp_irt`
  take a single part.

## 7. Methods and plans

A **`Method`** is a name, one or more selectors and one estimator. `method.plan(frame, n,
history=, rng=)` runs the selectors in order (each draws from what the earlier ones left, via
`exclude`), builds the `Selection`, asks `supports`, fits, and returns a **`Plan`**: the
`item_ids` to run and `estimate(y)`.

Several selectors give a mixed selection: `method.plan(frame, [None, 20])` for a fixed list
followed by 20 random items. `SRSMean` handles take-all parts followed by an SRS of the rest.
This is the route by which a history-based subset will get a design-based interval.

`plan` also enforces two guards before anything is selected: the history must be over the same
frame, and a frame with item weights is accepted only if every selector and the estimator
declare `handles_item_weights`.

## 8. Models: the IRT model

`models/irt.py` holds the one model so far. It is used from both sides: `IRTAnchors` (a
selector) clusters on its item parameters, and `PIRT` / `GPIRT` (estimators) use its predictions.

| Piece | Role |
|---|---|
| `IRTSettings` | how to fit: `dims` or `candidates`, `systems`, `epochs`, `lr`, `seed`, `cache_dir`, `scope` |
| `fit_2pl(responses, dims, mask=)` | one fit with py-irt; picks the matrix computation for complete data and the per-observation one otherwise |
| `fit_irt(history, settings)` | the tinyBenchmarks recipe for one task: threshold, choice of dimension on held-out history systems, final fit |
| `fit_irt_suite(suite, settings)` | the same over the tasks of a suite; returns each task's part |
| `irt_for(history, settings)` | **the entry point for selectors and estimators**: fits once per history (or suite) and settings, then reuses; also reads and writes `cache_dir` |
| `IRTModel` | item parameters plus `info`; `probability(θ)`, `mean_probability(θs, positions)`, `ability(responses, positions)` |
| `joint_abilities(parts)` | one θ per system from answers on several tasks' items |

How the selector and the estimators share one model: both call `irt_for(history, settings)`
with the same settings, which hits the same cache entry; and `IRTAnchors` passes the model it
used through `part.meta["irt"]`, which the estimators prefer. Give the same `irt:` mapping to
every method of a study (a YAML anchor does it) and one fit serves all of them.

### Fit-time checks are not evaluations

A method may measure its own accuracy while it is being fitted, on history systems it holds
out (the IRT fit does, to choose its dimension). Keep that separate from replay:

- it may use history only, never target systems;
- it must work in production, where the new system has no ground truth;
- store what you measured in the fitted object (`IRTModel.info`), not in a `Result`.

## 9. Suites: learning across tasks

A `Suite` is several tasks scored on the same systems. A selector or an estimator still works
on one task: `select` and `fit` receive that task's frame and history, and return a part or a
fitted estimator for that task. What changes is where a model comes from.

- **Finding the suite.** `suite_of(history)` returns `(suite, task_name)` when the history is a
  task of a suite, and None otherwise. Raise a clear error if your method needs a suite and
  does not get one.
- **Fitting once.** Fit across tasks inside `suite.cached(key, compute)`, so that the fit is
  made once however many tasks and replications ask for it. `irt_for(history, settings)` does
  this for the IRT model when `settings.scope == "suite"`, and returns the task's part.
- **Estimating together.** A fitted estimator whose estimate needs a system's answers on other
  tasks cannot be served by `Plan.estimate`, which sees one task. `SuitePlan.estimate_many`
  gathers what is shared, computes it once, and passes it to each task's fitted estimator.
  Today this exists for `FittedIRT` with `ability: suite` (the shared quantity is θ). A new
  estimator of this kind needs a branch there; raise in `estimate` when the shared quantity is
  missing, so that using it through a one-task plan fails loudly.
- **One result per task.** Whatever is shared, return a `Result` for each task. Do not return
  or report a score pooled over tasks.

```text
plan_suite(method, frames, n, history=suite)
   for each task:  method.plan(frame, n, history=suite[task])  ──► Plan
   ──► SuitePlan(plans)

suite_plan.estimate(scores)        scores[task]: the system's scores on that task's items
   shared θ (if ability: suite):   joint_abilities over every task's chosen items
   for each task:                  that task's FittedEstimator ──► Result
   ──► {task: Result}
```

A method that does not learn across tasks needs no change to run in a suite, and gives the
same numbers there as on its own.

## 10. Evaluation: replay and studies

Replay tests a method on systems whose full results are known. It is the only place where
ground truth appears.

| Function | Input | Output |
|---|---|---|
| `replay(method, targets, budgets, history=, replications=, seed=)` | one task | `ReplayResult`: errors `[budget, replication, target]`, intervals, truth |
| `replay_suite(method, targets, budgets, history=)` | a suite | one `ReplayResult` per task |
| `summarise(result)` | a `ReplayResult` | one `BudgetSummary` per budget: bias, MAE, RMSE, efficiency against SRS theory, Kendall's tau, coverage, width |
| `run_study(config)` | a YAML config | one `TaskResult` per task; optional CSV and saved replications |

For each budget and replication, replay makes one plan (with a random generator derived from
the seed, the budget and the replication), looks up every target system's scores on the chosen
items, estimates, and compares with `targets.truth()`. A summary pools the target systems and
replications of one task. It never pools tasks.

**Replay on benchmarks run here.** A study config may list `benchmarks` (names from the
definitions file) next to `tasks` and `suites`. The targets are then the models with full
results under the benchmark's own definition, and the history is either a split of those
models (`history_strict: true`) or the benchmark's borrowed history (`false`). It uses the
same history functions as the run loop (`run/history.py`), so a method is tested with exactly
the history it would have in a live run.

With `leave_one_out: true` each such model is the target in turn and the history is rebuilt
without it (own models only, borrowed only, or both with `history_mix: true`). One replay is
made per held-out model, each with its own history, and `combine_targets` puts them side by
side so that the summary pools the held-out models. A history-based fit is therefore made
once per held-out model, and kept in the IRT cache.

**Reporting a study.** Always give four measures together, per method and budget: the mean
absolute error of the estimate, the efficiency against simple random sampling, the coverage
of the intervals, and their width. Efficiency alone hides a biased estimate's bad intervals;
coverage alone hides intervals that are needlessly wide. `scripts/summarize_study.py` prints
the four from a study's CSV (median over tasks with the range, and each task with
`--by-task`). A median over tasks compares methods; it is not a result for any benchmark.

In production there is no replay: the same `Method.plan` and `Plan.estimate` (or `plan_suite`
and `SuitePlan.estimate`) are used, the scores come from running the system, and the output is
an estimate and interval per benchmark (section 16).

## 11. Configs and the registry

`build_method(config)` turns a dict into a `Method`. Each selector and estimator class is
registered under a `kind`; the other keys of the dict are passed to the class.

```yaml
name: tiny-mean
selectors: [{kind: anchor_points_irt, trials: 5, irt: {dims: 10}}]
estimator: {kind: srs_mean, interval: t, assume_srs: true}
```

```python
from efficient_evals import registry

registry.register_selector("hardest", HardestItems)
registry.register_estimator("my_estimator", MyEstimator)
```

After this, `{kind: hardest}` works in any method config. A study config (`StudyConfig`) adds
the tasks or suites, the split, the budgets, the replications, the seed and the list of methods;
every option that changes a number is in that one file.

## 12. Adding a selector

A selector is any object with a `needs_history` attribute and a `select` method that returns a
`Part`. It must draw only from the items not in `exclude`, and use the `rng` it is given.

```python
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from efficient_evals.data import ItemFrame, ScoreMatrix
from efficient_evals.select import Part


@dataclass(frozen=True)
class HardestItems:
    """Take the n items that past systems got wrong most often."""

    needs_history: bool = True

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        assert history is not None and n is not None
        taken = set(exclude or ())
        pool = [i for i in frame.item_ids if i not in taken]
        difficulty = 1 - history.values(pool).mean(axis=0)
        chosen = [pool[j] for j in np.argsort(-difficulty, kind="stable")[:n]]
        return Part.take_all(chosen, design="hardest", pool_size=len(pool))
```

Rules:

- For items the method always takes, or takes with probabilities it cannot state, return
  `Part.take_all(ids, design=..., pool_size=...)`.
- For a random design, return `Part.probability(ids, pi, design=..., pool_size=...)` with the
  true inclusion probabilities. For a simple random sample of n items from a pool of P items,
  that is n/P.
- `pool_size` is the number of items the selector could draw from: `frame.N` minus the size of
  `exclude`, unless the selector restricts itself further.
- Put anything an estimator may need in `meta` (weights, a fitted model), and anything needed
  to explain the choice (configuration, diagnostics). Do not compute an estimate in a selector.
- Work that depends only on the history (a clustering, a fitted model, a choice of probes)
  should go through `history.cached(key, compute)`, so that it is done once per history and
  not once per replication of a replay.
- A selector must give the same items for the same `rng` state, whatever estimator follows.

A quick one-off needs no class: `Custom(function)` wraps a function taking
`(frame, n, history, rng, exclude)` that returns a list of ids or a `Part`.

## 13. Adding an estimator

An estimator has `supports(selection)` and `fit(selection, frame, history=...)`. `fit` returns
an object with `estimate(y, level=..., method=...)`, where `y` is aligned with
`selection.item_ids`.

- Return `False` from `supports` for any selection the estimator isn't valid for.
  `Method.plan` then raises instead of producing a wrong number.
- Do the expensive work (model fitting, weights) in `fit`. One plan is reused for many systems.
- Read what the selector left in `selection.parts[i].meta`, and do not assume it is there:
  an estimator that needs weights returns `False` from `supports` when they are missing.
- Claim `interval_kind="design"` only when `selection.covered` is true and the interval follows
  from the inclusion probabilities. An interval obtained by pretending is `assumed`.
- Use `check_scores(y, selection)` from `efficient_evals.estimate.base` to validate the input.
- Provide `estimate_many(Y, level=, method=)` if a vectorised version is much faster; replay
  uses it when present.

`efficient_evals.estimate.mean` is the smallest complete example.

## 14. Rules that keep results honest

- **One estimate per system per task.** Nothing in `estimate`, `estimate_many`, a suite plan or
  replay averages over systems' estimates or over tasks.
- **A selector never sees target systems.** It gets the history only.
- **An invalid pairing raises.** It does not fall back to something approximate.
- **An interval says what it rests on** (`interval_kind`), and a forced one is always
  labelled `assumed`.
- **A different target is declared, not assumed** (item weights: `handles_item_weights`).
- **Every number comes from a config.** Seeds, sources, probes, intervals and IRT settings are
  options, so a config plus the cache reproduces a result.

## 15. Testing a new method

- Use `simulate_irt` for data with a known truth; the tests in `tests/test_foundations.py` show
  the pattern.
- For an estimator that claims to be unbiased, check that the mean error over many random
  selections is within two Monte Carlo standard errors of zero.
- For an interval of kind `design`, check that a 95% interval covers the truth between 93% and
  97% of the time over at least 1,000 selections.
- Check the formula against a by-hand computation on one system, and check that the estimate
  from all N items equals `truth()`.
- Add your selector or estimator to the table test in section 6, so the pairing table stays true.
- For a method that learns across tasks, cut one simulated matrix into tasks (the systems then
  share abilities), as `tests/test_suite.py` does, and check both that it runs through
  `replay_suite` and that a method without shared state gives the same numbers there as
  through `replay`.
- With item weights, use sub-tasks of unequal size, where weighted and plain means differ
  (`tests/test_item_weights.py`).
- When you speed up a computation, keep the plain version reachable and test the two against
  each other (`test_fast_path_computes_the_same_logits`).

## 16. Running models: the run loop and backends

`evaluate/` tests methods on systems whose results are known. `run/` uses a method on a system
whose results are not: it gets the scores by running the model.

| Piece | Role |
|---|---|
| `BenchmarkSpec` (`run/config.py`) | What a benchmark is: cache task name, Inspect task and arguments, generation settings, version, optional borrowed history. `run_context()` builds the cache context from the definition alone |
| `RunConfig` | Models, benchmarks, endpoint, optional method, `history_strict`, seed, `on_error`, `dry_run` |
| `resolve_history` (`run/history.py`) | The history a method may use: same-definition results, or borrowed ones through an item map |
| `map_items` (`data/item_map.py`) | Our item ids translated into another definition's ids |
| `Backend` (`run/evaluate.py`) | A protocol: `item_ids(spec)`, `preflight(config)`, `run(spec, model, item_ids, config) -> RunOutcome` |
| `run_evaluations` | The loop below |
| `InspectBackend` (`adapters/inspect.py`) | The backend that uses Inspect |

```text
for each benchmark:
    context = spec.run_context()                 the cache key, from the definition alone
    items   = the benchmark's items              asked from the backend once, then kept in
                                                 <cache>/frames/
    history = resolve_history(...)               only if the method or its estimator uses one
    plan    = method.plan(frame, n, history)     one plan per benchmark: the same items for
                                                 every model (seeded by seed and benchmark)
    for each model:
        hit     = cache.get(...)                 what is already there
        outcome = backend.run(missing items)     only if something is missing
        cache.put(outcome.scores)                at once, before anything else
        failures -> reported loudly; no estimate from an incomplete set
        interrupted -> scores stored, rows written, the run stops
        result  = plan.estimate(scores)          one row per model and benchmark
```

Design rules:

- **The context is computed from the config, not from Inspect.** That is what lets a second run
  find its results without loading the task. It also means a change in the task's code is
  invisible to the cache unless `version` is changed with it; the Inspect and task versions
  are recorded beside each score as provenance.
- **Scores are stored the moment they exist.** `RunOutcome` separates `scores` from `failed`;
  the loop stores the first and reports the second. `ResultCache.get_or_run` follows the same
  rule.
- **History is explicit.** Same-definition history is preferred; borrowed history is used
  only with `history_strict: false`, when the first has too few systems; the two are stacked
  only with `history_mix: true`. The output row says which, with the count of each kind. The
  models being evaluated are excluded from history.
- **A mixed history marks its own-definition systems as preferred** (`ScoreMatrix.prefer`).
  Any code that takes a random subset of history systems must draw it with
  `draw_systems(history, k, rng, focus=...)`, which always includes the preferred ones; the
  IRT fit and the anchor-point selectors do. With nothing preferred and no focus it makes the
  same draw as before.
- **One mechanism for which history systems are used.** `Focus(at, width, floor)`
  (`data/focus.py`) turns each history system's rank by full score into a weight, and
  `draw_systems` draws with those weights. A selector or model that subsamples the history
  should take a `focus` option and pass it there, as `IRTSettings`, the anchor-point
  selectors and `BestRand` do; `Focus.of` turns the config mapping into the object. It is off
  by default, and it is part of a fit's identity, so a focused fit never reuses an even one.
- **A method that uses no history loads none.** A selector says so with `needs_history`; an
  estimator that may fit a model from history says so with `uses_history` (the IRT estimators).
- **A backend never raises for a failed call.** It returns the failure in `RunOutcome.failed`
  with the endpoint's message. It raises `CallsFailed` only from `preflight`, when nothing can
  be called at all.
- **An interrupted run loses nothing.** A backend that is stopped from outside returns what
  had finished, with `RunOutcome.interrupted = True`. The loop stores those scores, writes
  the rows so far and raises `KeyboardInterrupt`, so no further model is started. The
  Inspect backend gets the finished samples from the log Inspect leaves behind
  (`interrupted_log`, `scores_from_log` in `adapters/inspect.py`): an interrupted
  `inspect_ai.eval` returns an empty list, not the log.
- **No request holds up a run.** `endpoint.request_timeout` and `endpoint.max_retries` bound
  the time one item can take; an item that exhausts them is a failed call, reported like any
  other. Without them one endless retry stops every model queued behind it.

Writing another backend (another harness, a local runner) means implementing the three methods
of `Backend`; `tests/test_run.py` has a 30-line stand-in to copy. Item ids must be stable from
run to run: a backend should refuse a dataset whose items have no ids of their own.

Testing: `tests/test_run.py` covers the loop with the stand-in backend (cache reuse, same items
across models, history rules, failures). `tests/test_inspect_adapter.py` runs real Inspect
evaluations on Inspect's mock model, with no key and no network.

## 17. Predictors

A third kind of piece, next to selectors and estimators. A selector chooses items; an
estimator turns scores into a benchmark score with an interval; a **predictor** gives a
system's expected score on every item. Estimators that use predictions take a predictor as an
option, so any predictor works with any of them.

| Piece | Role |
|---|---|
| `Predictor` (`predict/base.py`) | a protocol: `fit(frame, *, history) -> FittedPredictor` |
| `FittedPredictor` | `predict(positions, scores, known=None) -> [system, N]`, `adaptive`, and `numbers_per_system` (how many numbers it fits to one system's answers) |
| `Known` | the optional third input: the same systems' results on other benchmarks, `{task: (positions, scores)}` |
| `fit_logistic`, `choose_alpha` (`predict/logistic.py`) | penalised logistic regression (ridge, lasso, elastic net) for many systems at once on shared features, and the choice of its strength by leaving groups of rows out |
| `check_observed`, `need_history` | input checks to reuse |
| `imputed_score` | the benchmark score the predictions imply when observed scores are kept |
| `build_predictor`, `register_predictor` (`registry.py`) | predictors by `kind` in configs |

Rules for a new predictor:

- **Return every item.** `predict` returns one column per item of the frame, in frame order,
  the observed items included. For an observed item return the model's fitted value, not the
  observed score: an estimator that works with residuals needs both.
- **Stay in [0, 1].** Clip if the model can leave it, and say so.
- **Say whether you are adaptive.** `adaptive = False` promises that the predictions do not
  depend on the system's scores (the item mean). An estimator may rely on that promise for
  unbiasedness.
- **Do not estimate.** No benchmark score, no interval. If your method has both a prediction
  and a rule for using it, split them, as p-IRT is the IRT predictor plus imputation.
- **Fit to the history once.** Put the fit in `history.cached(key, compute)`, with every
  setting that changes it in the key, as `FactorModel` does.
- **Draw history systems with `draw_systems`,** and take a `focus` option if you subsample
  them, so that mixed histories and the focus work for your predictor too.
- **Accept `known`, and ignore it unless you learn across benchmarks.** A predictor that does
  (`SelectedSources`) finds the other benchmarks through `suite_of(history)`, and says
  `adaptive = False` when its predictions use nothing from the benchmark being predicted.
- **Reuse the logistic solver.** A predictor that regresses a system's scores on item features
  should call `fit_logistic`: it handles all systems in one pass, per-system penalties, row
  weights and a mask of allowed coefficients.
- **Be batched.** `scores` has one row per system; replay calls `predict` with hundreds of
  systems at once. Avoid a Python loop over systems where a batched solve will do
  (`ScoreVectorRegression` solves one n-by-n system for all systems together).

Testing: check `predict` against a by-hand or reference computation
(`test_score_vector_regression_is_ridge_on_the_history_scores` compares with scikit-learn);
check a property the method should have (`test_factor_model` checks that the fitted vector
maximises the posterior); and compare with `ItemMean` on simulated data, stating in the test
what was found, including when the new predictor is worse.

## 18. Estimators that use predictions

`estimate/powered.py`. One class, `PredictionPowered`, covers five estimators; which one a
setup is follows from the selection and the predictor (`resolve`). The reasons for each
formula are in `docs/estimator_plan.md`.

| Piece | Role |
|---|---|
| `layout(selection)` | (seed items, randomly sampled items), or None for a selection it cannot handle |
| `resolve(has_seed, has_random, uses_answers, many_parameters, predictor_fit)` | the estimator and the answers the predictor is fitted on |
| `too_many_numbers(numbers_per_system, observed)` | whether a predictor fitted on the observed answers must be cross-fitted (fewer than `ANSWERS_PER_NUMBER` = 20 answers per fitted number) |
| `fitted_predictor(predictor, frame, history)` | the history-side fit, kept for the last few histories so that a study fits once |
| `_FittedPowered.predictions(values)` | predictions [system, N] for the mode: all observed answers, the seed only, or cross-fitted |
| `PlugIn` | observed scores plus predictions for the rest; no interval |

How a method with a predictor is built: `build_method` reads `predictor:` and hands the built
predictor to an estimator registered with `uses_predictor=True`. A predictor named for an
estimator that does not use one is an error, and so is the reverse. `share` on each selector
becomes `Method.shares`, and `Method.plan(frame, n)` divides n by them.

Design rules:

- **The setup names the estimator, not the user.** A config that says `ppi` with a random
  sample gets the difference estimator. An explicit name is a check: the setup must be that.
- **The seed counts exactly.** Every formula reduces the seed's terms to the sum of its scores,
  so nothing fitted on the seed can bias the estimate, and only the random part contributes
  variance.
- **Predictions are never corrected in-sample on a seed alone.** A predictor fitted on a
  seed's answers is cross-fitted there.
- **GREG only when the fit is small.** Predictors report `numbers_per_system`; below 20
  observed answers per number the default is cross-fitting.
- **The interval kind says what it rests on:** `design` with a random part, `assumed` with a
  seed only.
- **Several intervals per estimate.** `interval_names` turns one name, a list or None into
  the intervals to compute; `Results.intervals` holds them by name, each with its kind, and
  `lower`/`upper` are the first. `summarise(result, every_interval=True)` gives one row per
  budget and interval; a study's CSV has `interval`, `interval_kind` and `estimator` columns.
- **Slopes on flat predictions are zero.** Predictions with a variance below `FLAT` over the
  answers being corrected are treated as constant.

**Results on other benchmarks (`known`).** `Plan.estimate`, `Plan.estimate_many` and
`SuitePlan.estimate_many` take an optional `known`, the same systems' scores on other
benchmarks. `estimate_many` in `estimate/base.py` hands it to a fitted estimator that declares
`takes_known = True` and drops it for the others, so nothing else has to know about it.
`replay_suite` builds it once per task from the targets' full results on the other tasks.
`selected_sources` keeps its last selection when asked the same thing again (the same
`known` arrays), because a replay asks once per replication.

**Replaying predictors.** `evaluate/predictors.py`: `replay_predictors(predictors, folds,
task, budgets)` measures predictions on unseen items, with `folds` a list of (history suite,
target suite) pairs: one pair for a split, one per system for leave-one-out.
`PredictorStudyConfig` and `run_predictor_study` drive it from YAML. `benchmark_results` in
`evaluate/study.py` loads the full results of a benchmark run here, for both kinds of study.

To add an estimator that uses predictions: implement the `Estimator` protocol with a
`predictor` argument and register it with `register_estimator(kind, factory,
uses_predictor=True)`.

## 19. Studies on the models run here: pools and repeated splits

A study of `benchmarks` (benchmarks run here through Inspect) takes its targets from the models
with full results. `_run_benchmark` in `evaluate/study.py` builds a list of (targets, history)
pairs and replays every method on each; `combine_targets` puts the pairs side by side.

| Config key | Meaning |
|---|---|
| `pool_benchmarks` | a model counts only if it has full results on all of these benchmarks, so that several benchmarks are studied on the same models |
| `exclude_models` | models left out altogether, as "provider/model". A model outside the pool is never a target and never history |
| `leave_one_out` | one pair per model: it is the target, the history is built without it |
| `own_split: {targets, splits, seed}` | one pair per split: `targets` models drawn at random are the targets; the others are history if the arm uses them. Splits are drawn from the models in sorted order, so benchmarks that share a pool share their splits. Each split replays with its own seed (`SPLIT_STRIDE`), so item draws differ between splits |
| `history_strict`, `history_mix` | the history: own models only (`history_strict: true`), borrowed only (both false), or both stacked (`history_mix: true`, with leave-one-out or an own split) |

A method entry may carry `budgets` of its own, next to `replications`, to be run at sizes the
other methods are not (`split_method`). A selector may carry `n`, a size of its own whatever
the budget (`Method.fixed`); the plan then holds more items than the budget, and
`ReplayResult.used` and the `n_used` column record how many, which is what efficiency is
computed against.

## 20. The report: from saved results to one page

`scripts/build_analysis.py` and `scripts/analysis_template.html`. The script gathers numbers;
the template draws them. Nothing is computed in the page that is not already a column of a
study's summary, except "worth in random items" (items used times efficiency).

| Piece | Role |
|---|---|
| `load_arm(repo, arm)` | for each benchmark of an arm: the rows of the summary CSV if they exist, otherwise `rows_from_replays`, which summarises the methods saved so far with `summarise(..., every_interval=True)`. Also how many methods are done out of those the config lists |
| `parse_method(name)` | what a method name of the history experiment says: selector, whether 50 random items are added, predictor, and how the predictions are used. The page groups and labels by these, so a new naming pattern has to be taught here |
| `demo_rows` | made-up rows with the shape of real ones, for `--demo` |
| `build` | everything the page needs as one dict: the rows, the arms and their status, the design, facts per benchmark. The first interval listed for a method is marked `main` |
| the template | the dict is written into the page in place of `/*__DATA__*/null`. Plain JavaScript and inline SVG, no library and no network: `dotPlot` (dots with whiskers by row), `renderScatter`, the sortable table, the coloured table of histories |

Design rules:

- **One file, no network.** The page must open from a laptop in a meeting.
- **It never invents a number.** A missing result is an empty cell or an absent dot, and an
  arm that is not finished is labelled so. Made-up numbers exist only behind `--demo` and
  carry a banner.
- **One choice at the top scopes the page:** benchmark, history, interval. Coverage and width
  follow the interval chosen (`chosen`, `find`); error, efficiency and bias do not depend on it.
- **Estimates are never pooled over benchmarks.** A figure shows one benchmark; the ranking can
  list rows of several, each still one benchmark.
- **Colour follows the charting rules the page was built to:** two or three series at most in
  one plot, a filled dot for a design-based interval and a hollow one for an assumed interval,
  and a table under every figure.

To add a section: write a `render...` function in the template that reads `DATA.rows` through
`find` or `rows`, add its container to the page, and call it from `renderAll`. To report another
experiment: its method names need a `parse_method` of their own.

## 21. Ranking: from saved replications to the order of the models

`scripts/build_ranking.py` and `scripts/ranking_template.html`. Unlike the report of section
20, this one goes back to the saved replications (`ReplayResult` files): a ranking needs the
estimates of all the targets of a split in the same replication, which a summary row does not
hold.

| Piece | Role |
|---|---|
| `load(path)` | the meta (method, budgets, targets), the true scores and the errors [budget, replication, target] of one saved method |
| `one_split(truth, error, jitter)` | every measure for the 10 targets of one split: Kendall's tau-b; tau over the pairs at least `NEAR` apart (a tie in the estimates counts as half right); Spearman's rho; top-1, top 3 and regret, ties broken at random by `jitter`; rank shift; pairs in the right order by true gap; the squared error of each pairwise difference; each target's true rank and the spread of its estimated rank |
| `gap_scale(parts)` | s in P(right order) = Φ(gap / s), fitted by maximum likelihood to every pair; the gap told apart 90% of the time is 1.28 s |
| `equivalent(budgets, curve, value)` | the number of random items whose plain mean gives `value` of tau, interpolated on log n between the budgets the random sample was run at; a flag where it lies outside them |
| `build(repo, arm)` | for each benchmark, method and budget: the measures averaged over replications, then splits, with 95% intervals from resampling the splits (`DRAWS`); the reference is the plain mean of a random sample (`REFERENCE`) |

Rules:

- **Targets must match.** Every method of an arm must have the same targets in the same
  order; the script refuses otherwise. Splits are blocks of 10 targets, as `own_split` writes
  them.
- **Ties are rounded, not guessed.** Errors are saved as float32, so estimates are rounded to
  `ROUND` decimals before ties are counted.
- **One split is one unit.** Every measure is a mean over a split's replications first, so
  methods with 20 and 100 replications weigh each split the same.
- **Estimates are never pooled over benchmarks.**

The page reuses the tokens, helpers and charting rules of `analysis_template.html`: at most
three compared methods plus the reference in one plot, a legend and a table under every figure,
and a sequential one-hue scale for the rank-shift table. Tests: `tests/test_build_ranking.py`.

