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
evaluate/   replay / replay_suite ──► ReplayResult ──► summarise;   run_study(config)
registry.py build_method(config): names in YAML ──► classes
```

Dependencies point one way: `data` knows nothing of selectors, `select` nothing of
estimators, and neither knows about replay. `models` is used by both `select` and `estimate`.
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

In production there is no replay: the same `Method.plan` and `Plan.estimate` (or `plan_suite`
and `SuitePlan.estimate`) are used, the scores come from running the system, and the output is
an estimate and interval per benchmark.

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
