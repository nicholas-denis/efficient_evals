# Tutorial: one study, from the command line to the last number

This follows one command through the whole repository:

```bash
uv run --no-sync python scripts/replay.py configs/replay_models_run_here_mixed.yaml
```

It goes file by file and function by function, in the order the program executes them. Every
step says which file it is in, what goes in, what comes out, and why it is there. Read it with
the code open beside it.

Notation: M is a number of systems (models), N the number of items of a benchmark, n a number
of chosen items. A "system" is whatever was evaluated; here, an LLM.

Contents:

1. What the command does, in one page
2. The config, key by key
3. `scripts/replay.py`: the entry point
4. Loading and checking the config: `load_study`, `StudyConfig`
5. Building a method from its config entry: `build_method`
6. `run_study`: the outer loop
7. `_run_benchmark`: data, pool, histories, splits
8. `replay`: one method, one split
9. `Method.plan`: choosing items and preparing the estimator
10. The selectors of this config
11. The IRT model
12. The predictors of this config
13. The estimators of this config
14. From estimates to numbers: recording, combining, summarising
15. What is written to disk
16. Three methods traced end to end
17. Where the randomness comes from
18. What is computed once and what is repeated
19. A map of the files

---

## 1. What the command does, in one page

Nothing is sent to a model. Every score the study needs is already in the result cache
(`data/cache`), put there earlier by `scripts/run.py` (the models run here) and by the import
scripts (the downloaded leaderboards). A replay pretends that some of those models are new:
it chooses a few items, looks up the model's stored scores on them, estimates the model's
score on the whole benchmark, and compares the estimate with the truth, which it knows because
the full results are stored.

For this config the program does the following.

```
for each benchmark in [gsm8k, mmlu_pro]:
    load the full results of the models run here            -> the pool H_new (29 models)
    for each of 10 splits:
        draw 10 models of H_new as targets
        history = downloaded results (H_old) + the other 19 models of H_new
    for each of the 83 methods:
        for each split:
            for each budget (30 and 100 items):
                for each replication (100 or 20):
                    the method chooses its items, using the history            (a "plan")
                    look up the 10 targets' scores on those items
                    the method estimates each target's benchmark score, with intervals
                    record estimate - truth, and whether each interval contains the truth
        put the 10 splits side by side, save everything, print one summary row per budget
    write the summary table
```

A "method" is a way of choosing items (one or two *selectors*), optionally a *predictor* of
item scores, and an *estimator* that turns scores on the chosen items into an estimate of the
benchmark score. The three kinds of piece are independent; a config names one of each.

The quantity estimated is always the same: **one system's mean score over all N items of one
benchmark.** Nothing is ever averaged over systems or over benchmarks before it is estimated.

---

## 2. The config, key by key

`configs/replay_models_run_here_mixed.yaml`. The top of the file is comments; the keys are:

```yaml
cache_dir: data/cache
definitions: configs/benchmarks.yaml
benchmarks: [gsm8k, mmlu_pro]

pool_benchmarks: [gsm8k, mmlu_pro]
exclude_models:
  - gemini/gemini-3.1-flash-lite
  - gemini/gemini-2.5-flash
own_split: {targets: 10, splits: 10, seed: 0}
history_strict: false
history_mix: true

budgets: [30, 100]
replications: 100
level: 0.95
seed: 0

methods:
  - name: ...
output: reports/models_run_here_mixed.csv
save_replications: data/replays/models_run_here_mixed
```

| Key | Meaning |
|---|---|
| `cache_dir` | the folder of the result cache: a SQLite file plus score matrices on disk |
| `definitions` | the file that says what each benchmark is (section 7.1) |
| `benchmarks` | the benchmarks to study, by their names in that file. Each is studied separately |
| `pool_benchmarks` | a model is in the pool only if it has full results on all of these. This makes the pool the same on both benchmarks |
| `exclude_models` | models removed from the pool, as `provider/model` |
| `own_split` | how the pool is divided: `splits` times, `targets` models are drawn as targets |
| `history_strict`, `history_mix` | which history the methods learn from. `false`/`true` is "mixed": downloaded results stacked with the models of the pool that are not targets |
| `budgets` | numbers of items a method may choose. Every method is replayed at each |
| `replications` | how many times a method chooses items, per split and budget. A method entry can override it |
| `level` | the confidence level of every interval |
| `seed` | the seed from which every item draw is derived (section 17) |
| `methods` | the list of methods |
| `output` | where the summary table is written |
| `save_replications` | a folder that receives every single replication, and makes the study resumable |

### A method entry

```yaml
  - name: bestrand+50-irt-seed
    replications: 20
    selectors: [{kind: bestrand, probes: 5}, {kind: srs, n: 50}]
    predictor: {kind: irt, irt: *irt}
    estimator: {kind: prediction_powered, predictor_fit: seed}
```

| Key | Meaning |
|---|---|
| `name` | a label; it appears in the output and in file names, and must be unique |
| `replications` | this method's own number of replications (20 here, because it is slow) |
| `budgets` | this method's own budgets. The random-sample methods carry `[30, 80, 100, 150]` |
| `selectors` | one or two ways of choosing items, applied in order; each has a `kind` and its options |
| `predictor` | a predictor of item scores, for the estimators that use one |
| `estimator` | how scores on the chosen items become an estimate; a `kind` and its options |

Two things on a selector are not options of the selector itself: `share` (its part of the
budget when there are two selectors) and `n` (a size of its own, whatever the budget). Here
the first selector gets the budget and the second always draws 50 items, so at a budget of
100 this method evaluates 150 items.

`*irt` is YAML, not ours: the first method that needs the IRT settings writes them once as
`irt: &irt {dims: null, candidates: [2, 5, 10, 15], systems: 300, epochs: 2000, lr: 0.1,
seed: 42, cache_dir: data/irt}`, and every later `*irt` is replaced by the same mapping when
the file is read. Identical settings matter: they are what lets every method share one fitted
model (section 11.4).

### The 83 methods

| Block | Names | Items chosen | Estimator |
|---|---|---|---|
| 1 | `srs`, `tiny`, `bestrand`, `anchors` | a random sample; IRT anchors; BestRand; score-vector anchor points | `srs_mean`: the plain mean (with a forced interval for all but `srs`) |
| 2 | `srs-p-irt`, `srs-gp-irt`, `srs-irt`, `srs-factor(-plug-in)`, `srs-ridge(-plug-in)`, `srs-curve(-plug-in)` | a random sample | p-IRT, gp-IRT; and per predictor the plug-in and the prediction-powered estimator |
| 3 | the same nine with `tiny-`, `bestrand-`, `anchors-` in place of `srs-` | a seed only | the same |
| 4 | `<seed>+50-mean`, `<seed>+50-<predictor>-seed`, `<seed>+50-<predictor>`, `<seed>+50-<predictor>-plug-in`; and `srs+50-<predictor>-seed` | a seed plus 50 random items | the mean; the prediction-powered estimator with the predictor fitted on the seed, or on everything observed; the plug-in |

---

## 3. `scripts/replay.py`: the entry point

The script is thirty lines. `main()` does four things.

1. **Reads the command line** with `argparse`: the config path, and two optional overrides,
   `--cache-dir` and `--output`.
2. **Loads the config**: `config = load_study(args.config)` (section 4). If an override was
   given, `config.model_copy(update=...)` makes a copy with that key replaced.
3. **Runs the study**: `results = run_study(config, progress=print)` (section 6). `progress`
   is a function that receives one line of text at a time; the script prints each line at
   once (`flush=True`), which is what you see scrolling by.
4. **Prints** how many tasks were done and the total time.

The script contains no logic of its own. Everything is in the package `efficient_evals`,
under `src/efficient_evals/`, so the same study can be run from Python by calling `load_study`
and `run_study`.

---

## 4. Loading and checking the config

File: `src/efficient_evals/evaluate/study.py`.

### 4.1 `load_study(path)`

```python
return StudyConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
```

`yaml.safe_load` turns the file into nested Python dicts and lists (this is where `*irt` is
expanded). `StudyConfig.model_validate` turns that into a checked object.

### 4.2 `StudyConfig`

`StudyConfig` is a pydantic model: a class whose attributes are declared with their types,
and which checks and converts what it is given. All config classes here derive from `_Strict`,
which sets `extra="forbid"`: **a misspelt key is an error**, not something silently ignored.

Its fields are the keys of section 2, plus a few this config does not use (`tasks`, `suites`,
`leave_one_out`, `split`). Nested keys have classes of their own; `own_split` becomes an
`OwnSplitSpec(targets=10, splits=10, seed=0)`.

After the fields are read, the method `_check` runs (a pydantic "model validator"). It
enforces what the types cannot say:

- budgets are counts of at least 1, or shares in (0, 1];
- `leave_one_out` and `own_split` are not both given;
- `history_mix` needs `history_strict: false` and either `leave_one_out` or `own_split`. A
  mixed history contains the models run here that are not targets; if no model is held out as
  a target, there is nothing left to mix in;
- there is at least one task, suite or benchmark;
- **every method can be built**: for each entry it calls `split_method` and then
  `build_method` (section 5). A wrong selector name, an unknown option or a predictor given
  to an estimator that takes none therefore fails here, before anything is computed;
- method names are unique.

### 4.3 `split_method(entry)`

A method entry holds two keys that belong to the study, not to the method: `replications`
and `budgets`. `split_method` pops them off and returns three things: the method's own config
(name, selectors, predictor, estimator), its replications or None, its budgets or None.

---

## 5. Building a method: `build_method`

File: `src/efficient_evals/registry.py`.

The registry is three dictionaries from a `kind` to a class or function that builds the
piece:

```python
SELECTORS  = {"srs": SRS, "bestrand": BestRand, "anchor_points_irt": IRTAnchors,
              "anchor_points_score_vector": AnchorPointsScoreVector, "ids": FixedIds, ...}
ESTIMATORS = {"srs_mean": SRSMean, "p_irt": PIRT, "gp_irt": GPIRT, "weighted_mean": WeightedMean,
              "prediction_powered": ..., "plug_in": PlugIn, ...}
PREDICTORS = {"irt": IRTPredictor, "factor_model": FactorModel,
              "score_vector_regression": ScoreVectorRegression,
              "difficulty_curve": DifficultyCurve, ...}
```

They are filled at the bottom of the file with `register_selector`, `register_estimator` and
`register_predictor`. Adding a method to the repository means writing a class and adding one
such line.

`build_method(config)` does this:

1. **Refuses unknown keys** (anything but `name`, `selectors`, `estimator`, `predictor`).
2. **Takes `share` and `n` off each selector entry.** What is left of each entry goes to
   `_build(SELECTORS, spec, "selector")`, which pops `kind`, looks it up, and calls the class
   with the remaining keys as arguments: `{kind: bestrand, probes: 5}` becomes
   `BestRand(probes=5)`. The classes are frozen dataclasses that check their own arguments in
   `__post_init__`, so `probes: 0` fails here.
3. **Handles the predictor.** The set `USES_PREDICTOR` lists the estimator kinds that take
   one. If the estimator is one of them, `build_predictor(config["predictor"])` builds the
   predictor the same way and it is added to the estimator's arguments. A predictor without
   such an estimator, or such an estimator without a predictor, is an error.
4. **Builds the estimator** with `_build(ESTIMATORS, ...)`.
5. **Returns** `Method(name, selectors, estimator, shares, fixed)`.

One detail about the prediction-powered kinds. `prediction_powered`, `ppi`, `ppi_plus_plus`,
`difference`, `classic_ppi`, `greg`, `cross_fitted_difference` and `cross_ppi` are all
registered through the small function `_powered(expect, **defaults)`. It returns a factory
that renames the config key `lambda` to the argument `lam` (`lambda` is a reserved word in
Python) and builds a `PredictionPowered`. The explicit names pass `expect=<that name>`, which
makes the estimator refuse a setup that is a different estimator (section 13.4).

### `Method` (file `src/efficient_evals/method.py`)

```python
@dataclass(frozen=True)
class Method:
    name: str
    selectors: tuple[Selector, ...]
    estimator: Estimator
    shares: tuple[float, ...] | None = None      # from `share`
    fixed: tuple[int | None, ...] | None = None  # from `n`
```

A `Method` holds no data. It is a recipe that can be applied to any benchmark by calling
`method.plan(frame, n, history=..., rng=...)` (section 9).

---

## 6. `run_study`: the outer loop

File: `evaluate/study.py`.

```python
def run_study(config, *, cache=None, progress=None) -> list[TaskResult]:
```

1. `say = progress or (lambda _line: None)`: the function used for every printed line.
2. **Opens the result cache**: `store = ResultCache(config.cache_dir)`.
3. Loops over the three kinds of thing a study can hold. This config has only benchmarks:

   ```python
   for name in config.benchmarks:                       # "gsm8k", then "mmlu_pro"
       results.append(_run_benchmark(config, store, name, saved, say))
       _write_outputs(config, results, saved)           # after EVERY benchmark
   ```

   `saved` is a list that collects a description of every replay saved to disk.
4. Closes the cache (in a `finally`, so also when interrupted).
5. Returns the list of `TaskResult`, one per benchmark.

`_write_outputs` rewrites the summary CSV and the index of saved replays each time, so what
is finished is on disk even if the study stops later.

### The result cache, briefly

File: `data/result_cache.py`. The cache answers one question: *what did system S score on
item I of task T under context C?* A **task** is a benchmark's name. A **context** is a dict
of everything that changes scores (the harness, the Inspect task, its version, generation
settings). Results under different contexts never mix: GSM8K as the Open LLM Leaderboard ran
it and GSM8K as we ran it through Inspect are two different (task, context) pairs, called
*scopes*.

Two kinds of storage sit behind one lookup. **Blocks** are dense matrices [system, item]
stored as files and memory-mapped; the downloaded leaderboards are blocks. **Rows** are
single results in a SQLite table; the models run here are rows, appended as their answers
arrive. The study uses `cache.systems`, `cache.items`, `cache.get_matrix`, `cache.read_scope`
and `cache.scopes`, which hide the difference.

---

## 7. `_run_benchmark`: data, pool, histories, splits

File: `evaluate/study.py`. This is the function that sets up everything for one benchmark.
Take `name = "gsm8k"`.

### 7.1 The benchmark's definition

```python
specs = load_definitions(config.definitions)     # configs/benchmarks.yaml
spec = specs[name]
```

`load_definitions` (file `run/config.py`) reads the YAML into one `BenchmarkSpec` per
benchmark. The entry for GSM8K is:

```yaml
gsm8k:
  task: gsm8k                                  # the name results are stored under
  inspect: {task: inspect_evals/gsm8k}         # the Inspect task that runs it
  version: inspect-evals-0.29
  frame: borrowed
  borrowed_history:
    context: {harness: open-llm-leaderboard-v1}
    items: {kind: file, path: configs/item_maps/gsm8k_open-llm-leaderboard-v1.csv}
```

- `task`, `inspect`, `version` define the benchmark as we run it. `spec.run_context()` builds
  the context its results are cached under:
  `{"harness": "inspect", "inspect_task": "inspect_evals/gsm8k", "version": "inspect-evals-0.29"}`.
- `borrowed_history` says where results for *the same questions under another definition*
  can be found (the Open LLM Leaderboard's GSM8K), and how our item ids translate into
  theirs (`items`, an *item map*; here a CSV file with one row per item).
- `frame: borrowed` says that only the items the borrowed history covers count as the
  benchmark. For GSM8K that is all 1,319. For MMLU-Pro it matters: the dataset has 12,032
  questions, HELM ran 1,000 of them, and those 1,000 are the benchmark here.

### 7.2 `benchmark_results`: the full results of the models run here

```python
context, all_items, frame, everyone = benchmark_results(store, config.cache_dir, spec, name)
```

Inside:

1. `context = spec.run_context()`.
2. **The item list.** When `scripts/run.py` first ran this benchmark it wrote the dataset's
   item ids to `data/cache/frames/gsm8k-<hash>.json`. They are read back as `all_items`. If
   the file is missing, the benchmark has never been run and the function raises.
3. **The frame.** Because `frame: borrowed`, `borrowed_items(store, spec, all_items)` (file
   `run/history.py`) is called. It resolves the borrowed context to the one cached version
   that matches it, applies the item map (`data/item_map.py`), and keeps the items that have
   results there. `frame = ItemFrame.of(items)` is the list of items that are the benchmark.
4. **The systems.** `same_definition_history(store, spec.task, context, frame)` asks the cache
   for every system stored under exactly this task and context, reads their scores on the
   frame's items into one array with `cache.get_matrix`, and keeps the systems that have a
   score on **every** item (no NaN in their row) and that do not score 0 on every item (a
   failed run). The result is a `ScoreMatrix` called `everyone`.

Two data classes appear here for the first time.

**`ItemFrame`** (file `data/frame.py`): the items of one task in a fixed order. In survey
terms it is the sampling frame.

- `frame.item_ids`: a tuple of ids. `frame.N`: how many.
- `frame.positions(ids)`: the column number of each id. Everything downstream works with
  positions, because they index arrays.
- `frame.frame_hash`: a short fingerprint of this exact list in this order.
- `frame.weights`: optional item weights, for benchmarks whose score is a weighted mean. None
  here, and the estimators of this config refuse weighted frames.

**`ScoreMatrix`** (file `data/matrix.py`): scores [system, item] over a frame.

- `systems`: a tuple of `SystemKey(provider, model)`. `frame`: the `ItemFrame`.
- `scores`: the array, stored compactly (`uint8` when every score is 0 or 1).
- `mask`: which cells are observed, or None when all are. `complete` says whether all are.
- `truth()`: each system's mean over the items. For a complete matrix this is the quantity
  the whole study estimates. Computed once and kept.
- `subset(systems=..., item_ids=...)`: a smaller matrix.
- `cached(key, compute)`: a small memo attached to the matrix. Anything that depends only on
  the matrix (an IRT fit, BestRand's probes) is computed once and stored under a key. This is
  what makes 100 replications cost one fit.
- `prefer(systems)` and `preferred`: a mark on some systems, used by the mixed history
  (section 7.4).

### 7.3 The pool

```python
allowed = set(everyone.systems)
for other in config.pool_benchmarks:            # ["gsm8k", "mmlu_pro"]
    if other == name: continue
    allowed &= set(benchmark_results(store, config.cache_dir, specs[other], other)[3].systems)
dropped = set(config.exclude_models)
pool = [s for s in everyone.systems if s in allowed and f"{s.provider}/{s.model}" not in dropped]
outside = [s for s in everyone.systems if s not in set(pool)]
own = everyone.subset(systems=pool)
```

A model is in the pool if it has full results on this benchmark **and** on every other
benchmark of `pool_benchmarks`, and is not excluded. `own` is the pool's score matrix: 29
systems by 1,319 items for GSM8K. This is H_new.

`outside` are the models that have full results here but are not in the pool (a model with
GSM8K but not MMLU-Pro, or an excluded one). They are never targets and never history: the
next step removes them from every history.

### 7.4 The history

`history_without(left_out)` is a small function defined inside `_run_benchmark`. Given the
targets of one split, it returns the history the methods may learn from, and a description.
It first adds `outside` to `left_out`. Then, because `history_strict` is false and
`history_mix` is true, it calls:

```python
stacked, n_own, n_borrowed = mixed_history(store, spec, context, frame, all_items, exclude=left_out)
```

File `run/history.py`:

- `same_definition_history(..., exclude)` gives the models run here **without the targets**
  (and without `outside`): 19 systems. This is "the rest of H_new".
- `borrowed_history(...)` gives H_old as a matrix **over our frame and our item ids**. It
  loads the leaderboard's whole score matrix with `load_scores` (which keeps complete,
  non-failed systems), looks up through the item map which of their columns is each of our
  items, and reorders the columns accordingly: 4,618 systems by 1,319 items.
- The two are stacked, own systems first: 4,637 rows. Then `stacked.prefer(own.systems)` marks
  the 19 own systems as *preferred*.

Why the mark: several methods do not use all history systems but a random 300 of them (an IRT
fit, a factor model, anchor points, the ridge regression). Among 4,618 leaderboard systems,
19 models of ours would almost never be drawn. The function that does every such draw,
`draw_systems` (file `data/matrix.py`), always includes the preferred systems and draws the
rest from the others:

```python
def draw_systems(matrix, k, rng, *, focus=None, scores=None):
    if k is None or k >= n: return all rows
    kept = rows of matrix.preferred
    others = all rows except kept
    drawn = rng.choice(others, size=k - len(kept), replace=False, p=<focus weights or None>)
    return sorted(kept + drawn)
```

So in this arm "300 history systems" always means the 19 other models run here plus 281
leaderboard systems. (In the focus arm, `p` gives leaderboard systems near the top of the
ranking a larger chance: `data/focus.py`.)

The other two arms differ only here. `history_strict: true` returns the 19 own systems alone;
both flags false returns `borrowed_history` alone.

### 7.5 The splits

```python
ordered = sorted(own.systems, key=lambda s: (s.provider, s.model))
for index in range(wanted.splits):                              # 0 .. 9
    rng = np.random.default_rng([wanted.seed, index])
    picked = [ordered[i] for i in sorted(rng.choice(len(ordered), size=wanted.targets, replace=False))]
    history, source = history_without(picked)
    pairs.append((own.subset(systems=picked), history))
targets = own
```

Ten times: draw 10 of the 29 models without replacement, build the history without them, and
keep the pair (targets matrix, history matrix). The models are sorted first and the generator
is seeded by `[seed, index]`, so split number 3 picks the same ten models on GSM8K and on
MMLU-Pro, and in every arm. That is what makes the arms comparable: they differ in the
history only.

`pairs` now holds 10 (targets, history) pairs. `targets = own` is kept for reporting.

The same function builds `pairs` for the other designs too: one pair per model for
`leave_one_out`, a single pair otherwise. Everything after this point is the same for all of
them.

### 7.6 Budgets

```python
budgets = resolve_budgets(config.budgets, frame.N)      # [30, 100]
```

`resolve_budgets` turns shares into counts and drops budgets larger than the benchmark.

### 7.7 The loop over methods

For each entry of `config.methods`:

```python
method_config, own_replications, own_budgets = split_method(entry)
method = build_method(method_config)
replications = own_replications or config.replications
mine = budgets if own_budgets is None else resolve_budgets(own_budgets, frame.N)
```

**Has it been done before?** A file name and a *signature* are built. The signature is a dict
of everything that determines the numbers: the benchmark, its context, the history's
description and size, the method's config, the split settings, the list of pool models, a hash
of the items, the budgets, the replications, the seed, the level. `_saved_replay` looks in
`save_replications` for a result file with a signature file beside it; if the stored signature
equals this one, the result is loaded and the method is not recomputed. Change anything and
the signatures differ, so stale results are never reused.

**Otherwise, replay:**

```python
outcome = combine_targets([
    replay(method, some_targets, mine, history=their_history,
           replications=replications,
           seed=config.seed + SPLIT_STRIDE * index,
           level=config.level)
    for index, (some_targets, their_history) in enumerate(pairs)
])
```

One call of `replay` per split (section 8), each with its own seed so that the splits draw
different items, and `combine_targets` to put the ten results side by side (section 14.2).

Two exceptions are caught: `ScoreTypeError` (an interval for right/wrong scores asked on
graded scores) and `ItemWeightsError`. The method is then listed as skipped, with the reason,
and the study continues.

**Then:** `_store_replay` writes the result and its signature; `summarise(outcome,
every_interval=True)` computes the summary rows (section 14.3); `format_summary` formats them
and `say` prints them.

After the last method the function returns a `TaskResult`: the benchmark's name, context,
number of items, size of the history, size of the pool, the range of true scores, all summary
rows, and what was skipped.

---

## 8. `replay`: one method, one split

File: `evaluate/replay.py`.

```python
def replay(method, targets, budgets, *, history=None, replications=1000, seed=0, level=0.95):
    recorder = _Recorder(targets, len(budgets), replications)
    frame = targets.frame
    for b, n in enumerate(budgets):
        for rep in range(replications):
            rng = np.random.default_rng([seed, n, rep])
            plan = method.plan(frame, n, history=history, rng=rng)
            columns = frame.positions(plan.item_ids)
            recorder.add(b, rep, plan.estimate_many(recorder.scores[:, columns], level=level))
    return recorder.result(method.name, budgets, level, seed, elapsed)
```

Line by line:

- `_Recorder` holds the targets' full scores (`recorder.scores`, [10, N]) and their truth, and
  allocates the arrays that will receive the results (section 14.1).
- **One random generator per (budget, replication)**, seeded by `[seed, n, rep]`. The result
  of replication 17 at n = 100 therefore does not depend on which other budgets were asked or
  how many replications were run.
- `method.plan(...)` chooses the items and prepares the estimator. It sees the frame and the
  history. **It does not see the targets.** This is the rule that keeps the replay honest:
  item choice and model fitting use history only.
- `recorder.scores[:, columns]` is the lookup that stands in for running the models: the 10
  targets' scores on the chosen items, [10, n].
- `plan.estimate_many(...)` returns a `Results`: for each of the 10 targets an estimate, and
  intervals. Each target is estimated from its own row alone.
- `recorder.add` stores estimate minus truth, and for each interval whether it contains the
  truth and how wide it is.

One plan serves all 10 targets of the split: they are all evaluated on the same chosen items,
as they would be if one subset were chosen once and every new model were run on it.

---

## 9. `Method.plan`: choosing items and preparing the estimator

File: `method.py`.

```python
def plan(self, frame, n=None, *, history=None, rng=None) -> Plan:
```

1. **Sizes.** With one selector, it gets `n`. With several and one number, `self.sizes(n)`
   divides it: by `shares`, or, with `fixed`, the selector without a fixed size gets `n` and
   the others their own size. `[{kind: bestrand}, {kind: srs, n: 50}]` at n = 100 gives
   `[100, 50]`.
2. **Checks.** A method that needs history must be given one; the history must be over the
   same items as the frame; and a frame with item weights is refused unless every piece
   declares that it handles them.
3. **Selection.**

   ```python
   parts, chosen = [], set()
   for selector, size in zip(self.selectors, sizes):
       part = selector.select(frame, size, history=history, rng=rng, exclude=frozenset(chosen))
       parts.append(part)
       chosen.update(part.item_ids)
   selection = Selection(tuple(parts), frame.N)
   ```

   Each selector returns a `Part`. A later selector is told which items are already taken
   (`exclude`) and draws from the rest. All selectors use the same generator, in order.
4. **Compatibility.** `self.estimator.supports(selection)` must be true; otherwise the plan
   raises, naming the estimator and the designs. An estimator answers False rather than guess
   (the plain weighted mean, for instance, refuses a selection without weights).
5. **Fit.** `self.estimator.fit(selection, frame, history=history)` returns a *fitted
   estimator*: the estimator bound to this selection, with everything precomputed that does
   not depend on the target.
6. **Return** `Plan(self.name, selection, fitted)`.

### `Part` and `Selection` (file `select/base.py`)

A `Part` is one group of chosen items and how they were chosen:

| Field | Meaning |
|---|---|
| `item_ids` | the chosen items |
| `kind` | `"take_all"` (taken with certainty) or `"probability"` (drawn by a random design) |
| `pi` | each chosen item's inclusion probability; all 1 for a take-all part |
| `design` | a label: `"srs"`, `"bestrand"`, `"anchor_points_irt"`, ... |
| `pool_size` | how many items the part was drawn from: the frame, or what earlier parts left |
| `meta` | anything the selector wants to pass on: anchor weights, a fitted IRT model |

A `Selection` is the parts in order plus N. It checks that no item is chosen twice.
`selection.item_ids`, `selection.n` and `selection.pi` are the concatenation over parts.
`selection.covered` says whether every item of the frame had a positive chance of being
chosen, which is what a design-based interval needs.

This is the survey-sampling core of the design. A seed chosen by BestRand is a *take-all
stratum*: its items are known exactly and contribute no sampling variance. A random sample of
the rest is a second stratum with inclusion probability n_r / (N - c).

### `Plan`

```python
@dataclass(frozen=True)
class Plan:
    method: str
    selection: Selection
    fitted: FittedEstimator
    item_ids -> selection.item_ids
    estimate(y, level=0.95, known=None) -> Result            # one system
    estimate_many(scores, level=0.95, known=None) -> Results # several systems, [system, item]
```

A plan is what a real evaluation would use too: `plan.item_ids` are the items to send to the
model, and `plan.estimate(scores)` gives the answer. Replay and a live run share this code.

---

## 10. The selectors of this config

Every selector implements `select(frame, n, *, history, rng, exclude) -> Part`.

### 10.1 `SRS` (file `select/srs.py`): a simple random sample

Draws n positions without replacement from the items not excluded and returns a probability
part with `pi = n / pool` for each. It needs no history.

With `as_seed: true` the same draw is returned as a take-all part (design `srs_seed`). That is
for the `srs+50-...-seed` methods: a first random sample plays the seed, a second corrects.

### 10.2 `BestRand` (file `select/bestrand.py`)

Idea: among many random subsets, keep the one on which a few history systems score closest to
what they score on a larger random pool. Steps in `select`:

1. `choose_probes(history, 5, "score", ...)`: 5 history systems, spread evenly over the range
   of full scores (the system nearest the midpoint of each of 5 equal score bands). This
   depends only on the history, so it is stored with `history.cached`.
2. `draw_pool`: a random pool of `min(4 n, N)` items.
3. `best_of_candidates`: draw 128 random subsets of n items from the pool; for each, the 5
   probes' mean scores; the distance to their means on the whole pool (sum of squared
   differences); keep the closest. Exact ties, common at small n, go to the subset whose
   sorted item positions come first, as in the reference implementation.
4. Return a **take-all** part with design `bestrand`. The subset is random, but the chance of
   a given item being in it is not known, so it is not a probability part.

### 10.3 `AnchorPointsScoreVector` (file `select/anchors.py`)

Idea: items on which history systems behave alike can stand for one another.

1. `_source_scores`: draw 300 source systems with `draw_systems` (the 19 preferred plus 281),
   and take their scores on the available items, transposed: one row per item, 300 numbers.
2. `kmeans_anchors(features, n, rng, trials=5)`:
   - `unique_rows` merges items with identical rows, keeping a count, so that clustering
     works on distinct patterns;
   - `kmeans` (file `select/clustering.py`; k-means++ seeding, Lloyd iterations, weighted by
     the counts) is run 5 times and the run with the lowest inertia is kept;
   - the anchor of each cluster is the item nearest its centre; its weight is the cluster's
     share of the items.
3. Return a take-all part with `meta["weights"]`, the anchors' weights (they sum to 1).

A new draw of source systems and new random starts make each replication different, but not
very: this is why these methods get 20 replications.

### 10.4 `IRTAnchors` (file `select/irt_anchors.py`): tinyBenchmarks' selection

The same clustering, on different features: each item is described by its fitted IRT
parameters instead of its raw scores.

```python
model = irt_for(history, self.irt)                 # section 11
features = model.item_features()[columns]          # [item, dims + 1]: discriminations, difficulty
items, weights, inertia, distinct = kmeans_anchors(features, n, rng, self.trials)
```

The part carries both the weights and the model itself (`meta["irt"]`), so that an IRT
estimator applied to this selection uses the very model that chose the items.

---

## 11. The IRT model

File: `models/irt.py`.

### 11.1 The model

A multidimensional two-parameter logistic model, as in tinyBenchmarks:

```
P(system l answers item i correctly) = sigmoid( sum over dimensions d of ( a_id * theta_ld - b_i ) )
```

`a_i` is the item's discrimination (one number per dimension), `b_i` its difficulty,
`theta_l` the system's ability (one number per dimension). Item parameters are learned from
the history. A new system's ability is fitted to its answers on the few items it was run on.

### 11.2 `IRTSettings`

The mapping written as `&irt` in the config becomes an `IRTSettings`:

| Field | Value here | Meaning |
|---|---|---|
| `dims` | None | number of ability dimensions; None chooses among `candidates` |
| `candidates` | (2, 5, 10, 15) | the dimensions tried |
| `systems` | 300 | how many history systems the model is fitted on |
| `epochs`, `lr` | 2000, 0.1 | py-irt's optimisation steps and learning rate |
| `seed` | 42 | seed of the fit and of the draw of the 300 systems |
| `cache_dir` | data/irt | where fitted models are kept |
| `focus` | None | draw the 300 mostly from one part of the ranking (the focus arm sets it) |

### 11.3 `fit_irt(history, settings)`: the tinyBenchmarks recipe

1. **Training systems.** `_training_rows` calls `draw_systems(history, 300, rng(42), ...)`:
   the 19 preferred systems plus 281 leaderboard systems.
2. **Right/wrong responses.** `binarise` leaves 0/1 scores alone (graded scores would be cut
   at a threshold).
3. **Choosing the dimension** (`_fit_blocks`). Every fifth training system (60 of 300) is held
   out. For each candidate dimension the model is fitted on the other 240 with `fit_2pl`, and
   `prediction_errors` measures it on the 60: fit each held-out system's ability from the
   even-numbered items, predict its mean score on the odd-numbered items, take the absolute
   difference, average over the 60. The **smallest** dimension whose error is within 0.0025
   of the best is chosen.
4. **Final fit** on all 300 with that dimension.
5. The result is an `IRTModel`: `item_ids`, `discrimination` [N, dims], `difficulty` [N], and
   `info`, which records the dimension chosen, each candidate's validation error, the
   `validation_error` of the chosen one (called b below), the `score_variance` (the mean over
   training systems of the variance of a system's scores, called v below), and an identifier
   of the fit.

`fit_2pl` hands the data to the library py-irt, which fits the model by stochastic variational
inference in Pyro, with the tinyBenchmarks authors' model definition (`models/_pyro_2pl.py`).
That is five fits of 2,000 steps each: four for the dimension, one final. It is the slow step
of the whole study, about five minutes for a benchmark of this size.

Note what the validation error is: it is measured on **history** systems only. It is not an
evaluation on the targets and uses nothing about them.

### 11.4 `irt_for(history, settings)`: fitted once

Every piece that needs the model calls `irt_for`, never `fit_irt` directly:

```python
return history.cached(("irt", resolved), lambda: fit_irt(history, resolved))
```

Two levels of reuse follow.

- **In memory, per history.** The key is the settings; the store is the history matrix's own
  memo. The IRT anchors selector, the p-IRT estimator and the IRT predictor all pass the same
  settings (that is what `*irt` guarantees), so within one split they share one model, and
  the 2nd to 2,000th call are a dictionary lookup.
- **On disk, by content.** Inside `_fit_blocks`, `_digest` hashes the exact training scores
  and the settings into an identifier, and the model is saved as `data/irt/irt-<id>.npz`. A
  later process with the same data and settings loads it instead of fitting. This is why
  stopping and restarting a study loses no fit, and why two arms that need the same fit make
  it once.

Each of the 10 splits has a different history (a different 19 models of ours), so the mixed
arm makes 10 fits per benchmark.

### 11.5 Using the model for a new system

- `model.abilities(responses, positions)`: for each system, the ability that maximises the
  likelihood of its right/wrong answers on the items at `positions`. `_max_likelihood_ability`
  starts from zero and minimises the negative log-likelihood with BFGS (from SciPy), with its
  gradient, as the authors' code does. There is no prior.
- `model.probabilities(thetas)`: the chance of a right answer on every item, [system, N].
- `model.mean_probability(thetas, positions)`: the mean chance over some items.

---

## 12. The predictors of this config

A predictor answers a narrower question than an estimator: *what score do we expect from this
system on each item?* It gives no benchmark score and no interval. Files: `predict/`.

The interface has two steps (file `predict/base.py`):

```python
fitted = predictor.fit(frame, history=history)          # once per history
predictions = fitted.predict(positions, scores)         # [system, N]
```

`positions` are the items whose scores the predictor may look at, and `scores` [system,
len(positions)] the systems' scores on them. The predictions cover **every** item, the
observed ones included (for those it is the model's fitted value, not the score).

A fitted predictor also says two things about itself:

- `adaptive`: whether its predictions depend on the system's own scores;
- `numbers_per_system`: how many numbers it fits to one system's answers.

| Predictor | File | What it learns from history | What it fits to the system | Numbers per system |
|---|---|---|---|---|
| `irt` | `simple.py` | the IRT model of section 11 | the ability, by maximum likelihood | the chosen dimension |
| `factor_model` | `factor.py` | a vector per item and per history system, P = sigmoid(u·v), fitted with AdamW on 300 systems | the system's vector u: the most probable one given its answers and a Gaussian prior (mean and covariance of the history systems' vectors) | 16 |
| `score_vector_regression` | `regression.py` | nothing is trained; each item is described by 300 history systems' scores on it | a ridge regression (penalty 10, free intercept) of its observed scores on those 300 features | 300 |
| `difficulty_curve` | `curve.py` | each item's easiness: the log-odds of its mean score over the history | a level and a slope: P = sigmoid(level + slope × easiness) | 2 |

Details worth knowing:

- The factor model's history fit is stored per history content, so that equal histories do
  not refit it. The system's vector is found by Newton steps on the log posterior, each step
  halved until it improves the objective; without that check a full step can overshoot and
  the fit never settles.
- The difficulty curve is fitted the same way, with the same safeguard, and weak penalties
  that pull the slope to 1 and the level to 0, so that a system with every observed answer
  right still gets finite parameters.
- The ridge regression is solved in its dual form, an n by n system, whatever the number of
  features.

---

## 13. The estimators of this config

Every estimator implements two methods (file `estimate/base.py`):

```python
estimator.supports(selection) -> bool
estimator.fit(selection, frame, *, history) -> FittedEstimator
```

and the fitted estimator implements `estimate_many(scores, *, level, method) -> Results`.

### 13.1 `Results`

One estimate per system, all from the same selection:

| Field | Meaning |
|---|---|
| `estimate` | the estimates, one per system |
| `n`, `N` | items evaluated, items in the frame |
| `lower`, `upper`, `interval_kind`, `level` | the main interval |
| `se` | the estimator's own standard error |
| `intervals` | every interval computed, by name, each a `Bounds(lower, upper, kind)` |
| `details` | what was done: the interval names, the design, and for a prediction-powered estimator `resolved` (which estimator it turned out to be) |

`interval_kind` says what an interval rests on:

- `design`: valid over the random choice of items, with no modelling assumption;
- `assumed`: computed as if the items were a random sample when they were not. Nothing
  guarantees its coverage; replay measures what it actually is;
- `model`: valid only if a fitted model is right; `none`: no interval.

### 13.2 `SRSMean` (file `estimate/srs.py`): kind `srs_mean`

For a random sample of n of N items:

```
estimate = mean of the n scores
variance = (1 - n/N) * s^2 / n          s^2: sample variance, divisor n - 1
```

With c take-all items first and a random sample of r from the other N - c:

```
estimate = ( sum of the take-all scores + (N - c) * sample mean ) / N
variance = ((N - c)/N)^2 * (1 - r/(N - c)) * s^2 / r
```

`supports` accepts exactly these two shapes. With `assume_srs: true` it accepts any single
part and applies the first formula as if the items were a random sample of the frame; the
interval is then labelled `assumed`. That is how `bestrand`, `tiny` and `anchors` in block 1
get intervals.

Intervals (function `srs_total_bounds`, and file `estimate/intervals.py`):

| Name | What it is |
|---|---|
| `t` | estimate ± t quantile (n - 1 degrees of freedom) × standard error |
| `z` | the same with the Normal quantile |
| `exact` | for right/wrong scores: inverts the hypergeometric distribution, so coverage is at least the level for every system |
| `wilson` | for right/wrong scores: the Wilson score interval, with a finite-population adjustment |

`interval` (or `intervals`) takes one name, a list, or nothing. With nothing, all that apply
are computed and `t` is the main one. In this config no interval is named, so every `srs_mean`
row reports all four.

### 13.3 `PIRT` and `GPIRT` (file `estimate/irt.py`): kinds `p_irt`, `gp_irt`

`fit`: take the IRT model from the selection (`part.meta["irt"]`, when the selector was IRT
anchors) or get it with `irt_for(history, self.irt)`. Work out the positions of the chosen
items (`seen`) and of all the others (`unseen`) in the model. Take the selection's weights if
it has any, otherwise equal weights.

`estimate_many`, for each system:

```
theta   = model.abilities(its answers on the n chosen items)
p-IRT   = (n/N) * mean of its n scores + (1 - n/N) * mean predicted chance on the N - n others
gp-IRT  = lam * (weighted mean of its n scores) + (1 - lam) * p-IRT
lam     = b^2 / (v/(4n) + b^2)   for anchors with weights;   b^2 / (v/n + b^2)   otherwise
```

b and v are the model's validation error and score variance from section 11.3. The blend
gives the model more say when its validation error is small and the sample is small.

Both handle a single-part selection only. With `assume_srs: true` (as in this config) they
attach a forced t interval around the estimate, using the standard error the chosen items
would have as a random sample. It ignores both the accuracy the model adds and the bias it can
bring, and is labelled `assumed`.

### 13.4 `PredictionPowered` (file `estimate/powered.py`): kind `prediction_powered`

This one class is five estimators. Which one a setup is follows from the selection and the
predictor.

**`layout(selection)`** returns (c, r): the number of seed items and of randomly sampled
items. It accepts a random sample of the frame (c = 0), take-all parts followed by one random
sample of everything they left, or take-all parts only (r = 0).

**`resolve(...)`** decides:

| The predictor's fit for this system uses | A random part is present | A seed only |
|---|---|---|
| none of the answers being corrected | `difference` | `classic_ppi` |
| the observed answers | `greg` | `cross_ppi` |
| the observed answers, cross-fitted | `cross_fitted_difference` | `cross_ppi` |

The option `predictor_fit` chooses the row for a predictor that uses the system's answers:

- `seed`: the predictor is fitted on the seed answers only (top row; needs a seed and a random
  part);
- `observed`: on every observed answer (middle row);
- `cross_fit`: bottom row.

Left out, it is `observed`, with two exceptions. If the predictor fits many numbers per system
for the answers observed (`too_many_numbers`: fewer than 20 observed answers per number), it
is cross-fitted. And with a seed only, a predictor fitted on the answers is always
cross-fitted: predictions are never corrected with the very answers they were fitted to.

For this config that gives:

| Method | n = 30 | n = 100 |
|---|---|---|
| `srs-curve` (2 numbers) | cross-fitted difference | GREG |
| `srs-irt` (the chosen dimension) | cross-fitted difference | GREG if the dimension is 2 or 5, else cross-fitted |
| `srs-factor` (16), `srs-ridge` (300) | cross-fitted difference | cross-fitted difference |
| `<seed>-<predictor>` (block 3) | cross-PPI | cross-PPI |
| `<seed>+50-<predictor>-seed` | difference | difference |
| `<seed>+50-<predictor>` | as the `srs-` rows, with 80 and 150 answers observed | |

**`fit`** does the following:

1. `layout` and, through `fitted_predictor(predictor, frame, history)`, the predictor's
   history-side fit. That function keeps the last few fits and returns the stored one when
   asked again for the same history, so a replay fits once.
2. `resolve`, and the check against `expect` when the estimator was named explicitly.
3. The intervals to compute (`t`, `z`, and `ppi_paper` for classic PPI only).
4. Checks that the answers being corrected are enough for a variance.
5. Returns a `_FittedPowered` holding the selection, the positions of the chosen items (seed
   first), c, r, the resolved estimator, the fitted predictor, lambda, the folds, the interval
   names.

**`estimate_many`** has three stages.

*Stage 1, predictions* (`predictions(values, known)`), one of three ways:

- fitted on everything observed: `predictor.predict(positions, values)`;
- fitted on the seed: `predictor.predict(positions[:c], values[:, :c])`;
- cross-fitted: the answers being corrected (the random part, or the seed when there is no
  random part) are numbered and dealt into 5 folds. For each fold the predictor is given all
  observed answers **except** that fold and predicts every item. A corrected item keeps the
  prediction from the fit that did not see it; an unobserved item gets the average of the 5.

Either way the result is `f`, the prediction for every item, [system, N].

*Stage 2, the estimate and its standard error.* Notation: C the seed (c items), R the other
N - c items, s the random sample (r items), e = y - f.

```
difference   ( sum_C y + (N - c) * ( mean_R f + mean_s e ) ) / N
             se = ((N - c)/N) * sqrt( (1 - r/(N - c)) * var_s(e) / r )

with lambda  mean_R f + mean_s e   becomes   mean_s y + lambda * ( mean_R f - mean_s f )
             and e becomes y - lambda f.   lambda: 1 by default, or cov(y, f)/var(f) over s

greg         weighted least squares of y on (1, f) over all observed items, weight 1 for the
             seed and (N - c)/r for the sample; the estimate is the fitted line averaged over
             all N items. se from the g-weighted residuals of the random part, where
             g_i = 1 + N (mean_U f - weighted mean f)(f_i - weighted mean f) / S_ff

seed only    estimate = mean_C y + lambda * ( mean_U f - mean_C f )
             se = sqrt( (1 - c/N) * var_C(y - lambda f) / c )
```

In every formula with a seed, the seed's own terms cancel to the plain sum of its scores. The
seed therefore counts exactly whatever the predictor did with its answers, and only the random
part contributes variance. This is the reason a predictor may be fitted on the seed and still
leave the estimate unbiased.

A slope (lambda estimated, or GREG's) on predictions that do not vary over the answers being
corrected is set to 0: a ratio of two rounding errors would otherwise be enormous.

*Stage 3, intervals.* For `t` and `z`: estimate ± quantile × se, clipped to the range the
truth can lie in given the seed's scores (between seed total / N and (seed total + N - c) / N).
The kind is `design` when a random part is present and `assumed` with a seed only.

### 13.5 `PlugIn`: kind `plug_in`

```
( sum of the observed scores + sum of the predictions on the unobserved items ) / N
```

with the predictor fitted on all observed answers (`imputed_score` in `predict/base.py`). No
interval. It is the predictions with nothing to correct them; with the IRT predictor it is
p-IRT. Its rows show how good a predictor is on its own.

---

## 14. From estimates to numbers

File: `evaluate/replay.py`.

### 14.1 `_Recorder`

Created once per call of `replay`. It allocates, with shape [budget, replication, target]:

- `error`: estimate minus truth;
- `se`: the estimator's standard error, when it gives one;
- `covered`, `width`: for the main interval, whether it contains the truth, and upper minus
  lower;
- `named`: the same pair for every named interval;
- per budget, `used` (items actually evaluated) and `estimators` (what a prediction-powered
  method resolved to).

`add(b, rep, results)` fills one slice. `result(...)` packs everything into a `ReplayResult`,
with the targets, their truth, and each target's variance of item scores (`item_variance`,
divisor N - 1), which the efficiency needs.

### 14.2 `combine_targets`

`_run_benchmark` has ten `ReplayResult`s, one per split, each [budgets, replications, 10]. It
concatenates them along the target axis: [budgets, replications, 100]. A model that is a
target in three splits appears three times, each time estimated with a different history and
different item draws.

### 14.3 `summarise(result, every_interval=True)`

One row (`BudgetSummary`) per budget and interval. Take the errors at one budget,
`err[replication, target]`.

| Column | How it is computed |
|---|---|
| `bias` | the mean error: mean over targets within a replication, then mean over replications |
| `bias_se` | the standard deviation of those per-replication means, divided by √replications. A Monte Carlo standard error: how much `bias` would move with another seed |
| `mae` | mean absolute error, the same two-step mean; `mae_se` likewise |
| `mae_p95` | the 95th percentile over replications of the per-replication MAE: a bad draw |
| `rmse` | the square root of the mean squared error; `rmse_se` |
| `srs_rmse` | what the mean of a simple random sample of the same number of items achieves in theory: the square root of the mean over targets of (1 - m/N) S² / m, with S² the target's item variance and m = `n_used` |
| `efficiency` | (`srs_rmse` / `rmse`)². 1.5 means as accurate as a random sample 1.5 times as large; below 1 means worse than a random sample |
| `tau` | Kendall's tau between true and estimated scores across the targets, averaged over replications: how well the method ranks systems |
| `coverage` | the share of intervals that contain the truth; `coverage_se` |
| `coverage_p05` | each target's own coverage over the replications, then the 5th percentile over targets: the badly served systems |
| `width` | the mean interval width |
| `interval`, `interval_kind` | which interval the row's coverage and width are for, and what it rests on |
| `n`, `n_used` | the budget, and the items actually evaluated (more than `n` for the `+50` methods) |
| `estimator` | what a prediction-powered method resolved to at this budget |

The accuracy columns are the same in every row of a method and budget; only the coverage
columns change with the interval.

Two points for reading them. First, `efficiency` compares with `n_used` items, so a `+50`
method at a budget of 30 is compared with a random sample of 80. Second, the Monte Carlo
standard errors describe the noise of the item draws for **these** targets. They say nothing
about how the result would change with other models; for that, the 29 models are the sample.

---

## 15. What is written to disk

| Path | Written by | Content |
|---|---|---|
| `data/replays/models_run_here_mixed/<benchmark>-<hash>-<method>.npz` | `_store_replay` → `ReplayResult.save` | every replication: `error`, `se`, `covered`, `width`, each named interval's coverage and width, the truth, and the metadata |
| the same name + `.json` | `_store_replay` | the signature; written last, so a result without it is not trusted |
| `data/replays/models_run_here_mixed/index.json` | `_write_outputs` | the whole config and a list of the saved replays |
| `reports/models_run_here_mixed.csv` | `write_summary_csv` | one row per benchmark, method, budget and interval: the columns of section 14.3, plus `task`, `context`, `items`, `history`, `targets` |
| `data/irt/irt-<id>.npz` | `models/irt.py` | each fitted IRT model |

The summary is written after each benchmark. The replays are written after each method.

To read the summary:

```bash
uv run --no-sync python scripts/summarize_study.py reports/models_run_here_mixed.csv --by-task
```

`scripts/summarize_study.py` prints MAE, efficiency, coverage and width side by side, each
cell the median over the tasks with the lowest and highest task in brackets, one line per
method and interval, and with `--by-task` every task's own numbers. The four measures are
shown together because none means much alone: a method is better than a random sample only if
its efficiency is above 1 **and** its interval is honest **and** no wider than it needs to be.

The saved replications allow any further analysis without recomputing:

```python
from efficient_evals.evaluate import ReplayResult, summarise
result = ReplayResult.load("data/replays/models_run_here_mixed/gsm8k-....-srs.npz")
result.error.shape          # (budgets, replications, 100)
summarise(result, every_interval=True)
```

---

## 16. Three methods traced end to end

All on GSM8K (N = 1,319), split 0, budget n = 100, one replication.

### 16.1 `srs`

Config: `selectors: [{kind: srs}]`, `estimator: {kind: srs_mean}`.

1. `Method.plan`: `SRS.select` draws 100 of 1,319 positions; a probability part,
   pi = 100/1319.
2. `SRSMean.supports`: one probability part with design `srs` covering the frame: yes.
3. `SRSMean.fit`: no interval was named, so all four are kept; returns a fitted estimator
   holding the selection.
4. `replay` looks up the 10 targets' scores on the 100 items: an array [10, 100].
5. `estimate_many`: per target the mean; the standard error `sqrt((1 - 100/1319) s²/100)`;
   the t, z, exact and Wilson intervals. `interval_kind` is `design`.
6. `recorder.add`: 10 errors, and for each of the four intervals 10 hits and 10 widths.

The history was never touched.

### 16.2 `tiny-gp-irt`

Config: `selectors: [{kind: anchor_points_irt, trials: 5, irt: *irt}]`,
`estimator: {kind: gp_irt, irt: *irt, assume_srs: true}`.

1. `IRTAnchors.select`: `irt_for(history, settings)`. The first time in this split, this is
   the five-minute fit (or a load from `data/irt`); afterwards a lookup. Then k-means on the
   items' parameters, 5 runs; 100 anchors with weights. A take-all part carrying the weights
   and the model.
2. `GPIRT.supports`: a single part: yes. `fit`: the model comes from the part; `seen` and
   `unseen` positions; the weights; the blend `lam = b² / (v/(4·100) + b²)`.
3. Lookup: [10, 100].
4. `estimate_many`: per target, the ability by BFGS on its 100 answers; p-IRT; the weighted
   mean of its 100 scores; the blend. Because of `assume_srs`, a t interval of kind `assumed`.
5. `recorder.add`.

### 16.3 `bestrand+50-irt-seed`

Config: `selectors: [{kind: bestrand, probes: 5}, {kind: srs, n: 50}]`,
`predictor: {kind: irt, irt: *irt}`,
`estimator: {kind: prediction_powered, predictor_fit: seed}`.

1. `Method.sizes(100)` gives `[100, 50]`.
2. `BestRand.select(n=100)`: probes, a pool of 400 items, 128 candidate subsets, the best one.
   A take-all part of 100 items.
3. `SRS.select(n=50, exclude=<those 100>)`: 50 of the other 1,219 items; a probability part,
   pi = 50/1219.
4. `Selection` of two parts, 150 items.
5. `PredictionPowered.supports`: `layout` gives (c, r) = (100, 50): yes.
6. `fit`: `fitted_predictor` gives the fitted IRT predictor (the model, through `irt_for`,
   shared with every other IRT method of the split). `resolve(has_seed, has_random,
   uses_answers, predictor_fit="seed")` returns (`difference`, `seed`).
7. Lookup: [10, 150], seed columns first.
8. `estimate_many`:
   - predictions: each target's ability is fitted to its **100 seed answers only**, and the
     model's chance of a right answer is computed for all 1,319 items;
   - residuals on the 50 random items, e = y - f;
   - estimate = (sum of the 100 seed scores + 1,219 × (mean of f over the 1,219 non-seed
     items + mean of e over the 50)) / 1,319;
   - se = (1219/1319) × sqrt((1 - 50/1219) × var(e)/50);
   - t and z intervals, kind `design`.
9. `recorder.add`, with `used = 150` and `estimators = "difference"`.

In the summary this method is compared with a simple random sample of 150 items.

Why this estimate is unbiased whatever the IRT model is worth: given the seed, the predictions
are fixed numbers, and the 50 random items are a random sample of the 1,219. The mean residual
on them is an unbiased estimate of the mean residual over the 1,219, so prediction plus
correction is unbiased for the mean of y over the 1,219. A poor model costs variance (large
residuals), not bias.

---

## 17. Where the randomness comes from

| What | Seeded by | So that |
|---|---|---|
| which models are targets in split i | `[own_split.seed, i]` | the splits are the same on both benchmarks and in every arm |
| the item draws of a method in split i | `config.seed + 1,000,003 × i`, then per (budget, replication) `[that, n, rep]` | splits draw different items; a replication does not depend on the others |
| the 300 systems of the IRT fit, and the fit itself | `irt.seed` (42) | one fit per history, reproducible |
| the 300 systems of the factor model and of the ridge regression | the predictor's `seed` (0) | the same |
| source systems of the anchor points, k-means starts, BestRand's pool and candidates | the replication's generator | they vary from replication to replication |

Within a replication all selectors share one generator, in order: the seed selector draws
first, the random sample after.

Two methods at the same budget and replication start from the same seed. `srs` and `srs-curve`
therefore evaluate **the same** random samples, which makes their comparison sharper than
independent draws would.

Given the config and the cache, every number is reproducible.

---

## 18. What is computed once and what is repeated

| Work | How often | Kept where |
|---|---|---|
| reading the pool's and the leaderboard's scores | once per benchmark | in memory |
| building a history | once per split | in memory |
| the IRT fit | once per split and benchmark | the history's memo; `data/irt/` |
| the factor model's history fit | once per history content | the history's memo; a small in-process store |
| BestRand's probes | once per history | the history's memo |
| a predictor's history-side fit | once per history | `fitted_predictor`'s store |
| choosing items | every replication | not kept |
| a system's ability, vector or regression | every replication and target | not kept |
| a finished method's replications | once | `data/replays/...` |

Hence the cost of a method: cheap ones (`srs`, the difficulty curve) are a few array
operations per replication; the expensive ones repeat a clustering (anchors) or a per-target
optimisation (abilities, cross-fitting does it five times) in every replication.

---

## 19. A map of the files

| File | What it holds |
|---|---|
| `scripts/replay.py` | the command-line entry point |
| `scripts/summarize_study.py` | reads a summary CSV and prints the four measures |
| `configs/benchmarks.yaml` | what each benchmark is |
| `src/efficient_evals/evaluate/study.py` | `StudyConfig`, `load_study`, `run_study`, `_run_benchmark`, `benchmark_results`, the CSV writer |
| `src/efficient_evals/evaluate/replay.py` | `replay`, `_Recorder`, `ReplayResult`, `combine_targets`, `summarise` |
| `src/efficient_evals/registry.py` | `build_method`, `build_predictor`, the three tables of kinds |
| `src/efficient_evals/method.py` | `Method`, `Plan` |
| `src/efficient_evals/run/config.py` | `BenchmarkSpec`, `load_definitions` |
| `src/efficient_evals/run/history.py` | `same_definition_history`, `borrowed_history`, `mixed_history` |
| `src/efficient_evals/data/result_cache.py` | `ResultCache`, `SystemKey` |
| `src/efficient_evals/data/frame.py`, `matrix.py` | `ItemFrame`, `ScoreMatrix`, `load_scores`, `draw_systems` |
| `src/efficient_evals/data/item_map.py`, `focus.py` | item maps; the focus weights |
| `src/efficient_evals/select/base.py` | `Part`, `Selection`, the `Selector` interface |
| `src/efficient_evals/select/srs.py`, `bestrand.py`, `anchors.py`, `irt_anchors.py`, `clustering.py` | the selectors |
| `src/efficient_evals/models/irt.py` | `IRTSettings`, `IRTModel`, `fit_irt`, `irt_for`, abilities |
| `src/efficient_evals/predict/base.py` and `simple.py`, `factor.py`, `regression.py`, `curve.py` | the predictor interface and the predictors |
| `src/efficient_evals/estimate/base.py` | `Result`, `Results`, the `Estimator` interface, `interval_names` |
| `src/efficient_evals/estimate/srs.py`, `intervals.py` | `SRSMean` and its intervals |
| `src/efficient_evals/estimate/irt.py` | `PIRT`, `GPIRT` |
| `src/efficient_evals/estimate/powered.py` | `PredictionPowered`, `resolve`, `layout`, `PlugIn` |

Further reading: `docs/methods.md` (how the pieces fit and how to add one),
`docs/estimator_plan.md` (the derivations behind section 13.4), `docs/planned_experiments.md`
(what this study is for).
