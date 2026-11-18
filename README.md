# efficient-evals

Efficient benchmark evaluation through item subsetting and statistical inference.
Requires Python 3.12 or newer; `.python-version` selects 3.12 for local development.

**Status.** Working today: dataset download and conversion; the result cache; the core
interfaces (item frame, score matrix, splits, selections, estimators, methods, suites of
tasks); five ways of choosing items (simple random sampling, BestRand, two kinds of anchor
points, IRT anchors); five estimators (plain mean, random-sample mean with four intervals,
anchor-weighted mean, p-IRT, gp-IRT), each of which can be given a forced interval; and replay
of any selector with any compatible estimator on cached results, driven by one YAML file. A
first [report](reports/bestrand_coverage/index.html) is built from saved replications. The
[Wiki](#wiki) explains each piece, and [docs/methods.md](docs/methods.md) explains how they fit
together. The Inspect integration is not implemented yet.

## Quickstart

Five steps: set up the environment, download the datasets, build the result cache, look up
a result, replay a method. Run every command from the repository root.

### 1. Set up the environment

With `uv` installed, the recommended setup in **Git Bash, Linux, or macOS** is:

```sh
uv venv --python 3.12
bash scripts/setup-activate.sh
source .venv/bin/activate
uv pip install -e ".[dev]"
python -c "import efficient_evals"
```

`uv` can download Python 3.12 if it is not installed. Windows environments use
`Scripts/` for Python and activation; the helper adds `.venv/bin/activate` as a
Git Bash wrapper around `.venv/Scripts/activate`. On Linux and macOS it keeps the
native `bin/activate`. Run the helper again whenever you recreate `.venv`.

For **PowerShell**, use:

```powershell
uv venv --python 3.12
& .\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
python -c "import efficient_evals"
```

To enable the classic activation path for this environment too, run
`bash scripts/setup-activate.sh` with Git Bash installed.

Alternatively, use Python's built-in **venv** and pip, without uv. In Git Bash
on Windows (with Python 3.12 and the `py` launcher installed):

```sh
py -3.12 -m venv .venv
bash scripts/setup-activate.sh
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Linux/macOS, replace the first command with `python3.12 -m venv .venv`.
In PowerShell, use `py -3.12 -m venv .venv`, then
`& .\.venv\Scripts\Activate.ps1` and `python -m pip install -e ".[dev]"`.

For subsequent Git Bash sessions, just run `source .venv/bin/activate` from the
repository root. In PowerShell, run `& .\.venv\Scripts\Activate.ps1`.
Use `deactivate` to leave the environment. `.venv/` is local and excluded from Git.

Optional extras are `irt` (`py-irt`, which brings PyTorch and Pyro; a large download) and
`inspect` (Inspect AI). For example, `uv pip install -e ".[dev,irt]"` adds IRT fitting.

pandas is pinned below version 3 because `py-irt` requires it. If your environment was
created before the pin, run the install command again to switch.
The core package does not require either extra.

### 2. Download the datasets

With the environment activated:

```sh
python scripts/fetch_bestrand.py
python scripts/fetch_faq.py
python scripts/fetch_helm_capabilities.py
python scripts/summarize_v0.py          # re-checks every converted file and lists sizes
```

Each fetch script downloads a pinned version of its source, verifies it, and converts it to
the common format described under [Data format](#data-format-v0). Together they take a few
minutes and need no login.

- Raw downloads go to `data/raw/` (about 1.6 GB) and converted data to `data/v0/` (about 100 MB).
- `data/` is excluded from Git, so every machine runs these scripts itself.
- Files already downloaded are not fetched again.
- To keep the data elsewhere, pass `--out DIR` to each script or set `EFFICIENT_EVALS_DATA`.

### 3. Build the result cache

```sh
python scripts/build_cache.py
```

This registers the converted datasets in the result cache at `data/cache/` (about 250 MB),
following `configs/cache_imports.yaml`. It prints one line per task with the number of systems
and items. Running it again rebuilds the same entries.

### 4. Look up a result

```python
from efficient_evals.data.result_cache import ResultCache, SystemKey

cache = ResultCache("data/cache")
system = SystemKey(provider="openai", model="openai/gpt-5.1-2025-11-13")
context = {
    "harness": "helm-capabilities",
    "score": "chain_of_thought_correctness",
    "prompting": "subset=all,use_chain_of_thought=true,use_few_shot=false",
}
print(cache.systems("mmlu_pro", context)[:3])            # which systems are cached
hit = cache.get("mmlu_pro", system, ["id8603", "id1663"], context)
print(hit.scores, hit.missing)                           # scores in request order; ids with no result
```

### 5. Replay a method on the cached data

```sh
uv run --no-sync python scripts/replay.py configs/replay_example.yaml
```

The YAML config drives the whole run: the task (GSM8K), how systems are split, the budgets,
the number of replications, and the methods to compare, including which confidence interval
each one uses. Here the methods are four versions of simple random sampling that differ only
in the interval.

For each of 400 held-out systems the run pretends to evaluate it 1,000 times on random samples
of 50, 200 and 500 items. Each system gets its own estimate and interval, which are compared
with that system's score on the whole task. It takes under half a minute and calls no endpoint.
[Replay](#replay-replay-summarise) explains the printed columns, and
[Studies from a config](#studies-from-a-config-studyconfig-run_study) the config.

## Datasets

All three hold item-level results: one score in [0, 1] for each (system, item).

| Source | What it holds | Systems | Items per benchmark | Scores |
|---|---|---|---|---|
| **BestRand-Data** ([repo](https://github.com/George-Ling3/BestRand)) | 12 benchmarks from the Open LLM Leaderboard, versions 1 and 2: ARC-Challenge, BBH, GPQA, GSM8K, HellaSwag, IFEval, MATH level 5, MMLU, MMLU-Pro, MuSR, TruthfulQA, WinoGrande. Includes item prompts | 1,823 to 5,000 open-weight models | 541 to 14,042 | Binary; TruthfulQA continuous |
| **FAQ data** ([repo](https://github.com/skbwu/efficiently-evaluating-llms)) | Open LLM Leaderboard v2: MMLU-Pro, BBH, GPQA, IFEval, MATH level 5, MuSR. Each system has a creation date and an older/newer flag (`faq_file`: `M1` or `M2`) | 4,423 to 4,425 open-weight models | 541 to 12,032 | Binary |
| **HELM Capabilities** v1.15.0 ([bucket](https://storage.googleapis.com/crfm-helm-public/capabilities/benchmark_output/releases/v1.15.0/run_specs.json)) | MMLU-Pro, GPQA, IFEval, Omni-MATH, WildBench, up to 1,000 items each | 68 models, including frontier API models of late 2025 | 446 to 1,000 | GPQA and MMLU-Pro binary; the rest graded |

Things to know before using them:

- **BestRand-Data and the FAQ data overlap.** Both come from the Open LLM Leaderboard v2, and
  `python scripts/check_bestrand_vs_faq.py` compares them. On MMLU-Pro, BBH, GPQA, MATH and
  MuSR, over 99.6% of shared systems have identical scores. On IFEval almost none do, so the
  two sources recorded different IFEval scores; the cache leaves leaderboard IFEval out.
- **The same benchmark name can mean different measurements.** HELM prompts for a free-text
  answer with chain of thought; the leaderboard mostly compares log-likelihoods of answer
  options. Item ids also differ between the two.
- **Licences.** Each source and each benchmark keeps its own terms; see the `licence` and
  `provenance` fields in each `meta.json`, and `data/raw/bestrand/THIRD_PARTY_NOTICES.md`.
  Do not commit item text. GPQA's authors ask that its questions not be republished.

## Data format (v0)

Every converted benchmark is one directory, `data/v0/<source>/<benchmark>/`, with four files:

| File | Contents |
|---|---|
| `scores.npz` | Array `scores` with shape `[system, item]`: `uint8` when every score is 0 or 1, `float32` otherwise. An optional boolean array `mask` marks observed cells when some are missing |
| `items.parquet` | One row per item, in matrix column order. `item_id` is unique. Other columns depend on the source: `subset`, `source_index`, `text_hash`, `text` |
| `systems.parquet` | One row per system, in matrix row order. `system_id` is unique. Other columns depend on the source: `source_id`, `date`, `sha`, `faq_file`, `provider`, `model_deployment` |
| `meta.json` | Source, benchmark, sizes, score type, what a score means, provenance (pinned commit or release), licence note, and a checksum of each file |

Reading one benchmark:

```python
import numpy as np, pandas as pd

d = "data/v0/faq/mmlu-pro"
scores = np.load(f"{d}/scores.npz")["scores"]      # [4425, 12032]
items = pd.read_parquet(f"{d}/items.parquet")      # row j describes scores[:, j]
systems = pd.read_parquet(f"{d}/systems.parquet")  # row i describes scores[i, :]
truth = scores.mean(axis=1)                        # each system's full-benchmark score
```

`scripts/_common.py` has `read_v0` and `write_v0`, which validate shapes, ids and score range.

## Result cache

The cache answers one question: do we already have the result of this system on this item?
If so it is read from disk; if not, a caller-supplied function runs the evaluation and the
result is stored. Code: `src/efficient_evals/data/result_cache.py`.

### What identifies a result

| Part of the key | Meaning |
|---|---|
| `task` | The benchmark, e.g. `mmlu_pro` |
| `item_id` | The item within the task; it maps to one prompt |
| `provider`, `model` | The system: who served the model, and which model |
| `context` | An open dict of everything else that changes the result: harness, score name, judge model, `max_tokens`, prompting options, and so on |
| `repeat` | Index of a repeated run; 0 unless there are several runs |

- **Contexts match exactly.** A result stored under one context is not returned for another,
  even if they differ in a single field. Key order and `1` versus `1.0` do not matter.
- **Put in the context only what changes the result.** Timeouts and connection limits do not
  belong there.
- **Where a result came from is not part of the key.** The source dataset, or a pointer to an
  Inspect log, is stored beside the result.

### How the downloaded datasets are keyed

`configs/cache_imports.yaml` lists each cache entry: its task, its context, and the converted
datasets it is built from.

| Data | Task names | Context | System | Item id |
|---|---|---|---|---|
| Leaderboard v2 (FAQ + BestRand-Data, merged) | `mmlu_pro`, `bbh`, `gpqa`, `math_level5`, `musr` | `{harness: open-llm-leaderboard-v2, score: correctness}` | provider `open-llm-leaderboard`, model `org/name` | `<subset>/<index>`, or `<index>` when there are no subsets |
| Leaderboard v1 (BestRand-Data) | `arc_challenge`, `gsm8k`, `hellaswag`, `mmlu`, `truthfulqa`, `winogrande` | `{harness: open-llm-leaderboard-v1, score: correctness}` (`mc_score` for TruthfulQA) | as above | as above |
| HELM Capabilities | `mmlu_pro`, `gpqa`, `ifeval`, `omni_math`, `wildbench` | `harness: helm-capabilities`, plus the score name and prompting options; see the YAML | provider = who served the model (e.g. `openai`, `together`), model = HELM's name (e.g. `openai/gpt-5.1-2025-11-13`) | HELM's instance id, e.g. `id8603` |

**Merging sources.** When an entry lists several sources, each system is handled separately:
- if the sources agree on every item they share, the system is stored once;
- if they differ on any item, both versions are kept, as `repeat` 0 and `repeat` 1, in the
  order the sources are listed. About 10 systems per leaderboard v2 task are stored this way.

A system present in only one source keeps the items that source has. For example, systems
found only in BestRand-Data have the `extended/...` GPQA items but not `main/...` or
`diamond/...`.

### Using it

```python
cache.get(task, system, item_ids, context)                # Lookup: .scores, .missing, .complete
cache.get_matrix(task, systems, item_ids, context)        # array [system, item]; NaN = no result
cache.get_or_run(task, system, item_ids, runner, context) # runs only the missing items, then stores them
cache.put(task, system, {"id1": 1.0}, context, log="logs/run.eval")
cache.systems(task, context)                              # systems with results
cache.repeats(task, system, context)                      # repeat indices stored
cache.scopes()                                            # every (task, context) in the cache
```

- `runner` is any function that takes the missing item ids and returns `{item_id: score}`.
  The Inspect integration will supply one, so that a model endpoint is called only for items
  with no cached result.
- With `runner=None`, a missing result raises an error. Use this for systems that exist only
  in downloaded data and cannot be run.
- `get_matrix` over 1,000 systems and 500 items takes about 0.1 s.

### How it is stored

`data/cache/` holds `cache.db` (SQLite) and a `blocks/` directory.

- **Blocks** are dense `[system, item]` matrices, one per (task, context), memory-mapped from
  disk. The downloaded datasets are stored this way.
- **Rows** are single results in a SQLite table. `put` and `get_or_run` write here.
- A lookup checks the blocks first, then the rows.

## Wiki

What the code is built from, why each piece exists, and how to use it. It covers what is
implemented today. The order is: the idea, the data, selection, estimation, how the two are
paired, each selector and estimator in turn, suites of tasks, replay, and configs.
[docs/methods.md](docs/methods.md) has the developer's view of the same pieces.

### The problem and the flow

A benchmark task has N items. Running a system on all of them is expensive. We want to run it
on a small subset and still say what it would have scored on all N, ideally with a confidence
interval.

Every method does this in the same four moves:

```text
1. choose items      Selector(s)  ──►  Selection    which items, and how they were chosen
2. prepare           Estimator.fit ──► Plan         anything learned from past systems
3. get the scores    result cache                   look up, or run only what is missing
4. estimate          Plan.estimate(y) ──► Result    estimate, interval, kind of interval
```

Splitting a method into a selector and an estimator is the main design choice. **Choosing a
subset and estimating from it are separate steps**, combined by name in a config. The same
subset can be given to several estimators (IRT anchors followed by a plain mean, a weighted
mean, or an IRT prediction), the same estimator to several subsets, and an estimator checks how
the items were chosen before it claims anything. See
[Pairing selectors and estimators](#pairing-selectors-and-estimators).

### Vocabulary

| Term | Meaning |
|---|---|
| System | Whatever is evaluated: a model served by a provider. Key: `SystemKey(provider, model)` |
| Item | One unit of a task that gets a score: a question, a prompt, a query |
| Score | One number in [0, 1] per (system, item). Binary correctness is the common case |
| Task and context | The benchmark, plus the settings that define a score (harness, score name, judge, ...) |
| Frame | The full list of a task's items. Its size is N |
| Target quantity | A system's mean score over the whole frame (a weighted mean, if the frame has [item weights](#item-weights-itemframeweights)) |
| History systems | Systems with full results, which a method may learn from |
| Target systems | Held-out systems we pretend are new. Their full results give the truth to compare with |
| Take-all item | An item a method always includes, so its inclusion probability is 1 |
| Suite | Several tasks scored on the same systems. Some methods learn across the tasks of a suite; results stay per task |

### Using a method, and evaluating one

These are two different activities, and the code keeps them apart.

| | Using a method (production) | Evaluating a method (replay) |
|---|---|---|
| Systems | One new system | Systems whose full results we already have, pretending they are new |
| Tasks | The benchmarks named in the config: one, or a list | The cached tasks named in the config |
| Ground truth | None | Each target system's full-task score |
| Output | For each benchmark: an estimate and, where the method has one, an interval | For each task, method and budget: bias, error, coverage, width |
| Code | `Method.plan` and `Plan.estimate`, or `plan_suite` and `SuitePlan.estimate` | `replay`, `replay_suite`, `run_study` |

Three rules follow.

- **Every estimate is for one system on one benchmark.** A list of benchmarks gives a list of
  estimates. Nothing is averaged over benchmarks, in production or in replay.
- **Replay pools only within a task.** A summary row pools a task's target systems and
  replications. Any figure over several tasks (a median over tasks in a results note) is
  computed from the per-task rows and labelled as such; the per-task rows are always kept.
- **Errors inside a fit are not evaluations.** The IRT fit measures how well it predicts
  held-out *history* systems, to choose its dimension and to set gp-IRT's blend. That uses
  history only, needs no truth for the new system, and happens in production too.

### Result cache: `ResultCache`

**What.** A store of item-level scores, keyed by task, item, provider, model, context and
repeat. See [Result cache](#result-cache) above for the key and the storage.

**Why.** Endpoint calls cost money and time, so a score is computed once. The downloaded
datasets sit in the same store, which means a method can't tell a looked-up score from a
freshly run one. Testing a method on a published dataset and running it on a live endpoint
use the same code.

**How.** `cache.get_or_run(task, system, item_ids, runner, context)` returns the scores,
calling `runner` only for items that are missing. Passing `None` as the runner means "cache
only".

### Item frame: `ItemFrame`

**What.** The item ids of one task, in a fixed order. `frame.N` is the number of items,
`frame.positions(ids)` gives their positions, `frame.sub(ids)` a frame of some of them, and
`frame.frame_hash` identifies the exact list. A frame may also carry
[item weights](#item-weights-itemframeweights); by default it has none.

**Why.** A statement about "the whole benchmark" needs a fixed definition of the whole. A
selection is always made from a frame, and an estimate is always about a frame.

### Item weights: `ItemFrame.weights`

**What.** By default a system's score on a task is the plain mean over its items. A frame can
carry one weight per item, and the score is then the weighted mean Σ wᵢyᵢ / Σ wᵢ. Weights are
rescaled to average 1.

**Why.** Some benchmarks are reported that way. MMLU is often given as the mean over its 57
subjects of the subject's accuracy, so an item of a small subject counts for more than an item
of a large one. tinyBenchmarks calls these balance weights. Weights change *what is estimated*,
which is why they sit on the frame and not on a method.

**How.** In a study config, on the task:

```yaml
tasks:
  - task: mmlu
    context: {harness: open-llm-leaderboard-v1}
    item_weights: {kind: balance, groups: id_prefix}
```

| Entry | Weights |
|---|---|
| `{kind: balance, groups: id_prefix}` | Every sub-task counts equally. The sub-task is the item id up to the last `/` (`abstract_algebra/12` → `abstract_algebra`); `separator` changes the `/` |
| `{kind: balance, groups: groups.csv}` | The same, with sub-tasks read from a CSV with columns `item_id`, `group` |
| `{kind: file, path: weights.csv}` | Any weights, from a CSV with columns `item_id`, `weight` |

In code: `load_scores(cache, task, context, item_weights={...})`, or
`ItemFrame.of(item_ids, weights)`. `ScoreMatrix.truth()` then returns the weighted score, so
replay compares estimates with the right truth. In the cache, MMLU, BBH, MATH, MuSR and GPQA
(leaderboard v2) have item ids with a sub-task prefix.

**Methods opt in.** A weighted score is a different target, so a method must say that it
estimates it. `Method.plan` refuses a frame with weights unless every selector and the estimator
declare `handles_item_weights = True`; a study lists the method as skipped, with the reason.

| Piece | With item weights |
|---|---|
| `SRS`, `FixedIds`, `Custom` selectors | Supported: the choice of items does not depend on the weights |
| `SRSMean` with `t` or `z` | Supported: the same formulas on wᵢyᵢ. Unbiased |
| `SRSMean` with `exact` or `wilson` | Refused: a weighted score is not binary |
| `Mean`, `WeightedMean`, `PIRT`, `GPIRT`; `BestRand` and the anchor-point selectors | Not yet; refused |

**A caution.** With balance weights, a simple random sample is unbiased but a poor design. On
simulated data with sub-tasks of 200, 80 and 20 items, the error at n = 100 was 1.5 times the
unweighted one, and the 95% t interval covered 91.3% (87.6% at n = 50, 93.4% at n = 200),
because the few sampled items of the small sub-task carry weight 5 each. Sampling each sub-task
separately (stratified sampling) is the natural design for such a target, and is what the
tinyBenchmarks random baseline does. It is not implemented yet.

### Score matrix: `ScoreMatrix` and `load_scores`

**What.** Scores `[system, item]` for many systems over one frame. `truth()` gives each
system's score on the whole frame (the mean over items, or the weighted mean if the frame has
weights), `values(item_ids, systems)` gives the scores of chosen items, and
`subset(systems=..., item_ids=...)` gives a smaller matrix. `complete` says whether every
system has a score on every item; if not, `mask` marks the observed cells.
`cached(key, compute)` stores anything computed from the matrix alone (a fitted model, a
choice of probes), so that it is computed once however often it is asked for.

**Why.** History-based methods learn from the full results of past systems, and tests need
the truth for target systems. Both are a matrix.

**How.** `load_scores(cache, task, context)` reads every cached system of a task. It applies
three rules, the last two of which can be switched off:

- it reads repeat 0 only;
- it keeps only systems with a score on every item (`complete_only`);
- it drops systems that score 0 on every item (`drop_failed`). These are failed runs or
  extremely weak models, and they add little. On MATH level 5 this removes 504 of 4,476
  systems, and on GSM8K 382 of 5,000.

Binary scores stay `uint8`, so the largest task (5,000 systems × 14,042 items) takes 70 MB and
loads in about 0.1 s.

### Splits: `split_systems`

**What.** A division of systems into history and targets. The two never overlap.

**Why.** To test a method we pretend the target systems are new: the method may look at
history only, and the targets' full results are used to judge it. How the split is made
decides how hard the test is, so there are three kinds:

| Kind | Targets are | What it tests |
|---|---|---|
| `random` | a random share of the systems | the easy case: targets resemble history |
| `chronological` | the newest systems | the realistic case: new systems come after the old ones |
| `top_score` | the highest-scoring systems | extrapolation: targets are better than anything in history |

**How.** `split_systems(systems, kind=..., targets=0.3, seed=0)` returns a `Split` with
`history`, `targets` and `dropped`. The chronological kind needs dates, which
`cache.system_meta()` supplies for the 4,425 systems of the newer leaderboard. Systems without
a date are listed in `dropped`.

### Parts and selections: `Part`, `Selection`

**What.** A `Part` is one group of chosen items together with how they were chosen:

| Field | Meaning |
|---|---|
| `item_ids` | The chosen items |
| `kind` | `take_all` (always included, or chosen in a way whose probabilities are not known) or `probability` (drawn at random with known probabilities) |
| `pi` | Each item's inclusion probability: 1 for take-all items, the sampling probability otherwise |
| `design` | A name for how it was chosen: `ids`, `srs`, `bestrand`, `anchor_points_irt`, ... |
| `pool_size` | How many items it was drawn from: the frame, or what earlier parts left |
| `meta` | Anything an estimator may need or a reader may want: weights, a fitted model, diagnostics. It is the only channel from a selector to an estimator |

A `Selection` is one or more parts, in order, plus N.

**Why.** How items were chosen decides what can be said afterwards. A random sample with known
probabilities supports a confidence interval that needs no assumptions. A hand-picked or
optimised subset doesn't. Recording the probabilities with the items lets every estimator see
which case it is in.

Parts exist so that a selection can mix the two cases. The plan for giving anchor points,
tinyBenchmarks and BestRand a confidence interval is to add a small random sample to their own
items: the method's items are take-all items with probability 1, and the random sample carries
its sampling probability.

```python
from efficient_evals.data import ItemFrame
from efficient_evals.select import Part, Selection

frame = ItemFrame.of(f"q{j}" for j in range(1000))
anchors = Part.take_all(frame.item_ids[:80], design="anchors", pool_size=1000)
audit = Part.probability(frame.item_ids[500:520], 20 / 920, design="srs", pool_size=920)
selection = Selection((anchors, audit), N=frame.N)

selection.pi        # 1.0 eighty times, then 20/920 twenty times
selection.covered   # True
```

`selection.covered` answers one question: did every item of the frame have a chance of being
chosen? It is true when a random part was drawn from everything the earlier parts left. An
interval that rests only on the random choice of items needs it. A selection made only of
take-all items is not covered, so it can't have such an interval.

### Selectors: `Selector`, `FixedIds`, `Custom`

**What.** A selector chooses items from a frame and returns a `Part`. It gets the frame, the
number of items wanted, the history matrix, a random generator, and the items already taken by
earlier selectors (`exclude`).

**Why.** One interface for every way of choosing items, from "these ids" to a method that
clusters items on thousands of past systems. Selectors that learn from past systems declare
`needs_history = True`, so a missing history fails early with a clear message.

**The selectors.** Each is described in its own section below.

| Selector | Config kind | Chooses | Learns from history |
|---|---|---|---|
| `SRS` | `srs` | n items at random | no |
| `BestRand` | `bestrand` | the best of 128 random subsets, judged on a few past systems | yes |
| `AnchorPointsOriginal` | `anchor_points_original` | medoids of items clustered by correlation | yes |
| `AnchorPointsScoreVector` | `anchor_points_score_vector` | items nearest k-means centres of raw score vectors | yes |
| `IRTAnchors` | `anchor_points_irt` | items nearest k-means centres of IRT item parameters | yes |
| `FixedIds` | `ids` | a given list | no |
| `Custom` | `custom` | whatever a function you supply returns | optional |

A selector only chooses. It never computes an estimate, and it gives the same items whatever
estimator follows.

### Estimators and results: `Estimator`, `Mean`, `Result`

**What.** An estimator has two steps. `fit(selection, frame, history=...)` prepares everything
that doesn't depend on the new system, and returns an object whose `estimate(y)` turns the
scores of the chosen items into a `Result`.

**Why two steps.** Fitting can be expensive (an IRT model, cluster weights) and is the same for
every system evaluated on that selection. Estimating is cheap and happens once per system.

**Why `supports`.** Each estimator also has `supports(selection)`, which returns `False` for a
selection it isn't valid for. A method with such a pair refuses to build, instead of
returning a wrong number.

**The estimators.** They differ in what they use beyond the scores of the chosen items.

| Estimator | Config kind | Estimate | Uses beyond the scores |
|---|---|---|---|
| `Mean` | `mean` | plain mean of the chosen items' scores | nothing |
| `SRSMean` | `srs_mean` | the same mean, with a confidence interval | that the items are a simple random sample |
| `WeightedMean` | `weighted_mean` | weighted mean | the weights an anchor selector recorded |
| `PIRT` | `p_irt` | observed scores plus predictions for the items not run | an IRT model |
| `GPIRT` | `gp_irt` | a blend of the (weighted) mean and p-IRT | an IRT model |

Every one except `Mean` takes `assume_srs: true`, which attaches the interval a simple random
sample would get, labelled `assumed` (see the table below). `Mean`, the simplest, supports
single-part selections only: averaging 80 anchors with 20 random items would weight the two
groups wrongly.

**One system at a time.** `estimate(y)` takes one system's scores and returns that system's
`Result`. `estimate_many(Y)` takes the scores of several systems on the same items and returns
one estimate and one interval per system; it exists for speed and pools nothing.

**The result.** A `Result` holds the estimate, `n`, `N`, the method name, and optionally an
interval with its level and standard error. `interval_kind` says what the interval rests on:

| `interval_kind` | The interval is valid | Example |
|---|---|---|
| `design` | over the random choice of items, with no modelling assumptions | a random sample |
| `model` | only if a fitted model is right | an IRT-based interval |
| `assumed` | only if the items behave like a simple random sample, which they were not | the SRS formula applied to BestRand's items |
| `none` | there is no interval | anchor points today |

The label is there because intervals of different kinds look alike in a table but deserve
different amounts of trust.

### Methods and plans: `Method`, `Plan`

**What.** A `Method` is a name, one or more selectors, and an estimator. `method.plan(frame,
n, history=..., rng=...)` runs the selectors, checks that the estimator supports the result,
fits it, and returns a `Plan`. The plan has the `item_ids` to evaluate and `estimate(y)`.

**Why.** A method is what a config file names and what a results table compares. A plan
separates "decide what to run" from "use the scores", with the endpoint calls in between. One
plan can serve many systems.

With several selectors, each draws from what the earlier ones left, and `plan` takes one size
per selector, for example `method.plan(frame, [None, 20], ...)` for a fixed list followed by
20 further items.

### Pairing selectors and estimators

Selection and estimation are independent. A method is one selector (or several) and one
estimator, and any pair is allowed that the estimator can justify. A test builds every pair
below and checks it.

| Selector ↓ / Estimator → | `mean` | `srs_mean` | `srs_mean` + `assume_srs` | `weighted_mean` | `p_irt` | `gp_irt` |
|---|---|---|---|---|---|---|
| `srs` | yes | yes, a `design` interval | yes | no: no weights | yes | yes |
| `bestrand` | yes | no: not a simple random sample | yes | no: no weights | yes | yes |
| `anchor_points_original` | yes | no | yes | yes | yes | yes |
| `anchor_points_score_vector` | yes | no | yes | yes | yes | yes |
| `anchor_points_irt` | yes | no | yes | yes | yes | yes |
| `ids` | yes | no | yes | no: no weights | yes | yes |

"no" means the method refuses to build. Three things the table says:

- **A subset can be used with no weights and no predictions.** Any selector followed by `mean`
  gives the plain mean of the chosen items' scores as a point estimate. With `srs_mean` and
  `assume_srs: true` it gives the same number plus a forced interval.
- **Weights come from anchor selectors only**, so `weighted_mean` follows only those.
- **The IRT estimators follow any selector.** They predict the items that were not chosen,
  however the others were chosen.

```yaml
# IRT anchors chosen as in tinyBenchmarks, then only the mean of their scores
- name: tiny-mean
  selectors: [{kind: anchor_points_irt, trials: 5, irt: {cache_dir: data/irt}}]
  estimator: {kind: mean}                                        # point estimate
# estimator: {kind: srs_mean, interval: t, assume_srs: true}     # the same, with a forced interval
```

### Simple random sampling: `SRS`, `SRSMean`

**What.** `SRS` draws n items at random without replacement, so every item has inclusion
probability n/N. `SRSMean` estimates one system's score on the whole task by the mean of its
scores on the sampled items, and attaches a confidence interval of kind `design`.

```text
estimate = mean of the system's n sampled scores
variance = (1 − n / N) × s² / n          s²: variance of those n scores (divisor n − 1)
```

N and n count items. The factor (1 − n/N) is the finite-population correction.

Each system is estimated on its own. When several systems are evaluated on the same sample,
each one gets its own estimate and its own interval, from its own scores. Nothing is averaged
across systems.

**Why.** It is the reference every other method is compared with, and the one method whose
interval needs no assumptions about the system: it is valid for a system unlike everything in
the history. It needs no history at all.

**How.** `Method("srs", (SRS(),), SRSMean(interval="t"))` in code, or
`estimator: {kind: srs_mean, interval: t}` in a config. Four intervals are offered:

| `interval` | Item scores | What it is |
|---|---|---|
| `"t"` (default) | any in [0, 1] | Estimate ± t quantile × standard error: the usual central-limit interval, with the t quantile (n − 1 degrees of freedom) in place of the normal one |
| `"z"` | any in [0, 1] | Estimate ± normal quantile × standard error. The same interval, 2.5% narrower at n = 50 and 0.6% at n = 200 |
| `"exact"` | binary | Inverts the hypergeometric distribution of the number of right answers in the sample. Covers at least the stated level for every system; slightly wide |
| `"wilson"` | binary | Wilson score interval. Close to the stated level on average, narrower than `exact`, no guarantee per system |

**Why offer more than the normal interval.** All four are intervals for the same quantity: the
system's mean score, a number between 0 and 1 whatever the item scores are. They differ in how
they approximate the sampling distribution of the sample mean. `t` and `z` rely on the central
limit theorem, which works well unless the sample holds very few right answers or very few
wrong ones. When item scores are binary, the exact distribution is known, so `exact` needs no
approximation.

On most cached tasks the choice barely matters. It matters where systems score near 0 or 1: on
GSM8K and MATH level 5, `t` at n = 50 covers 86% and 75% of the time instead of
95%, while `exact` stays above 95%. A sample with no right answers has a standard error of
zero, so `t` and `z` return a zero-width interval there. See
[docs/srs_results.md](docs/srs_results.md).

`fpc=True` (the default) applies the finite-population correction. It is right when the target
is the score on these N items, which is the case in replay and whenever a benchmark is treated
as a fixed set of questions. Turn it off to treat the items as a sample of a larger population
of questions.

**With take-all items.** `SRSMean` also accepts a selection of c take-all items followed by a
simple random sample of n of the other N − c items. The take-all scores are known, so they
enter as they are, and only the sampled part is uncertain:

```text
estimate = ( sum of the c take-all scores + (N − c) × sample mean ) / N
variance = ((N − c) / N)² × (1 − n / (N − c)) × s² / n
```

With c = 0 this is the ordinary case above. Again every count is a count of items, and the
formula is applied to one system at a time. This is the baseline for giving the history-based
methods an interval: it is valid, but it doesn't yet use predictions to make the interval
narrower.

### BestRand: `BestRand`

**What.** A selector that draws many random subsets and keeps the one on which a few known
systems score most like they do on a larger random pool. For a budget of n items:

1. Draw a pool of min(4n, N) items at random.
2. Take a few *probe* systems from the history (5 by default) and compute each one's mean score
   on the pool.
3. Draw 128 candidate subsets of n items from the pool, each at random.
4. Keep the candidate whose probe means are closest to the pool's, by the sum over probes of
   squared differences.

The estimate for a new system is the plain mean of its scores on the kept items (`Mean`). The
method is from Ling et al., [arXiv 2611.00883](https://arxiv.org/abs/2611.00883).

**Why.** A random subset is right on average but can be unlucky, for example by holding too
many easy items. If a few systems with known scores come out wrong on a subset, a new system
probably will too, so the probes let us discard unlucky subsets. Nothing is fitted, and the
probes only need scores on the pool, not on the whole task.

In survey terms this is a balanced sample obtained by rejective sampling: of 128 simple random
samples, keep the one best balanced on a few auxiliary variables, the probes' scores.

**How.** `Method("bestrand", (BestRand(),), Mean())` in code, planned with the history:
`method.plan(frame, 200, history=history, rng=rng)`. In a config:

```yaml
- name: bestrand
  selectors: [{kind: bestrand, probes: 5, probe_choice: score, pool_multiplier: 4, candidates: 128}]
  estimator: {kind: mean}
```

| Option | Default | Meaning |
|---|---|---|
| `probes` | 5 | How many history systems to use as probes. `null` uses all of them |
| `probe_choice` | `score` | How they are picked: `score` spaces them evenly over the range of scores, as the paper's data does; `rank` spaces them evenly over the ranking; `random` draws them |
| `pool_multiplier` | 4 | The pool holds this many times n items |
| `candidates` | 128 | How many random subsets of the pool are compared |

**What it returns.** A point estimate, with `interval_kind = "none"`. The kept items are
recorded as take-all items: they were chosen by a search, so an item's chance of being included
is unknown, and the interval of a simple random sample doesn't apply.

**What if its items are treated as a simple random sample anyway?** `SRSMean(assume_srs=True)`
applies the SRS interval to BestRand's items and labels it `assumed`. In replay that interval
covers the truth more often than its nominal level: averaged over the 10 leaderboard tasks with binary scores, at n = 200 a nominal 95% t interval covers 93.9% for a real simple random sample, 96.3% for BestRand with 5 probes and 97.1% with 50 probes.
The interval is wider than it needs to be because BestRand's errors are smaller than the SRS
standard error says. This is a measurement on these systems, not a guarantee. The full report,
with methods, figures and tables, is `reports/bestrand_coverage/index.html`.

A valid interval is available today by spending part of the budget on a random sample of the other
items: `Method("bestrand+srs", (BestRand(), SRS()), SRSMean())`, planned with one size per
selector, such as `[150, 50]`. BestRand's items then count exactly and the sample covers the
rest (see [above](#simple-random-sampling-srs-srsmean)).

**Checked against the reference implementation.** With the reference's data, split and random
streams, our code selects exactly the same items in all 720 cases of its test fixture
(12 benchmarks, 6 budgets, 10 seeds). `scripts/check_bestrand_reference.py` reruns this, and a
test covers 240 of the cases.

**On the cached data.** With 5 probes, BestRand's squared error on the 11 leaderboard tasks is lower than
simple random sampling's by a factor of 1.08 to 2.30 (median 1.28), and the error of an unlucky
subset (95th percentile over replications) drops by 3% to 55%. More probes help:
the median factor is 1.46 with 50 probes and 1.57 with 500. These numbers come from a random
split of systems, which flatters methods that learn from history. See
[docs/bestrand_results.md](docs/bestrand_results.md).

### Anchor points: `AnchorPointsOriginal`, `AnchorPointsScoreVector`, `WeightedMean`

**What.** Choose n items that each stand for a cluster of items that behave alike across past
systems. Each anchor carries a weight, its cluster's share of the task. A new system's score is
estimated by the weighted mean of its scores on the anchors (`WeightedMean`): the score it would
get if every item scored like its anchor.

Selecting the anchors and estimating from them are separate: `WeightedMean` is the estimator
the papers pair with anchors, but the plain mean of the anchors (`mean`), a forced interval
(`assume_srs`), or an IRT estimator can follow the same anchors (see
[Pairing selectors and estimators](#pairing-selectors-and-estimators)).

There are two implementations of the selection, chosen by name in the config. A third, which
clusters on IRT parameters, is described under [IRT anchors](#irt-anchors-irtanchors).

| | `anchor_points_original` | `anchor_points_score_vector` |
|---|---|---|
| Follows | Vivek et al. (EACL 2024), the "Anchor Points Weighted" routine of the official code | The "anchor points" baseline of tinyBenchmarks (Maia Polo et al., ICML 2024) |
| An item is described by | its scores on the source systems | the same |
| Two items are alike when | their scores are correlated across the source systems: distance 1 − Pearson correlation, which ignores an item's level and spread | their score vectors are close: Euclidean distance, in which level counts |
| Clustering | k-medoids, so the anchors are items | k-means, then the item nearest each centre |
| An item belongs to | the anchor it is most correlated with | its k-means cluster |
| `sources` (default) | 10, as in the paper | 300 |
| `trials` (default) | 1, as in the official code | 5, as in tinyBenchmarks |

**Why two.** They answer "which items are alike" differently, and both have a case. Correlation
groups items that move together even when one is much harder than the other. That suits the
paper's aim, which is to rank systems with a handful of items. Euclidean distance also asks for
similar difficulty, which matters when the weighted mean is meant to match the actual score.

**How.**

```yaml
- name: anchors-original
  selectors: [{kind: anchor_points_original, sources: 10, trials: 1}]
  estimator: {kind: weighted_mean}
- name: anchors-score-vector
  selectors: [{kind: anchor_points_score_vector, sources: 300, trials: 5}]
  estimator: {kind: weighted_mean}
```

| Option | Meaning |
|---|---|
| `sources` | How many history systems describe each item, drawn at random for every selection. `null` uses all of them |
| `trials` | How many random starts of the clustering to run; the best is kept |

**How faithful they are.** Both were written from the authors' code, not from descriptions of
it, and tests rebuild each one's steps independently on small data. For the original, our
k-medoids search reaches the same objective values as FasterPAM, the package the official code
calls, on four test problems. Four things had to be decided that the authors' data never raised:

- **Identical items.** Items with the same scores on every source system are clustered once,
  with a count. The result is unchanged and large tasks become fast.
- **More anchors than distinct patterns.** With 10 binary source systems there are at most 1,024
  distinct score patterns, often far fewer. When the budget exceeds that number, every pattern
  is its own cluster and the extra anchors are spread over the patterns in proportion to their
  size, sharing the pattern's weight.
- **Items with no variation.** An item every source system got right (or wrong) has no
  correlation with anything. All-right items are treated as one group, all-wrong items as
  another, and both as unrelated to every other item.
- **Distinct anchors.** tinyBenchmarks takes the item nearest each centre even when two centres
  share it. Here the second centre takes the next nearest unused item, so n distinct items come
  back.

**Intervals.** By default there is none: the anchors were chosen by clustering. Setting
`assume_srs: true` on `weighted_mean` attaches one anyway, labelled `assumed`, so that replay
can show how it behaves:

```text
estimate = Σ wᵢ yᵢ
variance = s² × Σ wᵢ² × (1 − n / N)        s² = n / (n − 1) × Σ wᵢ (yᵢ − estimate)²
```

It treats the anchors as independent draws with unequal weights. With equal weights it is
exactly the interval of a simple random sample. Only `t` and `z` are available, because the
exact and Wilson intervals need a count of right answers. Pairing the anchors with
`srs_mean` and `assume_srs: true` instead ignores the weights and offers all four.

**Replications.** Given a history, the anchors are fixed up to the draw of source systems and
the random start of the clustering. So a replication of these methods is a new draw and a new
start, and far fewer are needed than for a random sample. A method entry in a study config can
set its own number: `replications: 20`.

**On the cached data.** Neither version beats simple random sampling across budgets. Over the 11 leaderboard tasks, the
score-vector version's median efficiency is 2.29 at n = 25 and 1.90 at n = 50, but 1.02 at n = 200 and
0.79 at n = 500, and it is biased. The original at the paper's 10 sources beats simple random
sampling only at n = 25 (1.31), which is the range the paper studied. Both rank systems
better than simple random sampling at n = 25, and the score-vector version at every budget. The forced interval is either about twice as wide as it
needs to be or, where the method is biased, covers as little as 53%. See
[docs/anchor_points_results.md](docs/anchor_points_results.md).

### tinyBenchmarks, in three separate parts

tinyBenchmarks (Maia Polo et al., ICML 2024) is not one thing in this code. It is three, and
each can be used without the others.

| Part | What it is | Section |
|---|---|---|
| An IRT model of the items | fitted once from past systems | [IRT model](#irt-model-irtsettings-fit_irt-irt_for) |
| A way to choose items | k-means on the model's item parameters: a **selector** | [IRT anchors](#irt-anchors-irtanchors) |
| Two ways to estimate | predictions from the model: **estimators** | [IRT estimators](#irt-estimators-pirt-gpirt) |

The names used in the paper map to configs like this:

| In the paper | Selector | Estimator |
|---|---|---|
| IRT (anchor-weighted) | `anchor_points_irt` | `weighted_mean` |
| p-IRT | `anchor_points_irt` | `p_irt` |
| gp-IRT (the recommended one) | `anchor_points_irt` | `gp_irt` |
| random, with p-IRT or gp-IRT | `srs` | `p_irt` or `gp_irt` |
| not in the paper: the anchors alone | `anchor_points_irt` | `mean`, or `srs_mean` with `assume_srs` |

### IRT model: `IRTSettings`, `fit_irt`, `irt_for`

**What.** A multidimensional two-parameter logistic model of right and wrong answers:

```text
P(system answers item i correctly) = sigmoid( Σ_d ( a_id × θ_d − b_i ) )

a_i   discriminations of item i, one per dimension      b_i   difficulty of item i
θ     ability of the system, one value per dimension
```

`fit_irt(history, settings)` fits it to the full results of past systems, following the
authors' recipe:

1. draw `systems` history systems (default 300);
2. turn graded scores into right/wrong with a threshold chosen so that the share right matches
   the mean score;
3. hold out every fifth of those systems, fit on the rest for each candidate number of
   dimensions (2, 5, 10, 15), and measure how well each fit predicts the held-out systems;
4. keep the smallest dimension within 0.0025 of the best, and fit the final model on all.

`irt_for(history, settings)` is what selectors and estimators call: it fits once per history
and settings, keeps the model in memory, and stores it under `cache_dir` so that later runs
reuse it. A selector and an estimator given the same `irt:` settings share one fit.

**Why.** A fitted item is summarised by a few numbers, which makes items comparable (for
choosing a spread of them) and predictable (for estimating the score on items not run).

**How.** Settings, as written under `irt:` in a config:

| Setting | Default | Meaning |
|---|---|---|
| `dims` | `null` | number of ability dimensions; `null` chooses among `candidates` by validation |
| `candidates` | `[2, 5, 10, 15]` | dimensions tried when `dims` is `null` |
| `systems` | `300` | how many history systems to fit on, drawn at random; `null` uses all |
| `epochs`, `lr` | `2000`, `0.1` | py-irt optimisation settings |
| `seed` | `42` | seed of the fit and of the draw of systems |
| `cache_dir` | none | folder where fitted models are kept |
| `scope` | `task` | `task`: a model per task. `suite`: one model over all tasks of a [suite](#suites-suite-suiteplan-plan_suite-replay_suite) |

**How faithful it is.** Written from the authors' experiment code
(github.com/felipemaiapolo/efficbench).
[docs/tinybenchmarks_design.md](docs/tinybenchmarks_design.md) lists every difference.

- **The model is the authors', not py-irt's stock one.** tinyBenchmarks ran on the authors' fork
  of py-irt. py-irt 0.8's own `multidim_2pl` differs: it forces discriminations to be positive
  and gives each item a difficulty per dimension. We use py-irt's trainer, optimiser and
  settings, with the fork's model supplied as a py-irt model class (`models/_pyro_2pl.py`).
- **Two computations of the same fit, chosen from the data.** When every system has a score
  on every item, the model computes the likelihood from one matrix product, about 8 times
  faster. Otherwise it looks parameters up per observation, as the authors' code does. Tests
  check that the two give the same logits and the same fit.
- **Incomplete history is allowed.** Where some systems lack scores on some items, the fit, the
  choice of dimension and the gp-IRT constants use the observed cells only. Every item and
  every system needs at least one observed score. (BestRand and the score-based anchor points
  still need complete history.)
- **No balance weights.** The authors weight items so that each sub-task (an MMLU subject)
  counts equally. Here the target is the mean over items. A task can be given
  [item weights](#item-weights-itemframeweights), but the IRT pieces do not support them yet.

**Cost.** One fit of 2,000 epochs on 300 systems takes about 1 minute for 1,300 items and 6
minutes for 14,000 on a CPU; choosing the dimension needs five fits.

### IRT anchors: `IRTAnchors`

**What.** A selector, config kind `anchor_points_irt`. It represents each item by its fitted
parameters (a_i, b_i), runs k-means on those vectors (best of `trials` runs, 5 by default), and
takes the item nearest each centre. This is the selection step of tinyBenchmarks.

**What it returns.** The chosen items, and two things an estimator may use or ignore: each
anchor's weight (its cluster's share of the task) and the fitted model.

**Why.** Clustering on a handful of parameters per item is cheaper and less noisy than
clustering on hundreds of raw scores per item.

**How.** The selector fixes which items are run. What is computed from their scores is the
estimator's business:

```yaml
selectors: [{kind: anchor_points_irt, trials: 5, irt: {cache_dir: data/irt}}]
```

| Estimator after it | The estimate is | Uses the model at estimation |
|---|---|---|
| `{kind: mean}` | the plain mean of the anchors' scores | no |
| `{kind: srs_mean, assume_srs: true}` | the same, with a forced interval | no |
| `{kind: weighted_mean}` | the anchors' scores weighted by cluster shares | no |
| `{kind: p_irt}` or `{kind: gp_irt}` | scores plus predictions for the other items | yes |

### IRT estimators: `PIRT`, `GPIRT`

**What.** Two estimators that use the IRT model to predict a system's scores on the items it
was not run on. Both first fit the system's ability θ to its answers on the chosen items, by
maximum likelihood.

| Estimator | Kind | Estimate |
|---|---|---|
| p-IRT | `p_irt` | (n/N) × mean of the n scores + (1 − n/N) × the model's mean predicted score on the other N − n items |
| gp-IRT | `gp_irt` | λ × weighted mean of the n scores + (1 − λ) × p-IRT, with λ = b² / (v/(4n) + b²). b is the model's prediction error on held-out history systems and v the typical variance of a system's scores |

**They follow any selector.** With `anchor_points_irt` they use the model the anchors came
from. With any other selector (a random sample, BestRand, a fixed list) they fit the model from
the history themselves, with their own `irt:` settings. For gp-IRT the "weighted mean" is the
plain mean when the selection has no weights, and λ then uses v/n in place of v/(4n).

**What kind of estimator this is.** Model-based prediction: observed scores plus predictions,
with no correction term. It is accurate as far as the model is right, and biased where it is
not. It is not prediction-powered inference, which corrects predictions with a probability
sample; that comes with the next stage of this project.

**Which answers θ is fitted to: `ability`.**

| `ability` | θ is fitted to | Needs |
|---|---|---|
| `task` (default) | the system's n answers on this task | nothing more |
| `suite` | its answers on the chosen items of every task of a suite | a model with `scope: suite`, and a suite plan |

Together with the model's `scope`, this gives the three ways the authors use the model:

| Mode | `scope` (model) | `ability` (estimator) | The authors use it for |
|---|---|---|---|
| Per task | `task` | `task` | MMLU alone, AlpacaEval |
| Joint parameters, per-task ability | `suite` | `task` | one leaderboard task with the released package |
| Joint | `suite` | `suite` | the Open LLM Leaderboard (6 tasks) and HELM Lite in the paper |

```yaml
- name: tiny-gp-irt-joint
  selectors: [{kind: anchor_points_irt, irt: {scope: suite, cache_dir: data/irt}}]
  estimator: {kind: gp_irt, ability: suite}
```

In a joint fit the threshold for graded scores, the validation error and the score variance
are computed per task; the dimension is chosen on the validation error averaged over the tasks
with equal weight. Anchors are clustered inside each task, n per task. With `ability: suite`
one θ per system is fitted to all its answers, and the estimate is then formed task by task.
The joint mode gives θ more answers (600 for 6 tasks of 100), at the price that the new system
must be evaluated on every task of the suite and that one task's estimate depends on the others.

**Intervals.** None by default. `assume_srs: true` attaches the forced interval described under
anchor points, centred on the estimate and labelled `assumed`.

**Cost.** Fitting one system's ability takes a few milliseconds.

**On the cached data.** Studies are running; results will be in
`docs/tinybenchmarks_results.md`. The configs are `configs/replay_tinybenchmarks_small_tasks.yaml`
(per task, seven small tasks) and `configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml`
(the three modes on the six leaderboard tasks, at the paper's budgets).

### Replay: `replay`, `summarise`

**What.** `replay(method, targets, budgets, history=..., replications=1000)` pretends to
evaluate every target system many times. For each budget and replication it lets the method
choose items, looks up the targets' scores on them, and records the error of each estimate and
whether its interval contained the truth. `summarise` turns that into one row per budget.

A replay can be kept: `result.save(path)` writes every replication to one compressed file and
`ReplayResult.load(path)` reads it back. From a saved replay, `efficient_evals.evaluate.coverage`
rebuilds the interval a simple random sample would get, for any of the four interval types and
any confidence level, so one run answers questions about all of them.

Each target system is still estimated on its own, against its own true score. The summary is
the only place where systems are pooled, and what it pools is the errors: it describes how
well the method did across systems, not the score of any system.

**Why.** A method's accuracy can only be judged over many repetitions, and on systems whose
full results are known. Replay costs nothing, because every score is looked up.

**How.**

```python
import numpy as np
from efficient_evals import Method
from efficient_evals.data import simulate_irt
from efficient_evals.estimate import SRSMean
from efficient_evals.evaluate import format_summary, replay, summarise
from efficient_evals.select import SRS

scores = simulate_irt(200, 2000, seed=0).matrix          # or load_scores(cache, task, context)
method = Method("srs-exact", (SRS(),), SRSMean(interval="exact"))
result = replay(method, scores, budgets=[50, 200], replications=300, seed=0)
print(format_summary(summarise(result)))
```

| Column | Meaning |
|---|---|
| `bias`, `bias_se` | Mean error, and its Monte Carlo standard error |
| `mae`, `rmse` | Mean absolute error and root mean squared error |
| `mae_p95` | 95th percentile over replications of the mean absolute error across targets: how bad an unlucky selection is |
| `srs_rmse` | The RMSE that the mean of a simple random sample of the same size has in theory |
| `efficiency` | (`srs_rmse` / `rmse`)². Above 1 means the method beats simple random sampling at that budget |
| `tau`, `tau_se` | Kendall's tau between estimated and true scores across the target systems, averaged over replications: how well the method ranks systems. 1 means the same order as the truth |
| `coverage`, `coverage_se` | Share of intervals containing the truth |
| `coverage_p05` | 5th percentile over targets of each target's own coverage; it shows whether a few systems are badly served |
| `width` | Mean interval width |

A Monte Carlo standard error says how much a number would move if the replications were redone
with another seed, for the same target systems. It doesn't describe how the number would
change for other systems.

Each (budget, replication) has its own random stream derived from the seed, so a cell doesn't
change when other budgets or more replications are requested. `scripts/replay.py` runs this on
any cached task.

### Suites: `Suite`, `SuitePlan`, `plan_suite`, `replay_suite`

**What.** A `Suite` is several tasks scored on the same systems. Each task keeps its own frame
and score matrix; the suite records only that their rows are the same systems in the same order.
`Suite.of(name, {task: matrix})` restricts the matrices to the systems they share.

| Piece | What it does |
|---|---|
| `Suite` | Holds the tasks' matrices; `suite[task]`, `suite.frames`, `suite.truth()` (per task), `suite.subset(systems)` |
| `fit_irt_suite(suite, settings)` | One IRT model fitted to all tasks together; returns each task's part of it |
| `plan_suite(method, frames, n, history=suite)` | An ordinary `Plan` per task, wrapped in a `SuitePlan` |
| `SuitePlan.estimate(scores)` | `scores[task]` in, one `Result` per task out |
| `replay_suite(method, targets, budgets, history=...)` | `replay` on every task at once; one `ReplayResult` per task |

**Why.** Some methods learn from a system's answers on several tasks at once. tinyBenchmarks on
a leaderboard fits one ability vector per system from its anchors on all six tasks. A suite
makes that possible without changing anything else: selections, estimators and results keep
their one-task shape, and a method that does not learn across tasks behaves in a suite exactly
as it does task by task (`replay_suite` then returns what `replay` returns, number for number).

**Results stay per task.** A suite never produces a pooled score. `SuitePlan.estimate` returns a
dict of results keyed by task, and `replay_suite` measures each task against its own truth.

**How.**

```python
from efficient_evals import build_method, plan_suite
from efficient_evals.data import Suite, load_scores

tasks = ["arc_challenge", "gsm8k", "winogrande"]
history = Suite.of("leaderboard-v1", {t: load_scores(cache, t, {"harness": "open-llm-leaderboard-v1"}) for t in tasks})
method = build_method({
    "name": "tiny-joint",
    "selectors": [{"kind": "anchor_points_irt", "irt": {"scope": "suite"}}],
    "estimator": {"kind": "gp_irt", "ability": "suite"},
})
plan = plan_suite(method, history.frames, 100, history=history)
plan.item_ids                      # {task: the 100 items to run on that task}
results = plan.estimate(scores)    # scores[task]: the new system's scores on those items
results["gsm8k"].estimate          # one estimate per task
```

`plan_suite` accepts a subset of the suite's tasks for methods that do not share an ability, so
a user who wants one benchmark estimated can still use a model fitted over the whole suite
(`scope: suite`, `ability: task`). With `ability: suite` the system must be run on every task
planned.

### End to end

```python
import numpy as np
from efficient_evals import Method
from efficient_evals.data import ResultCache, load_scores, split_systems
from efficient_evals.estimate import SRSMean
from efficient_evals.select import SRS

cache = ResultCache("data/cache")
task = "mmlu_pro"
context = {"harness": "open-llm-leaderboard-v2", "score": "correctness"}

scores = load_scores(cache, task, context)             # 4,445 systems x 12,032 items
split = split_systems(scores.systems, targets=0.3, seed=0)
history = scores.subset(systems=split.history)         # what a method may learn from; SRS ignores it

method = Method("srs", (SRS(),), SRSMean(interval="exact"))
plan = method.plan(scores.frame, 200, history=history, rng=np.random.default_rng(0))

target = split.targets[0]                              # a system we pretend is new
y = cache.get_or_run(task, target, plan.item_ids, None, context).scores
result = plan.estimate(y)

truth = scores.truth()[scores.rows([target])[0]]
low, high = result.interval
print(f"estimate {result.estimate:.3f} [{low:.3f}, {high:.3f}] ({result.interval_kind}); truth {truth:.3f}")
```

On a live system the only change is the fourth argument of `get_or_run`: a function that runs
the missing items. The Inspect adapter will supply it.

### Methods from a config: `build_method`

**What.** `build_method(config)` builds a `Method` from a dict, as loaded from YAML:

```yaml
name: my-fixed-subset
selectors:
  - {kind: ids, ids: ["12", "40", "41"]}
estimator: {kind: mean}
```

**Why.** Studies compare many methods at many sizes. Naming them in a config keeps a study
reproducible and keeps the method list out of the code. New kinds are registered with
`registry.register_selector` and `registry.register_estimator`.

### Studies from a config: `StudyConfig`, `run_study`

**What.** One YAML file describes a whole replay study. `load_study(path)` validates it and
`run_study(config)` runs it; `scripts/replay.py` does both.

```yaml
cache_dir: data/cache
tasks:
  - {task: gsm8k, context: {harness: open-llm-leaderboard-v1}}
split: {kind: random, targets: 0.3, seed: 0, max_targets: 400}
budgets: [50, 200, 500]
replications: 1000
level: 0.95
seed: 0
methods:
  - name: srs-t
    selectors: [{kind: srs}]
    estimator: {kind: srs_mean, interval: t}
  - name: srs-exact
    selectors: [{kind: srs}]
    estimator: {kind: srs_mean, interval: exact}
output: reports/replay_example.csv
```

| Key | Meaning |
|---|---|
| `tasks` | Cached tasks, each replayed on its own. `context` may be partial, as long as it picks out one cached version. A task may add [`item_weights`](#item-weights-itemframeweights) |
| `suites` | Groups of cached tasks replayed together: `name`, `tasks` (names or full entries) and a `context` shared by them. Needed by methods with `scope: suite` or `ability: suite`; any method can run in one |
| `split` | `kind` (`random`, `chronological`, `top_score`), `targets` (a share or a count), `seed`, `max_targets` |
| `budgets` | Items to evaluate per system. Whole numbers are counts; numbers with a decimal point are shares of the task (`0.05` is 5%) |
| `replications`, `level`, `seed` | Repetitions per budget, confidence level, random seed |
| `methods` | Each as in [Methods from a config](#methods-from-a-config-build_method). The interval is an option of the estimator. A method may add `replications` to use its own number |
| `output` | Optional CSV with one row per task, method and budget (and a `suite` column, empty for a task on its own) |
| `save_replications` | Optional folder that receives every replication: one file per task and method, plus `index.json` with the config |

**Why.** Every choice that affects a number is in one file, so a config plus the cache
reproduces a result exactly, and changing the interval or the budgets is a one-line edit. A
misspelt key or an unknown interval is rejected before anything runs.

A suite is replayed on the systems that have results on all of its tasks, so every method in
it is compared on the same target systems. Budgets are items per task and must be counts. The
output still has one row per task: a study never reports a figure pooled over tasks.

```yaml
suites:
  - name: leaderboard-v1
    context: {harness: open-llm-leaderboard-v1}
    tasks: [mmlu, arc_challenge, hellaswag, winogrande, gsm8k, truthfulqa]
budgets: [10, 30, 60, 100]
```

A method that can't handle a task (the `exact` interval on graded scores) and a budget larger
than a task are left out, with the reason reported. Live runs through Inspect will be driven by
the same kind of file.

### Simulated data: `simulate_irt`

**What.** `simulate_irt(n_systems, n_items, dims=1, seed=0, clusters=0)` generates binary
scores from an item response model, and returns the matrix with the abilities, item parameters
and success probabilities that produced it.

**Why.** On real data we know each system's true score but not why items behave as they do. On
simulated data we know everything, so we can check that an estimator is unbiased, that an
interval covers as often as it claims, and that a model recovers the parameters. The tests
also run on it, so they need no downloaded data.

### What is not here yet

| Piece | Status |
|---|---|
| Results of the tinyBenchmarks studies (per task, and the three modes on the leaderboard suite) | running |
| Estimators that correct predictions with a random sample (prediction-powered inference) | next stage |
| Active and adaptive selection (active inference, adaptive testing) | the stage after |
| Item weights in the tinyBenchmarks methods, BestRand and anchor points | the abstraction is in; these methods have not opted in yet |
| Stratified sampling by sub-task (the natural design under balance weights) | deferred until the stages above are done; item weights stay off by default |
| Full study harness: config-driven runs, results tables, plots | alongside the methods |
| Inspect adapter (the runner for live systems) | planned |
| Estimator for mixed selections, giving intervals to the history-based methods | later, with prediction-powered inference |

[docs/methods.md](docs/methods.md) explains how all the pieces interact and how to add a
selector or an estimator of your own.

## Layout

```text
src/efficient_evals/
  data/       # result cache; item frame, item weights, score matrix, suite, splits, simulated data
  select/     # parts, selections, the selector interface; SRS, BestRand, anchor points (three kinds), ...
  estimate/   # results, the estimator interface; Mean, SRSMean, WeightedMean, PIRT, GPIRT, intervals
  method.py   # Method (selectors + estimator) and Plan
  suite.py    # SuitePlan and plan_suite: a plan per task of a suite, estimated together
  registry.py # build a method from a config dict
  models/     # IRT: fitting through py-irt (one task or a suite), ability of a new system
  evaluate/   # replay and its summary; studies driven by a YAML config; coverage from saved replays
  adapters/   # framework integrations; Inspect imports belong here
configs/      # cache_imports.yaml: what goes into the cache; replay_*.yaml: replay studies
reports/      # summary tables written by studies; bestrand_coverage/index.html, a full report
scripts/      # fetch_*.py, build_cache.py, replay.py, report_bestrand_coverage.py, check_bestrand_reference.py, ...
tests/        # automated tests
docs/         # methods.md: how the code fits together and how to extend it; results and design notes per method
data/         # local datasets and cache, excluded from git
```

Ruff checks that Inspect imports stay inside `adapters/`.

## Development

```sh
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync mypy
uv run --no-sync pytest -m "not sim"
```

Slow statistical tests use the `sim` marker and can be run with
`uv run --no-sync pytest -m sim` (about 20 seconds today).

With the environment activated, you can also run `ruff`, `mypy`, and `pytest`
directly (no uv required). `uv run --no-sync` uses the installed environment
without changing its dependencies.

Licence: Apache-2.0.
