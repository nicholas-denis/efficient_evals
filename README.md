# efficient-evals

Efficient benchmark evaluation through item subsetting and statistical inference.
Requires Python 3.12 or newer; `.python-version` selects 3.12 for local development.

**Status.** Working today: dataset download and conversion; the result cache; the core
interfaces (item frame, score matrix, splits, selections, estimators, methods, suites of
tasks); five ways of choosing items (simple random sampling, BestRand, two kinds of anchor
points, IRT anchors); five estimators (plain mean, random-sample mean with four intervals,
anchor-weighted mean, p-IRT, gp-IRT), each of which can be given a forced interval; seven
predictors, and estimators that combine their predictions with a sample (difference
estimator, PPI with and without lambda, GREG, cross-fitted versions), for a random sample, a
seed chosen by another method, or both together; and replay
of any selector with any compatible estimator on cached results, driven by one YAML file. A
first [report](reports/bestrand_coverage/index.html) is built from saved replications; the
report of the history experiment, `reports/analysis.html`, is built by
`scripts/build_analysis.py` from whatever has finished. 
What its results say is in [docs/history_experiment_results.md](docs/history_experiment_results.md).
How well each method ranks the models is in [docs/ranking_results.md](docs/ranking_results.md)
(page: `reports/ranking.html`, built by `scripts/build_ranking.py`).
[docs/tutorial.md](docs/tutorial.md) follows one study through the code step by step. The
[Wiki](#wiki) explains each piece, and [docs/methods.md](docs/methods.md) explains how they fit
together. Models can be run on benchmarks through Inspect, with every score cached so that
nothing is ever called twice (see
[Running models on benchmarks](#running-models-on-benchmarks-runconfig-run_evaluations-inspectbackend)).

## Quickstart

Six steps: set up the environment, download the datasets, build the result cache, look up
a result, replay a method, run a model. Run every command from the repository root.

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
`inspect` (Inspect AI, Inspect Evals and the OpenAI-compatible client, for running models). For
example, `uv pip install -e ".[dev,irt]"` adds IRT fitting and `".[dev,irt,inspect]"` everything.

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

### 6. Run a model on a benchmark

```sh
uv pip install -e ".[dev,inspect]"
cp .env.example .env        # then put your API key and the endpoint address in .env
uv run --no-sync python scripts/run.py configs/run_example.yaml --dry-run
uv run --no-sync python scripts/run.py configs/run_example.yaml
```

The config names the models and the benchmarks, and optionally a method that chooses which
items to run. Scores already in the cache are used; only missing items are sent to the model,
through Inspect, and each new score is stored. The dry run shows how many calls would be made
without making any, and running the same config twice makes no calls the second time.
[Running models on benchmarks](#running-models-on-benchmarks-runconfig-run_evaluations-inspectbackend)
explains the config, the benchmark definitions and how history is used.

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
| Code | `run_evaluations` (`scripts/run.py`), built on `Method.plan` and `Plan.estimate` | `replay`, `replay_suite`, `run_study` (`scripts/replay.py`) |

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

### Focusing the history: `Focus`

**What.** Three methods work on a subset of the history systems, and by default the subset is
spread evenly over the whole history:

| Method | What it draws | Default |
|---|---|---|
| IRT fit (so IRT anchors, p-IRT, gp-IRT) | `systems` (300), once per fit | at random, evenly |
| Anchor points (both kinds) | `sources` (10 or 300), for every selection | at random, evenly |
| BestRand | `probes` (5) | evenly spaced over the range of scores |

A `focus` makes each of them lean towards one part of the history's ranking:

```yaml
focus: {at: 0.95, width: 0.15, floor: 0.1}
```

| Key | Meaning |
|---|---|
| `at` | Where the system to be evaluated is expected, as a percentile of the history's scores on that benchmark: 0 is the weakest history system, 1.0 the strongest (or anything above it) |
| `width` | How far from `at` the extra weight reaches (default 0.15) |
| `floor` | The weight every system keeps, relative to 1 at `at` (default 0.1). No system is ever excluded |

A history system at percentile r gets the weight `floor + (1 − floor) × exp(−½ ((r − at) / width)²)`.

**Why.** A history system far weaker than the one being evaluated says little about the
questions that system might miss. When you know roughly where a new model sits (a new frontier
model is at the top), the systems near it are the relevant ones. The floor is there because a
model fitted only to systems of the same strength cannot tell which questions separate strong
from weak.

**How.** `focus` is an option of the IRT settings, of both anchor-point selectors and of
BestRand. It is off unless given, and without it every draw is exactly what it was before.

```yaml
selectors: [{kind: anchor_points_irt, irt: {systems: 300, focus: {at: 1.0}}}]
selectors: [{kind: anchor_points_score_vector, sources: 300, focus: {at: 1.0}}]
selectors: [{kind: bestrand, probes: 5, focus: {at: 1.0}}]
```

- The ranking is by each history system's full score on the benchmark (for a suite: its mean
  over the suite's tasks).
- For BestRand the focus replaces `probe_choice`: the probes are spaced so that each stands for
  an equal share of the weight.
- In a [mixed history](#running-models-on-benchmarks-runconfig-run_evaluations-inspectbackend)
  the models run under the benchmark's own definition are always included; the focus applies to
  the others.
- In a study with the `top_score` split every target is above the history, so `at: 1.0`. In a
  live run `at` is your estimate of where the new model sits.

**Not measured yet.** Whether a focused draw beats an even one, or simply using every history
system, is experiment 2 in [docs/planned_experiments.md](docs/planned_experiments.md).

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
`estimator: {kind: srs_mean, interval: t}` in a config. Four intervals are offered. `interval`
(or `intervals`) takes one name, a list of names, or nothing: one name computes that interval
only; a list computes each, the first being the result's main interval and all of them in
`Result.intervals`; left out, every interval that applies is computed, `t` first (`exact`
and `wilson` are left out for scores that are not right/wrong).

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
| `focus` | none | draw the `systems` mostly from one part of the history's ranking; see [Focusing the history](#focusing-the-history-focus) |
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

**On the cached data.** On seven small tasks with one model per task, the IRT estimators roughly
halve the error of simple random sampling (median efficiency 2.7 at n = 100), and they do so
on a plain random sample as well as on the IRT anchors: the gain comes from the estimator, not
from the selection. The anchors with a plain mean are biased and no better than a random sample
from n = 100. The forced intervals of the IRT estimators cover 99.8%, far too wide. See
[docs/tinybenchmarks_results.md](docs/tinybenchmarks_results.md) for error, efficiency, coverage
and interval width by method and budget. When the targets are the top 30% of systems and the
methods learn from the rest (the `top_score` split), the IRT estimators keep about half of
that gain (median efficiency 1.4 to 1.5 at n = 100): the model scores systems better than
any it has seen about a point too low, and that bias does not shrink with more items, so
p-IRT falls below a plain random sample at n = 500 while gp-IRT stays above it on every
task. A random sample and BestRand are unaffected. On the six leaderboard tasks replayed together
(`configs/replay_tinybenchmarks_leaderboard_v1_suite.yaml`), fitting one ability per system
from its answers on all six tasks roughly doubles the efficiency at 30 and 60 items per task
(6.8 and 4.8 against 3.2 and 3.6 for a model per task) and makes no difference at 100; joint
item parameters without the pooled ability do not help. The same note has those results.

### Predictors: item mean, difficulty curve, IRT, factor model, score-vector regressions, selected sources

**What.** A predictor gives a system's expected score on *every item* of a benchmark, from the
history and, optionally, the system's scores on a few items.

```text
Predictor.fit(frame, history)                -> FittedPredictor     once per history
FittedPredictor.predict(positions, scores, known=None)
                                             -> predictions [system, N items], each in [0, 1]
FittedPredictor.adaptive                     -> does it use the system's own scores?
```

**It is not an estimator.** It does not say what the system scores on the benchmark, and it has
no interval. p-IRT and gp-IRT are estimators: rules that turn the IRT predictor's output into a
benchmark score. Predictors exist so that any of them can feed the estimators that correct
predictions with a sample (PPI and its relatives), which are the next stage.

| Predictor | Config kind | From the history | Fitted to the system |
|---|---|---|---|
| `ItemMean` | `item_mean` | each item's mean score | nothing: the same predictions for every system |
| `DifficultyCurve` | `difficulty_curve` | how easy each item was (the log-odds of its mean score) | two numbers: a level and a slope on item easiness |
| `IRTPredictor` | `irt` | item parameters of the IRT model | its ability |
| `FactorModel` | `factor_model` | a vector per item and per system, P = sigmoid(u·v) (Wu, Nair and Candes, 2026) | its vector, from a prior and its answers |
| `ScoreVectorRegression` | `score_vector_regression` | each item described by the history systems' scores on it | a ridge regression of its observed scores on those vectors (Zhang, Dorner and Hardt, 2025) |
| `LogisticScoreVectorRegression` | `logistic_score_vector_regression` | the same vectors | a logistic regression with an `l2`, `l1` (lasso) or `elastic_net` penalty, its strength chosen by cross-validation |
| `SelectedSources` | `selected_sources` | the same vectors, on every benchmark of a suite | which history systems predict this system, selected by a lasso on its results on *other* benchmarks |

**Learning across benchmarks: `SelectedSources`.** A model fitted on "history systems' scores on
the item" is not tied to a benchmark: it can predict any item for which those scores exist.
`SelectedSources` uses that. Given a system's results on other benchmarks (`known`), it selects
the few history systems that predict it (a lasso, with the strength chosen by leaving each
known benchmark out in turn, and each choice checked for stability over random halves of the
items), fits a model on them, and predicts a benchmark the system has not been run on at all.
Those predictions are fixed before any item of the new benchmark is run, which is what an
unbiased correction by a random sample needs. It needs a history that is a task of a
[suite](#suites-suite-suiteplan-plan_suite-replay_suite).

```python
predictor = build_predictor({"kind": "selected_sources"})
fitted = predictor.fit(suite["gsm8k"].frame, history=suite["gsm8k"])
known = {"arc_challenge": (positions_arc, scores_arc), "mmlu": (positions_mmlu, scores_mmlu)}
predictions = fitted.predict([], empty, known=known)     # nothing run on gsm8k yet
fitted.select([], empty, known=known).names(0)           # the history systems kept, with frequencies
```

**How.**

```python
from efficient_evals import build_predictor
from efficient_evals.predict import imputed_score

predictor = build_predictor({"kind": "factor_model", "rank": 16})
fitted = predictor.fit(frame, history=history)
predictions = fitted.predict(positions, scores)        # [system, N]
imputed_score(predictions, positions, scores)          # observed scores kept, the rest predicted
```

`positions` are the items the system has been run on, as positions in the frame, and `scores`
its scores on them. The predictions cover every item, the observed ones included (there the
prediction is the model's fitted value, not the observed score). With the IRT predictor,
`imputed_score` is exactly the p-IRT estimate.

**Things to know.**

- Predictors that draw history systems take the same [`focus`](#focusing-the-history-focus)
  option as the selectors.
- The ridge penalty of the score-vector regression (`alpha`, 10 in the paper) matters: with
  about as many history systems as observed items, a small penalty predicts single items worse
  than the plain item mean. Raise `alpha` or lower `sources`. The logistic version chooses it
  by cross-validation.
- Selecting history systems from one benchmark's sample alone is hard: with 30 to 120 observed
  items the lasso was the weakest predictor on simulated data. Selection pays when it can
  learn from the system's results on other benchmarks.
- The difficulty curve, with two numbers per system, was close to the best predictors on
  simulated data. It is the baseline any richer predictor has to beat.
- The factor model needs PyTorch (the `irt` extra). Its fit is kept per history.
- Right/wrong scores limit every predictor: an answer's own coin-flip noise cannot be predicted.

[docs/predictor_plan.md](docs/predictor_plan.md) has the first measurements (simulated data
only), further predictors worth adding, and how predictors relate to GREG-type estimators.

### Estimators that use predictions: `PredictionPowered`, `PlugIn`

**What.** An estimator that combines a system's scores on the chosen items with a
predictor's predictions for every item. You choose three things, and the setup decides which
estimator that is:

1. how the items are chosen: a random sample, a seed chosen by another method (BestRand,
   anchors, a fixed list), or a seed plus a random sample of what the seed left;
2. a predictor (see the section above);
3. for a predictor that uses the system's own answers, which answers it is fitted on.

| The predictor's fit for this system uses | A random part is present | A seed only |
|---|---|---|
| none of the answers being corrected | `difference` | `classic_ppi` |
| the observed answers | `greg` | `cross_ppi` |
| the observed answers, cross-fitted | `cross_fitted_difference` | `cross_ppi` |

```yaml
methods:
  - name: bestrand-plus-random-irt
    selectors:
      - {kind: bestrand, share: 0.6}    # the seed: taken with certainty
      - {kind: srs, share: 0.4}         # a random sample of what the seed left
    predictor: {kind: irt}
    estimator:
      kind: prediction_powered   # or ppi; works out which estimator the setup is
      predictor_fit: seed        # observed | seed | cross_fit
      lambda: 1                  # 1 | estimate | a number
      intervals: [t, z]          # one name, a list, or left out for all that apply
```

| Option | Meaning |
|---|---|
| `predictor_fit: observed` | the predictor is fitted on every observed answer. With a random part this is GREG: weighted least squares of the scores on (1, prediction), calibrated to the number of items and the total of the predictions |
| `predictor_fit: seed` | fitted on the seed answers only; the random part corrects predictions that do not depend on it. Exactly unbiased. Needs a seed and a random part |
| `predictor_fit: cross_fit` | the answers being corrected are cut into `folds`; each is predicted by a fit that did not see it |
| `lambda` | the coefficient on the predictions. 1 is the estimator itself, 0 the plain mean, `estimate` chooses it from the data (PPI++). Not for GREG, which fits its own slope |
| `intervals` | `t`, `z`, and for classic PPI `ppi_paper` |

Left out, `predictor_fit` is `observed`, with two exceptions. A predictor that fits many
numbers per system for the answers observed (fewer than 20 answers per fitted number: the
score-vector regressions always, the factor model below 320 answers, IRT below 20 answers per
ability dimension) is cross-fitted. And with a seed only, a predictor fitted on the answers
is always cross-fitted. `predictor_fit` is ignored for a predictor that uses none of the
system's answers (the item mean; selected sources fitted on other benchmarks).

`Results.details["resolved"]` and the `estimator` column of a study say which estimator was
used. The names in the table can also be written as the `kind`; the setup must then be that
estimator, or the config is refused with an explanation. `ppi_plus_plus` is `ppi` with
`lambda: estimate`.

**The formulas,** with C the seed (c items), R the other N - c items, s the random sample of r
items from R, f the prediction and e = y - f:

```
difference    ( sum_C y + (N - c) * (mean_R f + mean_s e) ) / N
              variance ((N - c) / N)^2 * (1 - r / (N - c)) * var_s(e) / r
with lambda   mean_R f + mean_s e  becomes  mean_s y + lambda * (mean_R f - mean_s f)
classic_ppi   mean_U f + mean_C e,  variance (1 - c / N) * var_C(e) / c
greg          the fitted line of y on f, averaged over all N items
```

The seed's scores enter exactly, so only the random part contributes variance. The full
derivations are in [docs/estimator_plan.md](docs/estimator_plan.md).

**What the intervals rest on.**

| Estimator | Interval kind | Why |
|---|---|---|
| `difference`, fixed lambda | `design`, exact | the predictions do not depend on the random sample |
| `difference` with `lambda: estimate`, `greg`, `cross_fitted_difference` | `design`, approximate | something is fitted on the random sample |
| `classic_ppi`, `cross_ppi` | `assumed` | right only if the seed items are exchangeable with the others |

`ppi_paper` is the interval of the PPI papers. Its target is the mean of the distribution the
items come from, not this benchmark's mean, so for our target it is wider than needed: in
simulation it covered 96% to 99.5% where the `t` interval covered 95%.

**`PlugIn`** (`kind: plug_in`) is the observed scores plus the predictions for every other
item, for any predictor and any selection. No interval. With the IRT predictor it is p-IRT.

**First simulation** (240 simulated systems of which 40 are targets, 400 items, 100
replications; not a result on real data). The two GREG rows marked "forced" were run with
`predictor_fit: observed` against the default, to show why the default is what it is:

| Setup | n | Bias | MAE | Efficiency | Coverage (t) | Width |
|---|---|---|---|---|---|---|
| Random sample, mean | 200 | -0.000 | 0.0188 | 0.99 | 94.7% | 0.092 |
| Random sample, difference, item mean | 200 | -0.001 | 0.0175 | 1.14 | 94.7% | 0.086 |
| Random sample, GREG, difficulty curve | 200 | -0.001 | 0.0176 | 1.14 | 94.6% | 0.086 |
| Random sample, GREG forced, factor model (16 numbers per system) | 60 | +0.002 | 0.0478 | 0.86 | 83.8% | 0.172 |
| Random sample, GREG forced, score-vector regression | 200 | +0.003 | 0.0240 | 0.61 | 45.3% | 0.036 |
| Random sample, cross-fitted, score-vector regression | 200 | -0.000 | 0.0198 | 0.88 | 95.0% | 0.099 |
| BestRand seed only, classic PPI, item mean | 200 | -0.000 | 0.0174 | 1.17 | 95.2% | 0.086 |
| BestRand seed + random sample (half each), mean | 200 | +0.001 | 0.0229 | 0.66 | 94.9% | 0.114 |

Three things to take from it. GREG's interval fails when the predictor fits many numbers per
system, which is why those setups are cross-fitted by default. A good interval does not make
a predictor useful: the cross-fitted score-vector regression is honest and less accurate than
a plain random sample here. And a seed plus a random sample pays for its interval: with half
the budget in the seed, the random part is half as large, and efficiency against a random
sample of the full budget falls to about 0.66 unless the predictions make up for it.

**Things to know.**

- A seed plus a random sample needs `share` on every selector (they sum to 1). A budget of 100
  with shares 0.6 and 0.4 gives 60 and 40 items. Or give the random part a size of its own:
  `selectors: [{kind: bestrand}, {kind: srs, n: 50}]` takes the budget for the seed and adds
  50 random items, whatever the budget. A study then compares the method with a simple
  random sample of the total (the `n_used` column), not of the budget.
- A random sample can be the seed: `{kind: srs, as_seed: true}` followed by a second random
  sample. The predictor is fitted on the first and corrected on the second.
- `selected_sources` needs the system's results on other benchmarks. A study of a suite
  (`suites:` in the config) hands them over: for each task, every target's full results on
  the other tasks. In code, `Plan.estimate(y, known=...)` and
  `SuitePlan.estimate_many(scores, known=...)` take them. A single-task replay and a run
  (`scripts/run.py`) do not pass them on yet.
- The estimate itself is not clipped to [0, 1]; the interval is clipped to the range the truth
  can lie in given the seed's scores.
- Frames with item weights are refused.
- A run (`scripts/run.py`) writes the main interval as before, plus the columns `interval` (its
  name), `intervals` (every interval, as JSON) and `estimator` (what the setup resolved to).

### The report of the history experiment: `scripts/build_analysis.py`

**What.** One self-contained HTML page of the results of the history experiment (the four
studies `configs/replay_models_run_here_<arm>.yaml`; see
[docs/planned_experiments.md](docs/planned_experiments.md)):

```bash
uv run --no-sync python scripts/build_analysis.py            # writes reports/analysis.html
uv run --no-sync python scripts/build_analysis.py --demo --out /tmp/demo.html
```

It reads each arm's summary CSV, and for an arm that is still running the methods saved so
far, so it can be built at any time; the page says which parts are complete. The file needs
no network and no other file.

| Section | Content |
|---|---|
| 1 | What was run, what has finished, how to read the four measures |
| 2 | The ways of choosing items with the plain mean: error with error bars, efficiency, and the coverage or width of the t, z, exact and Wilson intervals |
| 3 | For one selector: every predictor and estimator, by efficiency, MAE, coverage, width or bias |
| 4 | Every method in a table sorted by clicking a column, with filters, and efficiency plotted against coverage |
| 5 | The four histories side by side, method by method |
| 6 | A seed alone against a seed plus 50 random items |

At the top of the page: the benchmark, the history, the interval (t, z, exact, Wilson) and
the theme. The interval choice sets which interval's coverage and width sections 3 to 6 show;
error, efficiency and bias do not depend on it. A method that has no such interval shows no
dot. A link can open a given view: `analysis.html#interval=wilson&selector=bestrand&measure=coverage`.

`--demo` fills the page with made-up numbers for every arm and method, to test the page
itself. Such a page carries a banner on every screen. Never present it as results.

**Why.** The four measures only mean something together and side by side across methods;
a page built by one command from whatever has finished keeps the results and their
presentation from drifting apart.

### Ranking the models: `scripts/build_ranking.py`

**What.** For every method of one arm of the history experiment (default: own), how well its
estimates put the target models in their true order:

```bash
uv run --no-sync python scripts/build_ranking.py                 # own arm -> reports/ranking.html
uv run --no-sync python scripts/build_ranking.py --arm mixed --out reports/ranking_mixed.html
```

In each split the 10 target models are scored on the same items in every replication, so a
replication gives one estimated ranking of 10 models; their scores on the full benchmark give
the true ranking. The script reads the saved replications (`data/replays/models_run_here_<arm>/`)
and the arm's summary CSV, and writes:

| File | Content |
|---|---|
| `reports/ranking_<arm>.csv` | one row per method, benchmark and budget: Kendall's tau without near-ties (pairs under 0.005 apart dropped, tied estimates counted half), tau-b, Spearman's rho, top-1, top 3, regret, rank shift, the gap told apart 90% of the time, ranking efficiency, efficiency for a difference, and the efficiency for the score from the main summary; 95% intervals from resampling the splits |
| `reports/ranking_<arm>_gaps.csv` | share of pairs in the right order, by true gap |
| `reports/ranking_<arm>_models.csv` | each model's mean distance from its true rank |
| `reports/ranking.html` | the page: every method at the same number of items, the measure against items, pairs by gap, score accuracy against ranking accuracy, which models get misplaced, and a sortable table |

What the results say is in [docs/ranking_results.md](docs/ranking_results.md).

**Why.** Estimating a score and ordering models are different aims: a method can estimate a
score badly and order models well, or the reverse. Ranking needs only point estimates, so
every method is compared, including those with no interval.

### Replaying predictors: `replay_predictors`, `scripts/replay_predictors.py`

**What.** A replay of the predictors alone, with no estimator: how good are the predictions?
For each task, predictor and number n of observed items, the target systems' scores on n
random items are shown to the predictor, together with their full results on the other tasks
(for a predictor that learns across benchmarks), and the predictions for the items that were
not shown are compared with the scores.

```bash
uv run --no-sync python scripts/replay_predictors.py configs/predictors_leaderboard_suite.yaml
```

| Column | Meaning |
|---|---|
| `brier` | mean squared difference between prediction and score on the unseen items |
| `log_loss` | the logarithmic score there |
| `score_mae`, `score_bias` | error of the benchmark score the predictions imply, keeping the observed scores (the plug-in estimate) |
| `mean_mae` | the same error for the plain mean of the n observed items |
| `selected`, `stable` | for `selected_sources`: history systems kept per target, and the share of them kept in every resample |

**How.** The config gives `suite` (cached tasks, replayed on the systems they share and
divided by `split`) or `benchmarks` (benchmarks run here: every model with full results on all
of them is held out in turn, the others are the history), `budgets` (0 shows nothing of the
task), `replications` and a list of `predictors`. `hold_out` limits which tasks are predicted.

**Why.** An estimator can hide a bad predictor (the correction does the work) or be blamed for
one. This looks at the predictions directly, including what a predictor can say before a
single item of the benchmark is run.

### Replay: `replay`, `summarise`

**What.** `replay(method, targets, budgets, history=..., replications=1000)` pretends to
evaluate every target system many times. For each budget and replication it lets the method
choose items, looks up the targets' scores on them, and records the error of each estimate and
whether its interval contained the truth. `summarise` turns that into one row per budget;
with `every_interval=True`, one row per budget and interval when the estimator computed
several. A study's CSV is written that way, with the columns `interval`, `interval_kind` and
`estimator` (which estimator a prediction-powered method resolved to).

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
the missing items. `scripts/run.py` does all of this from a config, with Inspect running the
missing items; see
[Running models on benchmarks](#running-models-on-benchmarks-runconfig-run_evaluations-inspectbackend).

### Methods from a config: `build_method`

**What.** `build_method(config)` builds a `Method` from a dict, as loaded from YAML:

```yaml
name: my-fixed-subset
selectors:
  - {kind: ids, ids: ["12", "40", "41"]}
estimator: {kind: mean}
```

Two optional keys. `predictor: {kind: ...}` names the predictor of an estimator that uses
one. `share` on each selector divides a budget between several selectors:

```yaml
name: seed-plus-random
selectors:
  - {kind: bestrand, share: 0.6}
  - {kind: srs, share: 0.4}
predictor: {kind: difficulty_curve}
estimator: {kind: prediction_powered}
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
| `benchmarks`, `definitions`, `history_strict` | Benchmarks that were run here through Inspect, by name from the definitions file. The targets are the models with full results under the benchmark's own definition. With `history_strict: false` the history is the benchmark's borrowed history and every such model is a target; with `true` those models are split into history and targets |
| `leave_one_out`, `history_mix` | For `benchmarks`. `leave_one_out: true` makes each model with full results the target in turn, with a history built without it: the other models run here (`history_strict: true`), the borrowed history (`false`), or both stacked (`history_mix: true`). The summary pools the held-out models |
| `own_split`, `pool_benchmarks`, `exclude_models` | For `benchmarks`. `own_split: {targets: 10, splits: 10, seed: 0}` draws 10 of the models run here as targets, ten times; the others are history if the arm uses them (`history_strict: true`: they alone; `history_mix: true`: stacked with the borrowed history; both false: left out). Every split draws its own items, and the rows summarise all splits together. `pool_benchmarks` keeps only the models with full results on all the benchmarks named, so that several benchmarks are studied on the same models; `exclude_models` leaves models out by `provider/model` |
| `split` | `kind` (`random`, `chronological`, `top_score`), `targets` (a share or a count), `seed`, `max_targets` |
| `budgets` | Items to evaluate per system. Whole numbers are counts; numbers with a decimal point are shares of the task (`0.05` is 5%) |
| `replications`, `level`, `seed` | Repetitions per budget, confidence level, random seed |
| `methods` | Each as in [Methods from a config](#methods-from-a-config-build_method). The interval is an option of the estimator. A method may add `replications` to use its own number |
| `output` | Optional CSV with one row per task, method and budget (and a `suite` column, empty for a task on its own) |
| `save_replications` | Optional folder that receives every replication: one file per task and method, plus `index.json` with the config |

A method entry may carry `replications` and `budgets` of its own, which override the study's
for that method: slow methods get fewer replications, and a random sample can be run at the
total number of items another method uses.

The output has one row per task, method and budget, and one per interval when a method
computes several. Besides the accuracy columns it has `interval` and `interval_kind` (which
interval the row's coverage and width are for, and what it rests on), `n_used` (the items
actually evaluated, which is what efficiency is computed against) and `estimator` (what a
prediction-powered method resolved to).

**Stopping and resuming.** With `save_replications` set, each method's result is saved as soon
as it finishes on a task, and each IRT fit as soon as it is made (`irt.cache_dir`). Running
the same command again reloads what is saved and computes the rest. A saved result is reused
only if everything that determines its numbers is unchanged: the method, the data, the
split, the budgets, the replications and the seed.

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

**Summarising a study: four measures, always together.** `scripts/summarize_study.py` reads a
study's CSV and prints, for every method and budget, the median over tasks (with the lowest and
highest task) of:

| Measure | Question it answers |
|---|---|
| MAE | How far off is the estimate, in score points? |
| Efficiency | Is it more accurate than a simple random sample of the same size? |
| Coverage | Do the 95% intervals contain the truth 95% of the time? |
| Width | How wide are those intervals? |

```sh
uv run --no-sync python scripts/summarize_study.py reports/tinybenchmarks_small_tasks.csv
uv run --no-sync python scripts/summarize_study.py reports/tinybenchmarks_small_tasks.csv --by-task
```

No one of them is enough. A method beats simple random sampling only if its efficiency is above
1 *and* its interval is honest (coverage near the stated level) *and* no wider than it needs to
be: an interval that covers 99.8% at the width of a random sample's is wasting the accuracy
the method gained. Results notes report all four. The medians over tasks are for comparing
methods; `--by-task` gives the per-task numbers, which are what the CSV holds.

A method that can't handle a task (the `exact` interval on graded scores) and a budget larger
than a task are left out, with the reason reported. Running models through Inspect is driven by
a config of the same kind; see
[Running models on benchmarks](#running-models-on-benchmarks-runconfig-run_evaluations-inspectbackend).

### Running models on benchmarks: `RunConfig`, `run_evaluations`, `InspectBackend`

**What.** One YAML file names models (one or many) and benchmarks (one or many). For every pair,
`scripts/run.py` looks the needed scores up in the result cache, sends only the missing items to
the model through [Inspect](https://inspect.aisi.org.uk/), stores each score as it comes back,
and reports the model's estimated score on the benchmark.

```sh
uv pip install -e ".[dev,inspect]"                                    # once
uv run --no-sync python scripts/run.py configs/run_example.yaml --dry-run   # shows the calls; makes none
uv run --no-sync python scripts/run.py configs/run_example.yaml
uv run --no-sync python scripts/run.py configs/run_example.yaml             # again: no calls at all
```

**Inspect in four words.** A *task* is a benchmark as Inspect runs it: a dataset, a way of
prompting, and a scorer. A *sample* is one item of the dataset, with an id. A *scorer* turns an
answer into a score. A *log* is the file Inspect writes for a run, holding every prompt, answer
and score; open one with `inspect view`. The ready-made tasks come from the Inspect Evals
package. We change nothing in Inspect: a run here is an ordinary Inspect evaluation of a task
restricted to chosen samples.

**What a benchmark is.** A dataset together with every setting that changes its scores.
`configs/benchmarks.yaml` holds the definitions:

```yaml
mmlu_pro:
  task: mmlu_pro                              # the name results are stored under
  inspect: {task: inspect_evals/mmlu_pro}     # the Inspect task; `args` are its own options
  generate: {}                                # temperature, max_tokens, ...; empty = provider defaults
  version: inspect-evals-0.29                 # change it when the task's code changes the scores
  frame: borrowed                             # see "History" below
  borrowed_history:
    context: {harness: helm-capabilities}
    items: {kind: prefix, prefix: id}
```

All of `task`, `inspect`, `generate`, `version` and `context` go into the cache key. Results
obtained under different settings are therefore never mixed, and changing a setting means the
benchmark is run again under the new definition.

**Generation settings.** None is set unless the definition sets it. Inspect has no defaults of
its own, and the two tasks defined so far set none, so each model runs at its provider's
defaults. Set `generate` only when a benchmark's accepted protocol asks for it.

**The run config.**

```yaml
benchmarks: [mmlu_pro, gsm8k]
models:
  - deepinfra/moonshotai/Kimi-K3
  - openai/gpt-5.4-nano-2026-03-17
endpoint:
  inspect_prefix: openai-api/las      # an OpenAI-compatible endpoint called "las"
  api_key_env: LAS_API_KEY            # the NAME of the variable; never the key
  base_url_env: LAS_BASE_URL
  headers: {x-litellm-tags: benchmarking}
method:                               # leave out to run every item
  name: bestrand-200
  selectors: [{kind: bestrand, probes: 5}]
  estimator: {kind: srs_mean, interval: t, assume_srs: true}
  n: 200
history_strict: false
```

| Key | Meaning |
|---|---|
| `benchmarks`, `models` | One or many of each. Every pair gets its own row of output; nothing is pooled |
| `endpoint` | How models are reached. With `inspect_prefix: openai-api/<name>`, Inspect reads `<NAME>_API_KEY` and `<NAME>_BASE_URL` from the environment or from a `.env` file in the folder you run from. `.env` is ignored by git |
| `method` | A selector, an estimator and `n`, as in a study. Without it every item is run, which is also how a model's full results (and so future history) are obtained |
| `history_strict`, `min_history` | Which past results a method may learn from; see below |
| `seed` | The items chosen depend on the seed and the benchmark, not on the model, so every model is run on the same items |
| `on_error` | `stop` (default) ends the run at the first failed calls; `continue` goes on to the next model |
| `dry_run` | Report how many calls would be made; make none |
| `output` | CSV with one row per model and benchmark |

**Cache first.** A score is identified by benchmark definition, item, provider and model. If it
is in the cache it is used; only missing items are run. So: the same config twice makes no
calls the second time; a larger sample calls only the items not yet seen; a model added to the
list is the only one run. The item list of a benchmark is kept beside the cache after its first
use, so a fully cached run needs neither the dataset nor the network.

**History.** A method such as BestRand or IRT anchors learns from models that already have full
results. Nothing has to be downloaded for that: a cache that starts empty gains history as models
are run on every item.

| `history_strict` | `history_mix` | A method learns from |
|---|---|---|
| `true` (default) | | results stored under the benchmark's **own definition** only |
| `false` | `false` (default) | the same; but when fewer than `min_history` systems have such results, the benchmark's `borrowed_history`: results for the same questions measured under **another definition** (downloaded leaderboard data, another harness) |
| `false` | `true` | **both, stacked into one table**: the systems measured under the own definition, then the borrowed ones |

- The two kinds are mixed only when `history_mix` asks for it, and the model being evaluated is
  never in its own history.
- In a mixed history the own-definition systems are marked as *preferred*: any method that
  works on a random subset of the history (an IRT fit on 300 systems, anchor points on some
  source systems) always includes them. Among thousands of borrowed systems they would
  otherwise almost never be drawn. BestRand chooses its probes by score, so it uses an own
  system only when that system sits where a probe is wanted.
- Mixing treats a question as the same question under both definitions. Where the two
  harnesses make a question behave differently, a model fitted to the mix describes neither
  exactly. Whether mixing helps is an empirical matter; the leave-one-out study below tests it.
- Borrowing needs an *item map* saying which of their items is which of ours:
  `identity`, `prefix`, `position`, or a CSV `file`. `scripts/item_maps.py check` tests a map
  against the question text; `build` makes one by matching text.
- `frame: borrowed` makes the items the borrowed history covers the benchmark (MMLU-Pro here is
  the 1,000 questions HELM ran, not all 12,032).
- Borrowed history is safe for *choosing* items, because the estimate still comes only from the
  new model's own scores. It is an assumption for p-IRT and gp-IRT, which predict scores from
  history and so take items to behave the same under both definitions.
- Every output row says which history was used (`none`, `same`, `borrowed`, `mixed`), how many
  systems it had, and how many of them were measured under the own definition. A method that needs history and has none stops with the reason.

| Benchmark | Inspect task | Borrowed history | Item map | Checked by text |
|---|---|---|---|---|
| `mmlu_pro` | `inspect_evals/mmlu_pro` | HELM Capabilities, 68 systems, 1,000 questions | `id` + question id | 1,000 of 1,000 |
| `gsm8k` | `inspect_evals/gsm8k` | Open LLM Leaderboard v1, 4,618 systems, 1,319 questions | CSV built by text | 1,319 of 1,319 |

**Full runs.** A run config without `method` runs every item, which gives a model's true score on
the benchmark. `configs/run_full_mmlu_pro_gsm8k.yaml` does this for two models on MMLU-Pro and
GSM8K (4,628 calls, 16 minutes, no failures). Models with full results are history for later
models, and they can be replay targets: a study config with `benchmarks: [...]` replays any
method on them, learning from their own kind or from borrowed history
(`configs/replay_new_models_mmlu_pro_gsm8k.yaml`).

**Leave-one-out.** With several models run in full, `configs/replay_leave_one_out_mmlu_pro_gsm8k.yaml`
holds each out in turn and predicts it from the downloaded history plus the other models run
here. Changing `history_mix` and `history_strict` in that file gives the same test with the
downloaded history alone, or the other models alone.

**On two models run here.** With borrowed history, BestRand kept its gain on MMLU-Pro
(efficiency 1.24 to 1.45, honest intervals) and gained nothing on GSM8K, where both models score
above every system in the history. IRT anchors with a plain mean were biased on both. See
[docs/new_models_results.md](docs/new_models_results.md) for error, efficiency, coverage and
interval width by method and budget, and for how little two models can show.

**When calls fail.** The reason is printed in a banner (`CALLS FAILED`, with the first error from
the endpoint). Scores obtained before the failure are already stored, so a rerun calls only what
failed. No estimate is made from an incomplete set of items. A missing key or endpoint address
stops the run before anything is called.

**When a run is interrupted** (Ctrl+C, a closed terminal). Inspect stops and leaves a log holding
the answers that had come back. Their scores are read from that log and stored, the run stops
without starting the next model, and the same command picks up where it left off.

**Speed.** `endpoint.max_connections` is the number of calls in flight at once for a model.
Models are run one after another, so this number sets the pace: a model that reasons at
length can take one or two minutes per answer, which at 10 connections is about two hours
for 1,000 items. Two configs can be run at the same time in two terminals; they share the
cache safely.

**Requests that never come back.** Set `endpoint.request_timeout` (seconds per request) and
`endpoint.max_retries`. Without them an OpenAI-style client gives up on a request after 10
minutes and Inspect then retries it without end. A model that reasons for longer than that
on one question therefore never finishes, and because models run one after another, every
model after it waits. This happened: two runs each stood still for hours on their last
question. With both set, a request gets the time you allow, and an item that still fails
after the retries is reported as a failed call and the run goes on. These are transport
settings: they do not change what the model is asked or how it answers.

**In code.**

```python
from efficient_evals.adapters.inspect import InspectBackend
from efficient_evals.run import load_run, run_evaluations

rows = run_evaluations(load_run("configs/run_example.yaml"), InspectBackend())
rows[0].estimate, rows[0].lower, rows[0].upper, rows[0].cached, rows[0].called
```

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
| Results of the leave-one-out test on the models run here, of the focused draw, and of the realistic splits | planned: [docs/planned_experiments.md](docs/planned_experiments.md) |
| Prediction-powered estimators on real data | built and checked on simulated data; studied on the models run here in the history experiment (below) |
| Results on other benchmarks handed to `selected_sources` in a single-task replay or a run | not yet; a study of a suite does it |
| The history experiment on the models run here (four arms) | done on 2026-11-20, every arm with all its methods. Results: [docs/history_experiment_results.md](docs/history_experiment_results.md); report: `reports/analysis.html`, built by `scripts/build_analysis.py`; design: [docs/planned_experiments.md](docs/planned_experiments.md) |
| How well each method ranks the models (own arm) | done on 2026-11-20 from the saved replications: [docs/ranking_results.md](docs/ranking_results.md); page `reports/ranking.html`, built by `scripts/build_ranking.py`. The other arms: `--arm`, not yet read |
| Reference check of the PPI formulas against the PPI authors' package | not yet |
| Active and adaptive selection (active inference, adaptive testing) | the stage after |
| Item weights in the tinyBenchmarks methods, BestRand and anchor points | the abstraction is in; these methods have not opted in yet |
| Stratified sampling by sub-task (the natural design under balance weights) | deferred until the stages above are done; item weights stay off by default |
| Full study harness: config-driven runs, results tables, plots | alongside the methods |
| IFEval through Inspect | left out: its scorer needs a package that is not on PyPI |
| Running a suite of benchmarks with a shared ability (joint tinyBenchmarks) on live models | not yet; one benchmark at a time works |

[docs/methods.md](docs/methods.md) explains how all the pieces interact and how to add a
selector or an estimator of your own.

[docs/tutorial.md](docs/tutorial.md) follows one study from the command line to the last
number, file by file and function by function: start there to learn how the code executes.

## Layout

```text
src/efficient_evals/
  data/       # result cache; item frame, item weights, score matrix, suite, splits, simulated data
  select/     # parts, selections, the selector interface; SRS, BestRand, anchor points (three kinds), ...
  estimate/   # results, the estimator interface; Mean, SRSMean, WeightedMean, PIRT, GPIRT, PredictionPowered, PlugIn, intervals
  method.py   # Method (selectors + estimator) and Plan
  suite.py    # SuitePlan and plan_suite: a plan per task of a suite, estimated together
  registry.py # build a method from a config dict
  models/     # IRT: fitting through py-irt (one task or a suite), ability of a new system
  predict/    # predictors of a system's score on every item: item mean, difficulty curve, IRT, factor
              # model, score-vector regressions, selected sources
  evaluate/   # replay and its summary; studies driven by a YAML config; the replay of predictors;
              # coverage from saved replays
  run/        # running models on benchmarks: configs, history, the cache-then-run loop
  adapters/   # inspect.py: the Inspect backend. The only place that imports Inspect
configs/      # cache_imports.yaml: what goes into the cache; replay_*.yaml: replay studies;
              # benchmarks.yaml: what each benchmark is; run_*.yaml: runs of models; item_maps/
reports/      # summary tables written by studies; analysis.html, the report of the history
              # experiment; ranking.html and ranking_*.csv, how well methods rank the models;
              # bestrand_coverage/index.html, an earlier report
scripts/      # fetch_*.py, build_cache.py: data; replay.py, summarize_study.py: studies of methods;
              # replay_predictors.py: predictors on their own; build_analysis.py (with
              # analysis_template.html): the report; build_ranking.py (with ranking_template.html):
              # the ranking report; run.py, item_maps.py: running models through
              # Inspect; report_*.py, check_*.py
tests/        # automated tests
docs/         # tutorial.md: one study followed from the command line to the last number;
              # methods.md: how the code fits together and how to extend it; estimator_plan.md and
              # predictor_plan.md: the designs; results per method; planned_experiments.md: what is
              # run and why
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
