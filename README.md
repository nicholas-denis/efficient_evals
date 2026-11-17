# efficient-evals

Efficient benchmark evaluation through item subsetting and statistical inference.
Requires Python 3.12 or newer; `.python-version` selects 3.12 for local development.

**Status.** Working today: dataset download and conversion, and the result cache. The
evaluation methods (selectors, estimators, the Inspect integration) are not implemented yet.

## Quickstart

Four steps: set up the environment, download the datasets, build the result cache, look up
a result. Run every command from the repository root.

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

Optional extras are `irt` (PyTorch) and `inspect` (Inspect AI). For example,
`uv pip install -e ".[dev,inspect]"` installs the Inspect integration dependency.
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

## Layout

```text
src/efficient_evals/
  data/       # result cache (result_cache.py, cache_keys.py, cache_merge.py); later: item frames, splits
  select/     # item selectors
  estimate/   # estimators, intervals, results
  models/     # IRT fitting and ability estimation
  evaluate/   # protocols, replay, metrics, reports, CLI
  adapters/   # framework integrations; Inspect imports belong here
configs/      # cache_imports.yaml: which datasets go into the cache, and under which key
scripts/      # fetch_*.py, build_cache.py, summarize_v0.py, check_bestrand_vs_faq.py
tests/        # automated tests
docs/         # specifications, decisions, and data documentation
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
`uv run --no-sync pytest -m sim` once implemented.

With the environment activated, you can also run `ruff`, `mypy`, and `pytest`
directly (no uv required). `uv run --no-sync` uses the installed environment
without changing its dependencies.

Licence: Apache-2.0.
