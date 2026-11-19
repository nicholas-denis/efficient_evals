# Prime Bench Research Prototype

This repository is a minimal research scaffold for compute-efficient, model-agnostic benchmark evaluation.

## Current milestone

The initial milestone focuses on:

- environment and dependency audit
- verification of package availability and API surface
- a minimal typed project architecture
- interface-level unit tests for benchmark adapters, model adapters, sampling, and estimators

## Architecture snapshot

The prototype is organized around interchangeable components:

- benchmark adapters
- model adapters
- sampling strategies
- estimation logic
- experiment execution
- result capture

The implementation in this milestone intentionally stops at the interface layer and statistical scaffolding so the design can be reviewed before full benchmark integrations are added.

## Resource notes

The current container does not expose a functioning NVIDIA driver, so local CUDA benchmarking is not available in this environment. The Inspect AI package is also blocked by a missing `readline` standard-library module in this container, which prevents a live import of the framework in the current runtime.

These limitations are explicitly tracked to avoid ungrounded assumptions about GPU resources or benchmark integrations.

## MTEB task sampling contracts

Supported task types are currently STS, classification, and retrieval.

### STS

- Sampling unit: complete labeled sentence pair.
- Fixed inputs: task split, normalization, cosine similarity, and model encoding configuration.
- Subsampled inputs: sentence pairs.
- Metric: official cosine Spearman recomputed from normalized labels and sampled cosine predictions.
- Uncertainty: Fisher-z fixed-budget interval with independent-pair/asymptotic assumptions.
- Full reference: directly comparable to official full cosine Spearman.

### Classification

- Sampling unit: labeled test document.
- Fixed inputs: official training split, classifier setup, encoding configuration, and random setup.
- Subsampled inputs: test documents.
- Metric: fit on fixed training embeddings and recompute MTEB sklearn accuracy/F1/AP metrics.
- Uncertainty: finite-population mean estimators for decomposable accuracy and fixed-budget binomial/normal approximations.
- Full reference: comparable only with the same training data and model configuration.

### Retrieval

- Sampling unit: test query.
- Fixed inputs: complete corpus, qrels for evaluated queries, corpus embeddings, cutoff, and ranking settings.
- Subsampled inputs: evaluated queries only.
- Metric: rank against the full corpus and aggregate trec_eval-compatible NDCG@10/MAP/Recall/MRR.
- Uncertainty: fixed-budget mean estimators over per-query metrics; Fisher-z is not appropriate.
- Full reference: comparable only while the full corpus and relevance judgments remain unchanged.

Corpus subsampling is not enabled because it changes the retrieval problem.

Unsupported MTEB types include clustering, pair classification, reranking, bitext mining, instruction retrieval, and cross-modal retrieval. Each requires a separate sampling contract.

## Live GPU cost measurement

`GPUCostMeter` records wall-clock time, CUDA-synchronized inference time, peak/reserved GPU memory, throughput, evaluated units, GPU identity, CUDA availability, and cache state. `LocalCausalLMAdapter` supports local Hugging Face LLM inference.

Offline reproducible comparison:

```bash
.venv/bin/python scripts/compute_error_comparison.py --repetitions 20 --output artifacts
```

Live embedding measurement:

```bash
.venv/bin/python scripts/compute_error_comparison.py --embedding-model sentence-transformers/all-MiniLM-L6-v2 --repetitions 20 --output artifacts
```

An optional `--llm-model` run is also supported. Fewer samples do not necessarily produce proportional compute savings: loading, corpus/training costs, batching, ranking, and caches can dominate.

## Final research validation

Use independent final-report seeds and the repository model/budget configuration:

```bash
.venv/bin/python scripts/final_research_validation.py --repetitions 1000 --output artifacts/final-research
.venv/bin/python scripts/compute_error_comparison.py --repetitions 20 --output artifacts
.venv/bin/python -m pytest -q
```

The independent seed base and model lists are in `config/research_models.json`. Live GPU runs remain optional and are skipped when CUDA is unavailable; `artifacts/final-research/RESEARCH_REPORT.md` separates completed offline results from pending live experiments.

## LiteLLM remote model access

Set the API key without storing it in the repository:

```bash
export LITELLM_API_KEY="your-api-key"
```

List available models:

```bash
.venv/bin/python scripts/compute_error_comparison.py --list-remote-models
```

Run a remote chat model:

```bash
.venv/bin/python scripts/compute_error_comparison.py --llm-model "model-name-from-status"
```

`--api-key`, `--base-url`, and `--model-status-url` can override environment and configuration defaults. `OPENAI_API_KEY` is also accepted.

## Configured LiteLLM model

The research configuration includes `fireworks_ai/accounts/fireworks/models/glm-5p3` and the LiteLLM endpoint `https://llm-west.ncsu-las.net`.

Run it with a securely prompted API key:

```bash
.venv/bin/python scripts/compute_error_comparison.py --use-configured-llm
```

Alternatively, supply `LITELLM_API_KEY` or pass `--api-key`. The key is never written to the JSON configuration or source files.
