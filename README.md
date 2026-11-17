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
