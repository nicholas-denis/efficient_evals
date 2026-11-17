from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from .types import BenchmarkSpec, EstimationResult, ModelSpec, Observation


class BenchmarkAdapter(ABC):
    """Abstract interface for benchmark-specific evaluation logic."""

    @property
    @abstractmethod
    def spec(self) -> BenchmarkSpec:
        raise NotImplementedError

    @abstractmethod
    def evaluate_sample(self, sample_id: int, model: "ModelAdapter") -> Observation:
        """Evaluate a single benchmark sample under a model."""
        raise NotImplementedError

    @abstractmethod
    def full_benchmark_score(self) -> float:
        """Return the full-benchmark score for retrospective validation only."""
        raise NotImplementedError


class ModelAdapter(ABC):
    """Abstract interface for model wrappers used by benchmark adapters."""

    @property
    @abstractmethod
    def spec(self) -> ModelSpec:
        raise NotImplementedError

    @abstractmethod
    def predict(self, prompt: str) -> str:
        """Generate one model response for a prompt."""
        raise NotImplementedError


class SamplingStrategy(ABC):
    """Abstract interface for sample-selection strategies."""

    @abstractmethod
    def select_indices(
        self,
        population_size: int,
        fraction: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return a set of indices to evaluate from a benchmark population."""
        raise NotImplementedError


class Estimator(ABC):
    """Abstract interface for benchmark estimation procedures."""

    @abstractmethod
    def estimate(
        self,
        observations: Sequence[Observation],
        *,
        metric_min: float | None = None,
        metric_max: float | None = None,
    ) -> EstimationResult:
        raise NotImplementedError
