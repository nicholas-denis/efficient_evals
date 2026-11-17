from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .interfaces import SamplingStrategy


class SimpleRandomSampler(SamplingStrategy):
    """Uniform random sampling without replacement."""

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def select_indices(
        self,
        population_size: int,
        fraction: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if population_size <= 0:
            raise ValueError("population_size must be positive")
        if fraction <= 0.0 or fraction > 1.0:
            raise ValueError("fraction must be in the interval (0, 1]")

        if rng is None:
            rng = np.random.default_rng(self.seed)

        sample_size = max(1, int(round(population_size * fraction)))
        if sample_size > population_size:
            sample_size = population_size

        return rng.choice(population_size, size=sample_size, replace=False)


class ProportionalStratifiedSampler(SamplingStrategy):
    """Placeholder for proportional stratified sampling across known strata."""

    def select_indices(
        self,
        population_size: int,
        fraction: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        count = max(1, int(round(population_size * fraction)))
        return rng.choice(population_size, size=min(count, population_size), replace=False)


class AdaptiveStratifiedSampler(SamplingStrategy):
    """Placeholder for adaptive sampling logic using observed variance information."""

    def select_indices(
        self,
        population_size: int,
        fraction: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        count = max(1, int(round(population_size * fraction)))
        return rng.choice(population_size, size=min(count, population_size), replace=False)


__all__ = [
    "SimpleRandomSampler",
    "ProportionalStratifiedSampler",
    "AdaptiveStratifiedSampler",
]
