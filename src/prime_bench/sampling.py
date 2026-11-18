from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .interfaces import SamplingStrategy


def _fraction_size(population_size: int, fraction: float) -> int:
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError("fraction must be in the interval (0, 1]")
    return min(population_size, max(1, int(np.floor(population_size * fraction + 1e-12))))


def _stable_seed(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(seed)


class SimpleRandomSampler(SamplingStrategy):
    """Uniform random sampling without replacement."""

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def select_indices(self, population_size: int, fraction: float,
                       rng: np.random.Generator | None = None) -> np.ndarray:
        rng = _stable_seed(self.seed, rng)
        n = _fraction_size(population_size, fraction)
        return rng.choice(np.arange(population_size, dtype=np.int64), size=n, replace=False)


class ProportionalStratifiedSampler(SamplingStrategy):
    """Allocation proportional to stratum population size (with integer rounding)."""

    def __init__(self, stratum_labels: Sequence[str | int] | None = None, seed: int | None = None):
        self.stratum_labels = tuple(stratum_labels) if stratum_labels is not None else None
        self.seed = seed
        self.last_allocation: dict[str | int, int] = {}

    def select_indices(self, population_size: int, fraction: float,
                       rng: np.random.Generator | None = None,
                       stratum_labels: Sequence[str | int] | None = None) -> np.ndarray:
        labels = tuple(stratum_labels) if stratum_labels is not None else self.stratum_labels
        rng = _stable_seed(self.seed, rng)
        n = _fraction_size(population_size, fraction)
        if labels is None:
            raise ValueError("stratum_labels are required for proportional stratified sampling")
        if len(labels) != population_size:
            raise ValueError("stratum_labels length must equal population_size")

        unique, counts = np.unique(np.asarray(labels, dtype=object), return_counts=True)
        raw = n * counts / population_size
        allocation = np.floor(raw).astype(int)
        for index in np.argsort(-(raw - allocation), kind="stable")[: n - allocation.sum()]:
            allocation[index] += 1

        selected = []
        self.last_allocation = {}
        for stratum, count, total in zip(unique, counts, allocation):
            positions = np.flatnonzero(np.asarray(labels, dtype=object) == stratum)
            take = min(int(total), int(count))
            chosen = rng.choice(positions, size=take, replace=False)
            selected.extend(chosen.tolist())
            self.last_allocation[stratum] = take
        return np.asarray(sorted(selected), dtype=np.int64)


class AdaptiveStratifiedSampler(SamplingStrategy):
    """Two-phase Neyman allocation prototype. Pilot observations drive variance-aware allocation."""

    def __init__(self, stratum_labels: Sequence[str | int] | None = None,
                 pilot_fraction: float = 0.10, seed: int | None = None):
        if pilot_fraction <= 0.0 or pilot_fraction > 1.0:
            raise ValueError("pilot_fraction must be in (0, 1]")
        self.stratum_labels = tuple(stratum_labels) if stratum_labels is not None else None
        self.pilot_fraction = pilot_fraction
        self.seed = seed
        self.last_allocation: dict[str | int, int] = {}
        self.last_pilot_indices: np.ndarray = np.asarray([], dtype=np.int64)
        self.last_design: dict[str | int, dict[str, int | float]] = {}

    def select_indices(self, population_size: int, fraction: float,
                       rng: np.random.Generator | None = None,
                       stratum_labels: Sequence[str | int] | None = None,
                       pilot_outcomes: dict[int, float] | None = None) -> np.ndarray:
        labels = tuple(stratum_labels) if stratum_labels is not None else self.stratum_labels
        rng = _stable_seed(self.seed, rng)
        n = _fraction_size(population_size, fraction)
        if labels is None:
            raise ValueError("stratum_labels are required for adaptive stratified sampling")
        if len(labels) != population_size:
            raise ValueError("stratum_labels length must equal population_size")

        unique, counts = np.unique(np.asarray(labels, dtype=object), return_counts=True)
        pilot_n = min(n, max(len(unique), int(np.ceil(n * self.pilot_fraction))))
        pilot_n = min(pilot_n, population_size)

        if pilot_outcomes:
            pilot = np.asarray([i for i in sorted(pilot_outcomes) if i < population_size], dtype=np.int64)
            pilot_n = 0
        else:
            pilot_counts = np.maximum(1, np.floor(pilot_n * counts / population_size).astype(int))
            while pilot_counts.sum() > pilot_n:
                i = int(np.argmax(pilot_counts)); pilot_counts[i] -= 1
            pilot = []
            for stratum, count in zip(unique, pilot_counts):
                positions = np.flatnonzero(np.asarray(labels, dtype=object) == stratum)
                chosen = rng.choice(positions, size=min(int(count), int(len(positions))), replace=False)
                pilot.extend(chosen.tolist())
            pilot = np.asarray(pilot, dtype=np.int64)

        self.last_pilot_indices = pilot
        if not pilot_outcomes:
            allocation = np.zeros(len(unique), dtype=int)
            selected = pilot.tolist()
        else:
            variances = []
            for stratum in unique:
                values = [value for index, value in pilot_outcomes.items()
                          if labels[index] == stratum]
                variances.append(float(np.var(values, ddof=1)) if len(values) > 1 else 0.0)
            weights = counts * np.sqrt(np.maximum(variances, 0.0))
            if weights.sum() <= 0:
                weights = counts.astype(float)
            allocation = np.minimum(counts, np.maximum(1, np.floor(n * weights / weights.sum()).astype(int)))
            while allocation.sum() < n:
                allocation[int(np.argmax(weights / np.maximum(allocation, 1)))] += 1
            while allocation.sum() > n:
                i = int(np.argmax(allocation)); allocation[i] -= 1
            selected = []

        for stratum_index, (stratum, count) in enumerate(zip(unique, counts)):
            positions = np.flatnonzero(np.asarray(labels, dtype=object) == stratum)
            already = np.intersect1d(positions, pilot if len(pilot) else np.asarray([], dtype=np.int64))
            if pilot_outcomes:
                take = int(allocation[stratum_index])
                available = np.setdiff1d(positions, already, assume_unique=False)
                chosen = rng.choice(available, size=min(take, len(available)), replace=False)
                selected.extend(chosen.tolist())
            else:
                take = len(already)
            self.last_allocation[stratum] = take
            self.last_design[stratum] = {"population": int(count), "selected": int(take), "method": "adaptive-neyman" if pilot_outcomes else "pilot"}

        result = np.asarray(sorted(set(selected)), dtype=np.int64)
        if len(result) > n:
            result = np.asarray(sorted(rng.choice(result, size=n, replace=False)), dtype=np.int64)
        return result


SequentialStoppingSampler = SimpleRandomSampler

__all__ = ["SimpleRandomSampler", "ProportionalStratifiedSampler", "AdaptiveStratifiedSampler", "SequentialStoppingSampler"]
