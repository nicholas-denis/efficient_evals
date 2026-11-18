from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from .sampling import AdaptiveStratifiedSampler, ProportionalStratifiedSampler, SimpleRandomSampler
from .stats import FinitePopulationMeanEstimator, StratifiedMeanEstimator
from .types import Observation


@dataclass(frozen=True)
class SimulationRow:
    strategy: str
    sample_fraction: float
    repetition: int
    seed: int
    sample_size: int
    point_estimate: float
    confidence_interval: tuple[float, float]
    standard_error: float
    population_score: float
    covered: bool
    selected_ids: tuple[int, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


class OfflineSimulation:
    """Expose item outcomes only through selected indices during each experiment."""

    def __init__(self, outcomes: Sequence[float], *, stable_ids: Sequence[int] | None = None,
                 stratum_labels: Sequence[str | int] | None = None,
                 benchmark_name: str = "offline-benchmark", metric_name: str = "accuracy"):
        self.outcomes = np.asarray(outcomes, dtype=float)
        if self.outcomes.ndim != 1:
            raise ValueError("outcomes must be a one-dimensional vector")
        self.stable_ids = tuple(stable_ids) if stable_ids is not None else tuple(range(len(self.outcomes)))
        if len(self.stable_ids) != len(self.outcomes):
            raise ValueError("stable_ids length must equal outcomes length")
        self.stratum_labels = tuple(stratum_labels) if stratum_labels is not None else None
        if self.stratum_labels is not None and len(self.stratum_labels) != len(self.outcomes):
            raise ValueError("stratum_labels length must equal outcomes length")
        self.benchmark_name = benchmark_name
        self.metric_name = metric_name

    @property
    def population_score(self) -> float:
        return float(np.mean(self.outcomes))

    def _observations(self, indices: np.ndarray) -> list[Observation]:
        observations = []
        for index in indices:
            i = int(index)
            metadata = {"stable_id": self.stable_ids[i], "stratum": None}
            if self.stratum_labels is not None:
                metadata["stratum"] = self.stratum_labels[i]
            observations.append(Observation(self.benchmark_name, "population", int(self.stable_ids[i]),
                                             self.metric_name, float(self.outcomes[i]), metadata))
        return observations

    def run_fixed(self, fraction: float, repetitions: int = 100, seeds: Sequence[int] | None = None,
                  strategy: Literal["srs", "stratified", "adaptive"] = "srs",
                  confidence_level: float = 0.95) -> list[SimulationRow]:
        if seeds is not None and len(seeds) != repetitions:
            raise ValueError("seeds length must equal repetitions")
        seed_values = tuple(seeds) if seeds is not None else tuple(range(repetitions))
        rows = []

        stratum_sizes = None
        if self.stratum_labels is not None:
            unique, counts = np.unique(np.asarray(self.stratum_labels, dtype=object), return_counts=True)
            stratum_sizes = {stratum: int(count) for stratum, count in zip(unique, counts)}

        for repetition, seed in enumerate(seed_values):
            rng = np.random.default_rng(seed)
            if strategy == "srs":
                sampler = SimpleRandomSampler(seed)
                indices = sampler.select_indices(len(self.outcomes), fraction, rng=rng)
                observations = self._observations(indices)
                estimator = FinitePopulationMeanEstimator(confidence_level)
                estimate = estimator.estimate(observations, metric_min=0.0, metric_max=1.0,
                                               population_size=len(self.outcomes))
            elif strategy == "stratified":
                if self.stratum_labels is None:
                    raise ValueError("stratified strategy requires stratum_labels")
                sampler = ProportionalStratifiedSampler(seed=seed)
                indices = sampler.select_indices(len(self.outcomes), fraction, rng=rng,
                                                 stratum_labels=self.stratum_labels)
                observations = self._observations(indices)
                estimator = StratifiedMeanEstimator(confidence_level)
                estimate = estimator.estimate(observations, metric_min=0.0, metric_max=1.0,
                                               population_size=len(self.outcomes), stratum_sizes=stratum_sizes)
            elif strategy == "adaptive":
                if self.stratum_labels is None:
                    raise ValueError("adaptive strategy requires stratum_labels")
                sampler = AdaptiveStratifiedSampler(self.stratum_labels, pilot_fraction=0.15, seed=seed)
                pilot_indices = sampler.select_indices(len(self.outcomes), fraction, rng=rng)
                pilot_observations = self._observations(pilot_indices)
                pilot_outcomes = {int(obs.metadata["stable_id"]): float(obs.value)
                                  for obs in pilot_observations}
                # Remap stable IDs to population positions for the adaptive allocator.
                id_to_position = {stable: i for i, stable in enumerate(self.stable_ids)}
                pilot_by_position = {id_to_position[stable]: value for stable, value in pilot_outcomes.items()}
                indices = sampler.select_indices(len(self.outcomes), fraction, rng=rng,
                                                 pilot_outcomes=pilot_by_position)
                observations = self._observations(indices)
                estimator = StratifiedMeanEstimator(confidence_level)
                estimate = estimator.estimate(observations, metric_min=0.0, metric_max=1.0,
                                               population_size=len(self.outcomes), stratum_sizes=stratum_sizes)
            else:
                raise ValueError("strategy must be srs, stratified, or adaptive")

            lo, hi = estimate.confidence_interval
            rows.append(SimulationRow(strategy, fraction, repetition, seed, len(indices), estimate.point_estimate,
                                      (lo, hi), estimate.standard_error, self.population_score,
                                      lo <= self.population_score <= hi,
                                      tuple(int(self.stable_ids[i]) for i in indices),
                                      {"allocation": getattr(sampler, "last_allocation", {})}))
        return rows

def normalized_estimation_error(point_estimate: float, population_score: float,
                                metric_min: float = -1.0,
                                metric_max: float = 1.0) -> float:
    """Normalized absolute estimation error shared across benchmark metrics."""
    error = abs(float(point_estimate) - float(population_score))
    scale = abs(float(population_score))
    if scale == 0.0:
        scale = abs(float(metric_max) - float(metric_min))
    return float(error / scale) if scale > 0.0 else float(error)


def research_metrics(estimates: Sequence[float], population_score: float,
                     intervals: Sequence[tuple[float, float]] | None = None,
                     metric_min: float = -1.0,
                     metric_max: float = 1.0) -> dict[str, float]:
    values = np.asarray(estimates, dtype=float)
    errors = np.abs(values - population_score)
    result = {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(values - population_score)),
        "normalized_estimation_error": float(np.mean([
            normalized_estimation_error(v, population_score, metric_min, metric_max)
            for v in values
        ])),
    }
    if intervals is not None:
        result["coverage"] = float(np.mean([
            lo <= population_score <= hi for lo, hi in intervals
        ]))
    return result


MonteCarloSimulator = OfflineSimulation

__all__ = ["OfflineSimulation", "MonteCarloSimulator", "SimulationRow",
           "normalized_estimation_error", "research_metrics"]
