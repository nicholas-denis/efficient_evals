from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .sampling import SimpleRandomSampler
from .stats import SpearmanCorrelationEstimator
from .types import Observation


@dataclass(frozen=True)
class MTEBSimulationRow:
    task_name: str
    model_name: str
    sample_fraction: float
    repetition: int
    seed: int
    sample_size: int
    point_estimate: float
    confidence_interval: tuple[float, float]
    standard_error: float
    population_score: float
    covered: bool
    selected_ids: tuple[str, ...]


class MTEBOfflineSimulation:
    """Repeated SRS over cached, complete STS pair predictions and labels."""

    def __init__(self, predictions: Sequence[float], labels: Sequence[float],
                 *, stable_ids: Sequence[str] | None = None,
                 task_name: str = "STS-task", model_name: str = "local-model"):
        self.predictions = np.asarray(predictions, dtype=float)
        self.labels = np.asarray(labels, dtype=float)
        if self.predictions.ndim != 1 or self.labels.ndim != 1:
            raise ValueError("predictions and labels must be one-dimensional")
        if len(self.predictions) != len(self.labels):
            raise ValueError("predictions and labels must have equal length")
        self.stable_ids = tuple(stable_ids) if stable_ids is not None else tuple(str(i) for i in range(len(labels)))
        if len(self.stable_ids) != len(labels):
            raise ValueError("stable_ids length must equal pair count")
        self.task_name = task_name
        self.model_name = model_name

    @property
    def population_score(self) -> float:
        from scipy.stats import spearmanr

        score = float(spearmanr(self.labels, self.predictions).correlation)
        return score if np.isfinite(score) else 0.0

    def run_fixed(self, fraction: float, repetitions: int = 100,
                  seeds: Sequence[int] | None = None,
                  confidence_level: float = 0.95) -> list[MTEBSimulationRow]:
        if repetitions <= 0:
            raise ValueError("repetitions must be positive")
        seed_values = tuple(seeds) if seeds is not None else tuple(range(repetitions))
        if len(seed_values) != repetitions:
            raise ValueError("seeds length must equal repetitions")

        rows = []
        for repetition, seed in enumerate(seed_values):
            rng = np.random.default_rng(seed)
            indices = SimpleRandomSampler(seed=seed).select_indices(
                len(self.labels), fraction, rng=rng
            )
            observations = [Observation(
                "MTEB-English-STS", self.task_name, int(i), "cosine_spearman", 0.0,
                {"stable_id": self.stable_ids[int(i)],
                 "label": float(self.labels[int(i)]),
                 "prediction": float(self.predictions[int(i)])},
            ) for i in indices]
            estimate = SpearmanCorrelationEstimator(confidence_level).estimate(
                observations, metric_min=-1.0, metric_max=1.0
            )
            lo, hi = estimate.confidence_interval
            rows.append(MTEBSimulationRow(
                self.task_name, self.model_name, float(fraction), repetition, seed,
                len(indices), estimate.point_estimate, (lo, hi), estimate.standard_error,
                self.population_score, lo <= self.population_score <= hi,
                tuple(self.stable_ids[int(i)] for i in indices),
            ))
        return rows


__all__ = ["MTEBOfflineSimulation", "MTEBSimulationRow"]
