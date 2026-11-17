from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkRunResult:
    """Minimal result row captured per benchmark-sampling experiment."""

    benchmark_name: str
    strategy: str
    sample_fraction: float
    sample_size: int
    estimate: float
    confidence_interval: tuple[float, float]
    full_score: float | None = None
    gpu_seconds: float | None = None
    wall_clock_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ExperimentController:
    """Placeholder for orchestration of benchmark sampling experiments."""

    def __init__(self, *, benchmark_adapter: Any, model_adapter: Any, sampling_strategy: Any, estimator: Any):
        self.benchmark_adapter = benchmark_adapter
        self.model_adapter = model_adapter
        self.sampling_strategy = sampling_strategy
        self.estimator = estimator

    def run(self, sample_fraction: float, *, rng: Any | None = None) -> BenchmarkRunResult:
        raise NotImplementedError("This controller is intentionally scaffolded for the initial milestone.")
