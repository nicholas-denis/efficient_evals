from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    family: str
    metric_name: str
    metric_min: float
    metric_max: float
    sample_unit: str
    task_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.metric_min >= self.metric_max:
            raise ValueError("metric_max must be strictly greater than metric_min")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    provider: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    benchmark_name: str
    task_name: str
    sample_id: int
    metric_name: str
    value: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EstimationResult:
    benchmark_name: str
    metric_name: str
    point_estimate: float
    confidence_interval: tuple[float, float]
    standard_error: float
    sample_size: int
    metric_min: float | None = None
    metric_max: float | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    sample_fractions: tuple[float, ...]
    seeds: tuple[int, ...]
    repetitions: int

    def __post_init__(self) -> None:
        if not self.sample_fractions:
            raise ValueError("sample_fractions cannot be empty")
        if any(f <= 0.0 or f > 1.0 for f in self.sample_fractions):
            raise ValueError("Each sample fraction must be in the open interval (0, 1]")
        if self.repetitions <= 0:
            raise ValueError("repetitions must be positive")
        if not self.seeds:
            raise ValueError("seeds cannot be empty")
