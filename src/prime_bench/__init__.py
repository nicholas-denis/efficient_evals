"""Prime Bench research prototype package."""

from .interfaces import BenchmarkAdapter, Estimator, ModelAdapter, SamplingStrategy
from .sampling import AdaptiveStratifiedSampler, ProportionalStratifiedSampler, SimpleRandomSampler
from .stats import MeanEstimator
from .types import BenchmarkSpec, EstimationResult, ExperimentConfig, ModelSpec, Observation

__all__ = [
    "BenchmarkAdapter",
    "BenchmarkSpec",
    "Estimator",
    "EstimationResult",
    "ExperimentConfig",
    "ModelAdapter",
    "ModelSpec",
    "MeanEstimator",
    "Observation",
    "ProportionalStratifiedSampler",
    "AdaptiveStratifiedSampler",
    "SamplingStrategy",
    "SimpleRandomSampler",
    "build_mmlu_task",
    "export_eval_results",
    "load_mmlu_dataset",
    "mmlu",
]


def __getattr__(name: str):
    if name in {"build_mmlu_task", "load_mmlu_dataset", "export_eval_results", "mmlu"}:
        from .mmlu_inspect import build_mmlu_task, export_eval_results, load_mmlu_dataset, mmlu

        if name == "build_mmlu_task":
            return build_mmlu_task
        if name == "load_mmlu_dataset":
            return load_mmlu_dataset
        if name == "export_eval_results":
            return export_eval_results
        if name == "mmlu":
            return mmlu
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
