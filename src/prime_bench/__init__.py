"""Prime Bench research prototype package."""

from .interfaces import BenchmarkAdapter, Estimator, ModelAdapter, SamplingStrategy
from .sampling import AdaptiveStratifiedSampler, ProportionalStratifiedSampler, SimpleRandomSampler
from .stats import (FinitePopulationMeanEstimator, MeanEstimator,
                    SequentialStoppingEstimator, StratifiedMeanEstimator, SpearmanCorrelationEstimator)
from .simulation import (MonteCarloSimulator, OfflineSimulation, SimulationRow,
                         normalized_estimation_error, research_metrics)
from .types import BenchmarkSpec, EstimationResult, ExperimentConfig, ModelSpec, Observation
from .mteb_adapter import (MTEBEnglishSTSAdapter, MTEBSTSAdapter,
                           STSModelConfig, SentenceTransformerAdapter)
from .mteb_simulation import MTEBOfflineSimulation, MTEBSimulationRow
from .mteb_extended import (
    MTEBEnglishClassificationAdapter, MTEBEnglishRetrievalAdapter,
    MTEBClassificationAdapter, MTEBRetrievalAdapter,
    TaskSamplingContract, CLASSIFICATION_CONTRACT, RETRIEVAL_CONTRACT,
    SUPPORTED_TASK_TYPES, UNSUPPORTED_TASK_TYPES,
)
from .cost import GPUEvaluationCost, GPUCostMeter, LiteLLMChatAdapter, LocalCausalLMAdapter
from .model_catalog import DEFAULT_MODEL_STATUS_URL, fetch_model_catalog, get_api_key

__all__ = [
    "BenchmarkAdapter",
    "BenchmarkSpec",
    "Estimator",
    "EstimationResult",
    "ExperimentConfig",
    "ModelAdapter",
    "ModelSpec",
    "MeanEstimator",
    "FinitePopulationMeanEstimator",
    "StratifiedMeanEstimator",
    "SequentialStoppingEstimator",
    "SpearmanCorrelationEstimator",
    "Observation",
    "ProportionalStratifiedSampler",
    "AdaptiveStratifiedSampler",
    "SamplingStrategy",
    "SimpleRandomSampler",
    "build_mmlu_task",
    "export_eval_results",
    "load_mmlu_dataset",
    "mmlu",
    "MTEBEnglishSTSAdapter",
    "MTEBSTSAdapter",
    "STSModelConfig",
    "SentenceTransformerAdapter",
    "MTEBOfflineSimulation",
    "MTEBSimulationRow",
    "normalized_estimation_error",
    "research_metrics",
    "MTEBEnglishClassificationAdapter",
    "MTEBEnglishRetrievalAdapter",
    "MTEBClassificationAdapter",
    "MTEBRetrievalAdapter",
    "TaskSamplingContract",
    "CLASSIFICATION_CONTRACT",
    "RETRIEVAL_CONTRACT",
    "SUPPORTED_TASK_TYPES",
    "UNSUPPORTED_TASK_TYPES",
    "GPUEvaluationCost",
    "GPUCostMeter",
    "LiteLLMChatAdapter",
    "LocalCausalLMAdapter",
    "DEFAULT_MODEL_STATUS_URL",
    "fetch_model_catalog",
    "get_api_key",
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
