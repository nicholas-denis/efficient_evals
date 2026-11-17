import numpy as np
import pytest

from prime_bench.interfaces import BenchmarkAdapter, ModelAdapter, SamplingStrategy, Estimator
from prime_bench.types import BenchmarkSpec, EstimationResult, ExperimentConfig, ModelSpec, Observation
from prime_bench.sampling import SimpleRandomSampler
from prime_bench.stats import MeanEstimator


class DummyBenchmark(BenchmarkAdapter):
    def __init__(self):
        self._spec = BenchmarkSpec(
            name="demo-benchmark",
            family="custom",
            metric_name="accuracy",
            metric_min=0.0,
            metric_max=1.0,
            sample_unit="example",
            task_names=["task_a"],
        )

    @property
    def spec(self) -> BenchmarkSpec:
        return self._spec

    def evaluate_sample(self, sample_id: int, model: ModelAdapter) -> Observation:
        return Observation(
            benchmark_name=self.spec.name,
            task_name="task_a",
            sample_id=sample_id,
            metric_name=self.spec.metric_name,
            value=1.0 if sample_id % 2 == 0 else 0.0,
            metadata={"sample_id": sample_id},
        )

    def full_benchmark_score(self) -> float:
        return 0.5


class DummyModel(ModelAdapter):
    def __init__(self):
        self._spec = ModelSpec(name="demo-model", family="dummy", provider="local")

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    def predict(self, prompt: str) -> str:
        return "demo-output"


def test_benchmark_and_model_specs_are_typed_and_immutable_enough():
    benchmark = DummyBenchmark()
    model = DummyModel()

    assert benchmark.spec.name == "demo-benchmark"
    assert model.spec.name == "demo-model"
    assert benchmark.spec.metric_max == 1.0
    assert model.spec.provider == "local"


def test_random_sampling_returns_unique_indices_in_bounds():
    sampler = SimpleRandomSampler(seed=7)
    rng = np.random.default_rng(123)
    indices = sampler.select_indices(population_size=25, fraction=0.2, rng=rng)

    assert len(indices) == 5
    assert len(set(indices)) == len(indices)
    assert indices.min() >= 0
    assert indices.max() < 25


def test_mean_estimator_builds_point_and_interval_estimates():
    estimator = MeanEstimator()
    observations = [
        Observation("demo", "task", 0, "accuracy", 0.8, {"id": 0}),
        Observation("demo", "task", 1, "accuracy", 0.9, {"id": 1}),
        Observation("demo", "task", 2, "accuracy", 1.0, {"id": 2}),
    ]

    estimate = estimator.estimate(observations, metric_min=0.0, metric_max=1.0)

    assert isinstance(estimate, EstimationResult)
    assert estimate.point_estimate == pytest.approx(0.9, abs=1e-12)
    assert estimate.confidence_interval[0] <= estimate.point_estimate <= estimate.confidence_interval[1]
    assert estimate.metric_name == "accuracy"


def test_experiment_config_requires_valid_sample_fraction():
    config = ExperimentConfig(name="demo", sample_fractions=(0.01, 0.05, 0.1), seeds=(123, 456), repetitions=200)

    assert config.sample_fractions == (0.01, 0.05, 0.1)
    assert config.repetitions == 200

    with pytest.raises(ValueError):
        ExperimentConfig(name="bad", sample_fractions=(0.0,), seeds=(123,), repetitions=10)


def test_abstract_bases_do_not_allow_direct_instantiation():
    with pytest.raises(TypeError):
        BenchmarkAdapter()

    with pytest.raises(TypeError):
        ModelAdapter()

    with pytest.raises(TypeError):
        SamplingStrategy()

    with pytest.raises(TypeError):
        Estimator()
