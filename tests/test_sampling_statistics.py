import numpy as np
import pytest

from prime_bench.sampling import AdaptiveStratifiedSampler, ProportionalStratifiedSampler, SimpleRandomSampler
from prime_bench.simulation import OfflineSimulation
from prime_bench.stats import FinitePopulationMeanEstimator, SequentialStoppingEstimator, StratifiedMeanEstimator
from prime_bench.types import Observation


def test_simple_random_reproducible_and_without_replacement():
    sampler = SimpleRandomSampler(seed=11)
    a = sampler.select_indices(100, 0.2, rng=np.random.default_rng(7))
    b = sampler.select_indices(100, 0.2, rng=np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert len(a) == len(set(a)) == 20


def test_finite_population_estimator_matches_formula():
    values = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    observations = [Observation("mmlu", "task", i, "accuracy", float(v), {"stable_id": i})
                    for i, v in enumerate(values[:3])]
    estimate = FinitePopulationMeanEstimator(0.95).estimate(observations, metric_min=0.0,
                                                             metric_max=1.0, population_size=8)
    sample_var = np.var(values[:3], ddof=1)
    expected_se = np.sqrt((1 - 3 / 8) * sample_var / 3)
    assert estimate.standard_error == pytest.approx(expected_se)


def test_proportional_stratified_allocation_and_estimator():
    labels = np.array(["a"] * 80 + ["b"] * 20)
    outcomes = np.r_[np.ones(80), np.zeros(20)]
    simulation = OfflineSimulation(outcomes, stratum_labels=labels)
    rows = simulation.run_fixed(0.25, repetitions=500, seeds=range(500), strategy="stratified")
    assert all(r.sample_size == 25 for r in rows)
    estimate = StratifiedMeanEstimator().estimate([
        Observation("m", "t", 0, "accuracy", 1.0, {"stratum": "a"}),
        Observation("m", "t", 1, "accuracy", 1.0, {"stratum": "a"}),
        Observation("m", "t", 2, "accuracy", 0.0, {"stratum": "b"}),
    ], population_size=100, stratum_sizes={"a": 80, "b": 20})
    assert 0.0 <= estimate.point_estimate <= 1.0


def test_adaptive_sampler_records_design_and_uses_unique_indices():
    labels = ["rare"] * 20 + ["variable"] * 80
    sampler = AdaptiveStratifiedSampler(labels, pilot_fraction=0.20, seed=3)
    rng = np.random.default_rng(3)
    pilot = sampler.select_indices(100, 0.20, rng=rng)
    pilot_outcomes = {int(i): float(i % 7 == 0) for i in pilot}
    selected = sampler.select_indices(100, 0.20, rng=rng, pilot_outcomes=pilot_outcomes)
    assert len(selected) == len(set(selected)) <= 20
    assert set(sampler.last_design) == {"rare", "variable"}


def test_sequential_stopping_is_monotonic_with_a_union_bound():
    estimator = SequentialStoppingEstimator(confidence_level=0.95, min_samples=5)
    observations = [Observation("m", "t", i, "accuracy", float(i % 3 == 0), {}) for i in range(20)]
    n10 = estimator.estimate(observations[:10], metric_min=0.0, metric_max=1.0)
    n20 = estimator.estimate(observations[:20], metric_min=0.0, metric_max=1.0)
    assert n10.confidence_interval[0] <= n10.point_estimate <= n10.confidence_interval[1]
    assert n20.confidence_interval[0] <= n20.point_estimate <= n20.confidence_interval[1]


def test_simulation_rare_success_and_variable_population_coverage():
    rng = np.random.default_rng(123)
    outcomes = np.zeros(1000)
    rare = rng.choice(1000, 25, replace=False)
    outcomes[rare] = 1.0
    outcomes[rng.choice(1000, 300, replace=False)] = 1.0
    labels = np.array(["small"] * 100 + ["large"] * 900)
    for strategy in ("srs", "stratified"):
        simulation = OfflineSimulation(outcomes, stratum_labels=labels)
        rows = simulation.run_fixed(0.10, repetitions=300, seeds=range(300), strategy=strategy)
        coverage = sum(r.covered for r in rows) / len(rows)
        se_mc = np.sqrt(coverage * (1 - coverage) / len(rows))
        assert coverage >= 0.85
        assert se_mc < 0.03
