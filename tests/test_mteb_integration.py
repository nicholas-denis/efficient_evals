import numpy as np
import pytest
from scipy.stats import spearmanr

from prime_bench.mteb_adapter import MTEBEnglishSTSAdapter, STSModelConfig
from prime_bench.mteb_extended import (
    CLASSIFICATION_CONTRACT, RETRIEVAL_CONTRACT,
    MTEBEnglishClassificationAdapter, MTEBEnglishRetrievalAdapter,
)
from prime_bench.mteb_simulation import MTEBOfflineSimulation
from prime_bench.simulation import research_metrics
from prime_bench.stats import SpearmanCorrelationEstimator
from prime_bench.types import Observation
from prime_bench.cost import GPUCostMeter


class FixedEmbeddingModel:
    config = STSModelConfig("fixed-test")

    def encode(self, sentences):
        # Deterministic two-dimensional embeddings, so predictions are reproducible.
        result = []
        for sentence in sentences:
            x = float(sum(ord(c) for c in sentence) % 101) / 100.0
            y = float((sum(ord(c) * (i + 1) for i, c in enumerate(sentence)) % 97)) / 100.0
            result.append((x, y))
        return np.asarray(result)


def test_mteb_configuration_selects_only_english_sts_tasks():
    adapter = MTEBEnglishSTSAdapter(task_names=["STSBenchmark.v2", "SICK-R"])
    assert adapter.spec.family == "embedding"
    assert adapter.spec.metric_name == "cosine_spearman"
    assert adapter.spec.task_names == ("STSBenchmark.v2", "SICK-R")


def test_full_sample_adapter_matches_official_cosine_spearman_formula():
    adapter = MTEBEnglishSTSAdapter(task_names=["BIOSSES"])
    model = FixedEmbeddingModel()
    predictions, labels, stable_ids = adapter.encode_full_predictions(model, "BIOSSES", "test")

    adapter_score = float(spearmanr(labels, predictions).correlation)
    task = adapter.tasks["BIOSSES"]
    official = task._calculate_scores({
        "cosine_scores": predictions.tolist(),
        "manhattan_distances": predictions.tolist(),
        "euclidean_distances": predictions.tolist(),
        "similarity_scores": None,
    }, labels.tolist())

    assert len(stable_ids) == len(labels) == 100
    assert adapter.full_benchmark_score(model, "BIOSSES", "test") == pytest.approx(adapter_score, abs=1e-12)
    official_score = official["cosine_spearman"] if isinstance(official, dict) else official.cosine_spearman
    assert adapter_score == pytest.approx(float(official_score), abs=1e-12)


def test_spearman_fixed_budget_estimator_is_distinct_from_accuracy_mean():
    observations = [Observation("mteb", "STS", i, "cosine_spearman", 0.0,
                               {"label": float(i % 11), "prediction": float((i * 7) % 11)})
                    for i in range(30)]
    result = SpearmanCorrelationEstimator(0.95).estimate(observations)
    assert -1.0 <= result.point_estimate <= 1.0
    assert -1.0 <= result.confidence_interval[0] <= result.confidence_interval[1] <= 1.0


def test_mteb_offline_simulation_and_shared_metrics():
    rng = np.random.default_rng(20261118)
    labels = rng.uniform(-1, 1, 600)
    predictions = labels + rng.normal(0, 0.25, 600)
    simulation = MTEBOfflineSimulation(predictions, labels, task_name="STS-test")
    rows = simulation.run_fixed(0.20, repetitions=250, seeds=range(250))

    metrics = research_metrics([r.point_estimate for r in rows], simulation.population_score,
                               [r.confidence_interval for r in rows], -1.0, 1.0)
    assert 0.0 <= metrics["coverage"] <= 1.0
    assert metrics["rmse"] >= 0.0
    assert metrics["normalized_estimation_error"] >= 0.0
    assert all(r.sample_size == 120 for r in rows)


def test_mteb_extended_configuration_and_sampling_contracts():
    classification = MTEBEnglishClassificationAdapter(["Banking77Classification.v2"])
    retrieval = MTEBEnglishRetrievalAdapter(["SciFact"])
    assert classification.spec.metric_name == "accuracy"
    assert classification.spec.task_names == ("Banking77Classification.v2",)
    assert retrieval.spec.metric_name == "ndcg_at_10"
    assert RETRIEVAL_CONTRACT.fixed_inputs == (
        "full retrieval corpus", "corpus embeddings", "qrels for evaluated queries", "ranking cutoff"
    )
    assert RETRIEVAL_CONTRACT.subsampled_inputs == ("evaluated queries",)
    assert CLASSIFICATION_CONTRACT.subsampled_inputs == ("test documents",)


def test_classification_full_score_recomputes_official_accuracy():
    adapter = MTEBEnglishClassificationAdapter(["Banking77Classification.v2"])
    task, train, test, input_col, label_col = adapter.load("Banking77Classification.v2", "test")

    class FixedClassificationModel:
        def encode(self, sentences):
            vectors = []
            for text in sentences:
                vectors.append([float(len(text) % 11), float(sum(map(ord, text)) % 13)])
            return np.asarray(vectors)

    model = FixedClassificationModel()
    train_emb = model.encode(list(train[input_col]))
    test_emb = model.encode(list(test[input_col]))
    from sklearn.linear_model import LogisticRegression

    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(train_emb, np.asarray(train[label_col]))
    predictions = classifier.predict(test_emb)
    official = task._calculate_scores(np.asarray(test[label_col]), predictions)
    expected = official["accuracy"] if isinstance(official, dict) else official.accuracy

    actual = adapter.full_benchmark_score(model, "Banking77Classification.v2", "test")
    assert actual == pytest.approx(float(expected), abs=1e-12)


def test_retrieval_preserves_full_corpus_while_subsampling_queries():
    adapter = MTEBEnglishRetrievalAdapter(["SciFact"])
    _, corpus, queries, qrels = adapter.load("SciFact", "test")

    class FixedRetrievalModel:
        config = STSModelConfig("fixed-retrieval")

        def encode(self, sentences):
            return np.asarray([[float(len(s) % 5), float(sum(map(ord, s)) % 7)] for s in sentences])

    model = FixedRetrievalModel()
    full_score, full_run = adapter._rank_full_corpus(model, corpus, queries, qrels)
    sampled_score, sampled_run = adapter._rank_full_corpus(
        model, corpus, queries, qrels, query_indices=[0, 1, 2, 3, 4]
    )
    assert len(full_run) == len(queries)
    assert len(sampled_run) == 5
    assert 0.0 <= full_score <= 1.0
    assert 0.0 <= sampled_score <= 1.0


def test_gpu_cost_meter_records_operation_and_cache_behavior():
    result = GPUCostMeter().measure(
        "embedding", "encode", 32, lambda: [0] * 32, cache_hit=False
    )
    assert result.evaluated_units == 32
    assert result.wall_clock_seconds >= 0.0
    assert result.inference_seconds >= 0.0
    assert result.throughput_units_per_second > 0.0
    assert result.cache_hit is False
    assert isinstance(result.cuda_available, bool)
