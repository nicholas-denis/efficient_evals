from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pytrec_eval

from .interfaces import BenchmarkAdapter
from .types import BenchmarkSpec


SUPPORTED_TASK_TYPES = ("STS", "Classification", "Retrieval")
UNSUPPORTED_TASK_TYPES = (
    "Clustering", "PairClassification", "Reranking", "BitextMining",
    "InstructionRetrieval", "Text-to-Image Retrieval", "Image-to-Text Retrieval",
)


@dataclass(frozen=True)
class TaskSamplingContract:
    task_type: str
    evaluation_unit: str
    fixed_inputs: tuple[str, ...]
    subsampled_inputs: tuple[str, ...]
    metric_recomputation: str
    uncertainty_methods: tuple[str, ...]
    full_reference_comparable: bool


CLASSIFICATION_CONTRACT = TaskSamplingContract(
    "Classification",
    "labeled test document",
    ("official training split", "classifier configuration", "random seed/experiment setup"),
    ("test documents",),
    "Fit on fixed training embeddings; predict test subset; recompute official sklearn accuracy and macro/weighted F1.",
    ("finite-population mean for accuracy", "fixed-budget binomial/normal approximation"),
    True,
)

RETRIEVAL_CONTRACT = TaskSamplingContract(
    "Retrieval",
    "test query",
    ("full retrieval corpus", "corpus embeddings", "qrels for evaluated queries", "ranking cutoff"),
    ("evaluated queries",),
    "Rank the full corpus for sampled queries; recompute NDCG/MAP/Recall/MRR with pytrec_eval-compatible official qrels.",
    ("fixed-budget query mean estimator", "Fisher-z only for correlations, never retrieval metrics"),
    True,
)


class MTEBEnglishClassificationAdapter(BenchmarkAdapter):
    """Official MTEB English classification tasks; training remains fixed."""

    def __init__(self, task_names: Sequence[str] | None = None,
                 eval_split: str | None = None):
        import mteb

        names = tuple(task_names or ("Banking77Classification.v2",))
        tasks = mteb.get_tasks(tasks=list(names), languages=["eng"], task_types=["Classification"])
        matched = {task.metadata.name: task for task in tasks}
        missing = [name for name in names if name not in matched]
        if missing:
            raise ValueError(f"Unsupported or non-English classification tasks: {missing}")
        self.tasks = matched
        self._eval_split = eval_split
        self._spec = BenchmarkSpec(
            "MTEB-English-Classification", "embedding", "accuracy",
            0.0, 1.0, "labeled_document", tuple(names),
            {"languages": ("eng",), "task_type": "Classification",
             "contract": CLASSIFICATION_CONTRACT.__dict__},
        )

    @property
    def spec(self) -> BenchmarkSpec:
        return self._spec

    def load(self, task_name: str, split: str | None = None):
        task = self.tasks[task_name]
        task.load_data()
        chosen_split = split or self._eval_split or task.metadata.eval_splits[-1]
        train_split = task.metadata.train_split if getattr(task.metadata, "train_split", None) else "train"
        if train_split not in task.dataset:
            raise ValueError(f"Task {task_name} has no {train_split!r} training split")
        if chosen_split not in task.dataset:
            raise ValueError(f"Task {task_name} has no {chosen_split!r} eval split")
        train = task.dataset[train_split]
        test = task.dataset[chosen_split]
        input_col = getattr(task, "input_column_name", "text")
        label_col = getattr(task, "label_column_name", "label")
        return task, train, test, input_col, label_col

    def full_benchmark_score(self, model: Any, task_name: str | None = None,
                             split: str | None = None) -> float:
        task, train, test, input_col, label_col = self.load(task_name or next(iter(self.tasks)), split)
        from sklearn.linear_model import LogisticRegression

        train_emb = np.asarray(model.encode(list(train[input_col])), dtype=float)
        test_emb = np.asarray(model.encode(list(test[input_col])), dtype=float)
        classifier = LogisticRegression(max_iter=1000)
        classifier.fit(train_emb, np.asarray(train[label_col]))
        predictions = classifier.predict(test_emb)
        scores = task._calculate_scores(np.asarray(test[label_col]), predictions)
        value = scores["accuracy"] if isinstance(scores, dict) else scores.accuracy
        return float(value)

    def evaluate_sample(self, sample_id: int, model: Any) -> Any:
        raise NotImplementedError("Use classification sampling over test positions")


class MTEBEnglishRetrievalAdapter(BenchmarkAdapter):
    """Official MTEB retrieval with full corpus fixed and query-only subsampling."""

    def __init__(self, task_names: Sequence[str] | None = None,
                 eval_split: str | None = None, cache_path: str | Path | None = None):
        import mteb

        names = tuple(task_names or ("SciFact",))
        tasks = mteb.get_tasks(tasks=list(names), languages=["eng"], task_types=["Retrieval"])
        matched = {task.metadata.name: task for task in tasks}
        missing = [name for name in names if name not in matched]
        if missing:
            raise ValueError(f"Unsupported or non-English retrieval tasks: {missing}")
        self.tasks = matched
        self._eval_split = eval_split
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._spec = BenchmarkSpec(
            "MTEB-English-Retrieval", "embedding", "ndcg_at_10",
            0.0, 1.0, "test_query", tuple(names),
            {"languages": ("eng",), "task_type": "Retrieval",
             "full_corpus_fixed": True, "queries_subsampled": True,
             "contract": RETRIEVAL_CONTRACT.__dict__},
        )

    @property
    def spec(self) -> BenchmarkSpec:
        return self._spec

    def load(self, task_name: str, split: str | None = None):
        task = self.tasks[task_name]
        task.load_data()
        chosen = split or self._eval_split or task.metadata.eval_splits[-1]
        subset = next(iter(task.dataset))
        split_data = task.dataset[subset][chosen]
        corpus = split_data["corpus"]
        queries = split_data["queries"]
        qrels = split_data["relevant_docs"]
        return task, corpus, queries, qrels

    def _rank_full_corpus(self, model: Any, corpus, queries,
                          qrels, top_k: int = 10,
                          query_indices: Sequence[int] | None = None,
                          cache: bool = True) -> tuple[float, dict[str, dict[str, float]]]:
        corpus_text = [f"{title} {text}".strip() if title else text
                       for title, text in zip(corpus["title"] if "title" in corpus.column_names else [""] * len(corpus),
                                               corpus["text"])]
        query_indices = list(range(len(queries))) if query_indices is None else list(query_indices)
        corpus_ids = [str(value) for value in corpus["id"]]
        query_ids = [str(queries["id"][i]) for i in query_indices]
        query_text = [str(queries["text"][i]) for i in query_indices]

        cache_prefix = corpus_ids[0] + ":" + str(len(corpus)) + ":" + model.config.name
        corpus_emb = None
        query_emb = None
        cache_hit = False
        if cache and self._cache_path is not None:
            import hashlib
            digest = hashlib.sha256(cache_prefix.encode()).hexdigest()[:16]
            path = self._cache_path / f"retrieval-corpus-{digest}.npz"
            self._cache_path.mkdir(parents=True, exist_ok=True)
            if path.exists():
                corpus_emb = np.load(path)["embeddings"]
                cache_hit = True

        if corpus_emb is None:
            corpus_emb = np.asarray(model.encode(corpus_text), dtype=float)
            if cache and self._cache_path is not None:
                np.savez(path, embeddings=corpus_emb)

        query_emb = np.asarray(model.encode(query_text), dtype=float)

        corpus_emb = corpus_emb / np.maximum(np.linalg.norm(corpus_emb, axis=1, keepdims=True), 1e-12)
        query_emb = query_emb / np.maximum(np.linalg.norm(query_emb, axis=1, keepdims=True), 1e-12)
        scores = query_emb @ corpus_emb.T

        run = {}
        for q_pos, qid in enumerate(query_ids):
            order = np.argsort(-scores[q_pos], kind="stable")[:top_k]
            run[qid] = {corpus_ids[d_pos]: float(scores[q_pos, d_pos]) for d_pos in order}

        qrels_subset = {qid: {doc_id: int(rel) for doc_id, rel in qrels.get(qid, {}).items()}
                        for qid in query_ids}
        evaluator = pytrec_eval.RelevanceEvaluator(qrels_subset, {"ndcg_cut.10"})
        measured = evaluator.evaluate(run)
        values = [float(row["ndcg_cut_10"]) for row in measured.values()]
        return (float(np.mean(values)) if values else 0.0), run

    def full_benchmark_score(self, model: Any, task_name: str | None = None,
                             split: str | None = None) -> float:
        _, corpus, queries, qrels = self.load(task_name or next(iter(self.tasks)), split)
        score, _ = self._rank_full_corpus(model, corpus, queries, qrels)
        return score

    def evaluate_sample(self, sample_id: int, model: Any) -> Any:
        raise NotImplementedError("Use query_indices in _rank_full_corpus")


MTEBClassificationAdapter = MTEBEnglishClassificationAdapter
MTEBRetrievalAdapter = MTEBEnglishRetrievalAdapter

__all__ = [
    "SUPPORTED_TASK_TYPES", "UNSUPPORTED_TASK_TYPES", "TaskSamplingContract",
    "CLASSIFICATION_CONTRACT", "RETRIEVAL_CONTRACT",
    "MTEBEnglishClassificationAdapter", "MTEBEnglishRetrievalAdapter",
    "MTEBClassificationAdapter", "MTEBRetrievalAdapter",
]
