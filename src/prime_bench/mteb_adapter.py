from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr

from .interfaces import BenchmarkAdapter, ModelAdapter
from .types import BenchmarkSpec, Observation


@dataclass(frozen=True)
class STSModelConfig:
    """SentenceTransformer loading and encoding configuration."""

    name: str
    revision: str | None = None
    device: str | None = None
    encode_kwargs: dict[str, Any] | None = None
    model_prompts: dict[str, str] | None = None


class SentenceTransformerAdapter:
    """Local SentenceTransformer-compatible model wrapper."""

    def __init__(self, config: STSModelConfig):
        self.config = config
        self._model = None

    @property
    def spec(self):
        from .types import ModelSpec

        return ModelSpec(self.config.name, "embedding", "local", {
            "revision": self.config.revision,
            "encode_kwargs": dict(self.config.encode_kwargs or {}),
        })

    def load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {}
            if self.config.revision is not None:
                kwargs["revision"] = self.config.revision
            if self.config.device is not None:
                kwargs["device"] = self.config.device
            self._model = SentenceTransformer(self.config.name, **kwargs)
        return self._model

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        model = self.load()
        kwargs = dict(self.config.encode_kwargs or {})
        kwargs.setdefault("convert_to_numpy", True)
        kwargs.setdefault("normalize_embeddings", True)
        kwargs.setdefault("show_progress_bar", False)
        return np.asarray(model.encode(list(sentences), **kwargs), dtype=float)

    def predict(self, prompt: str) -> str:
        raise NotImplementedError("STS models encode pairs; use encode()")


class MTEBEnglishSTSAdapter(BenchmarkAdapter):
    """Official MTEB English STS task adapter with complete labeled-pair selection."""

    DEFAULT_TASK_NAMES = (
        "STSBenchmark.v2",
        "SICK-R",
        "BIOSSES",
        "STS12",
        "STS13",
        "STS14",
        "STS15",
        "STS16",
    )

    def __init__(self, task_names: Sequence[str] | None = None,
                 eval_split: str | None = None,
                 cache_path: str | Path | None = None):
        import mteb

        names = tuple(task_names or self.DEFAULT_TASK_NAMES)
        matched = mteb.get_tasks(tasks=list(names), languages=["eng"], task_types=["STS"])
        matched_names = {task.metadata.name for task in matched}
        missing = [name for name in names if name not in matched_names]
        if missing:
            raise ValueError(f"Unsupported or non-English STS tasks: {missing}")
        self.tasks = {task.metadata.name: task for task in matched}
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._eval_split = eval_split

        first = next(iter(self.tasks.values()))
        self._spec = BenchmarkSpec(
            name="MTEB-English-STS",
            family="embedding",
            metric_name="cosine_spearman",
            metric_min=-1.0,
            metric_max=1.0,
            sample_unit="labeled_sentence_pair",
            task_names=tuple(names),
            metadata={"languages": ("eng",), "task_type": "STS"},
        )

    @property
    def spec(self) -> BenchmarkSpec:
        return self._spec

    def load_pairs(self, task_name: str, split: str | None = None):
        task = self.tasks[task_name]
        task.load_data()
        chosen = split or self._eval_split
        if chosen is None:
            chosen = task.metadata.eval_splits[-1] if task.metadata.eval_splits else "test"
        if chosen not in task.dataset:
            raise ValueError(f"Unknown split {chosen!r}; available: {tuple(task.dataset)}")
        ds = task.dataset[chosen]
        cols = ds.column_names
        if not {"sentence1", "sentence2", "score"}.issubset(cols):
            raise ValueError(f"Task {task_name} does not expose the expected STS pair columns")
        stable_ids = tuple(f"{task_name}:{chosen}:{i}" for i in range(len(ds)))
        sentence1 = list(ds["sentence1"])
        sentence2 = list(ds["sentence2"])
        raw_labels = np.asarray(ds["score"], dtype=float)
        labels = np.asarray([task._normalize(float(v)) for v in raw_labels], dtype=float)
        return stable_ids, sentence1, sentence2, labels

    def encode_full_predictions(self, model: SentenceTransformerAdapter,
                                task_name: str, split: str | None = None,
                                cache: bool = True) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        stable_ids, sentence1, sentence2, labels = self.load_pairs(task_name, split)
        cache_key = f"{task_name}|{split or 'default'}|{model.config.name}|{model.config.revision}"
        if cache and self._cache_path is not None:
            self._cache_path.mkdir(parents=True, exist_ok=True)
            import hashlib
            digest = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
            path = self._cache_path / f"{task_name}-{digest}.npz"
            if path.exists():
                data = np.load(path)
                return data["predictions"], data["labels"], tuple(data["stable_ids"])

        emb1 = model.encode(sentence1)
        emb2 = model.encode(sentence2)
        norms1 = np.linalg.norm(emb1, axis=1)
        norms2 = np.linalg.norm(emb2, axis=1)
        denom = np.maximum(norms1 * norms2, np.finfo(float).eps)
        predictions = np.sum(emb1 * emb2, axis=1) / denom

        if cache and self._cache_path is not None:
            np.savez(path, predictions=predictions, labels=labels,
                     stable_ids=np.asarray(stable_ids, dtype=str))
        return predictions, labels, stable_ids

    def full_benchmark_score(self, model: SentenceTransformerAdapter | None = None,
                             task_name: str | None = None,
                             split: str | None = None) -> float:
        if model is None:
            raise ValueError("model is required for MTEB STS full_benchmark_score")
        name = task_name or self._spec.task_names[0]
        predictions, labels, _ = self.encode_full_predictions(model, name, split)
        result = spearmanr(labels, predictions)
        score = float(result.correlation)
        if not np.isfinite(score):
            return 0.0
        return score

    def evaluate_sample(self, sample_id: int, model: ModelAdapter) -> Observation:
        raise NotImplementedError("Use encode_full_predictions and pair indices for STS sampling")


MTEBSTSAdapter = MTEBEnglishSTSAdapter

__all__ = ["STSModelConfig", "SentenceTransformerAdapter", "MTEBEnglishSTSAdapter", "MTEBSTSAdapter"]
