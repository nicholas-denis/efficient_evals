from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inspect_ai import Task, eval, task
from inspect_ai.dataset import Dataset, FieldSpec, MemoryDataset, Sample, hf_dataset
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

DEFAULT_MMLU_DATASET = "cais/mmlu"
DEFAULT_MMLU_SPLIT = "test"


def _answer_letter(answer: Any, choices: list[str]) -> str:
    if isinstance(answer, str):
        normalized = answer.strip().upper()
        if not normalized:
            return "A"
        if normalized.isalpha():
            if normalized[0].isalpha():
                return normalized[0].upper()
        if normalized.isdigit():
            index = int(normalized)
            if 0 <= index < len(choices):
                return chr(ord("A") + index)
            return chr(ord("A") + min(index, len(choices) - 1))
    if isinstance(answer, int):
        index = answer
        if 0 <= index < len(choices):
            return chr(ord("A") + index)
        return "A"
    return "A"


def _clean_choices(raw_choices: Any) -> list[str]:
    if raw_choices is None:
        return []
    if isinstance(raw_choices, str):
        return [piece.strip() for piece in raw_choices.split("|") if piece.strip()]
    if not isinstance(raw_choices, list):
        return [str(raw_choices)]
    return [str(choice).strip() for choice in raw_choices if str(choice).strip()]


def _record_to_sample(record: dict[str, Any], index: int) -> Sample:
    question = str(record.get("question") or record.get("prompt") or "")
    subject = str(record.get("subject") or record.get("category") or "unknown")
    choices = _clean_choices(record.get("choices") or record.get("options"))
    if not choices:
        raise ValueError(f"Sample {index} is missing a valid choices field")

    answer = record.get("answer")
    target = _answer_letter(answer, choices)
    sample_id = str(record.get("id") or f"{subject}-{index}")

    metadata = {
        "subject": subject,
        "source": "mmlu",
        "index": index,
        "question_id": sample_id,
    }
    return Sample(
        input=question,
        choices=choices,
        target=target,
        id=sample_id,
        metadata=metadata,
    )


def load_fixture_dataset(fixture_path: str | Path, *, subject: str | None = None, limit: int | None = None) -> Dataset:
    path = Path(fixture_path)
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            if subject and str(record.get("subject") or "").lower() != str(subject).lower():
                continue
            records.append(_record_to_sample(record, index))

    dataset = MemoryDataset(records)
    if limit is not None:
        dataset = dataset[: min(limit, len(dataset))]
    return dataset


def load_mmlu_dataset(
    *,
    subject: str | None = None,
    split: str = DEFAULT_MMLU_SPLIT,
    limit: int | None = None,
    dataset_name: str = DEFAULT_MMLU_DATASET,
    fixture_path: str | Path | None = None,
    trust: bool = True,
) -> Dataset:
    """Load the official MMLU dataset from Hugging Face, or a local fixture for smoke tests."""
    if fixture_path is not None:
        return load_fixture_dataset(fixture_path, subject=subject, limit=limit)

    dataset = hf_dataset(
        dataset_name,
        split=split,
        trust=trust,
        sample_fields=FieldSpec(
            id="id",
            input="question",
            choices="choices",
            target="answer",
            metadata=["subject"],
        ),
    )

    if subject is not None:
        dataset = dataset.filter(
            lambda sample: str((sample.metadata or {}).get("subject") or "").lower()
            == str(subject).lower()
        )
    if limit is not None:
        dataset = dataset[: min(limit, len(dataset))]
    return dataset


def build_mmlu_task(
    *,
    subject: str | None = None,
    split: str = DEFAULT_MMLU_SPLIT,
    limit: int | None = None,
    dataset_name: str = DEFAULT_MMLU_DATASET,
    fixture_path: str | Path | None = None,
    trust: bool = True,
) -> Task:
    dataset = load_mmlu_dataset(
        subject=subject,
        split=split,
        limit=limit,
        dataset_name=dataset_name,
        fixture_path=fixture_path,
        trust=trust,
    )
    return Task(
        dataset=dataset,
        solver=multiple_choice(),
        scorer=choice(),
    )


@task
def mmlu(
    *,
    subject: str | None = None,
    split: str = DEFAULT_MMLU_SPLIT,
    limit: int | None = None,
    dataset_name: str = DEFAULT_MMLU_DATASET,
    fixture_path: str | Path | None = None,
    trust: bool = True,
) -> Task:
    return build_mmlu_task(
        subject=subject,
        split=split,
        limit=limit,
        dataset_name=dataset_name,
        fixture_path=fixture_path,
        trust=trust,
    )


def _summarize_eval_log(log: Any) -> dict[str, Any]:
    score_payload: dict[str, Any] = {}
    if log.results and log.results.scores:
        for score in log.results.scores:
            score_payload[score.name] = {
                metric_name: metric.value for metric_name, metric in score.metrics.items()
            }

    sample_count = 0 if log.samples is None else len(log.samples)
    return {
        "status": log.status,
        "samples_evaluated": sample_count,
        "scores": score_payload,
        "model": getattr(log.eval, "model", None),
    }


def export_eval_results(logs: list[Any], output_path: str | Path) -> dict[str, Any]:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_count": len(logs),
        "logs": [_summarize_eval_log(log) for log in logs],
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small MMLU smoke evaluation with Inspect AI.")
    parser.add_argument("--model", default="google/flan-t5-small", help="Public HF model identifier to evaluate (for example: google/flan-t5-small).")
    parser.add_argument("--subject", default=None, help="Optional MMLU subject filter.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of samples to evaluate.")
    parser.add_argument("--dataset", default=DEFAULT_MMLU_DATASET, help="Hugging Face dataset name for the benchmark.")
    parser.add_argument("--split", default=DEFAULT_MMLU_SPLIT, help="Dataset split to read (typically test).")
    parser.add_argument("--fixture", default=None, help="Optional fixture JSONL path for smoke tests.")
    parser.add_argument("--output", default="artifacts/mmlu_eval.json", help="Path for the structured export JSON.")
    parser.add_argument("--trust", action="store_true", help="Trust remote dataset code for HF loading.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    task_obj = build_mmlu_task(
        subject=args.subject,
        split=args.split,
        limit=args.limit,
        dataset_name=args.dataset,
        fixture_path=args.fixture,
        trust=args.trust,
    )
    logs = eval(
        task_obj,
        model=args.model,
        limit=args.limit,
        log_dir=str(Path(args.output).parent),
        log_format="eval",
        display="plain",
    )
    export_eval_results(logs, args.output)
    print(json.dumps({
        "model": args.model,
        "subject": args.subject,
        "limit": args.limit,
        "output": str(Path(args.output)),
        "log_count": len(logs),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
