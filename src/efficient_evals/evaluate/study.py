"""A study: replay several methods on several cached tasks, as described by one config.

    cache_dir: data/cache
    tasks:
      - {task: gsm8k, context: {harness: open-llm-leaderboard-v1}}
    split: {kind: random, targets: 0.3, seed: 0, max_targets: 400}
    budgets: [50, 200, 500]
    replications: 1000
    level: 0.95
    seed: 0
    methods:
      - name: srs-t
        selectors: [{kind: srs}]
        estimator: {kind: srs_mean, interval: t}
    output: reports/srs.csv

Every choice that affects a number is in the config, so a config plus the cache reproduces
the results exactly.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from efficient_evals.data.matrix import load_scores
from efficient_evals.data.result_cache import ResultCache
from efficient_evals.data.splits import split_systems
from efficient_evals.estimate.base import ScoreTypeError
from efficient_evals.registry import build_method

from .replay import BudgetSummary, format_summary, replay, summarise


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt key is an error, not silently ignored


class TaskSpec(_Strict):
    """A cached task. `context` may be partial if it still identifies one cached version."""

    task: str
    context: dict[str, Any] = Field(default_factory=dict)


class SplitSpec(_Strict):
    """How systems are divided into history and targets."""

    kind: Literal["random", "chronological", "top_score"] = "random"
    targets: int | float = 0.3  # a count, or a share of the systems
    seed: int = 0
    max_targets: int | None = Field(default=None, ge=1)  # use only the first so many targets


class StudyConfig(_Strict):
    """Everything that defines a replay study."""

    cache_dir: str = "data/cache"
    tasks: list[TaskSpec] = Field(min_length=1)
    split: SplitSpec = Field(default_factory=SplitSpec)
    budgets: list[int] = Field(min_length=1)
    replications: int = Field(default=1000, ge=1)
    level: float = Field(default=0.95, gt=0, lt=1)
    seed: int = 0
    methods: list[dict[str, Any]] = Field(min_length=1)  # each as `build_method` expects
    output: str | None = None  # where to write the summary table (CSV)

    @model_validator(mode="after")
    def _check(self) -> StudyConfig:
        if any(n < 1 for n in self.budgets):
            raise ValueError("budgets must be positive")
        names = [str(build_method(m).name) for m in self.methods]  # also validates each method
        if len(set(names)) != len(names):
            raise ValueError(f"method names must be unique, got {names}")
        return self


@dataclass(frozen=True)
class TaskResult:
    """The outcome of a study on one task."""

    task: str
    context: dict[str, Any]
    items: int
    history: int
    targets: int
    target_scores: tuple[float, float]  # lowest and highest true score among the targets
    summaries: tuple[BudgetSummary, ...]  # one per method and budget
    skipped: dict[str, str]  # method or budget -> why it was left out
    seconds: float


def load_study(path: str | Path) -> StudyConfig:
    """Read and validate a study config from a YAML file."""
    return StudyConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def resolve_context(
    cache: ResultCache, task: str, partial: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The full context of the one cached version of `task` that agrees with `partial`."""
    wanted = dict(partial or {})
    versions = [ctx for name, ctx in cache.scopes() if name == task]
    matches = [ctx for ctx in versions if all(ctx.get(k) == v for k, v in wanted.items())]
    if len(matches) == 1:
        return matches[0]
    if not versions:
        known = sorted({name for name, _ in cache.scopes()})
        raise KeyError(f"task '{task}' is not in the cache; cached tasks: {known}")
    listing = "; ".join(json.dumps(ctx, sort_keys=True) for ctx in versions)
    raise KeyError(
        f"context {wanted} matches {len(matches)} cached versions of task '{task}', need exactly "
        f"one. Cached versions: {listing}"
    )


def run_study(
    config: StudyConfig,
    *,
    cache: ResultCache | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[TaskResult]:
    """Replay every method of the config on every task; one `TaskResult` per task.

    A method that cannot handle a task's scores (an interval for binary scores on a graded
    task) and a budget larger than the task are left out and listed in `skipped`.
    """
    say = progress or (lambda _line: None)
    own_cache = cache is None
    store = ResultCache(config.cache_dir) if cache is None else cache
    results = []
    try:
        for spec in config.tasks:
            started = time.perf_counter()
            context = resolve_context(store, spec.task, spec.context)
            scores = load_scores(store, spec.task, context)
            split = split_systems(
                scores.systems,
                kind=config.split.kind,
                targets=config.split.targets,
                seed=config.split.seed,
                meta=store.system_meta(),
                truth=scores.truth(),
            )
            chosen = split.targets[: config.split.max_targets]
            history = scores.subset(systems=split.history)
            targets = scores.subset(systems=chosen)
            truth = targets.truth()
            say(
                f"{spec.task} ({context.get('harness', 'no harness')}): {scores.frame.N:,d} items, "
                f"{history.n_systems:,d} history and {targets.n_systems:,d} target systems"
            )

            skipped = {
                f"budget {n}": f"the task has only {scores.frame.N} items"
                for n in config.budgets
                if n > scores.frame.N
            }
            budgets = [n for n in config.budgets if n <= scores.frame.N]
            summaries: list[BudgetSummary] = []
            for method_config in config.methods if budgets else []:
                method = build_method(method_config)
                try:
                    outcome = replay(
                        method,
                        targets,
                        budgets,
                        history=history,
                        replications=config.replications,
                        seed=config.seed,
                        level=config.level,
                    )
                except ScoreTypeError as problem:
                    skipped[method.name] = str(problem)
                    say(f"  {method.name}: skipped ({problem})")
                    continue
                rows = summarise(outcome)
                summaries.extend(rows)
                say(format_summary(rows))
            results.append(
                TaskResult(
                    task=spec.task,
                    context=context,
                    items=scores.frame.N,
                    history=history.n_systems,
                    targets=targets.n_systems,
                    target_scores=(float(truth.min()), float(truth.max())),
                    summaries=tuple(summaries),
                    skipped=skipped,
                    seconds=time.perf_counter() - started,
                )
            )
    finally:
        if own_cache:
            store.close()
    if config.output:
        write_summary_csv(results, config.output)
        say(f"summary written to {config.output}")
    return results


def write_summary_csv(results: Sequence[TaskResult], path: str | Path) -> None:
    """One row per task, method and budget."""
    fields = ["task", "context", "items", "history", "targets"] + [
        f.name for f in dataclasses.fields(BudgetSummary) if f.name != "targets"
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for row in result.summaries:
                writer.writerow(
                    {
                        **dataclasses.asdict(row),
                        "task": result.task,
                        "context": json.dumps(result.context, sort_keys=True),
                        "items": result.items,
                        "history": result.history,
                        "targets": result.targets,
                    }
                )
