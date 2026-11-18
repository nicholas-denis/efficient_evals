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

from efficient_evals.data.cache_keys import scope_hash
from efficient_evals.data.matrix import load_scores
from efficient_evals.data.result_cache import ResultCache
from efficient_evals.data.splits import split_systems
from efficient_evals.estimate.base import ScoreTypeError
from efficient_evals.registry import build_method

from .replay import BudgetSummary, ReplayResult, format_summary, replay, summarise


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
    # items per system: whole numbers are counts, numbers with a decimal point are shares of the task
    budgets: list[int | float] = Field(min_length=1)
    replications: int = Field(default=1000, ge=1)
    level: float = Field(default=0.95, gt=0, lt=1)
    seed: int = 0
    # each as `build_method` expects; a method may add `replications` to override the study's
    methods: list[dict[str, Any]] = Field(min_length=1)
    output: str | None = None  # where to write the summary table (CSV)
    # a directory to write every replication to (one file per task and method, plus index.json)
    save_replications: str | None = None

    @model_validator(mode="after")
    def _check(self) -> StudyConfig:
        for budget in self.budgets:
            if isinstance(budget, float) and not 0 < budget <= 1:
                raise ValueError(f"a budget given as a share must lie in (0, 1], got {budget}")
            if not isinstance(budget, float) and budget < 1:
                raise ValueError(f"a budget given as a count must be at least 1, got {budget}")
        names = []
        for entry in self.methods:
            method_config, replications = split_method(entry)
            if replications is not None and replications < 1:
                raise ValueError("a method's replications must be at least 1")
            names.append(str(build_method(method_config).name))  # also validates the method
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


def split_method(entry: Mapping[str, Any]) -> tuple[dict[str, Any], int | None]:
    """A method entry of a study config: the method itself, and its own replications if given."""
    method_config = dict(entry)
    replications = method_config.pop("replications", None)
    return method_config, None if replications is None else int(replications)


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


def resolve_budgets(budgets: Sequence[int | float], n_items: int) -> list[int]:
    """Budgets as item counts for a task of `n_items` items.

    A float is a share of the task, rounded to the nearest item (at least 1). Counts larger
    than the task are dropped, and repeats are removed.
    """
    counts: list[int] = []
    for budget in budgets:
        n = max(1, int(n_items * budget + 0.5)) if isinstance(budget, float) else budget
        if n <= n_items and n not in counts:
            counts.append(n)
    return counts


def run_study(
    config: StudyConfig,
    *,
    cache: ResultCache | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[TaskResult]:
    """Replay every method of the config on every task; one `TaskResult` per task.

    A method that cannot handle a task's scores (an interval for binary scores on a graded
    task) and a budget larger than the task are left out and listed in `skipped`.

    With `save_replications` set, a study can be interrupted and run again: a replay already
    saved for the same task, method and settings is loaded instead of recomputed. The summary
    table and the index of saved replays are rewritten after every task, so finished tasks
    are never lost.
    """
    say = progress or (lambda _line: None)
    own_cache = cache is None
    store = ResultCache(config.cache_dir) if cache is None else cache
    results = []
    saved: list[dict[str, Any]] = []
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
                if not isinstance(n, float) and n > scores.frame.N
            }
            budgets = resolve_budgets(config.budgets, scores.frame.N)
            summaries: list[BudgetSummary] = []
            for entry in config.methods if budgets else []:
                method_config, own_replications = split_method(entry)
                method = build_method(method_config)
                replications = own_replications or config.replications
                name = f"{spec.task}-{scope_hash(spec.task, context)[:8]}-{method.name}.npz"
                signature = {  # everything that determines the numbers of this replay
                    "task": spec.task,
                    "context": context,
                    "method": method_config,
                    "split": config.split.model_dump(),
                    "targets": [[s.provider, s.model] for s in targets.systems],
                    "history": history.n_systems,
                    "budgets": budgets,
                    "replications": replications,
                    "seed": config.seed,
                    "level": config.level,
                }
                outcome = _saved_replay(config.save_replications, name, signature)
                if outcome is not None:
                    say(f"  {method.name}: reusing saved replications")
                else:
                    try:
                        outcome = replay(
                            method,
                            targets,
                            budgets,
                            history=history,
                            replications=replications,
                            seed=config.seed,
                            level=config.level,
                        )
                    except ScoreTypeError as problem:
                        skipped[method.name] = str(problem)
                        say(f"  {method.name}: skipped ({problem})")
                        continue
                    if config.save_replications:
                        folder = Path(config.save_replications)
                        outcome.save(folder / name)
                        # written last: a replay without it is not trusted
                        (folder / f"{name}.json").write_text(
                            json.dumps(signature, sort_keys=True), encoding="utf-8"
                        )
                if config.save_replications:
                    saved.append(
                        {
                            "file": name,
                            "task": spec.task,
                            "context": context,
                            "method": method.name,
                            "method_config": method_config,
                            "items": scores.frame.N,
                            "history": history.n_systems,
                            "targets": targets.n_systems,
                        }
                    )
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
            _write_outputs(config, results, saved)  # after every task, so nothing finished is lost
    finally:
        if own_cache:
            store.close()
    if config.save_replications:
        say(f"{len(saved)} replays in {config.save_replications}")
    if config.output:
        say(f"summary written to {config.output}")
    return results


def _saved_replay(
    folder: str | None, name: str, signature: Mapping[str, Any]
) -> ReplayResult | None:
    """A replay saved by an earlier run of the same study, if its settings are exactly these."""
    if not folder:
        return None
    path = Path(folder) / name
    note = Path(folder) / f"{name}.json"
    if not (path.exists() and note.exists()):
        return None
    try:
        if json.loads(note.read_text(encoding="utf-8")) != json.loads(json.dumps(signature)):
            return None
        return ReplayResult.load(path)
    except (OSError, ValueError, KeyError):  # unreadable or half-written: compute it again
        return None


def _write_outputs(
    config: StudyConfig, results: Sequence[TaskResult], saved: Sequence[Mapping[str, Any]]
) -> None:
    if config.save_replications:
        folder = Path(config.save_replications)
        folder.mkdir(parents=True, exist_ok=True)
        index = {"config": config.model_dump(), "replays": list(saved)}
        (folder / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    if config.output:
        write_summary_csv(results, config.output)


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
