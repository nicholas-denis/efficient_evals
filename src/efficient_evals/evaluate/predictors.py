"""Replay predictors on systems whose full results are known: how good are the predictions?

A predictor (`efficient_evals.predict`) gives a system's expected score on every item. Before
an estimator is built on one, this measures the predictions themselves. For each task, each
predictor, each number n of observed items and each replication:

    1. n items of the task are drawn at random and the target systems' scores on them are
       shown to the predictor, together with their full results on the other tasks of the
       suite (for a predictor that learns across benchmarks);
    2. the predictions are compared, on the items that were NOT shown, with the scores.

What is reported, per task, predictor and n:

    brier        mean squared difference between prediction and score on the unseen items
    log_loss     mean of -[y log f + (1 - y) log(1 - f)] there, predictions clipped to
                 [0.001, 0.999]; for right/wrong scores
    score_mae    mean absolute error of the benchmark score the predictions imply: the observed
                 scores kept, the predictions used for every other item (the plug-in estimate)
    score_bias   the mean of that error, with its sign
    mean_mae     the same error for the plain mean of the n observed items, for comparison
    selected     for `selected_sources`: how many history systems it kept per target, on average
    stable       ... and the share of those kept in every resample

With n = 0 nothing of the task is shown. Predictors that cannot predict from nothing are left
out at that budget.

Two ways of forming history and targets:

    a split        the systems are divided once into history and targets, as in a study
    leave one out  each system is the target in turn and the history is all the others; used
                   for the few models run here

Nothing is pooled over tasks: every row is one task.
"""

from __future__ import annotations

import csv
import dataclasses
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from efficient_evals.data.matrix import load_scores
from efficient_evals.data.result_cache import ResultCache
from efficient_evals.data.splits import split_systems
from efficient_evals.data.suite import Suite
from efficient_evals.predict.base import Predictor, imputed_score
from efficient_evals.registry import build_predictor
from efficient_evals.run.config import load_definitions

from .study import SplitSpec, SuiteSpec, benchmark_results, resolve_context

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


@dataclass(frozen=True)
class PredictorRow:
    """How one predictor did on one task with n observed items."""

    task: str
    predictor: str
    n: int
    items: int
    history: int  # history systems (the average over targets, with leave-one-out)
    targets: int
    replications: int
    brier: float
    log_loss: float
    score_mae: float
    score_bias: float
    mean_mae: float | None  # None at n = 0: there is no observed mean
    selected: float | None
    stable: float | None
    seconds: float


@dataclass
class _Tally:
    squared: list[float] = dataclasses.field(default_factory=list)
    log: list[float] = dataclasses.field(default_factory=list)
    error: list[FloatArray] = dataclasses.field(default_factory=list)
    mean_error: list[FloatArray] = dataclasses.field(default_factory=list)
    kept: list[float] = dataclasses.field(default_factory=list)
    stable: list[float] = dataclasses.field(default_factory=list)
    weights: list[int] = dataclasses.field(default_factory=list)  # targets behind each entry


def replay_predictors(
    predictors: Mapping[str, Predictor],
    folds: Sequence[tuple[Suite, Suite]],
    task: str,
    budgets: Sequence[int],
    *,
    replications: int = 5,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[PredictorRow], dict[str, str]]:
    """Measure every predictor on one task; see the module docstring.

    folds  pairs (history, targets) of suites over the same tasks. One pair for a split; one
           per system for leave-one-out. The measures are taken over the targets of all pairs.
    Returns the rows, and for anything left out the reason.
    """
    say = progress or (lambda _line: None)
    rows: list[PredictorRow] = []
    skipped: dict[str, str] = {}
    n_items = folds[0][1][task].frame.N
    for name, predictor in predictors.items():
        started = time.perf_counter()
        tallies = {n: _Tally() for n in budgets if n < n_items}
        for n in budgets:
            if n >= n_items:
                skipped[f"budget {n}"] = f"task '{task}' has only {n_items} items"
        for history, targets in folds:
            frame = targets[task].frame
            scores = np.asarray(targets[task].scores, dtype=np.float64)
            truth = scores.mean(axis=1)
            elsewhere = {
                other: (np.arange(targets[other].frame.N), np.asarray(targets[other].scores))
                for other in targets.task_names
                if other != task
            }
            try:
                fitted = predictor.fit(frame, history=history[task])
            except (ValueError, ImportError) as problem:
                skipped[name] = str(problem)
                break
            for n, tally in tallies.items():
                for rep in range(replications if n else 1):
                    rng = np.random.default_rng([seed, n, rep])
                    shown = np.sort(rng.choice(frame.N, size=n, replace=False))
                    try:
                        predicted = np.asarray(
                            fitted.predict(shown, scores[:, shown], elsewhere or None),
                            dtype=np.float64,
                        )
                    except ValueError as problem:
                        skipped[f"{name} at n = {n}"] = str(problem)
                        break
                    unseen = np.ones(frame.N, dtype=bool)
                    unseen[shown] = False
                    f, y = predicted[:, unseen], scores[:, unseen]
                    clipped = np.clip(f, 1e-3, 1 - 1e-3)
                    tally.squared.append(float(((f - y) ** 2).mean()))
                    tally.log.append(
                        float(-(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)).mean())
                    )
                    tally.error.append(imputed_score(predicted, shown, scores[:, shown]) - truth)
                    if n:
                        tally.mean_error.append(scores[:, shown].mean(axis=1) - truth)
                    tally.weights.append(len(scores))
                    select = getattr(fitted, "select", None)
                    if select is not None and rep == 0:
                        chosen = select(shown, scores[:, shown], elsewhere or None)
                        tally.kept.append(float(chosen.kept.sum(axis=1).mean()))
                        kept = chosen.kept.sum()
                        always = (chosen.frequency[chosen.kept] >= 1.0).sum()
                        tally.stable.append(float(always / kept) if kept else float("nan"))
        if name in skipped:
            say(f"  {name}: skipped ({skipped[name]})")
            continue
        seconds = time.perf_counter() - started
        for n, tally in tallies.items():
            if not tally.error:
                continue
            weights = np.asarray(tally.weights, dtype=np.float64)
            errors = np.concatenate(tally.error)
            row = PredictorRow(
                task=task,
                predictor=name,
                n=n,
                items=n_items,
                history=int(round(float(np.mean([h.n_systems for h, _ in folds])))),
                targets=sum(t.n_systems for _, t in folds),
                replications=replications if n else 1,
                brier=float(np.average(tally.squared, weights=weights)),
                log_loss=float(np.average(tally.log, weights=weights)),
                score_mae=float(np.abs(errors).mean()),
                score_bias=float(errors.mean()),
                mean_mae=float(np.abs(np.concatenate(tally.mean_error)).mean())
                if tally.mean_error
                else None,
                selected=float(np.mean(tally.kept)) if tally.kept else None,
                stable=float(np.nanmean(tally.stable)) if tally.stable else None,
                seconds=seconds,
            )
            rows.append(row)
            say(format_predictor_row(row))
    return rows, skipped


def format_predictor_row(row: PredictorRow) -> str:
    line = (
        f"  {row.predictor:28s} n = {row.n:4d}  Brier {row.brier:.4f}  log loss {row.log_loss:.4f}  "
        f"score MAE {row.score_mae:.4f}  bias {row.score_bias:+.4f}"
    )
    if row.mean_mae is not None:
        line += f"  (plain mean {row.mean_mae:.4f})"
    if row.selected is not None:
        line += f"  kept {row.selected:.1f}, always {row.stable:.0%}"
    return line


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictorStudyConfig(_Strict):
    """A predictor study: which results, which predictors, how many items shown.

    Give `suite` (cached tasks, replayed on the systems they share, divided by `split`) or
    `benchmarks` (benchmarks run here, on the models with full results on all of them, each
    held out in turn). `hold_out` limits the tasks that are predicted; the others still serve
    as the "other benchmarks" a predictor may learn from.
    """

    cache_dir: str = "data/cache"
    suite: SuiteSpec | None = None
    benchmarks: list[str] = Field(default_factory=list)
    definitions: str = "configs/benchmarks.yaml"
    split: SplitSpec = Field(default_factory=SplitSpec)
    hold_out: list[str] = Field(default_factory=list)
    budgets: list[int] = Field(min_length=1)
    replications: int = Field(default=5, ge=1)
    seed: int = 0
    # each a predictor config ({kind: ..., ...}) with a `name` of its own
    predictors: list[dict[str, Any]] = Field(min_length=1)
    output: str | None = None

    @model_validator(mode="after")
    def _check(self) -> PredictorStudyConfig:
        if (self.suite is None) == (not self.benchmarks):
            raise ValueError("give either `suite` or `benchmarks`")
        if min(self.budgets) < 0:
            raise ValueError("budgets are numbers of items, 0 or more")
        names = [str(entry.get("name", entry.get("kind"))) for entry in self.predictors]
        if len(set(names)) != len(names):
            raise ValueError(f"predictor names must be unique, got {names}")
        self.built()
        return self

    def built(self) -> dict[str, Predictor]:
        out = {}
        for entry in self.predictors:
            spec = dict(entry)
            name = str(spec.pop("name", spec.get("kind")))
            out[name] = build_predictor(spec)
        return out


def load_predictor_study(path: str | Path) -> PredictorStudyConfig:
    return PredictorStudyConfig.model_validate(
        yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    )


def run_predictor_study(
    config: PredictorStudyConfig,
    *,
    cache: ResultCache | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[PredictorRow], dict[str, str]]:
    """Run the study of a config; the rows are also written to `config.output` after each task."""
    say = progress or (lambda _line: None)
    own_cache = cache is None
    store = ResultCache(config.cache_dir) if cache is None else cache
    try:
        if config.suite is not None:
            specs = {task.task: task for task in config.suite.specs()}
            full = Suite.of(
                config.suite.name,
                {
                    name: load_scores(
                        store,
                        name,
                        resolve_context(store, name, task.context),
                        item_weights=task.item_weights,
                    )
                    for name, task in specs.items()
                },
            )
            overall = np.mean(list(full.truth().values()), axis=0)
            split = split_systems(
                full.systems,
                kind=config.split.kind,
                targets=config.split.targets,
                seed=config.split.seed,
                meta=store.system_meta(),
                truth=overall,
            )
            targets = full.subset(split.targets[: config.split.max_targets])
            folds = [(full.subset(split.history), targets)]
            how = f"{folds[0][0].n_systems:,d} history and {targets.n_systems:,d} target systems"
        else:
            definitions = load_definitions(config.definitions)
            matrices = {}
            for name in config.benchmarks:
                if name not in definitions:
                    raise ValueError(f"benchmark '{name}' is not defined in {config.definitions}")
                matrices[name] = benchmark_results(
                    store, config.cache_dir, definitions[name], name
                )[3]
            full = Suite.of("run-here", matrices)
            if full.n_systems < 3:
                raise ValueError(
                    "leave-one-out needs at least 3 models with full results on all benchmarks"
                )
            folds = [
                (full.subset([s for s in full.systems if s != held]), full.subset([held]))
                for held in full.systems
            ]
            how = f"{full.n_systems} models, each held out in turn"
        tasks = config.hold_out or list(full.task_names)
        unknown = [task for task in tasks if task not in full.task_names]
        if unknown:
            raise ValueError(f"hold_out names tasks that are not in the study: {unknown}")
        rows: list[PredictorRow] = []
        skipped: dict[str, str] = {}
        for task in tasks:
            say(f"{task}: {full[task].frame.N:,d} items; {how}")
            found, left_out = replay_predictors(
                config.built(),
                folds,
                task,
                config.budgets,
                replications=config.replications,
                seed=config.seed,
                progress=say,
            )
            rows.extend(found)
            skipped.update({f"{task}: {what}": why for what, why in left_out.items()})
            if config.output:
                write_predictor_csv(rows, config.output)
        return rows, skipped
    finally:
        if own_cache:
            store.close()


def write_predictor_csv(rows: Sequence[PredictorRow], path: str | Path) -> None:
    """One row per task, predictor and number of observed items."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[f.name for f in dataclasses.fields(PredictorRow)]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(dataclasses.asdict(row))
