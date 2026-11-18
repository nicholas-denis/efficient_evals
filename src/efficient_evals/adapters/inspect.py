"""The Inspect backend: list a benchmark's items and run some of them for a model.

Inspect (inspect_ai) is the framework that sends prompts to a model and scores the answers.
Its terms, as used here:

    task     a benchmark as Inspect runs it: a dataset, a way of prompting, and a scorer
    sample   one item of the dataset; it has an id
    scorer   turns an answer into a score
    log      the file Inspect writes for a run, with every prompt, answer and score

This module is the only place that imports Inspect. It does three things for
`efficient_evals.run`:

    item_ids   the ids of a task's samples, in dataset order
    preflight  check that the key (and the endpoint address) are set before anything is called
    run        run chosen samples for a model and return their scores

It changes nothing in Inspect. A run is an ordinary Inspect evaluation of the task restricted
to the chosen samples, so its log opens in Inspect's own viewer (`inspect view`).

Generation settings. Nothing is set unless the benchmark definition sets it. Inspect has no
defaults of its own (an unset option is left to the model's provider), so with an empty
`generate:` each model runs at its provider's defaults plus whatever the task itself fixes.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from importlib import metadata
from typing import Any

from dotenv import find_dotenv, load_dotenv
from inspect_ai import Task, task_with
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import value_to_float

from efficient_evals.run.config import BenchmarkSpec, ModelSpec, RunConfig
from efficient_evals.run.evaluate import CallsFailed, RunOutcome


def load_task(spec: BenchmarkSpec) -> Task:
    """The Inspect task a benchmark definition names, built with the definition's arguments.

    `inspect.task` is either `package/name` (the task `name` of an installed package of tasks,
    such as `inspect_evals/gsm8k`) or `module.path:function` for a task function of your own.
    """
    if spec.inspect is None:
        raise ValueError(f"benchmark '{spec.task}' names no Inspect task and cannot be run")
    name = spec.inspect.task
    if ":" in name:
        module_name, _, function = name.partition(":")
    else:
        package, _, function = name.partition("/")
        if not function:
            raise ValueError(
                f"Inspect task '{name}' must be 'package/name' or 'module.path:function'"
            )
        module_name = f"{package}.{function}"
    try:
        factory = getattr(importlib.import_module(module_name), function)
    except (ImportError, AttributeError) as problem:
        raise ValueError(f"cannot find the Inspect task '{name}': {problem}") from problem
    task = factory(**spec.inspect.args)
    if not isinstance(task, Task):
        raise ValueError(f"'{name}' did not return an Inspect task")
    return task


def _samples(task: Task) -> dict[str, Sample]:
    """The task's samples by id (as text), in dataset order. Every sample must have an id."""
    found: dict[str, Sample] = {}
    for position, sample in enumerate(task.dataset):
        if sample.id is None:
            raise ValueError(
                f"sample {position} of the task has no id; items need ids that stay the same "
                "from run to run"
            )
        key = str(sample.id)
        if key in found:
            raise ValueError(f"two samples of the task have the id {key!r}")
        found[key] = sample
    return found


def _score(value: Any, key: str | None) -> float:
    """A sample's score as a number in [0, 1]."""
    if isinstance(value, dict):
        if key is None or key not in value:
            raise ValueError(
                f"the scorer reports several values {sorted(value)}; name one of them as "
                "`scorer: <scorer name>/<value name>` in the benchmark definition"
            )
        value = value[key]
    number = float(value_to_float()(value))
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"score {number} is outside [0, 1]")
    return number


class InspectBackend:
    """Runs benchmarks through Inspect. One instance serves a whole run."""

    def __init__(self) -> None:
        self._tasks: dict[str, tuple[Task, dict[str, Sample]]] = {}

    def _task(self, spec: BenchmarkSpec) -> tuple[Task, dict[str, Sample]]:
        key = spec.model_dump_json()
        if key not in self._tasks:
            task = load_task(spec)
            self._tasks[key] = (task, _samples(task))
        return self._tasks[key]

    def item_ids(self, spec: BenchmarkSpec) -> Sequence[str]:
        return list(self._task(spec)[1])

    def preflight(self, config: RunConfig) -> None:
        """Stop before any call if the key or the endpoint address is not set."""
        load_dotenv(find_dotenv(usecwd=True))  # Inspect reads the same file
        endpoint = config.endpoint
        for name, what in (
            (endpoint.api_key_env, "API key"),
            (endpoint.base_url_env, "endpoint address"),
        ):
            if name and not os.environ.get(name):
                raise CallsFailed(
                    f"the {what} is not set: no value for {name} in the environment or in a "
                    ".env file in the folder you are running from"
                )

    def run(
        self, spec: BenchmarkSpec, model: ModelSpec, item_ids: Sequence[str], config: RunConfig
    ) -> RunOutcome:
        """Evaluate the chosen samples with Inspect and return their scores.

        Calls that fail do not stop the others: each failed sample is reported with its error.
        If Inspect cannot run at all, every item is reported as failed with the reason.
        """
        assert spec.inspect is not None
        task, samples = self._task(spec)
        unknown = [item for item in item_ids if item not in samples]
        if unknown:
            raise ValueError(f"items {unknown[:3]} are not samples of '{spec.inspect.task}'")
        chosen = task_with(
            task, dataset=MemoryDataset([samples[item] for item in item_ids], name=spec.task)
        )
        scorer, _, value_key = (spec.inspect.scorer or "").partition("/")
        options: dict[str, Any] = dict(spec.generate)
        if config.endpoint.headers:
            options["extra_headers"] = dict(config.endpoint.headers)
        if config.endpoint.max_connections:
            options["max_connections"] = config.endpoint.max_connections
        source = f"inspect_ai {metadata.version('inspect_ai')}; task {spec.inspect.task}"
        if task.version:
            source += f" version {task.version}"
        try:
            (log,) = inspect_eval(
                chosen,
                model=config.endpoint.inspect_name(model),
                log_dir=config.log_dir,
                display="none",
                fail_on_error=False,  # a failed sample is recorded; the others go on
                **options,
            )
        except Exception as problem:  # noqa: BLE001 - whatever stops Inspect is reported, loudly
            reason = f"{type(problem).__name__}: {problem}"
            return RunOutcome({}, dict.fromkeys(item_ids, reason), source=source)

        scores: dict[str, float] = {}
        failed: dict[str, str] = {}
        for sample in log.samples or []:
            item = str(sample.id)
            if sample.error is not None:
                failed[item] = sample.error.message
                continue
            reported = sample.scores or {}
            name = scorer or (next(iter(reported)) if len(reported) == 1 else "")
            if name not in reported:
                failed[item] = (
                    f"no score named '{name}' (the task reports {sorted(reported)}); set "
                    "`scorer` in the benchmark definition"
                )
                continue
            try:
                scores[item] = _score(reported[name].value, value_key or None)
            except ValueError as problem:
                failed[item] = str(problem)
        overall = log.error.message if log.error is not None else f"the run ended as '{log.status}'"
        for item in item_ids:
            if item not in scores and item not in failed:
                failed[item] = overall
        return RunOutcome(scores, failed, log=str(log.location), source=source)
