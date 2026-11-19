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
from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log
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


# Inspect providers whose HTTP client takes a `client_timeout` (seconds per request)
CLIENT_TIMEOUT_PROVIDERS = ("openai", "openai-api", "vllm")


def log_names(log_dir: str) -> set[str]:
    """The log files in a folder (empty if the folder does not exist yet)."""
    try:
        return {info.name for info in list_eval_logs(log_dir)}
    except FileNotFoundError:
        return set()


def interrupted_log(log_dir: str, model_name: str, before: set[str]) -> EvalLog | None:
    """The log of a run that was interrupted, with the samples that had finished.

    When a run is interrupted (Ctrl+C, a closed terminal), Inspect returns nothing, but it has
    written a log with status `cancelled` holding every sample finished by then. This finds it:
    the newest log for this model that was not in the folder before the run started.
    """
    for info in list_eval_logs(log_dir):  # newest first
        if info.name in before:
            continue
        if read_eval_log(info, header_only=True).eval.model == model_name:
            return read_eval_log(info)
    return None


def scores_from_log(
    log: EvalLog, item_ids: Sequence[str], scorer: str = "", value_key: str | None = None
) -> tuple[dict[str, float], dict[str, str]]:
    """The scores of a log's samples, and for every other item what went wrong.

    Only the items of `item_ids` are returned. A sample with an error, or without the score
    asked for, is reported as failed; so is an item the log has no sample for.
    """
    wanted = set(item_ids)
    scores: dict[str, float] = {}
    failed: dict[str, str] = {}
    for sample in log.samples or []:
        item = str(sample.id)
        if item not in wanted:
            continue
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
            scores[item] = _score(reported[name].value, value_key)
        except ValueError as problem:
            failed[item] = str(problem)
    overall = log.error.message if log.error is not None else f"the run ended as '{log.status}'"
    for item in item_ids:
        if item not in scores and item not in failed:
            failed[item] = overall
    return scores, failed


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
        If the run is interrupted, the samples finished by then are returned and the outcome
        says `interrupted`.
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
        if config.endpoint.max_retries is not None:
            options["max_retries"] = config.endpoint.max_retries
        source = f"inspect_ai {metadata.version('inspect_ai')}; task {spec.inspect.task}"
        if task.version:
            source += f" version {task.version}"
        model_name = config.endpoint.inspect_name(model)
        if config.endpoint.request_timeout:
            options["attempt_timeout"] = config.endpoint.request_timeout
            # these providers cut a request off themselves (after 10 minutes by default),
            # so a longer limit has to be given to their client as well
            if model_name.split("/")[0] in CLIENT_TIMEOUT_PROVIDERS:
                options["model_args"] = {"client_timeout": config.endpoint.request_timeout}
        before = log_names(config.log_dir)
        try:
            logs = inspect_eval(
                chosen,
                model=model_name,
                log_dir=config.log_dir,
                display="none",
                fail_on_error=False,  # a failed sample is recorded; the others go on
                **options,
            )
        except Exception as problem:  # noqa: BLE001 - whatever stops Inspect is reported, loudly
            reason = f"{type(problem).__name__}: {problem}"
            return RunOutcome({}, dict.fromkeys(item_ids, reason), source=source)

        # An interrupted run comes back empty; what it finished is in the log it wrote.
        log = logs[0] if logs else interrupted_log(config.log_dir, model_name, before)
        if log is None:
            reason = "the run was interrupted before anything was written"
            return RunOutcome({}, dict.fromkeys(item_ids, reason), source=source, interrupted=True)
        scores, failed = scores_from_log(log, item_ids, scorer, value_key or None)
        return RunOutcome(
            scores,
            failed,
            log=str(log.location),
            source=source,
            interrupted=not logs or log.status == "cancelled",
        )
