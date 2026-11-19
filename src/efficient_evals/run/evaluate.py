"""Run models on benchmarks: look each score up in the cache, and run only what is missing.

For every benchmark of a run config:

    1. the benchmark's items are listed (once; the list is then kept beside the cache)
    2. a method chooses which items to run, the same for every model; without a method, all
    3. for every model: the chosen items are looked up in the result cache, the missing ones
       are run through the backend (Inspect), and every score obtained is stored at once
    4. the score on the whole benchmark is estimated from the chosen items' scores

Running the same config again finds every score in the cache and calls nothing.

The output has one row per model and benchmark. Nothing is pooled over benchmarks or models.

A backend is anything that can list a benchmark's items and run some of them for a model.
The real one is `efficient_evals.adapters.inspect.InspectBackend`; tests use a stand-in.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from efficient_evals.data.cache_keys import scope_hash
from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.result_cache import Lookup, ResultCache, SystemKey
from efficient_evals.estimate.mean import Mean
from efficient_evals.method import Method
from efficient_evals.registry import build_method
from efficient_evals.select.fixed import FixedIds

from .config import BenchmarkSpec, ModelSpec, RunConfig, load_definitions
from .history import HistoryInfo, borrowed_items, resolve_cached_context, resolve_history


@dataclass(frozen=True)
class RunOutcome:
    """What came back from running some items for one model.

    scores  item id -> score in [0, 1], for the items that were scored
    failed  item id -> what went wrong, for the others
    log     where the run's log was written (an Inspect log file)
    source  what produced the scores, for the record (package versions, say)
    interrupted  the run was stopped from outside (Ctrl+C) before it finished; `scores`
                 holds what had finished by then
    """

    scores: Mapping[str, float]
    failed: Mapping[str, str] = field(default_factory=dict)
    log: str | None = None
    source: str | None = None
    interrupted: bool = False


class Backend(Protocol):
    """Something that can list a benchmark's items and run some of them for a model."""

    def item_ids(self, spec: BenchmarkSpec) -> Sequence[str]:
        """Every item of the benchmark's dataset, in a fixed order, with stable ids."""
        ...

    def preflight(self, config: RunConfig) -> None:
        """Raise, with a clear message, if calls cannot be made (a key is not set, say)."""
        ...

    def run(
        self, spec: BenchmarkSpec, model: ModelSpec, item_ids: Sequence[str], config: RunConfig
    ) -> RunOutcome:
        """Run the given items for the model and return their scores."""
        ...


class CallsFailed(RuntimeError):
    """Model calls failed. Every score obtained before the failure is already in the cache."""


@dataclass(frozen=True)
class RunRow:
    """One model on one benchmark."""

    benchmark: str
    provider: str
    model: str
    method: str
    n: int  # items the estimate is based on
    N: int  # noqa: N815 - items in the benchmark
    estimate: float | None
    lower: float | None
    upper: float | None
    interval_kind: str
    level: float | None
    cached: int  # chosen items already in the cache
    called: int  # chosen items run now and scored
    failed: int  # chosen items that could not be scored
    history: str  # "none", "same", "borrowed" or "mixed"
    history_systems: int
    history_own: int  # of those, systems measured under the benchmark's own definition
    status: str  # "ok", "dry run", or what went wrong
    log: str | None
    task: str
    context: str  # the benchmark definition the scores are cached under, as JSON
    interval: str = ""  # the name of the interval in `lower` and `upper`, when it has one
    # every interval the estimator computed, as JSON: {name: [lower, upper, kind]}
    intervals: str = ""
    estimator: str = ""  # which estimator a prediction-powered method resolved to


def dataset_items(
    cache: ResultCache, cache_dir: str | Path, spec: BenchmarkSpec, backend: Backend
) -> tuple[dict[str, Any], list[str]]:
    """The context a benchmark is cached under, and all of its items in order.

    For a benchmark that can be run, the items are asked from the backend once and then kept
    in `<cache_dir>/frames/`, so that a later run needs neither the dataset nor the network.
    For a benchmark that exists only as cached results, they are the cached items.
    """
    if not spec.runnable:
        context = resolve_cached_context(cache, spec.task, spec.context)
        return context, cache.items(spec.task, context)
    context = spec.run_context()
    path = Path(cache_dir) / "frames" / f"{spec.task}-{scope_hash(spec.task, context)[:12]}.json"
    if path.exists():
        return context, list(json.loads(path.read_text(encoding="utf-8"))["item_ids"])
    items = [str(item) for item in backend.item_ids(spec)]
    if len(set(items)) != len(items) or not items:
        raise ValueError(f"benchmark '{spec.task}' must have at least one item and unique item ids")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"task": spec.task, "context": context, "item_ids": items}
    path.write_text(json.dumps(record), encoding="utf-8")
    return context, items


def _lookup(
    cache: ResultCache,
    task: str,
    system: SystemKey,
    items: Sequence[str],
    context: Mapping[str, Any],
) -> Lookup:
    try:
        return cache.get(task, system, items, context)
    except KeyError:  # nothing stored under this definition yet
        return Lookup(tuple(items), np.full(len(items), np.nan))


def _loud(say: Callable[[str], None], message: str) -> None:
    bar = "!" * 78
    for line in (bar, "CALLS FAILED", *message.splitlines(), bar):
        say(line)


def run_evaluations(
    config: RunConfig,
    backend: Backend,
    *,
    cache: ResultCache | None = None,
    definitions: Mapping[str, BenchmarkSpec] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[RunRow]:
    """Evaluate every model of the config on every benchmark; one `RunRow` for each pair.

    Scores already in the cache are used as they are. Only missing items are run, and each
    score obtained is stored before anything else happens, so a failed run loses nothing and
    a second run picks up where the first stopped.

    If calls fail, the reason is reported loudly. With `on_error: stop` the rows so far are
    written and `CallsFailed` is raised; with `continue` the row records the failure.

    If a run is interrupted (Ctrl+C), the scores it had obtained are stored, the rows so far
    are written, and `KeyboardInterrupt` is raised: no further model is started.
    """
    say = progress or (lambda _line: None)
    specs = dict(definitions) if definitions is not None else load_definitions(config.definitions)
    unknown = [name for name in config.benchmarks if name not in specs]
    if unknown:
        raise ValueError(f"benchmarks {unknown} are not defined; defined: {sorted(specs)}")
    own_cache = cache is None
    store = ResultCache(config.cache_dir) if cache is None else cache
    targets = [model.system for model in config.models]
    rows: list[RunRow] = []
    checked = False
    try:
        for name in config.benchmarks:
            spec = specs[name]
            context, all_items = dataset_items(store, config.cache_dir, spec, backend)
            items = all_items
            if spec.frame == "borrowed":
                _, _, mapping = borrowed_items(store, spec, all_items)
                items = [item for item in all_items if item in mapping]
                if not items:
                    raise ValueError(f"no item of '{name}' has results in its borrowed history")
            frame = ItemFrame.of(items)

            if config.method is None:
                method = Method("all-items", (FixedIds(items),), Mean())
                history, info = None, HistoryInfo("none", 0, "not needed: every item is run")
                size = None
            else:
                method = build_method(config.method.method_config())
                if method.needs_history or getattr(method.estimator, "uses_history", False):
                    history, info = resolve_history(
                        store,
                        spec,
                        context,
                        frame,
                        all_items,
                        strict=config.history_strict,
                        min_systems=config.min_history,
                        exclude=targets,
                        mix=config.history_mix,
                    )
                else:  # nothing is loaded, and nothing borrowed, for a method that ignores it
                    history, info = None, HistoryInfo("none", 0, "not used by this method")
                wanted = config.method.n
                size = max(1, round(frame.N * wanted)) if isinstance(wanted, float) else wanted
                if size > frame.N:
                    raise ValueError(f"method asks for {size} items; '{name}' has {frame.N}")
            say(f"{name}: {frame.N:,d} items; history: {info.kind} ({info.systems:,d} systems)")
            if info.kind in ("borrowed", "mixed"):
                say(f"  note: {info.note}")
            rng = np.random.default_rng([config.seed, zlib.crc32(name.encode())])
            try:
                plan = method.plan(frame, size, history=history, rng=rng)
            except ValueError as problem:
                if history is None and "history" in str(problem):
                    raise ValueError(f"{problem}. For '{name}': {info.note}.") from problem
                raise

            for model in config.models:
                system = model.system
                label = f"{system.provider}/{system.model}"
                hit = _lookup(store, spec.task, system, plan.item_ids, context)
                missing = hit.missing
                cached = len(plan.item_ids) - len(missing)
                called, lost, log, status = 0, 0, None, "ok"

                def row(estimate: Any = None, *, n: int, state: str) -> RunRow:
                    low, high = (
                        (None, None)
                        if estimate is None or estimate.interval is None
                        else estimate.interval
                    )
                    return RunRow(
                        benchmark=name,
                        provider=system.provider,  # noqa: B023 - used before the loop moves on
                        model=system.model,  # noqa: B023
                        method=method.name,  # noqa: B023
                        n=n,
                        N=frame.N,  # noqa: B023
                        estimate=None if estimate is None else float(estimate.estimate),
                        lower=None if low is None else float(low),
                        upper=None if high is None else float(high),
                        interval_kind="none" if estimate is None else estimate.interval_kind,
                        level=None
                        if estimate is None or estimate.interval is None
                        else estimate.level,
                        cached=cached,  # noqa: B023
                        called=called,  # noqa: B023
                        failed=lost,  # noqa: B023
                        history=info.kind,  # noqa: B023
                        history_systems=info.systems,  # noqa: B023
                        history_own=info.own,  # noqa: B023
                        status=state,
                        log=log,  # noqa: B023
                        task=spec.task,  # noqa: B023
                        context=json.dumps(context, sort_keys=True),  # noqa: B023
                        interval=""
                        if estimate is None
                        else str(estimate.details.get("interval") or ""),
                        intervals=""
                        if estimate is None or not estimate.intervals
                        else json.dumps(
                            {
                                name: [one.lower, one.upper, one.kind]
                                for name, one in estimate.intervals.items()
                            }
                        ),
                        estimator=""
                        if estimate is None
                        else str(estimate.details.get("resolved") or ""),
                    )

                if missing and config.dry_run:
                    say(f"  {label}: {cached} cached, {len(missing)} would be run")
                    rows.append(row(n=cached, state="dry run"))
                    continue
                if missing:
                    problem_text = None
                    if not spec.runnable:
                        lost = len(missing)
                        problem_text = (
                            f"'{name}' exists only as cached results and cannot be run, and "
                            f"{lost} of the {len(plan.item_ids)} chosen items have no result "
                            f"for {label}"
                        )
                    else:
                        if not checked:
                            backend.preflight(config)
                            checked = True
                        say(f"  {label}: {cached} cached, running {len(missing)}")
                        outcome = backend.run(spec, model, missing, config)
                        log = outcome.log
                        scored = {
                            i: float(outcome.scores[i]) for i in missing if i in outcome.scores
                        }
                        if scored:  # kept whatever happens next
                            store.put(
                                spec.task, system, scored, context, source=outcome.source, log=log
                            )
                        called = len(scored)
                        lost = len(missing) - called
                        if outcome.interrupted:  # stop here: do not start the next model
                            note = (
                                f"{label} on '{name}': interrupted; {called} of "
                                f"{len(missing)} scores were obtained and are stored"
                            )
                            say(f"  {note}")
                            rows.append(row(n=cached + called, state=f"interrupted: {note}"))
                            _write(config, rows)
                            raise KeyboardInterrupt(note)
                        if lost:
                            reasons = [outcome.failed[i] for i in missing if i in outcome.failed]
                            first = reasons[0] if reasons else "the backend returned no score"
                            problem_text = (
                                f"{label} on '{name}': {lost} of {len(missing)} calls failed; "
                                f"{called} succeeded and are stored.\nFirst error: {first}"
                            )
                    if problem_text is not None:
                        _loud(say, problem_text)
                        rows.append(row(n=cached + called, state=f"failed: {problem_text}"))
                        if config.on_error == "stop":
                            _write(config, rows)
                            raise CallsFailed(problem_text)
                        continue
                else:
                    say(f"  {label}: all {cached} items found in the cache; nothing to run")
                scores = _lookup(store, spec.task, system, plan.item_ids, context).scores
                rows.append(
                    row(
                        plan.estimate(scores, level=config.level),
                        n=len(plan.item_ids),
                        state=status,
                    )
                )
            _write(config, rows)  # after every benchmark, so finished work is on disk
    finally:
        if own_cache:
            store.close()
    return rows


def _write(config: RunConfig, rows: Sequence[RunRow]) -> None:
    if config.output:
        write_run_csv(rows, config.output)


def write_run_csv(rows: Sequence[RunRow], path: str | Path) -> None:
    """One row per model and benchmark."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in dataclasses.fields(RunRow)])
        writer.writeheader()
        for one in rows:
            writer.writerow(dataclasses.asdict(one))


def format_rows(rows: Sequence[RunRow]) -> str:
    """A plain-text table of the rows."""
    lines = [
        f"{'benchmark':14s} {'model':44s} {'method':16s} {'n':>6s} {'N':>6s} {'estimate':>8s} "
        f"{'interval':>17s} {'kind':>8s} {'cached':>6s} {'called':>6s} {'failed':>6s}  status"
    ]
    for r in rows:
        estimate = "" if r.estimate is None else f"{r.estimate:.4f}"
        interval = "" if r.lower is None or r.upper is None else f"[{r.lower:.4f}, {r.upper:.4f}]"
        lines.append(
            f"{r.benchmark:14s} {(r.provider + '/' + r.model)[:44]:44s} {r.method[:16]:16s} {r.n:6d} "
            f"{r.N:6d} {estimate:>8s} {interval:>17s} {r.interval_kind:>8s} {r.cached:6d} "
            f"{r.called:6d} {r.failed:6d}  {r.status.splitlines()[0][:60]}"
        )
    return "\n".join(lines)
