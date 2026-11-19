"""Which past results a method may learn from when a model is run on a benchmark.

History is whatever full results the cache holds. Nothing has to be downloaded first: a cache
that starts empty gains history as models are run on every item of a benchmark.

There are two kinds, and they are never mixed:

    same      results stored under this benchmark's own definition (same task, same context).
              Always valid. This is what a user builds up over time.
    borrowed  results for the same questions measured under another definition (a downloaded
              leaderboard, another harness), lined up through an item map. Used only when a
              run sets `history_strict: false` and there are too few systems of the first kind.

Borrowed history is safe for choosing items: the estimate still comes only from the new
model's own scores. It is an assumption for estimators that predict scores from history
(p-IRT, gp-IRT): they take items to behave under this definition as they did under the other.

A run may also ask for both at once (`history_mix: true`):

    mixed     the two stacked into one table: the systems measured under this benchmark's own
              definition, then the borrowed ones. The own systems are marked as preferred, so
              that any method that works on a random subset of the history (an IRT fit on 300
              systems, anchor points on some source systems) always includes them; among
              thousands of borrowed systems they would otherwise almost never be drawn.

Mixing treats a question as the same question under both definitions. Where the two harnesses
make a question behave differently, a model fitted to the mix describes neither exactly.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from efficient_evals.data.frame import ItemFrame
from efficient_evals.data.item_map import map_items
from efficient_evals.data.matrix import ScoreMatrix, load_scores
from efficient_evals.data.result_cache import ResultCache, SystemKey

from .config import BenchmarkSpec


@dataclass(frozen=True)
class HistoryInfo:
    """Where a history came from, for the output of a run."""

    kind: str  # "none", "same", "borrowed" or "mixed"
    systems: int
    note: str
    own: int = 0  # how many of the systems were measured under the benchmark's own definition


def resolve_cached_context(
    cache: ResultCache, task: str, partial: Mapping[str, Any]
) -> dict[str, Any]:
    """The full context of the one cached version of `task` that agrees with `partial`."""
    versions = [ctx for name, ctx in cache.scopes() if name == task]
    matches = [ctx for ctx in versions if all(ctx.get(k) == v for k, v in partial.items())]
    if len(matches) != 1:
        raise KeyError(
            f"context {dict(partial)} matches {len(matches)} cached versions of task '{task}', "
            f"need exactly one"
        )
    return matches[0]


def same_definition_history(
    cache: ResultCache,
    task: str,
    context: Mapping[str, Any],
    frame: ItemFrame,
    exclude: Collection[SystemKey] = (),
) -> ScoreMatrix | None:
    """Systems with a score on every item of the frame under exactly this task and context.

    Systems in `exclude` (the models being evaluated) and systems that score 0 on every item
    are left out. None when there is no such system.
    """
    try:
        systems = [s for s in cache.systems(task, context) if s not in set(exclude)]
    except KeyError:  # nothing has been stored under this definition yet
        return None
    if not systems:
        return None
    scores = cache.get_matrix(task, systems, frame.item_ids, context)
    keep = ~np.isnan(scores).any(axis=1)
    keep &= np.nan_to_num(scores).any(axis=1)
    if not keep.any():
        return None
    kept = scores[keep]
    binary = bool(((kept == 0) | (kept == 1)).all())
    return ScoreMatrix(
        tuple(s for s, k in zip(systems, keep, strict=True) if k),
        frame,
        kept.astype(np.uint8) if binary else kept.astype(np.float32),
    )


def borrowed_items(
    cache: ResultCache, spec: BenchmarkSpec, dataset_items: Sequence[str]
) -> tuple[str, dict[str, Any], dict[str, str]]:
    """The borrowed definition (task, context), and our item id -> its id there.

    `dataset_items` is the benchmark's whole item list in its own order (a map by position
    needs it). Only items that have results under the borrowed definition are in the mapping.
    """
    source = spec.borrowed_history
    if source is None:
        raise ValueError("the benchmark names no borrowed_history")
    task = source.task or spec.task
    context = resolve_cached_context(cache, task, source.context)
    theirs = map_items(source.items, dataset_items)
    available = set(cache.items(task, context))
    mapping = {
        ours: other
        for ours, other in zip(dataset_items, theirs, strict=True)
        if other is not None and other in available
    }
    return task, context, mapping


def borrowed_history(
    cache: ResultCache,
    spec: BenchmarkSpec,
    frame: ItemFrame,
    dataset_items: Sequence[str],
    exclude: Collection[SystemKey] = (),
) -> ScoreMatrix:
    """The borrowed results, as a matrix over this benchmark's frame and item ids."""
    task, context, mapping = borrowed_items(cache, spec, dataset_items)
    missing = sum(item not in mapping for item in frame.item_ids)
    if missing:
        raise ValueError(
            f"the borrowed history of '{spec.task}' has no results for {missing} of the "
            f"{frame.N} items; set `frame: borrowed` to make the covered items the benchmark"
        )
    scores = load_scores(cache, task, context)
    columns = scores.frame.positions([mapping[item] for item in frame.item_ids])
    rows = [i for i, s in enumerate(scores.systems) if s not in set(exclude)]
    return ScoreMatrix(
        tuple(scores.systems[i] for i in rows),
        frame,
        np.ascontiguousarray(scores.scores[np.ix_(rows, columns)]),
    )


def mixed_history(
    cache: ResultCache,
    spec: BenchmarkSpec,
    context: Mapping[str, Any],
    frame: ItemFrame,
    dataset_items: Sequence[str],
    exclude: Collection[SystemKey] = (),
) -> tuple[ScoreMatrix, int, int]:
    """Own-definition systems stacked on the borrowed ones; and how many there are of each.

    The own systems come first and are marked as preferred. A system present in both keeps its
    own-definition results.
    """
    own = same_definition_history(cache, spec.task, context, frame, exclude)
    borrowed = borrowed_history(cache, spec, frame, dataset_items, exclude)
    if own is None:
        return borrowed, 0, borrowed.n_systems
    taken = set(own.systems)
    rows = [i for i, system in enumerate(borrowed.systems) if system not in taken]
    stacked = ScoreMatrix(
        own.systems + tuple(borrowed.systems[i] for i in rows),
        frame,
        np.concatenate([np.asarray(own.scores), np.asarray(borrowed.scores)[rows]]),
    )
    stacked.prefer(own.systems)
    return stacked, own.n_systems, len(rows)


def resolve_history(
    cache: ResultCache,
    spec: BenchmarkSpec,
    context: Mapping[str, Any],
    frame: ItemFrame,
    dataset_items: Sequence[str],
    *,
    strict: bool,
    min_systems: int,
    exclude: Collection[SystemKey] = (),
    mix: bool = False,
) -> tuple[ScoreMatrix | None, HistoryInfo]:
    """The history a method may use for this benchmark, and where it came from.

    Same-definition history is used when it has at least `min_systems` systems. Otherwise,
    and only when `strict` is false and the benchmark names a `borrowed_history`, the borrowed
    one is used. Otherwise there is none.

    With `mix` (and `strict` false) the two are stacked, however many there are of each.
    """
    if mix and not strict and spec.borrowed_history is not None:
        stacked, n_own, n_borrowed = mixed_history(
            cache, spec, context, frame, dataset_items, exclude
        )
        kind = "mixed" if n_own else "borrowed"
        note = (
            f"{n_own} systems under this benchmark's own definition stacked with {n_borrowed} "
            f"borrowed from another definition ({spec.borrowed_history.context})"
        )
        return stacked, HistoryInfo(kind, stacked.n_systems, note, own=n_own)
    same = same_definition_history(cache, spec.task, context, frame, exclude)
    found = 0 if same is None else same.n_systems
    if same is not None and found >= min_systems:
        return same, HistoryInfo(
            "same", found, "results under this benchmark's own definition", own=found
        )
    short = f"{found} systems have full results under this benchmark's own definition"
    if strict:
        return None, HistoryInfo(
            "none", found, f"{short}; at least {min_systems} are needed (history_strict is true)"
        )
    if spec.borrowed_history is None:
        return None, HistoryInfo("none", found, f"{short}, and it names no borrowed_history")
    borrowed = borrowed_history(cache, spec, frame, dataset_items, exclude)
    source = spec.borrowed_history.context
    return borrowed, HistoryInfo(
        "borrowed",
        borrowed.n_systems,
        f"borrowed from another definition of the benchmark ({source}), because only {short}",
    )
