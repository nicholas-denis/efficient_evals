"""Scores of many systems on the items of one task, read from the result cache."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from .focus import Focus
from .frame import ItemFrame
from .result_cache import ResultCache, SystemKey
from .weights import item_weights as weights_from

FloatArray = npt.NDArray[np.float64]
T = TypeVar("T")


@dataclass(frozen=True)
class ScoreMatrix:
    """Scores [system, item] for a list of systems over an item frame.

    `scores` keeps a compact dtype (uint8 for binary data). `mask`, when present, marks
    the observed cells; unobserved cells hold 0 and must not be read as scores.
    """

    systems: tuple[SystemKey, ...]
    frame: ItemFrame
    scores: npt.NDArray[Any]
    mask: npt.NDArray[np.bool_] | None = None
    _row: dict[SystemKey, int] = field(init=False, repr=False, compare=False)
    _memo: dict[Hashable, Any] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.scores.shape != (len(self.systems), self.frame.N):
            raise ValueError(
                f"scores {self.scores.shape} do not match "
                f"{len(self.systems)} systems x {self.frame.N} items"
            )
        if self.mask is not None and self.mask.shape != self.scores.shape:
            raise ValueError("mask must have the shape of scores")
        row = {s: i for i, s in enumerate(self.systems)}
        if len(row) != len(self.systems):
            raise ValueError("systems must be unique")
        object.__setattr__(self, "_row", row)
        object.__setattr__(self, "_memo", {})

    @property
    def n_systems(self) -> int:
        return len(self.systems)

    @property
    def complete(self) -> bool:
        return self.mask is None or bool(self.mask.all())

    def rows(self, systems: Sequence[SystemKey]) -> npt.NDArray[np.intp]:
        try:
            return np.fromiter((self._row[s] for s in systems), dtype=np.intp, count=len(systems))
        except KeyError as ex:
            raise KeyError(f"system {ex.args[0]!r} is not in the matrix") from None

    def truth(self) -> FloatArray:
        """Each system's score over the items it was observed on (all items if complete).

        The plain mean over items, or the weighted mean when the frame has item weights.
        Computed once and kept; the returned array is read-only.
        """
        return self.cached("truth", self._row_means)

    def _row_means(self) -> FloatArray:
        weights = self.frame.weights
        if weights is not None:
            means = self._weighted_row_means(weights)
        elif self.mask is None:
            means = np.asarray(self.scores.mean(axis=1, dtype=np.float64))
        else:
            counts = self.mask.sum(axis=1)
            totals = np.where(self.mask, self.scores, 0).sum(axis=1, dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                means = np.asarray(totals / counts, dtype=np.float64)
        means.setflags(write=False)
        return means

    def _weighted_row_means(self, weights: FloatArray) -> FloatArray:
        """sum(w * y) / sum(w) over each system's observed items, a block of rows at a time."""
        means = np.empty(self.n_systems)
        step = max(1, 4_000_000 // max(1, self.frame.N))
        for start in range(0, self.n_systems, step):
            rows = slice(start, start + step)
            block = np.asarray(self.scores[rows], dtype=np.float64)
            if self.mask is None:
                means[rows] = block @ weights / weights.sum()
            else:
                seen = self.mask[rows]
                with np.errstate(invalid="ignore", divide="ignore"):
                    means[rows] = np.where(seen, block, 0.0) @ weights / (seen @ weights)
        return means

    def cached(self, key: Hashable, compute: Callable[[], T]) -> T:
        """Compute something that depends only on this matrix once, and keep it.

        The matrix never changes, so anything derived from it can be reused. Selectors use this
        for work that would otherwise be repeated in every replication of a replay.
        """
        if key not in self._memo:
            self._memo[key] = compute()
        value: T = self._memo[key]
        return value

    def remember(self, key: Hashable, value: Any) -> None:
        """Attach a fact about this matrix (the suite it belongs to, for instance)."""
        self._memo[key] = value

    def recall(self, key: Hashable) -> Any:
        """What was attached or cached under `key`, or None."""
        return self._memo.get(key)

    def prefer(self, systems: Sequence[SystemKey]) -> None:
        """Mark systems that any draw of a subset of systems must include (see `draw_systems`).

        A mixed history uses this for the few systems measured under the benchmark's own
        definition, which would otherwise almost never be drawn from among thousands of others.
        """
        self.rows(systems)  # raises if one is not in the matrix
        self._memo["preferred"] = tuple(systems)

    @property
    def preferred(self) -> tuple[SystemKey, ...]:
        found: tuple[SystemKey, ...] = self._memo.get("preferred", ())
        return found

    def values(
        self, item_ids: Sequence[str], systems: Sequence[SystemKey] | None = None
    ) -> FloatArray:
        """Scores [system, item] for the given items as float64; NaN where unobserved."""
        cols = self.frame.positions(item_ids)
        rows = np.arange(self.n_systems) if systems is None else self.rows(systems)
        out = np.asarray(self.scores[np.ix_(rows, cols)], dtype=np.float64)
        if self.mask is not None:
            out[~self.mask[np.ix_(rows, cols)]] = np.nan
        return out

    def subset(
        self,
        *,
        systems: Sequence[SystemKey] | None = None,
        item_ids: Sequence[str] | None = None,
    ) -> ScoreMatrix:
        """The matrix restricted to some systems and/or items, in the order given."""
        rows = np.arange(self.n_systems) if systems is None else self.rows(systems)
        cols = np.arange(self.frame.N) if item_ids is None else self.frame.positions(item_ids)
        grid = np.ix_(rows, cols)
        return ScoreMatrix(
            tuple(self.systems[i] for i in rows),
            self.frame if item_ids is None else self.frame.sub(item_ids),
            np.ascontiguousarray(self.scores[grid]),
            None if self.mask is None else np.ascontiguousarray(self.mask[grid]),
        )


def draw_systems(
    matrix: ScoreMatrix,
    k: int | None,
    rng: np.random.Generator,
    *,
    focus: Focus | None = None,
    scores: npt.ArrayLike | None = None,
) -> npt.NDArray[np.intp]:
    """Rows of k systems drawn at random, in row order; all rows when k is None or too large.

    Systems marked with `ScoreMatrix.prefer` are always among them (a random k of them if
    there are more than k); the rest of the k are drawn from the other systems.

    With a `focus`, the draw is weighted towards a place in the ranking of the systems (see
    `efficient_evals.data.focus`). The ranking is by `scores` when given (one per system), and
    by each system's score on the matrix's own items otherwise. Without a focus every system
    is equally likely, and the draw is the same as it was before the option existed.
    """
    n = matrix.n_systems
    if k is None or k >= n:
        return np.arange(n, dtype=np.intp)
    weights = None
    if focus is not None:
        weights = focus.weights(matrix.truth() if scores is None else scores)
    kept = matrix.rows(matrix.preferred) if matrix.preferred else np.empty(0, dtype=np.intp)
    if len(kept) >= k:
        return np.sort(rng.choice(kept, size=k, replace=False)).astype(np.intp)
    others = np.arange(n) if len(kept) == 0 else np.setdiff1d(np.arange(n), kept)
    chance = None if weights is None else weights[others] / weights[others].sum()
    drawn = rng.choice(others, size=k - len(kept), replace=False, p=chance)
    return np.sort(np.concatenate([kept, drawn])).astype(np.intp)


def load_scores(
    cache: ResultCache,
    task: str,
    context: Mapping[str, Any] | None = None,
    *,
    repeat: int = 0,
    complete_only: bool = True,
    drop_failed: bool = True,
    item_weights: Mapping[str, Any] | None = None,
) -> ScoreMatrix:
    """Read every cached system of (task, context) into a ScoreMatrix.

    complete_only  keep only systems with a score on every item, so the result has no mask
    drop_failed    drop systems that score 0 on every item, which are failed runs in practice
    item_weights   a config entry that defines the task's score as a weighted mean of its
                   items (see `efficient_evals.data.weights`); None is the plain mean
    """
    systems, item_ids, scores, mask = cache.read_scope(task, context, repeat=repeat)
    if not systems:
        raise KeyError(f"the cache has no results for task {task!r} with this context")
    keep = np.ones(len(systems), dtype=bool)
    if complete_only and mask is not None:
        keep &= mask.all(axis=1)
    if drop_failed:
        observed = scores if mask is None else np.where(mask, scores, 0)
        keep &= observed.any(axis=1)
    if not keep.all():
        scores = scores[keep]
        mask = None if mask is None else mask[keep]
        systems = [s for s, k in zip(systems, keep, strict=True) if k]
    if mask is not None and bool(mask.all()):
        mask = None
    weights = None if item_weights is None else weights_from(item_weights, item_ids)
    return ScoreMatrix(tuple(systems), ItemFrame.of(item_ids, weights), scores, mask)
