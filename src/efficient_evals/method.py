"""A method pairs selectors with an estimator; a plan is that pair applied to one frame."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame
from efficient_evals.estimate.base import (
    Estimator,
    FittedEstimator,
    ItemWeightsError,
    Result,
    Results,
    estimate_many,
)
from efficient_evals.select.base import Part, Selection, Selector

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix


@dataclass(frozen=True)
class Plan:
    """The items to evaluate, and the fitted estimator that will use their scores."""

    method: str
    selection: Selection
    fitted: FittedEstimator

    @property
    def item_ids(self) -> tuple[str, ...]:
        return self.selection.item_ids

    def estimate(self, y: npt.ArrayLike, *, level: float = 0.95) -> Result:
        """Estimate from the scores of `item_ids`, given in the same order."""
        return self.fitted.estimate(
            np.asarray(y, dtype=np.float64), level=level, method=self.method
        )

    def estimate_many(self, scores: npt.ArrayLike, *, level: float = 0.95) -> Results:
        """Estimates for several systems at once; `scores` is [system, item] in `item_ids` order."""
        return estimate_many(self.fitted, scores, level=level, method=self.method)


@dataclass(frozen=True)
class Method:
    """Selectors applied in order, then an estimator.

    With one selector this is an ordinary method. With several, each later selector draws
    from the items the earlier ones left, which gives a mixed selection.
    """

    name: str
    selectors: tuple[Selector, ...]
    estimator: Estimator

    def __post_init__(self) -> None:
        if not self.selectors:
            raise ValueError("a method needs at least one selector")

    @property
    def needs_history(self) -> bool:
        return any(s.needs_history for s in self.selectors)

    def plan(
        self,
        frame: ItemFrame,
        n: int | None | Sequence[int | None] = None,
        *,
        history: ScoreMatrix | None = None,
        rng: np.random.Generator | None = None,
    ) -> Plan:
        """Choose items and fit the estimator.

        n        the number of items: one value, or one per selector. None lets a selector
                 use its own size (a fixed id list, for instance).
        history  full results of past systems, for selectors and estimators that learn from them
        Raises if the estimator cannot handle the selection the selectors produced.
        """
        sizes: list[int | None]
        if n is None or isinstance(n, int):
            if len(self.selectors) > 1 and n is not None:
                raise ValueError("give one size per selector when a method has several")
            sizes = [n] * len(self.selectors)
        else:
            sizes = list(n)
            if len(sizes) != len(self.selectors):
                raise ValueError(f"expected {len(self.selectors)} sizes, got {len(sizes)}")
        if self.needs_history and history is None:
            raise ValueError(f"method '{self.name}' needs the results of past systems (history)")
        if history is not None and history.frame.item_ids != frame.item_ids:
            raise ValueError("history must be over the same item frame")
        if frame.weights is not None:
            # a weighted score is a different target; every piece must say it estimates it
            lacking = [
                type(piece).__name__
                for piece in (*self.selectors, self.estimator)
                if not getattr(piece, "handles_item_weights", False)
            ]
            if lacking:
                raise ItemWeightsError(
                    f"this task's score is a weighted mean of its items (the frame has item "
                    f"weights), which {' and '.join(lacking)} of method '{self.name}' "
                    f"do not support yet"
                )
        rng = rng if rng is not None else np.random.default_rng()

        parts: list[Part] = []
        chosen: set[str] = set()
        for selector, size in zip(self.selectors, sizes, strict=True):
            part = selector.select(frame, size, history=history, rng=rng, exclude=frozenset(chosen))
            parts.append(part)
            chosen.update(part.item_ids)
        selection = Selection(tuple(parts), frame.N)
        selection.check_frame(frame)
        if not self.estimator.supports(selection):
            designs = " + ".join(p.design for p in parts)
            raise ValueError(
                f"estimator {type(self.estimator).__name__} cannot handle the selection "
                f"'{designs}' produced by method '{self.name}'"
            )
        return Plan(self.name, selection, self.estimator.fit(selection, frame, history=history))
