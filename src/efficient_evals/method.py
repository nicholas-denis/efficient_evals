"""A method pairs selectors with an estimator; a plan is that pair applied to one frame."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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

    def estimate(
        self,
        y: npt.ArrayLike,
        *,
        level: float = 0.95,
        known: Mapping[str, Any] | None = None,
    ) -> Result:
        """Estimate from the scores of `item_ids`, given in the same order.

        known  the system's scores on other benchmarks, {task: (positions, scores)}, for a
               method whose predictor learns across benchmarks; others ignore it
        """
        values = np.asarray(y, dtype=np.float64)
        if known is not None:
            return self.estimate_many(values[None, :], level=level, known=known).result(0)
        return self.fitted.estimate(values, level=level, method=self.method)

    def estimate_many(
        self,
        scores: npt.ArrayLike,
        *,
        level: float = 0.95,
        known: Mapping[str, Any] | None = None,
    ) -> Results:
        """Estimates for several systems at once; `scores` is [system, item] in `item_ids` order."""
        return estimate_many(self.fitted, scores, level=level, method=self.method, known=known)


@dataclass(frozen=True)
class Method:
    """Selectors applied in order, then an estimator.

    With one selector this is an ordinary method. With several, each later selector draws
    from the items the earlier ones left, which gives a mixed selection: typically a seed
    chosen by a method of its own, then a simple random sample of the rest.

    shares  with several selectors, the share of a budget each one takes (they sum to 1).
            `plan(frame, 100)` with shares (0.6, 0.4) gives the selectors 60 and 40 items.
            Without shares, a method with several selectors must be given one size each.
    fixed   a size of its own for some selectors (None for the others), whatever the budget.
            `plan(frame, 100)` with fixed (None, 50) gives the first selector 100 items and
            the second 50: the budget goes to the selectors without a fixed size, and the
            plan evaluates 150 items. With several selectors without a fixed size, the
            budget is divided between them by `shares`.
    """

    name: str
    selectors: tuple[Selector, ...]
    estimator: Estimator
    shares: tuple[float, ...] | None = None
    fixed: tuple[int | None, ...] | None = None

    def __post_init__(self) -> None:
        if not self.selectors:
            raise ValueError("a method needs at least one selector")
        if self.shares is not None:
            if len(self.shares) != len(self.selectors):
                raise ValueError("give one share per selector")
            if min(self.shares) <= 0 or abs(sum(self.shares) - 1) > 1e-9:
                raise ValueError(f"shares must be positive and sum to 1, got {self.shares}")
        if self.fixed is not None:
            if len(self.fixed) != len(self.selectors):
                raise ValueError("give one fixed size (or None) per selector")
            if any(size is not None and size < 1 for size in self.fixed):
                raise ValueError("a fixed size must be at least 1")
            free = sum(size is None for size in self.fixed)
            if free == 0:
                raise ValueError("at least one selector must take its size from the budget")
            if free > 1 or self.shares is not None:
                raise ValueError(
                    "with fixed sizes, exactly one selector takes the budget (no shares)"
                )

    @property
    def needs_history(self) -> bool:
        return any(s.needs_history for s in self.selectors) or bool(
            getattr(self.estimator, "needs_history", False)
        )

    def sizes(self, n: int) -> list[int]:
        """A budget of n items divided over the selectors.

        With shares: each selector but the last gets its share, rounded to the nearest item,
        and the last gets what is left, so the sizes add up to n. With fixed sizes: the one
        selector without a fixed size gets n and the others their own size, so the plan holds
        more than n items.
        """
        if self.fixed is not None:
            return [n if size is None else size for size in self.fixed]
        if self.shares is None:
            raise ValueError("give one size per selector when a method has several")
        sizes = [int(n * share + 0.5) for share in self.shares[:-1]]
        sizes.append(n - sum(sizes))
        if min(sizes) < 1:
            raise ValueError(
                f"a budget of {n} items leaves a selector of method '{self.name}' with none "
                f"(shares {self.shares})"
            )
        return sizes

    def plan(
        self,
        frame: ItemFrame,
        n: int | None | Sequence[int | None] = None,
        *,
        history: ScoreMatrix | None = None,
        rng: np.random.Generator | None = None,
    ) -> Plan:
        """Choose items and fit the estimator.

        n        the number of items: one value, or one per selector. One value for several
                 selectors is divided by the method's `shares`. None lets a selector use
                 its own size (a fixed id list, for instance).
        history  full results of past systems, for selectors and estimators that learn from them
        Raises if the estimator cannot handle the selection the selectors produced.
        """
        sizes: list[int | None]
        if n is None or isinstance(n, int):
            if len(self.selectors) > 1 and n is not None:
                sizes = list(self.sizes(n))
            else:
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
