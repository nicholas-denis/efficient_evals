"""Simple random sampling without replacement."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from efficient_evals.data.frame import ItemFrame

from .base import Part

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

SRS_DESIGN = "srs"


@dataclass(frozen=True)
class SRS:
    """Draw n items at random, without replacement, from the items not yet taken.

    Every subset of size n of the pool is equally likely, so each item of the pool has
    inclusion probability n / (pool size). The pool is the frame minus `exclude`, which lets
    the same selector add a random sample to items another selector already chose.

    as_seed  report the drawn items as taken with certainty (a take-all part). For a random
             sample used as a seed: a predictor is fitted on it and a second random sample,
             drawn from the remaining items, corrects the predictions. Given the first
             draw, the estimate is unbiased over the second, whatever the first was.
    """

    as_seed: bool = False
    needs_history: bool = False
    handles_item_weights: ClassVar[bool] = True  # the draw does not depend on the weights

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        if n is None:
            raise ValueError("SRS needs the number of items to draw")
        available = np.ones(frame.N, dtype=bool)
        if exclude:
            available[frame.positions(list(exclude))] = False
        pool = np.flatnonzero(available)
        if not 1 <= n <= len(pool):
            raise ValueError(f"cannot draw {n} items from a pool of {len(pool)}")
        chosen = np.sort(rng.choice(pool, size=n, replace=False))
        if self.as_seed:
            return Part.take_all(
                [frame.item_ids[j] for j in chosen], design="srs_seed", pool_size=len(pool)
            )
        return Part.probability(
            [frame.item_ids[j] for j in chosen],
            n / len(pool),
            design=SRS_DESIGN,
            pool_size=len(pool),
        )
