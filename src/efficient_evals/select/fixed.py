"""Reference selectors: a given list of item ids, and a user-supplied function."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from efficient_evals.data.frame import ItemFrame

from .base import Part

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

SelectFn = Callable[
    [ItemFrame, "int | None", "ScoreMatrix | None", np.random.Generator, Collection[str]],
    "Part | Sequence[str]",
]


def pool_size(frame: ItemFrame, exclude: Collection[str] | None) -> int:
    """How many items a selector may draw from: the frame minus what earlier parts took."""
    return frame.N - len(exclude or ())


def check_part(
    part: Part, frame: ItemFrame, n: int | None, exclude: Collection[str] | None
) -> Part:
    """Raise unless the part is in the frame, has the size asked for and avoids `exclude`."""
    frame.positions(part.item_ids)
    if n is not None and part.n != n:
        raise ValueError(f"asked for {n} items, the selector returned {part.n}")
    clash = set(part.item_ids) & set(exclude or ())
    if clash:
        raise ValueError(f"{len(clash)} chosen items were excluded, e.g. {sorted(clash)[:3]}")
    return part


@dataclass(frozen=True)
class FixedIds:
    """A fixed list of item ids, taken with certainty (a take-all part)."""

    ids: Sequence[str]
    design: str = "ids"
    needs_history: bool = False
    handles_item_weights: ClassVar[bool] = True  # the choice does not depend on the weights

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", tuple(self.ids))

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        part = Part.take_all(self.ids, design=self.design, pool_size=pool_size(frame, exclude))
        return check_part(part, frame, n, exclude)


@dataclass(frozen=True)
class Custom:
    """A selector defined by a function.

    The function gets (frame, n, history, rng, exclude) and returns either a list of item ids,
    treated as take-all items, or a ready-made `Part` (for a random design with known
    inclusion probabilities).
    """

    function: SelectFn
    design: str = "custom"
    needs_history: bool = False
    handles_item_weights: ClassVar[bool] = True  # the choice does not depend on the weights

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        chosen = self.function(frame, n, history, rng, frozenset(exclude or ()))
        if not isinstance(chosen, Part):
            chosen = Part.take_all(chosen, design=self.design, pool_size=pool_size(frame, exclude))
        return check_part(chosen, frame, n, exclude)
