"""What a selector returns: parts, and the selection they add up to.

Every chosen item carries an inclusion probability. Items a method always takes (anchors, a
fixed list) are *take-all* items with probability 1. Randomly sampled items carry their
sampling probability. A selection can hold several parts, for example a method's own items
followed by a random sample of the items that were left.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from efficient_evals.data.frame import ItemFrame

if TYPE_CHECKING:
    from efficient_evals.data.matrix import ScoreMatrix

PartKind = Literal["take_all", "probability"]
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Part:
    """One group of chosen items and how they were chosen.

    pool_size is the number of items the part was drawn from: the whole frame, or what
    earlier parts left. For a probability part, every item of that pool had a known, positive
    chance of being chosen; `pi` holds the chance of each item that was.
    """

    item_ids: tuple[str, ...]
    kind: PartKind
    pi: FloatArray
    design: str
    pool_size: int
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.item_ids)
        if n == 0:
            raise ValueError("a part needs at least one item")
        if len(set(self.item_ids)) != n:
            raise ValueError("item ids within a part must be unique")
        pi = np.asarray(self.pi, dtype=np.float64)
        if pi.shape != (n,):
            raise ValueError(f"pi must have one value per item, got shape {pi.shape}")
        if not np.isfinite(pi).all() or pi.min() <= 0 or pi.max() > 1:
            raise ValueError("inclusion probabilities must lie in (0, 1]")
        if self.kind == "take_all" and not np.all(pi == 1.0):
            raise ValueError("take-all items have inclusion probability 1")
        if self.kind not in ("take_all", "probability"):
            raise ValueError(f"unknown part kind {self.kind!r}")
        if self.pool_size < n:
            raise ValueError("pool_size cannot be smaller than the number of chosen items")
        object.__setattr__(self, "pi", pi)

    @classmethod
    def take_all(
        cls,
        item_ids: Sequence[str],
        *,
        design: str,
        pool_size: int,
        meta: Mapping[str, Any] | None = None,
    ) -> Part:
        """Items taken with certainty."""
        ids = tuple(item_ids)
        return cls(ids, "take_all", np.ones(len(ids)), design, pool_size, dict(meta or {}))

    @classmethod
    def probability(
        cls,
        item_ids: Sequence[str],
        pi: npt.ArrayLike,
        *,
        design: str,
        pool_size: int,
        meta: Mapping[str, Any] | None = None,
    ) -> Part:
        """Items drawn by a random design with known inclusion probabilities."""
        ids = tuple(item_ids)
        probs = np.broadcast_to(np.asarray(pi, dtype=np.float64), (len(ids),)).copy()
        return cls(ids, "probability", probs, design, pool_size, dict(meta or {}))

    @property
    def n(self) -> int:
        return len(self.item_ids)


@dataclass(frozen=True)
class Selection:
    """The parts chosen for one evaluation, in order. `N` is the size of the frame."""

    parts: tuple[Part, ...]
    N: int  # noqa: N815 - the population size is written N throughout

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("a selection needs at least one part")
        ids = self.item_ids
        if len(set(ids)) != len(ids):
            raise ValueError("an item may be chosen by one part only")
        left = self.N
        for part in self.parts:
            if part.pool_size > left:
                raise ValueError(
                    f"part '{part.design}' claims a pool of {part.pool_size} items, "
                    f"but only {left} were left"
                )
            left -= part.n

    @property
    def item_ids(self) -> tuple[str, ...]:
        return tuple(i for part in self.parts for i in part.item_ids)

    @property
    def n(self) -> int:
        return sum(part.n for part in self.parts)

    @property
    def pi(self) -> FloatArray:
        """Inclusion probability of each chosen item, aligned with `item_ids`."""
        return np.concatenate([part.pi for part in self.parts])

    @property
    def part_index(self) -> npt.NDArray[np.intp]:
        """For each chosen item, the index of the part that chose it."""
        return np.concatenate(
            [np.full(part.n, k, dtype=np.intp) for k, part in enumerate(self.parts)]
        )

    @property
    def covered(self) -> bool:
        """Whether every item of the frame had a positive chance of being chosen.

        True when a probability part was drawn from everything the earlier parts left, or when
        all N items were chosen. A design-based interval needs this; a selection made only of
        take-all items (short of all N) does not have it.
        """
        if self.n == self.N:
            return True
        left = self.N
        for part in self.parts:
            if part.kind == "probability" and part.pool_size == left:
                return True
            left -= part.n
        return False

    def check_frame(self, frame: ItemFrame) -> None:
        """Raise unless the selection belongs to this frame."""
        if frame.N != self.N:
            raise ValueError(f"selection was made for {self.N} items, the frame has {frame.N}")
        frame.positions(self.item_ids)


@runtime_checkable
class Selector(Protocol):
    """Chooses items from a frame. Selectors that learn from past systems set `needs_history`."""

    @property
    def needs_history(self) -> bool:
        """Whether `select` must be given the results of past systems."""
        ...

    def select(
        self,
        frame: ItemFrame,
        n: int | None,
        *,
        history: ScoreMatrix | None,
        rng: np.random.Generator,
        exclude: Collection[str] | None = None,
    ) -> Part:
        """Choose `n` items (None: the selector's own size), never any item in `exclude`."""
        ...
