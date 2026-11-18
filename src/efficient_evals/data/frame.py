"""The item frame: the full list of items of one task, which selections are drawn from."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class ItemFrame:
    """The items of one task, in a fixed order. `N` is the number of items.

    `weights`, when given, define the task's score as a weighted mean of the items:
    sum(w_i * y_i) / sum(w_i). They are rescaled to average 1. Without them (the usual case)
    the score is the plain mean. Two frames with the same items compare equal whatever their
    weights; `frame_hash` tells them apart.
    """

    item_ids: tuple[str, ...]
    weights: npt.NDArray[np.float64] | None = field(default=None, repr=False, compare=False)
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        index = {item: j for j, item in enumerate(self.item_ids)}
        if len(index) != len(self.item_ids):
            raise ValueError("item ids must be unique")
        if not index:
            raise ValueError("a frame needs at least one item")
        object.__setattr__(self, "_index", index)
        if self.weights is not None:
            weights = np.array(self.weights, dtype=np.float64)
            if weights.shape != (len(index),):
                raise ValueError("weights must have one value per item")
            if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
                raise ValueError("weights must be finite, not negative, and not all zero")
            weights *= len(weights) / weights.sum()
            weights.setflags(write=False)
            object.__setattr__(self, "weights", weights)

    @classmethod
    def of(cls, item_ids: Iterable[str], weights: npt.ArrayLike | None = None) -> ItemFrame:
        return cls(tuple(item_ids), None if weights is None else np.asarray(weights, dtype=float))

    @property
    def N(self) -> int:  # noqa: N802 - the population size is written N throughout
        return len(self.item_ids)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._index

    def positions(self, item_ids: Sequence[str]) -> npt.NDArray[np.intp]:
        """Column positions of the given items; raises if one is not in the frame."""
        try:
            return np.fromiter(
                (self._index[i] for i in item_ids), dtype=np.intp, count=len(item_ids)
            )
        except KeyError as ex:
            raise KeyError(f"item {ex.args[0]!r} is not in the frame") from None

    def sub(self, item_ids: Sequence[str]) -> ItemFrame:
        """A frame of some of the items, in the order given; weights are kept and rescaled."""
        if self.weights is None:
            return ItemFrame(tuple(item_ids))
        return ItemFrame(tuple(item_ids), self.weights[self.positions(item_ids)])

    @property
    def frame_hash(self) -> str:
        """Identifier of this exact list of items, in this order, with these weights."""
        h = hashlib.sha256()
        for item in self.item_ids:
            h.update(item.encode("utf-8"))
            h.update(b"\x00")
        if self.weights is not None:
            h.update(np.ascontiguousarray(self.weights).tobytes())
        return h.hexdigest()[:16]
