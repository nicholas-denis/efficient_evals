"""The item frame: the full list of items of one task, which selections are drawn from."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class ItemFrame:
    """The items of one task, in a fixed order. `N` is the number of items."""

    item_ids: tuple[str, ...]
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        index = {item: j for j, item in enumerate(self.item_ids)}
        if len(index) != len(self.item_ids):
            raise ValueError("item ids must be unique")
        if not index:
            raise ValueError("a frame needs at least one item")
        object.__setattr__(self, "_index", index)

    @classmethod
    def of(cls, item_ids: Iterable[str]) -> ItemFrame:
        return cls(tuple(item_ids))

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

    @property
    def frame_hash(self) -> str:
        """Identifier of this exact list of items, in this order."""
        h = hashlib.sha256()
        for item in self.item_ids:
            h.update(item.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()[:16]
