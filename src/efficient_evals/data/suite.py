"""A suite: several tasks scored on the same systems.

Each task keeps its own item frame and score matrix. The suite only records that their rows
are the same systems in the same order, which is what lets a model be fitted across tasks.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from .frame import ItemFrame
from .matrix import ScoreMatrix
from .result_cache import SystemKey

T = TypeVar("T")
_LINK = "suite"


@dataclass(frozen=True)
class Suite:
    """Score matrices of several tasks over one list of systems.

    `tasks` maps a task name to its matrix, in a fixed order. Every matrix must have the same
    systems in the same order; `Suite.of` restricts matrices to the systems they share.
    """

    name: str
    tasks: Mapping[str, ScoreMatrix]
    _memo: dict[Hashable, Any] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.tasks:
            raise ValueError("a suite needs at least one task")
        first = next(iter(self.tasks.values()))
        own: dict[str, ScoreMatrix] = {}
        for task, matrix in self.tasks.items():
            if matrix.systems != first.systems:
                raise ValueError(
                    "every task of a suite must have the same systems in the same order; "
                    "Suite.of aligns matrices on the systems they share"
                )
            # a new wrapper around the same arrays, so that a matrix belongs to one suite only
            copy = ScoreMatrix(matrix.systems, matrix.frame, matrix.scores, matrix.mask)
            copy.remember(_LINK, (self, task))
            own[task] = copy
        object.__setattr__(self, "tasks", MappingProxyType(own))
        object.__setattr__(self, "_memo", {})

    @classmethod
    def of(cls, name: str, matrices: Mapping[str, ScoreMatrix]) -> Suite:
        """A suite over the systems that every matrix has, in the order of the first matrix."""
        if not matrices:
            raise ValueError("a suite needs at least one task")
        first = next(iter(matrices.values()))
        shared = set(first.systems).intersection(*(m.systems for m in matrices.values()))
        systems = [s for s in first.systems if s in shared]
        if not systems:
            raise ValueError(f"the tasks of suite '{name}' have no system in common")
        return cls(name, {task: m.subset(systems=systems) for task, m in matrices.items()})

    def __getitem__(self, task: str) -> ScoreMatrix:
        try:
            return self.tasks[task]
        except KeyError:
            raise KeyError(f"task '{task}' is not in suite '{self.name}'") from None

    @property
    def task_names(self) -> tuple[str, ...]:
        return tuple(self.tasks)

    @property
    def systems(self) -> tuple[SystemKey, ...]:
        return next(iter(self.tasks.values())).systems

    @property
    def n_systems(self) -> int:
        return len(self.systems)

    @property
    def frames(self) -> dict[str, ItemFrame]:
        return {task: matrix.frame for task, matrix in self.tasks.items()}

    @property
    def n_items(self) -> int:
        """Items of all tasks together."""
        return sum(matrix.frame.N for matrix in self.tasks.values())

    def truth(self) -> dict[str, npt.NDArray[np.float64]]:
        """Each system's mean score on each task: one array per task, never pooled over tasks."""
        return {task: matrix.truth() for task, matrix in self.tasks.items()}

    def subset(self, systems: Sequence[SystemKey]) -> Suite:
        """The suite restricted to some systems, in the order given."""
        return Suite(self.name, {t: m.subset(systems=systems) for t, m in self.tasks.items()})

    def cached(self, key: Hashable, compute: Callable[[], T]) -> T:
        """Compute something that depends only on this suite once, and keep it."""
        if key not in self._memo:
            self._memo[key] = compute()
        value: T = self._memo[key]
        return value


def suite_of(matrix: ScoreMatrix) -> tuple[Suite, str] | None:
    """The suite a matrix belongs to and its task name there, or None for a matrix on its own."""
    link: tuple[Suite, str] | None = matrix.recall(_LINK)
    return link
